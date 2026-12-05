"""Node 3: agent — invokes LLM with system prompt, delimited data, and bound MCP tools."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool

from src.agent.prompts import (
    SYSTEM_PROMPT,
    wrap_untrusted_customer_message,
    wrap_untrusted_tool_output,
)
from src.agent.state import AgentState


def _prepare_llm_messages(state: AgentState) -> list[AnyMessage]:
    """Build LLM input messages with explicit untrusted-data delimiters."""
    context_header = (
        f"{SYSTEM_PROMPT}\n\n"
        f"[VERIFIED_CONTEXT] customer_id={state['customer_id']}, "
        f"ticket_id={state.get('ticket_id') or 'none'}, "
        f"intent={state.get('intent', 'other')}, "
        f"step={state.get('step_count', 0)}"
    )
    prepared: list[AnyMessage] = [SystemMessage(content=context_header)]

    for msg in state.get("messages", []):
        if isinstance(msg, HumanMessage):
            content = str(msg.content)
            if "<untrusted_customer_message>" not in content:
                content = wrap_untrusted_customer_message(content)
            prepared.append(HumanMessage(content=content, id=msg.id))
        elif isinstance(msg, ToolMessage):
            content = str(msg.content)
            tool_name = msg.name or "mcp_tool"
            if "<untrusted_tool_output" not in content:
                content = wrap_untrusted_tool_output(tool_name, content)
            prepared.append(
                ToolMessage(
                    content=content,
                    tool_call_id=msg.tool_call_id,
                    name=msg.name,
                    id=msg.id,
                )
            )
        else:
            prepared.append(msg)

    return prepared


def make_agent_node(
    llm: BaseChatModel,
    tools: list[BaseTool],
    *,
    max_steps: int = 8,
) -> Any:
    """Create the LangGraph agent node bound to allowed MCP tools."""
    bound_llm = llm.bind_tools(tools)

    async def agent_node(state: AgentState) -> dict[str, Any]:
        current_step = state.get("step_count", 0)
        if current_step >= max_steps:
            return {
                "escalation_reason": (
                    f"Maximum agent step limit ({max_steps}) exceeded without resolution."
                )
            }
        if state.get("failed_tool_attempts", 0) >= 2:
            return {
                "escalation_reason": (
                    state.get("last_error") or "Two consecutive tool attempts failed."
                )
            }

        llm_messages = _prepare_llm_messages(state)
        response = await bound_llm.ainvoke(llm_messages)
        if not isinstance(response, AIMessage):
            response = AIMessage(content=str(getattr(response, "content", response)))

        return {
            "messages": [response],
            "step_count": current_step + 1,
            "pending_action": None,
        }

    return agent_node
