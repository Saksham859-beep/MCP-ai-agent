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
    approvals = state.get("approval_history") or []
    approval_lines = (
        "; ".join(
            f"{a.get('approval_id')}:{a.get('tool')}={a.get('status')}({a.get('reason', '')})"
            for a in approvals[-5:]
        )
        if approvals
        else "none"
    )
    context_header = (
        f"{SYSTEM_PROMPT}\n\n"
        f"[VERIFIED_CONTEXT] customer_id={state['customer_id']}, "
        f"ticket_id={state.get('ticket_id') or 'none'}, "
        f"intent={state.get('intent', 'other')}, "
        f"step={state.get('step_count', 0)}\n"
        f"[THREAD_APPROVALS] {approval_lines}"
    )
    if state.get("approval_status") == "rejected":
        rej_reason = state.get("approval_decision_reason") or "Declined by human approver."
        context_header += (
            f"\n[SUPERVISOR_DECISION] The human approver REJECTED the requested sensitive "
            f"action (reason: {rej_reason}). Do NOT re-call the rejected sensitive tool or "
            "submit another sensitive tool call right now. Politely inform the customer of "
            "the rejection and reason, and offer non-destructive alternatives."
        )

    prepared: list[AnyMessage] = [SystemMessage(content=context_header)]

    raw_messages = list(state.get("messages", []))
    answered_call_ids = {
        m.tool_call_id for m in raw_messages if isinstance(m, ToolMessage) and m.tool_call_id
    }

    for msg in raw_messages:
        if isinstance(msg, HumanMessage):
            content = str(msg.content)
            if "<untrusted_customer_message>" not in content:
                content = wrap_untrusted_customer_message(content)
            prepared.append(HumanMessage(content=content, id=msg.id))
        elif isinstance(msg, AIMessage) and msg.tool_calls:
            # Strip dangling tool_calls that have no matching ToolMessage so APIs stay valid.
            valid_calls = [tc for tc in msg.tool_calls if tc.get("id") in answered_call_ids]
            if valid_calls:
                prepared.append(
                    AIMessage(
                        content=msg.content,
                        tool_calls=valid_calls,
                        id=msg.id,
                    )
                )
            elif msg.content:
                prepared.append(AIMessage(content=msg.content, id=msg.id))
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
