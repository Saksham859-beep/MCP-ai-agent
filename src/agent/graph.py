"""LangGraph StateGraph assembly for the ShopEase customer-support workflow."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.agent.mcp_client import SupportMCPClient
from src.agent.nodes.agent_node import make_agent_node
from src.agent.nodes.classify_intent import classify_intent_node
from src.agent.nodes.escalate import make_escalate_node
from src.agent.nodes.finalize import make_finalize_node
from src.agent.nodes.human_approval import make_human_approval_node
from src.agent.nodes.ingest import ingest_node
from src.agent.nodes.policy_gate import make_policy_gate_node
from src.agent.nodes.tool_executor import make_tool_executor_node
from src.agent.state import AgentState
from src.core.audit import AuditRepository
from src.core.config import Settings, get_settings


@dataclass
class AgentGraphDeps:
    """Dependencies required to build the compiled support workflow."""

    llm: BaseChatModel
    tools: list[BaseTool]
    mcp_client: SupportMCPClient
    session_factory: async_sessionmaker[AsyncSession]
    audit_repo: AuditRepository
    settings: Settings | None = None


def _route_after_agent(state: AgentState) -> Literal["policy_gate", "escalate", "finalize"]:
    if state.get("escalation_reason"):
        return "escalate"
    messages = state.get("messages", [])
    last_msg = messages[-1] if messages else None
    if isinstance(last_msg, AIMessage) and last_msg.tool_calls:
        return "policy_gate"
    return "finalize"


def _route_after_policy_gate(
    state: AgentState,
) -> Literal["tool_executor", "human_approval", "escalate"]:
    if state.get("escalation_reason") or not state.get("pending_action"):
        return "escalate"
    pending = state["pending_action"]
    assert pending is not None
    if pending.get("requires_approval"):
        return "human_approval"
    return "tool_executor"


def _route_after_human_approval(
    state: AgentState,
) -> Literal["tool_executor", "agent"]:
    if state.get("approval_status") in {"approved", "edited"}:
        return "tool_executor"
    return "agent"


def _route_after_tool_executor(state: AgentState) -> Literal["agent", "escalate"]:
    if state.get("escalation_reason"):
        return "escalate"
    return "agent"


def build_support_graph(
    deps: AgentGraphDeps,
    *,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph[AgentState, None, AgentState, AgentState]:
    """Build and compile the 8-node ShopEase LangGraph workflow."""
    cfg = deps.settings or get_settings()

    builder: StateGraph[AgentState, None, AgentState, AgentState] = StateGraph(AgentState)

    builder.add_node("ingest", ingest_node)
    builder.add_node("classify_intent", classify_intent_node)
    builder.add_node(
        "agent",
        make_agent_node(deps.llm, deps.tools, max_steps=cfg.max_agent_steps),
    )
    builder.add_node(
        "policy_gate",
        make_policy_gate_node(high_value_refund_threshold=cfg.high_value_refund_threshold),
    )
    builder.add_node(
        "human_approval",
        make_human_approval_node(
            deps.session_factory,
            deps.audit_repo,
            approval_ttl_minutes=cfg.approval_ttl_minutes,
        ),
    )
    builder.add_node(
        "tool_executor",
        make_tool_executor_node(deps.mcp_client, deps.session_factory, deps.audit_repo),
    )
    builder.add_node("escalate", make_escalate_node(deps.mcp_client, deps.audit_repo))
    builder.add_node("finalize", make_finalize_node(deps.audit_repo))

    builder.add_edge(START, "ingest")
    builder.add_edge("ingest", "classify_intent")
    builder.add_edge("classify_intent", "agent")

    builder.add_conditional_edges(
        "agent",
        _route_after_agent,
        {
            "policy_gate": "policy_gate",
            "escalate": "escalate",
            "finalize": "finalize",
        },
    )
    builder.add_conditional_edges(
        "policy_gate",
        _route_after_policy_gate,
        {
            "tool_executor": "tool_executor",
            "human_approval": "human_approval",
            "escalate": "escalate",
        },
    )
    builder.add_conditional_edges(
        "human_approval",
        _route_after_human_approval,
        {
            "tool_executor": "tool_executor",
            "agent": "agent",
        },
    )
    builder.add_conditional_edges(
        "tool_executor",
        _route_after_tool_executor,
        {
            "agent": "agent",
            "escalate": "escalate",
        },
    )
    builder.add_edge("escalate", END)
    builder.add_edge("finalize", END)

    return builder.compile(checkpointer=checkpointer)
