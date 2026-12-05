"""LangGraph state schema for the ShopEase customer-support workflow."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

IntentType = Literal[
    "order_status",
    "ticket_status",
    "refund",
    "cancel",
    "address_change",
    "general_faq",
    "other",
]

ApprovalStatus = Literal["none", "pending", "approved", "edited", "rejected"]


class AgentState(TypedDict):
    """Persistent state saved in the Postgres LangGraph checkpointer."""

    messages: Annotated[list[AnyMessage], add_messages]
    thread_id: str
    correlation_id: str
    customer_id: str
    ticket_id: str | None
    intent: str
    pending_action: dict[str, Any] | None
    approval_status: ApprovalStatus
    approval_id: str | None
    approval_decision_reason: str | None
    retry_count: int
    failed_tool_attempts: int
    step_count: int
    last_error: str | None
    escalation_reason: str | None
    resolution: str | None
    tool_events: Annotated[list[dict[str, Any]], operator.add]
    approval_history: Annotated[list[dict[str, Any]], operator.add]
