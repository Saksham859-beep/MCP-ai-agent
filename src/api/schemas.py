"""Pydantic v2 request and response models for the FastAPI gateway."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class SendMessageRequest(BaseModel):
    """Customer message payload for POST /v1/threads/{thread_id}/messages."""

    message: str = Field(..., min_length=1, max_length=4000)
    customer_id: str | None = Field(
        default=None,
        description="Optional customer_id; verified against caller identity for customer tokens",
    )
    ticket_id: str | None = Field(default=None, max_length=64)


class ApprovalDecisionRequest(BaseModel):
    """Human decision payload for POST /v1/approvals/{id}/decision."""

    decision: Literal["approve", "edit", "reject"]
    edited_args: dict[str, Any] | None = Field(
        default=None,
        description="Modified tool arguments when decision is 'edit'",
    )
    reason: str | None = Field(default=None, max_length=1000)


class ApprovalRecordResponse(BaseModel):
    """Serialized approval request returned by GET /v1/approvals."""

    id: str
    thread_id: str
    customer_id: str
    ticket_id: str | None
    tool_name: str
    risk_level: str
    risk_reason: str
    justification: str
    original_args: dict[str, Any]
    edited_args: dict[str, Any] | None
    idempotency_key: str | None
    status: str
    decided_by: str | None
    decision_reason: str | None
    decided_at: str | None
    expires_at: str | None
    created_at: str | None


class ApprovalDecisionResponse(BaseModel):
    """Response returned after deciding an approval and resuming the LangGraph thread."""

    approval: ApprovalRecordResponse
    thread_id: str
    resumed_status: str
    resolution: str | None = None


class ThreadStateResponse(BaseModel):
    """Snapshot of a conversation thread from the LangGraph checkpointer."""

    thread_id: str
    intent: str | None = None
    approval_status: str | None = None
    approval_id: str | None = None
    resolution: str | None = None
    escalation_reason: str | None = None
    pending_interrupt: dict[str, Any] | None = None
    messages: list[dict[str, Any]] = Field(default_factory=list)
