"""Pydantic schemas and structured error helpers for the ShopEase MCP server."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ToolError(BaseModel):
    """Structured error returned by all MCP tools."""

    code: str = Field(..., description="Machine-readable error code")
    message: str = Field(..., description="Human-readable error description")
    retryable: bool = Field(default=False, description="Whether the caller may retry")


def make_error_response(code: str, message: str, *, retryable: bool = False) -> dict[str, Any]:
    """Build a structured error envelope."""
    return {
        "ok": False,
        "error": ToolError(code=code, message=message, retryable=retryable).model_dump(),
    }


def make_ok_response(data: dict[str, Any]) -> dict[str, Any]:
    """Build a structured success envelope."""
    return {"ok": True, "data": data}


class GetTicketInput(BaseModel):
    ticket_id: str = Field(..., min_length=1, max_length=64, description="Ticket ID, e.g. TKT-5001")
    customer_id: str = Field(
        ..., min_length=1, max_length=64, description="Authenticated customer ID"
    )


class SearchTicketsInput(BaseModel):
    customer_id: str = Field(
        ..., min_length=1, max_length=64, description="Authenticated customer ID"
    )
    status: str | None = Field(
        default=None,
        description="Optional status filter: open, pending_approval, escalated, resolved, closed",
    )
    limit: int = Field(default=20, ge=1, le=50, description="Max tickets to return")
    offset: int = Field(default=0, ge=0, description="Pagination offset")


class GetOrderStatusInput(BaseModel):
    order_id: str = Field(..., min_length=1, max_length=64, description="Order ID, e.g. ORD-1001")
    customer_id: str = Field(
        ..., min_length=1, max_length=64, description="Authenticated customer ID"
    )


class ListCustomerOrdersInput(BaseModel):
    customer_id: str = Field(
        ..., min_length=1, max_length=64, description="Authenticated customer ID"
    )
    limit: int = Field(default=20, ge=1, le=20, description="Max orders to return (up to 20)")


class AddTicketNoteInput(BaseModel):
    ticket_id: str = Field(..., min_length=1, max_length=64, description="Ticket ID")
    customer_id: str = Field(
        ..., min_length=1, max_length=64, description="Authenticated customer ID"
    )
    note: str = Field(..., min_length=1, max_length=2000, description="Internal support note text")
    idempotency_key: str | None = Field(
        default=None, max_length=128, description="Optional idempotency key"
    )


class IssueRefundInput(BaseModel):
    order_id: str = Field(..., min_length=1, max_length=64, description="Order ID to refund")
    customer_id: str = Field(
        ..., min_length=1, max_length=64, description="Authenticated customer ID"
    )
    amount: float = Field(..., gt=0.0, description="Refund amount in order currency")
    reason: str = Field(..., min_length=3, max_length=500, description="Refund justification")
    idempotency_key: str = Field(
        ..., min_length=4, max_length=128, description="Unique idempotency key for this refund"
    )


class CancelOrderInput(BaseModel):
    order_id: str = Field(..., min_length=1, max_length=64, description="Order ID to cancel")
    customer_id: str = Field(
        ..., min_length=1, max_length=64, description="Authenticated customer ID"
    )
    reason: str = Field(..., min_length=3, max_length=500, description="Cancellation reason")
    idempotency_key: str = Field(
        ..., min_length=4, max_length=128, description="Unique idempotency key for cancellation"
    )


class UpdateShippingAddressInput(BaseModel):
    order_id: str = Field(..., min_length=1, max_length=64, description="Order ID to update")
    customer_id: str = Field(
        ..., min_length=1, max_length=64, description="Authenticated customer ID"
    )
    address: str = Field(
        ..., min_length=5, max_length=500, description="New full shipping street address"
    )


class EscalateToHumanInput(BaseModel):
    ticket_id: str = Field(..., min_length=1, max_length=64, description="Ticket ID to escalate")
    customer_id: str = Field(
        ..., min_length=1, max_length=64, description="Authenticated customer ID"
    )
    summary: str = Field(
        ..., min_length=3, max_length=2000, description="Concise handoff summary for human agent"
    )
