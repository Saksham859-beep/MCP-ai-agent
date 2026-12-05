"""Refund and escalation MCP tools."""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import ValidationError

from src.mcp_server.schemas import (
    EscalateToHumanInput,
    IssueRefundInput,
    make_error_response,
)
from src.mcp_server.service import SupportDataService


def register_refund_and_escalation_tools(mcp: FastMCP, service: SupportDataService) -> None:
    """Register refund and human-escalation tools on FastMCP."""

    @mcp.tool(
        name="issue_refund",
        description=(
            "Issue a partial or full refund for an order up to its remaining refundable amount. "
            "Sensitive high-risk action requiring human approval and idempotency_key."
        ),
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=True,
            idempotentHint=True,
        ),
    )
    async def issue_refund(
        order_id: str,
        customer_id: str,
        amount: float,
        reason: str,
        idempotency_key: str,
    ) -> dict[str, Any]:
        try:
            payload = IssueRefundInput(
                order_id=order_id,
                customer_id=customer_id,
                amount=amount,
                reason=reason,
                idempotency_key=idempotency_key,
            )
        except ValidationError as exc:
            return make_error_response("VALIDATION_ERROR", str(exc), retryable=False)
        return await service.issue_refund(payload)

    @mcp.tool(
        name="escalate_to_human",
        description=(
            "Escalate a ticket to a human specialist when fraud, legal threat, strong "
            "dissatisfaction, explicit human request, or repeated tool failures occur."
        ),
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=False,
        ),
    )
    async def escalate_to_human(
        ticket_id: str,
        customer_id: str,
        summary: str,
    ) -> dict[str, Any]:
        try:
            payload = EscalateToHumanInput(
                ticket_id=ticket_id, customer_id=customer_id, summary=summary
            )
        except ValidationError as exc:
            return make_error_response("VALIDATION_ERROR", str(exc), retryable=False)
        return await service.escalate_to_human(payload)
