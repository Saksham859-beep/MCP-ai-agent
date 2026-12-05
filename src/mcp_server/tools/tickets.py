"""Ticket-related MCP tools."""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import ValidationError

from src.mcp_server.schemas import (
    AddTicketNoteInput,
    GetTicketInput,
    SearchTicketsInput,
    make_error_response,
)
from src.mcp_server.service import SupportDataService


def register_ticket_tools(mcp: FastMCP, service: SupportDataService) -> None:
    """Register ticket lookup, search, and note-taking tools on FastMCP."""

    @mcp.tool(
        name="get_ticket",
        description=(
            "Fetch a single support ticket by ticket_id for the verified customer_id. "
            "Read-only operation."
        ),
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
        ),
    )
    async def get_ticket(ticket_id: str, customer_id: str) -> dict[str, Any]:
        try:
            payload = GetTicketInput(ticket_id=ticket_id, customer_id=customer_id)
        except ValidationError as exc:
            return make_error_response("VALIDATION_ERROR", str(exc), retryable=False)
        return await service.get_ticket(payload)

    @mcp.tool(
        name="search_tickets",
        description=(
            "Search support tickets belonging to customer_id with optional status filter "
            "and pagination (limit, offset)."
        ),
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
        ),
    )
    async def search_tickets(
        customer_id: str,
        status: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> dict[str, Any]:
        try:
            payload = SearchTicketsInput(
                customer_id=customer_id, status=status, limit=limit, offset=offset
            )
        except ValidationError as exc:
            return make_error_response("VALIDATION_ERROR", str(exc), retryable=False)
        return await service.search_tickets(payload)

    @mcp.tool(
        name="add_ticket_note",
        description=(
            "Append an internal support note to an existing ticket belonging to customer_id. "
            "Low-risk write supporting optional idempotency_key."
        ),
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=True,
        ),
    )
    async def add_ticket_note(
        ticket_id: str,
        customer_id: str,
        note: str,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        try:
            payload = AddTicketNoteInput(
                ticket_id=ticket_id,
                customer_id=customer_id,
                note=note,
                idempotency_key=idempotency_key,
            )
        except ValidationError as exc:
            return make_error_response("VALIDATION_ERROR", str(exc), retryable=False)
        return await service.add_ticket_note(payload)
