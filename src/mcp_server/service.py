"""Async business-logic service backing MCP tools with validation & idempotency."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.models import IdempotencyKey, Order, Ticket
from src.mcp_server.schemas import (
    AddTicketNoteInput,
    CancelOrderInput,
    EscalateToHumanInput,
    GetOrderStatusInput,
    GetTicketInput,
    IssueRefundInput,
    ListCustomerOrdersInput,
    SearchTicketsInput,
    UpdateShippingAddressInput,
    make_error_response,
    make_ok_response,
)

CANCELLABLE_STATES = {"processing", "packed"}
ADDRESS_EDITABLE_STATES = {"processing", "packed"}
REFUNDABLE_STATES = {"processing", "packed", "shipped", "delivered"}


def _hash_payload(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _serialize_order(order: Order) -> dict[str, Any]:
    return {
        "order_id": order.id,
        "customer_id": order.customer_id,
        "status": order.status,
        "total_amount": float(order.total_amount),
        "refunded_amount": float(order.refunded_amount),
        "remaining_refundable": float(order.total_amount - order.refunded_amount),
        "currency": order.currency,
        "shipping_address": order.shipping_address,
        "tracking_number": order.tracking_number,
        "carrier": order.carrier,
        "items": order.items_json,
        "updated_at": order.updated_at.isoformat() if order.updated_at else None,
    }


def _serialize_ticket(ticket: Ticket) -> dict[str, Any]:
    return {
        "ticket_id": ticket.id,
        "customer_id": ticket.customer_id,
        "order_id": ticket.order_id,
        "subject": ticket.subject,
        "status": ticket.status,
        "priority": ticket.priority,
        "notes": ticket.notes,
        "escalation_reason": ticket.escalation_reason,
        "updated_at": ticket.updated_at.isoformat() if ticket.updated_at else None,
    }


class SupportDataService:
    """Validates ownership, state transitions, and idempotency against Postgres/SQLite."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def _check_idempotency(
        self,
        session: AsyncSession,
        key: str,
        tool_name: str,
        request_hash: str,
    ) -> dict[str, Any] | None:
        existing = await session.scalar(select(IdempotencyKey).where(IdempotencyKey.key == key))
        if existing is None:
            return None
        if existing.tool_name != tool_name or existing.request_hash != request_hash:
            return make_error_response(
                "IDEMPOTENCY_CONFLICT",
                "Idempotency key already used with different parameters.",
                retryable=False,
            )
        replayed = dict(existing.response_json)
        if isinstance(replayed.get("data"), dict):
            replayed["data"] = {**replayed["data"], "idempotent_replay": True}
        return replayed

    async def _save_idempotency(
        self,
        session: AsyncSession,
        key: str,
        tool_name: str,
        request_hash: str,
        response: dict[str, Any],
    ) -> None:
        session.add(
            IdempotencyKey(
                key=key,
                tool_name=tool_name,
                request_hash=request_hash,
                response_json=response,
            )
        )

    async def get_ticket(self, params: GetTicketInput) -> dict[str, Any]:
        async with self._session_factory() as session:
            ticket = await session.scalar(select(Ticket).where(Ticket.id == params.ticket_id))
            if ticket is None:
                return make_error_response("NOT_FOUND", f"Ticket {params.ticket_id} not found.")
            if ticket.customer_id != params.customer_id:
                return make_error_response(
                    "FORBIDDEN", "You do not have permission to access this ticket."
                )
            return make_ok_response(_serialize_ticket(ticket))

    async def search_tickets(self, params: SearchTicketsInput) -> dict[str, Any]:
        async with self._session_factory() as session:
            stmt = select(Ticket).where(Ticket.customer_id == params.customer_id)
            if params.status:
                stmt = stmt.where(Ticket.status == params.status)
            stmt = stmt.order_by(Ticket.created_at.desc()).offset(params.offset).limit(params.limit)
            rows = (await session.scalars(stmt)).all()
            return make_ok_response(
                {
                    "tickets": [_serialize_ticket(t) for t in rows],
                    "count": len(rows),
                    "offset": params.offset,
                    "limit": params.limit,
                }
            )

    async def get_order_status(self, params: GetOrderStatusInput) -> dict[str, Any]:
        async with self._session_factory() as session:
            order = await session.scalar(select(Order).where(Order.id == params.order_id))
            if order is None:
                return make_error_response("NOT_FOUND", f"Order {params.order_id} not found.")
            if order.customer_id != params.customer_id:
                return make_error_response(
                    "FORBIDDEN", "You do not have permission to access this order."
                )
            return make_ok_response(_serialize_order(order))

    async def list_customer_orders(self, params: ListCustomerOrdersInput) -> dict[str, Any]:
        async with self._session_factory() as session:
            stmt = (
                select(Order)
                .where(Order.customer_id == params.customer_id)
                .order_by(Order.created_at.desc())
                .limit(params.limit)
            )
            orders = (await session.scalars(stmt)).all()
            return make_ok_response(
                {
                    "orders": [_serialize_order(o) for o in orders],
                    "count": len(orders),
                }
            )

    async def add_ticket_note(self, params: AddTicketNoteInput) -> dict[str, Any]:
        async with self._session_factory() as session:
            req_hash = _hash_payload(params.model_dump(exclude={"idempotency_key"}))
            if params.idempotency_key:
                cached = await self._check_idempotency(
                    session, params.idempotency_key, "add_ticket_note", req_hash
                )
                if cached is not None:
                    return cached

            ticket = await session.scalar(select(Ticket).where(Ticket.id == params.ticket_id))
            if ticket is None:
                return make_error_response("NOT_FOUND", f"Ticket {params.ticket_id} not found.")
            if ticket.customer_id != params.customer_id:
                return make_error_response(
                    "FORBIDDEN", "You do not have permission to modify this ticket."
                )

            note_entry = {
                "id": f"note-{uuid.uuid4().hex[:8]}",
                "author": "agent",
                "content": params.note,
                "created_at": datetime.now(UTC).isoformat(),
            }
            ticket.notes = [*list(ticket.notes or []), note_entry]
            response = make_ok_response(
                {"ticket_id": ticket.id, "note": note_entry, "total_notes": len(ticket.notes)}
            )
            if params.idempotency_key:
                await self._save_idempotency(
                    session, params.idempotency_key, "add_ticket_note", req_hash, response
                )
            await session.commit()
            return response

    async def issue_refund(self, params: IssueRefundInput) -> dict[str, Any]:
        async with self._session_factory() as session:
            req_hash = _hash_payload(params.model_dump(exclude={"idempotency_key"}))
            cached = await self._check_idempotency(
                session, params.idempotency_key, "issue_refund", req_hash
            )
            if cached is not None:
                return cached

            order = await session.scalar(select(Order).where(Order.id == params.order_id))
            if order is None:
                return make_error_response("NOT_FOUND", f"Order {params.order_id} not found.")
            if order.customer_id != params.customer_id:
                return make_error_response(
                    "FORBIDDEN", "You do not have permission to refund this order."
                )
            if order.status not in REFUNDABLE_STATES:
                return make_error_response(
                    "INVALID_STATE",
                    f"Order {order.id} in status '{order.status}' cannot be refunded.",
                )

            requested = Decimal(str(params.amount)).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
            remaining = order.total_amount - order.refunded_amount
            if requested <= Decimal("0.00") or requested > remaining:
                return make_error_response(
                    "INVALID_AMOUNT",
                    f"Refund amount {requested} exceeds remaining refundable balance {remaining}.",
                )

            order.refunded_amount = (order.refunded_amount + requested).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
            if order.refunded_amount >= order.total_amount:
                order.status = "refunded"

            response = make_ok_response(
                {
                    "refund_id": f"REF-{uuid.uuid4().hex[:10].upper()}",
                    "order_id": order.id,
                    "refunded_amount": float(requested),
                    "total_refunded": float(order.refunded_amount),
                    "order_status": order.status,
                    "reason": params.reason,
                    "idempotency_key": params.idempotency_key,
                    "idempotent_replay": False,
                }
            )
            await self._save_idempotency(
                session, params.idempotency_key, "issue_refund", req_hash, response
            )
            await session.commit()
            return response

    async def cancel_order(self, params: CancelOrderInput) -> dict[str, Any]:
        async with self._session_factory() as session:
            req_hash = _hash_payload(params.model_dump(exclude={"idempotency_key"}))
            cached = await self._check_idempotency(
                session, params.idempotency_key, "cancel_order", req_hash
            )
            if cached is not None:
                return cached

            order = await session.scalar(select(Order).where(Order.id == params.order_id))
            if order is None:
                return make_error_response("NOT_FOUND", f"Order {params.order_id} not found.")
            if order.customer_id != params.customer_id:
                return make_error_response(
                    "FORBIDDEN", "You do not have permission to cancel this order."
                )
            if order.status not in CANCELLABLE_STATES:
                return make_error_response(
                    "INVALID_STATE",
                    f"Order {order.id} is '{order.status}'; cancel only allowed before shipping.",
                )

            order.status = "cancelled"
            response = make_ok_response(
                {
                    "order_id": order.id,
                    "status": order.status,
                    "reason": params.reason,
                    "idempotency_key": params.idempotency_key,
                    "idempotent_replay": False,
                }
            )
            await self._save_idempotency(
                session, params.idempotency_key, "cancel_order", req_hash, response
            )
            await session.commit()
            return response

    async def update_shipping_address(self, params: UpdateShippingAddressInput) -> dict[str, Any]:
        async with self._session_factory() as session:
            order = await session.scalar(select(Order).where(Order.id == params.order_id))
            if order is None:
                return make_error_response("NOT_FOUND", f"Order {params.order_id} not found.")
            if order.customer_id != params.customer_id:
                return make_error_response(
                    "FORBIDDEN", "You do not have permission to update this order."
                )
            if order.status not in ADDRESS_EDITABLE_STATES:
                return make_error_response(
                    "INVALID_STATE",
                    f"Shipping address cannot be updated once order is '{order.status}'.",
                )

            previous = order.shipping_address
            order.shipping_address = params.address.strip()
            await session.commit()
            return make_ok_response(
                {
                    "order_id": order.id,
                    "previous_address": previous,
                    "shipping_address": order.shipping_address,
                    "status": order.status,
                }
            )

    async def escalate_to_human(self, params: EscalateToHumanInput) -> dict[str, Any]:
        async with self._session_factory() as session:
            ticket = await session.scalar(select(Ticket).where(Ticket.id == params.ticket_id))
            if ticket is None:
                return make_error_response("NOT_FOUND", f"Ticket {params.ticket_id} not found.")
            if ticket.customer_id != params.customer_id:
                return make_error_response(
                    "FORBIDDEN", "You do not have permission to escalate this ticket."
                )

            ticket.status = "escalated"
            ticket.priority = "high"
            ticket.escalation_reason = params.summary
            handoff_note = {
                "id": f"note-{uuid.uuid4().hex[:8]}",
                "author": "system_escalation",
                "content": f"Escalated to human specialist: {params.summary}",
                "created_at": datetime.now(UTC).isoformat(),
            }
            ticket.notes = [*list(ticket.notes or []), handoff_note]
            await session.commit()
            return make_ok_response(
                {
                    "handoff_id": f"ESC-{uuid.uuid4().hex[:8].upper()}",
                    "ticket_id": ticket.id,
                    "status": ticket.status,
                    "summary": params.summary,
                }
            )
