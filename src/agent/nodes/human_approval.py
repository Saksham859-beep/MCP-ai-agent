"""Node 5: human_approval — pauses sensitive operations via LangGraph interrupt()."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from langchain_core.messages import ToolMessage
from langgraph.types import interrupt
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.agent.state import AgentState, ApprovalStatus
from src.core.audit import AuditRepository
from src.core.models import ApprovalRequest
from src.core.telemetry import current_trace_id_hex


def make_human_approval_node(
    session_factory: async_sessionmaker[AsyncSession],
    audit_repo: AuditRepository,
    *,
    approval_ttl_minutes: int = 60,
) -> Any:
    """Create the human_approval node backed by Postgres ApprovalRequest + interrupt()."""

    async def human_approval_node(state: AgentState) -> dict[str, Any]:
        pending = state.get("pending_action")
        if not pending:
            return {"approval_status": "none"}

        thread_id = state["thread_id"]
        tool_call_id = str(pending["tool_call_id"])
        tool_name = str(pending["tool_name"])
        args = dict(pending["args"])
        approval_key = f"{thread_id}:{tool_call_id}"
        approval_id = f"apr-{uuid.uuid5(uuid.NAMESPACE_URL, approval_key).hex[:16]}"
        now = datetime.now(UTC)
        expires_at = now + timedelta(minutes=approval_ttl_minutes)

        # Idempotent creation so interrupt replay never duplicates pending rows or audit events.
        created_now = False
        async with session_factory() as session:
            existing = await session.scalar(
                select(ApprovalRequest).where(ApprovalRequest.id == approval_id)
            )
            if existing is None:
                session.add(
                    ApprovalRequest(
                        id=approval_id,
                        thread_id=thread_id,
                        customer_id=state["customer_id"],
                        ticket_id=state.get("ticket_id"),
                        tool_name=tool_name,
                        risk_level=str(pending["risk_level"]),
                        risk_reason=str(pending["risk_reason"]),
                        justification=str(pending["justification"]),
                        original_args=args,
                        idempotency_key=pending.get("idempotency_key"),
                        status="pending",
                        expires_at=expires_at,
                    )
                )
                await session.commit()
                created_now = True

        if created_now:
            await audit_repo.record_event(
                correlation_id=state["correlation_id"],
                thread_id=thread_id,
                actor="agent",
                event_type="approval_requested",
                tool_name=tool_name,
                args=args,
                approval_id=approval_id,
                trace_id=current_trace_id_hex(),
                status="pending",
            )

        payload = {
            "approval_id": approval_id,
            "action": tool_name,
            "args": args,
            "customer_id": state["customer_id"],
            "ticket_id": state.get("ticket_id"),
            "risk_level": pending["risk_level"],
            "risk_reason": pending["risk_reason"],
            "justification": pending["justification"],
            "expires_at": expires_at.isoformat(),
        }

        resume_raw = interrupt(payload)
        resume_data = dict(resume_raw) if isinstance(resume_raw, dict) else {"decision": "reject"}
        decision = str(resume_data.get("decision", "reject")).lower()
        decided_by = str(resume_data.get("decided_by") or "human_approver")
        reason = str(resume_data.get("reason") or "")

        if decision in {"approve", "approved"}:
            new_status: ApprovalStatus = "approved"
            effective_args = args
        elif decision in {"edit", "edited"}:
            new_status = "edited"
            edited = resume_data.get("edited_args")
            effective_args = {**args, **(dict(edited) if isinstance(edited, dict) else {})}
        else:
            new_status = "rejected"
            effective_args = args

        async with session_factory() as session:
            record = await session.scalar(
                select(ApprovalRequest).where(ApprovalRequest.id == approval_id)
            )
            if record is not None and record.status == "pending":
                record.status = new_status
                record.decided_by = decided_by
                record.decision_reason = reason or None
                record.decided_at = datetime.now(UTC)
                if new_status == "edited":
                    record.edited_args = effective_args
                await session.commit()

        if new_status == "rejected":
            rejection_payload = {
                "ok": False,
                "rejected": True,
                "approval_id": approval_id,
                "reason": reason or "Human approver declined this action.",
            }
            return {
                "pending_action": None,
                "approval_status": "rejected",
                "approval_id": approval_id,
                "approval_decision_reason": reason or "Declined by human approver.",
                "messages": [
                    ToolMessage(
                        content=json.dumps(rejection_payload),
                        tool_call_id=tool_call_id,
                        name=tool_name,
                    )
                ],
                "tool_events": [
                    {
                        "event": "approval_rejected",
                        "tool": tool_name,
                        "approval_id": approval_id,
                        "reason": rejection_payload["reason"],
                    }
                ],
                "approval_history": [
                    {
                        "approval_id": approval_id,
                        "tool": tool_name,
                        "status": "rejected",
                        "reason": rejection_payload["reason"],
                    }
                ],
            }

        updated_pending = {**pending, "args": effective_args, "approval_id": approval_id}
        return {
            "pending_action": updated_pending,
            "approval_status": new_status,
            "approval_id": approval_id,
            "approval_decision_reason": reason or None,
            "tool_events": [
                {
                    "event": f"approval_{new_status}",
                    "tool": tool_name,
                    "approval_id": approval_id,
                }
            ],
            "approval_history": [
                {
                    "approval_id": approval_id,
                    "tool": tool_name,
                    "status": new_status,
                    "reason": reason or "Approved by reviewer",
                }
            ],
        }

    return human_approval_node
