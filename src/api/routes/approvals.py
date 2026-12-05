"""Human-in-the-loop approval queue and decision endpoints."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from sqlalchemy import select

from src.api.deps import AppContainer, get_container
from src.api.schemas import (
    ApprovalDecisionRequest,
    ApprovalDecisionResponse,
    ApprovalRecordResponse,
)
from src.api.security import AuthenticatedUser, require_approver
from src.core.models import ApprovalRequest

router = APIRouter(prefix="/v1/approvals", tags=["approvals"])


def _to_response(row: ApprovalRequest) -> ApprovalRecordResponse:
    return ApprovalRecordResponse(
        id=row.id,
        thread_id=row.thread_id,
        customer_id=row.customer_id,
        ticket_id=row.ticket_id,
        tool_name=row.tool_name,
        risk_level=row.risk_level,
        risk_reason=row.risk_reason,
        justification=row.justification,
        original_args=dict(row.original_args),
        edited_args=dict(row.edited_args) if row.edited_args is not None else None,
        idempotency_key=row.idempotency_key,
        status=row.status,
        decided_by=row.decided_by,
        decision_reason=row.decision_reason,
        decided_at=row.decided_at.isoformat() if row.decided_at else None,
        expires_at=row.expires_at.isoformat() if row.expires_at else None,
        created_at=row.created_at.isoformat() if row.created_at else None,
    )


@router.get("", response_model=list[ApprovalRecordResponse])
async def list_approvals(
    status_filter: str | None = Query(default=None, alias="status"),
    _user: AuthenticatedUser = Depends(require_approver),
    container: AppContainer = Depends(get_container),
) -> list[ApprovalRecordResponse]:
    """List approval requests, optionally filtered by status (e.g., ?status=pending)."""
    async with container.session_factory() as session:
        stmt = select(ApprovalRequest).order_by(ApprovalRequest.created_at.desc())
        if status_filter:
            stmt = stmt.where(ApprovalRequest.status == status_filter)
        rows = (await session.scalars(stmt)).all()
        return [_to_response(r) for r in rows]


@router.post("/{approval_id}/decision", response_model=ApprovalDecisionResponse)
async def decide_approval(
    approval_id: str,
    body: ApprovalDecisionRequest,
    user: AuthenticatedUser = Depends(require_approver),
    container: AppContainer = Depends(get_container),
) -> ApprovalDecisionResponse:
    """Record an approve/edit/reject decision and resume the paused LangGraph workflow."""
    async with container.session_factory() as session:
        record = await session.scalar(
            select(ApprovalRequest).where(ApprovalRequest.id == approval_id)
        )
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Approval '{approval_id}' not found.",
            )
        if record.status != "pending":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Approval '{approval_id}' is already '{record.status}'.",
            )

        if body.decision == "edit":
            if not body.edited_args:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="edited_args is required when decision is 'edit'.",
                )
            record.status = "edited"
            record.edited_args = {**dict(record.original_args), **body.edited_args}
        elif body.decision == "approve":
            record.status = "approved"
        else:
            record.status = "rejected"

        record.decided_by = user.sub
        record.decision_reason = body.reason
        record.decided_at = datetime.now(UTC)
        thread_id = record.thread_id
        tool_name = record.tool_name
        effective_args = (
            dict(record.edited_args)
            if record.status == "edited" and record.edited_args is not None
            else dict(record.original_args)
        )
        await session.commit()

    await container.audit_repo.record_event(
        correlation_id=f"apr-dec-{approval_id}",
        thread_id=thread_id,
        actor=f"approver:{user.sub}",
        event_type="approval_decision",
        tool_name=tool_name,
        args=effective_args,
        result={"decision": body.decision, "reason": body.reason},
        approval_id=approval_id,
        status="success",
    )

    resume_payload: dict[str, Any] = {
        "decision": body.decision,
        "edited_args": body.edited_args,
        "reason": body.reason,
        "decided_by": user.sub,
    }
    run_config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    resumed_state = await container.graph.ainvoke(
        Command(resume=resume_payload),
        config=run_config,
    )

    async with container.session_factory() as session:
        refreshed = await session.scalar(
            select(ApprovalRequest).where(ApprovalRequest.id == approval_id)
        )
        assert refreshed is not None
        approval_resp = _to_response(refreshed)

    resumed_status = "completed"
    if isinstance(resumed_state, dict) and resumed_state.get("escalation_reason"):
        resumed_status = "escalated"

    return ApprovalDecisionResponse(
        approval=approval_resp,
        thread_id=thread_id,
        resumed_status=resumed_status,
        resolution=resumed_state.get("resolution") if isinstance(resumed_state, dict) else None,
    )
