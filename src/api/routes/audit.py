"""Read-only audit log query endpoint."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query

from src.api.deps import AppContainer, get_container
from src.api.security import AuthenticatedUser, require_approver
from src.core.telemetry import compute_audit_metrics

router = APIRouter(prefix="/v1/audit", tags=["audit"])


@router.get("")
async def list_audit_events(
    thread_id: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    _user: AuthenticatedUser = Depends(require_approver),
    container: AppContainer = Depends(get_container),
) -> list[dict[str, Any]]:
    """Return recent immutable audit log events."""
    return await container.audit_repo.list_events(thread_id=thread_id, limit=limit)


@router.get("/metrics")
async def get_audit_metrics(
    _user: AuthenticatedUser = Depends(require_approver),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    """Return observed operational telemetry computed from audit_logs."""
    events = await container.audit_repo.list_events(limit=500)
    return compute_audit_metrics(events)
