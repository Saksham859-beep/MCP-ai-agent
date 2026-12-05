"""Append-only audit log repository with automatic PII redaction."""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.models import AuditLog
from src.core.pii import redact_value


class AuditRepository:
    """Append-only repository for tool calls, approvals, blocks, and escalations."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def record_event(
        self,
        *,
        correlation_id: str,
        thread_id: str,
        actor: str,
        event_type: str,
        status: str,
        tool_name: str | None = None,
        args: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
        approval_id: str | None = None,
        trace_id: str | None = None,
        latency_ms: float | None = None,
    ) -> int:
        """Append an immutable audit log entry (never updates or deletes)."""
        safe_args = redact_value(args or {})
        safe_result = redact_value(result) if result is not None else None
        entry = AuditLog(
            correlation_id=correlation_id,
            thread_id=thread_id,
            actor=actor,
            event_type=event_type,
            tool_name=tool_name,
            args_redacted=safe_args if isinstance(safe_args, dict) else {"value": safe_args},
            result_redacted=(
                safe_result
                if safe_result is None or isinstance(safe_result, dict)
                else {"value": safe_result}
            ),
            approval_id=approval_id,
            trace_id=trace_id,
            status=status,
            latency_ms=latency_ms,
        )
        async with self._session_factory() as session:
            session.add(entry)
            await session.commit()
            await session.refresh(entry)
            return entry.id

    async def list_events(
        self,
        *,
        thread_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Query recent audit log records."""
        async with self._session_factory() as session:
            stmt = select(AuditLog).order_by(AuditLog.id.desc()).limit(limit)
            if thread_id:
                stmt = stmt.where(AuditLog.thread_id == thread_id)
            rows = (await session.scalars(stmt)).all()
            return [
                {
                    "id": row.id,
                    "correlation_id": row.correlation_id,
                    "thread_id": row.thread_id,
                    "actor": row.actor,
                    "event_type": row.event_type,
                    "tool_name": row.tool_name,
                    "args_redacted": row.args_redacted,
                    "result_redacted": row.result_redacted,
                    "approval_id": row.approval_id,
                    "trace_id": row.trace_id,
                    "status": row.status,
                    "latency_ms": row.latency_ms,
                    "created_at": row.created_at.isoformat() if row.created_at else None,
                }
                for row in rows
            ]
