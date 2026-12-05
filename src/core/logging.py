"""Structured JSON logging with correlation IDs, OTel trace IDs, and PII redaction."""

from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

from opentelemetry import trace

from src.core.pii import redact_text, redact_value

_correlation_id_var: ContextVar[str] = ContextVar("correlation_id", default="")
_thread_id_var: ContextVar[str] = ContextVar("thread_id", default="")


def set_correlation_context(*, correlation_id: str = "", thread_id: str = "") -> None:
    """Bind correlation_id and thread_id into async ContextVars."""
    if correlation_id:
        _correlation_id_var.set(correlation_id)
    if thread_id:
        _thread_id_var.set(thread_id)


def get_correlation_id() -> str:
    """Return active correlation ID from ContextVar."""
    return _correlation_id_var.get()


def get_thread_id() -> str:
    """Return active thread ID from ContextVar."""
    return _thread_id_var.get()


class JsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON with automatic PII redaction."""

    _RESERVED = {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
        "message",
        "taskName",
    }

    def format(self, record: logging.LogRecord) -> str:
        span_ctx = trace.get_current_span().get_span_context()
        trace_id = (
            format(span_ctx.trace_id, "032x")
            if span_ctx and span_ctx.is_valid
            else None
        )

        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_text(record.getMessage()),
            "correlation_id": getattr(record, "correlation_id", None) or get_correlation_id(),
            "thread_id": getattr(record, "thread_id", None) or get_thread_id(),
        }
        if trace_id:
            payload["trace_id"] = trace_id

        extra: dict[str, Any] = {}
        for key, value in record.__dict__.items():
            if key not in self._RESERVED and not key.startswith("_"):
                extra[key] = value
        if extra:
            payload["extra"] = redact_value(extra)

        if record.exc_info:
            payload["exception"] = redact_text(self.formatException(record.exc_info))

        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    """Configure root logger to emit structured PII-redacted JSON to stdout."""
    root = logging.getLogger()
    root.setLevel(level.upper())
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root.handlers = [handler]
