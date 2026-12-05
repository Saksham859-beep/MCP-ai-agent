"""Node 1: ingest — input sanitization, customer identity binding, and PII-safe logging."""

from __future__ import annotations

import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage

from src.agent.state import AgentState
from src.core.pii import hash_customer_id, redact_text

logger = logging.getLogger(__name__)

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


async def ingest_node(state: AgentState) -> dict[str, Any]:
    """Sanitize latest customer message and initialize run guard counters."""
    messages = list(state.get("messages", []))
    if messages and isinstance(messages[-1], HumanMessage):
        raw_text = str(messages[-1].content)
        sanitized = _CONTROL_CHARS_RE.sub("", raw_text).strip()[:4000]
        if sanitized != raw_text:
            messages[-1] = HumanMessage(content=sanitized, id=messages[-1].id)
        logger.info(
            "Ingested customer message",
            extra={
                "thread_id": state["thread_id"],
                "correlation_id": state["correlation_id"],
                "customer_hash": hash_customer_id(state["customer_id"]),
                "preview": redact_text(sanitized[:160]),
            },
        )

    return {
        "messages": messages if messages != state.get("messages") else [],
        "step_count": 0,
        "retry_count": 0,
        "failed_tool_attempts": 0,
        "last_error": None,
        "pending_action": None,
        "approval_status": "none",
        "approval_id": None,
        "approval_decision_reason": None,
    }
