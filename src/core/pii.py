"""PII redaction utilities for logs, traces, and audit records."""

from __future__ import annotations

import hashlib
import re
from typing import Any

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[-.\s])?(?:\(?\d{3}\)?[-.\s])\d{3,4}[-.\s]?\d{4}\b"
    r"|(?<!\w)\+?\d{1,3}[-.\s]\d{3}[-.\s]\d{4}\b"
)
_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")

SENSITIVE_KEYS = {
    "email",
    "phone",
    "address",
    "shipping_address",
    "previous_address",
    "password",
    "token",
    "secret",
    "authorization",
    "api_key",
    "card_number",
    "ssn",
}


def redact_text(value: str) -> str:
    """Redact emails, phone numbers, and card-like numbers from text."""
    redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", value)
    redacted = _PHONE_RE.sub("[REDACTED_PHONE]", redacted)
    redacted = _CARD_RE.sub("[REDACTED_NUMBER]", redacted)
    return redacted


def redact_value(value: Any, *, key_hint: str | None = None) -> Any:
    """Recursively redact PII from dictionaries, lists, and strings."""
    if key_hint and key_hint.lower() in SENSITIVE_KEYS:
        return "[REDACTED]"
    if isinstance(value, dict):
        return {str(k): redact_value(v, key_hint=str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, str):
        return redact_text(value)
    return value


def hash_customer_id(customer_id: str) -> str:
    """Hash customer_id for safe observability tags (LangSmith/OTel)."""
    digest = hashlib.sha256(customer_id.encode("utf-8")).hexdigest()[:12]
    return f"cust_{digest}"
