"""Tool allowlist, risk classification, and code-level approval enforcement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.models import ApprovalRequest

LOW_RISK_TOOLS: frozenset[str] = frozenset(
    {
        "get_ticket",
        "search_tickets",
        "get_order_status",
        "list_customer_orders",
        "add_ticket_note",
        "escalate_to_human",
        "read_policy_resource",
    }
)

SENSITIVE_TOOLS: frozenset[str] = frozenset(
    {
        "issue_refund",
        "cancel_order",
        "update_shipping_address",
    }
)

ALLOWED_TOOLS: frozenset[str] = LOW_RISK_TOOLS | SENSITIVE_TOOLS


@dataclass(frozen=True)
class PolicyDecision:
    """Result of policy_gate tool classification."""

    allowed: bool
    risk_level: str  # "low" | "medium" | "high"
    risk_reason: str
    requires_approval: bool


def classify_tool_risk(
    tool_name: str,
    args: dict[str, Any],
    *,
    high_value_refund_threshold: float = 100.0,
) -> PolicyDecision:
    """Classify a tool call using allowlist + tool name + arguments (never trusting hints alone)."""
    if tool_name not in ALLOWED_TOOLS:
        return PolicyDecision(
            allowed=False,
            risk_level="high",
            risk_reason=f"Tool '{tool_name}' is not in the agent least-privilege allowlist.",
            requires_approval=True,
        )

    if tool_name == "issue_refund":
        amount = float(args.get("amount", 0.0) or 0.0)
        tier_note = (
            f"high-value refund (${amount:.2f} > ${high_value_refund_threshold:.2f})"
            if amount > high_value_refund_threshold
            else f"financial refund (${amount:.2f})"
        )
        return PolicyDecision(
            allowed=True,
            risk_level="high",
            risk_reason=f"Sensitive financial mutation: {tier_note}.",
            requires_approval=True,
        )

    if tool_name == "cancel_order":
        return PolicyDecision(
            allowed=True,
            risk_level="high",
            risk_reason="Destructive order cancellation requires human approval.",
            requires_approval=True,
        )

    if tool_name == "update_shipping_address":
        return PolicyDecision(
            allowed=True,
            risk_level="medium",
            risk_reason="Shipping destination modification requires human verification.",
            requires_approval=True,
        )

    return PolicyDecision(
        allowed=True,
        risk_level="low",
        risk_reason="Allowlisted read-only or low-risk support operation.",
        requires_approval=False,
    )


class ApprovalVerificationError(Exception):
    """Raised inside tool_executor when a sensitive tool lacks a valid persisted approval."""


async def verify_and_consume_approval(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    approval_id: str | None,
    thread_id: str,
    tool_name: str,
    args: dict[str, Any],
) -> dict[str, Any]:
    """Enforce in code that a valid, unconsumed approval record exists in Postgres/SQLite.

    Returns the verified effective arguments to pass to the MCP server.
    """
    if tool_name not in SENSITIVE_TOOLS:
        return args

    if not approval_id:
        raise ApprovalVerificationError(
            f"Blocked sensitive tool '{tool_name}': missing approval_id."
        )

    async with session_factory() as session:
        record = await session.scalar(
            select(ApprovalRequest).where(ApprovalRequest.id == approval_id)
        )
        if record is None:
            raise ApprovalVerificationError(
                f"Blocked sensitive tool '{tool_name}': approval record '{approval_id}' not found."
            )
        if record.thread_id != thread_id:
            raise ApprovalVerificationError(
                f"Blocked sensitive tool '{tool_name}': thread_id mismatch for '{approval_id}'."
            )
        if record.tool_name != tool_name:
            raise ApprovalVerificationError(
                f"Blocked sensitive tool '{tool_name}': approval '{approval_id}' is for "
                f"'{record.tool_name}'."
            )
        if record.status not in ("approved", "edited"):
            raise ApprovalVerificationError(
                f"Blocked sensitive tool '{tool_name}': approval status is '{record.status}'."
            )

        expected_args = (
            dict(record.edited_args)
            if record.status == "edited" and record.edited_args is not None
            else dict(record.original_args)
        )
        # Ensure caller didn't tamper with critical fields after approval.
        for key, expected_val in expected_args.items():
            if args.get(key) != expected_val:
                raise ApprovalVerificationError(
                    f"Blocked sensitive tool '{tool_name}': argument '{key}' does not match "
                    "approved value."
                )

        # Mark single-use approval as consumed so it cannot be replayed.
        record.status = "consumed"
        await session.commit()
        return expected_args
