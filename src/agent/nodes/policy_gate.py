"""Node 4: policy_gate — classifies tool calls via allowlist + args and binds customer_id."""

from __future__ import annotations

import uuid
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

from src.agent.policy import SENSITIVE_TOOLS, classify_tool_risk
from src.agent.state import AgentState


def make_policy_gate_node(*, high_value_refund_threshold: float = 100.0) -> Any:
    """Create the policy_gate node enforcing tool allowlist, customer_id binding, and risk."""

    async def policy_gate_node(state: AgentState) -> dict[str, Any]:
        messages = state.get("messages", [])
        last_msg = messages[-1] if messages else None
        if not isinstance(last_msg, AIMessage) or not last_msg.tool_calls:
            return {"pending_action": None, "approval_status": "none"}

        tool_call = last_msg.tool_calls[0]
        tool_name = str(tool_call["name"])
        tool_call_id = str(tool_call.get("id") or f"call_{uuid.uuid4().hex[:8]}")
        args = dict(tool_call.get("args") or {})

        # Enforce customer identity on all tools that take customer_id (FR-7 defense-in-depth).
        if tool_name != "read_policy_resource":
            args["customer_id"] = state["customer_id"]

        # Inject deterministic idempotency_key for refund/cancel if omitted by LLM.
        if tool_name in {"issue_refund", "cancel_order"} and not args.get("idempotency_key"):
            args["idempotency_key"] = f"{state['thread_id']}:{tool_call_id}"

        decision = classify_tool_risk(
            tool_name,
            args,
            high_value_refund_threshold=high_value_refund_threshold,
        )

        if not decision.allowed:
            blocked_msg = ToolMessage(
                content=(
                    f'{{"ok": false, "error": {{"code": "POLICY_BLOCKED", '
                    f'"message": "{decision.risk_reason}", "retryable": false}}}}'
                ),
                tool_call_id=tool_call_id,
                name=tool_name,
            )
            return {
                "messages": [blocked_msg],
                "pending_action": None,
                "approval_status": "none",
                "escalation_reason": decision.risk_reason,
            }

        pending = {
            "tool_name": tool_name,
            "args": args,
            "risk_level": decision.risk_level,
            "risk_reason": decision.risk_reason,
            "requires_approval": decision.requires_approval or (tool_name in SENSITIVE_TOOLS),
            "idempotency_key": args.get("idempotency_key"),
            "justification": str(args.get("reason") or last_msg.content or decision.risk_reason),
            "tool_call_id": tool_call_id,
        }
        return {
            "pending_action": pending,
            "approval_status": "pending" if pending["requires_approval"] else "none",
        }

    return policy_gate_node
