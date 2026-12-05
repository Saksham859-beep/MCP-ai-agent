"""Node 6: tool_executor — code-level approval check, MCP call, audit log, untrusted wrap."""

from __future__ import annotations

import json
import time
from typing import Any

from langchain_core.messages import ToolMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.agent.mcp_client import SupportMCPClient
from src.agent.policy import (
    SENSITIVE_TOOLS,
    ApprovalVerificationError,
    verify_and_consume_approval,
)
from src.agent.prompts import wrap_untrusted_tool_output
from src.agent.state import AgentState
from src.core.audit import AuditRepository
from src.core.telemetry import current_trace_id_hex


def make_tool_executor_node(
    mcp_client: SupportMCPClient,
    session_factory: async_sessionmaker[AsyncSession],
    audit_repo: AuditRepository,
) -> Any:
    """Create tool_executor enforcing code-level approval verification before MCP execution."""

    async def tool_executor_node(state: AgentState) -> dict[str, Any]:
        pending = state.get("pending_action")
        if not pending:
            return {"last_error": "No pending action to execute."}

        tool_name = str(pending["tool_name"])
        tool_call_id = str(pending["tool_call_id"])
        args = dict(pending["args"])
        approval_id = state.get("approval_id") or pending.get("approval_id")
        started = time.perf_counter()

        # HARD RULE: A sensitive tool must NEVER execute without a valid persisted approval record.
        if tool_name in SENSITIVE_TOOLS:
            try:
                args = await verify_and_consume_approval(
                    session_factory,
                    approval_id=approval_id,
                    thread_id=state["thread_id"],
                    tool_name=tool_name,
                    args=args,
                )
            except ApprovalVerificationError as exc:
                latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
                err_payload = {
                    "ok": False,
                    "error": {"code": "APPROVAL_REQUIRED", "message": str(exc), "retryable": False},
                }
                await audit_repo.record_event(
                    correlation_id=state["correlation_id"],
                    thread_id=state["thread_id"],
                    actor="agent",
                    event_type="policy_block",
                    tool_name=tool_name,
                    args=args,
                    result=err_payload,
                    approval_id=approval_id,
                    trace_id=current_trace_id_hex(),
                    status="blocked",
                    latency_ms=latency_ms,
                )
                return {
                    "messages": [
                        ToolMessage(
                            content=wrap_untrusted_tool_output(tool_name, json.dumps(err_payload)),
                            tool_call_id=tool_call_id,
                            name=tool_name,
                        )
                    ],
                    "pending_action": None,
                    "last_error": str(exc),
                    "escalation_reason": str(exc),
                    "tool_events": [
                        {"event": "policy_block", "tool": tool_name, "error": str(exc)}
                    ],
                }

        attempts = 1
        if tool_name == "read_policy_resource":
            uri = str(args.get("uri", "policy://refund"))
            try:
                content = await mcp_client.read_resource(uri)
                result: dict[str, Any] = {"ok": True, "data": {"uri": uri, "content": content}}
            except Exception as exc:
                result = {
                    "ok": False,
                    "error": {"code": "RESOURCE_ERROR", "message": str(exc), "retryable": True},
                }
        else:
            result, attempts = await mcp_client.call_tool(tool_name, args)

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        is_ok = bool(result.get("ok", False))
        err_info = result.get("error", {}) if not is_ok else {}

        await audit_repo.record_event(
            correlation_id=state["correlation_id"],
            thread_id=state["thread_id"],
            actor="agent",
            event_type="tool_call",
            tool_name=tool_name,
            args=args,
            result=result,
            approval_id=approval_id if tool_name in SENSITIVE_TOOLS else None,
            trace_id=current_trace_id_hex(),
            status="success" if is_ok else "error",
            latency_ms=latency_ms,
        )

        total_retries = state.get("retry_count", 0) + max(0, attempts - 1)
        failed_attempts = 0 if is_ok else state.get("failed_tool_attempts", 0) + 1
        last_error = None if is_ok else str(err_info.get("message", "Tool execution failed"))

        escalation_reason = state.get("escalation_reason")
        if not is_ok and (bool(err_info.get("retryable", False)) or failed_attempts >= 2):
            escalation_reason = (
                f"Tool '{tool_name}' failed after {attempts} attempt(s): {last_error}"
            )

        return {
            "messages": [
                ToolMessage(
                    content=wrap_untrusted_tool_output(tool_name, json.dumps(result)),
                    tool_call_id=tool_call_id,
                    name=tool_name,
                )
            ],
            "pending_action": None,
            "approval_status": "none",
            "retry_count": total_retries,
            "failed_tool_attempts": failed_attempts,
            "last_error": last_error,
            "escalation_reason": escalation_reason,
            "tool_events": [
                {
                    "event": "tool_call",
                    "tool": tool_name,
                    "ok": is_ok,
                    "attempts": attempts,
                    "latency_ms": latency_ms,
                }
            ],
        }

    return tool_executor_node
