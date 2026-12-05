"""Node 7: escalate — hands off unresolved, risky, or repeated-failure runs to humans."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage

from src.agent.mcp_client import SupportMCPClient
from src.agent.state import AgentState
from src.core.audit import AuditRepository


def make_escalate_node(
    mcp_client: SupportMCPClient,
    audit_repo: AuditRepository,
) -> Any:
    """Create the escalate node invoking escalate_to_human (when ticket_id exists) + auditing."""

    async def escalate_node(state: AgentState) -> dict[str, Any]:
        reason = (
            state.get("escalation_reason")
            or state.get("last_error")
            or "Escalated to human support specialist."
        )
        ticket_id = state.get("ticket_id")
        handoff_id = "PENDING-TRIAGE"

        if ticket_id:
            result, _ = await mcp_client.call_tool(
                "escalate_to_human",
                {
                    "ticket_id": ticket_id,
                    "customer_id": state["customer_id"],
                    "summary": reason[:1500],
                },
            )
            if result.get("ok") and isinstance(result.get("data"), dict):
                handoff_id = str(result["data"].get("handoff_id", handoff_id))

        await audit_repo.record_event(
            correlation_id=state["correlation_id"],
            thread_id=state["thread_id"],
            actor="system",
            event_type="escalation",
            tool_name="escalate_to_human" if ticket_id else None,
            args={"ticket_id": ticket_id, "reason": reason},
            result={"handoff_id": handoff_id},
            status="success",
        )

        reply = (
            "I have escalated your request to a human support specialist so they can "
            f"assist you directly. Reference: {handoff_id}.\n\n"
            "Current status: Escalated to human support.\n"
            "Next step: A specialist will review your case and follow up shortly."
        )
        return {
            "messages": [AIMessage(content=reply)],
            "escalation_reason": reason,
            "resolution": reply,
            "pending_action": None,
            "tool_events": [{"event": "escalated", "handoff_id": handoff_id, "reason": reason}],
        }

    return escalate_node
