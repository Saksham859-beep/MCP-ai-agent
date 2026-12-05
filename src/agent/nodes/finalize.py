"""Node 8: finalize — records final resolution and completes the run."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage

from src.agent.prompts import extract_text_content
from src.agent.state import AgentState
from src.core.audit import AuditRepository


def make_finalize_node(audit_repo: AuditRepository) -> Any:
    """Create the finalize node recording run completion."""

    async def finalize_node(state: AgentState) -> dict[str, Any]:
        final_text = ""
        for msg in reversed(state.get("messages", [])):
            if isinstance(msg, AIMessage) and not msg.tool_calls:
                final_text = extract_text_content(msg.content)
                break

        await audit_repo.record_event(
            correlation_id=state["correlation_id"],
            thread_id=state["thread_id"],
            actor="agent",
            event_type="run_finalized",
            args={"intent": state.get("intent", "other"), "steps": state.get("step_count", 0)},
            result={"resolved": bool(final_text)},
            status="success",
        )

        return {
            "resolution": final_text,
            "pending_action": None,
        }

    return finalize_node
