"""Thread messaging (SSE streaming) and thread inspection endpoints."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from typing import Any, cast

from fastapi import APIRouter, Depends, HTTPException, status
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from sse_starlette.event import ServerSentEvent
from sse_starlette.sse import EventSourceResponse

from src.agent.prompts import extract_text_content
from src.agent.state import AgentState
from src.api.deps import AppContainer, get_container
from src.api.schemas import SendMessageRequest, ThreadStateResponse
from src.api.security import AuthenticatedUser, resolve_user
from src.core.logging import set_correlation_context
from src.core.pii import hash_customer_id

router = APIRouter(prefix="/v1/threads", tags=["threads"])


def _resolve_customer_id(user: AuthenticatedUser, requested: str | None) -> str:
    if user.role == "customer":
        bound = user.customer_id or user.sub
        if requested and requested != bound:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Cannot send messages on behalf of another customer.",
            )
        return bound
    return requested or "cust_101"


@router.post("/{thread_id}/messages")
async def send_message(
    thread_id: str,
    body: SendMessageRequest,
    user: AuthenticatedUser = Depends(resolve_user),
    container: AppContainer = Depends(get_container),
) -> EventSourceResponse:
    """Send a customer message and stream workflow events over Server-Sent Events."""
    customer_id = _resolve_customer_id(user, body.customer_id)
    allowed, retry_after = container.rate_limiter.check(customer_id)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded.",
            headers={"Retry-After": str(retry_after)},
        )

    correlation_id = f"corr-{uuid.uuid4().hex[:12]}"
    set_correlation_context(correlation_id=correlation_id, thread_id=thread_id)
    run_config: RunnableConfig = {
        "configurable": {"thread_id": thread_id},
        "tags": [
            f"thread:{thread_id}",
            f"customer:{hash_customer_id(customer_id)}",
            f"env:{container.settings.app_env}",
        ],
        "metadata": {
            "thread_id": thread_id,
            "correlation_id": correlation_id,
            "customer_hash": hash_customer_id(customer_id),
            "env": container.settings.app_env,
        },
    }
    input_state = cast(
        AgentState,
        {
            "messages": [HumanMessage(content=body.message)],
            "thread_id": thread_id,
            "correlation_id": correlation_id,
            "customer_id": customer_id,
            "ticket_id": body.ticket_id,
        },
    )

    async def event_generator() -> AsyncIterator[ServerSentEvent]:
        yield ServerSentEvent(
            event="run_started",
            data=json.dumps(
                {
                    "thread_id": thread_id,
                    "correlation_id": correlation_id,
                    "customer_id": customer_id,
                }
            ),
        )
        try:
            existing_snap = await container.graph.aget_state(run_config)
            existing_intr: dict[str, Any] | None = None
            if existing_snap and existing_snap.tasks:
                for task in existing_snap.tasks:
                    if task.interrupts:
                        existing_intr = dict(task.interrupts[0].value)
                        break

            if existing_intr is not None:
                yield ServerSentEvent(
                    event="interrupt",
                    data=json.dumps(existing_intr, default=str),
                )
                yield ServerSentEvent(
                    event="final",
                    data=json.dumps(
                        {
                            "thread_id": thread_id,
                            "correlation_id": correlation_id,
                            "status": "pending_approval",
                            "already_pending": True,
                            "intent": (existing_snap.values or {}).get("intent"),
                            "resolution": (
                                f"Action '{existing_intr.get('action')}' "
                                f"(approval {existing_intr.get('approval_id')}) is still "
                                "awaiting human approval. Approve, edit, or reject it first."
                            ),
                            "pending_interrupt": existing_intr,
                        },
                        default=str,
                    ),
                )
                return

            async for chunk in container.graph.astream(
                input_state, config=run_config, stream_mode="updates"
            ):
                if not isinstance(chunk, dict):
                    continue
                if "__interrupt__" in chunk:
                    intr_list = chunk["__interrupt__"]
                    intr_val = intr_list[0].value if intr_list else {}
                    yield ServerSentEvent(
                        event="interrupt",
                        data=json.dumps(intr_val, default=str),
                    )
                    continue

                for node_name, update in chunk.items():
                    if not isinstance(update, dict):
                        continue
                    payload: dict[str, Any] = {
                        "node": node_name,
                        "intent": update.get("intent"),
                        "approval_status": update.get("approval_status"),
                        "tool_events": update.get("tool_events", []),
                    }
                    yield ServerSentEvent(
                        event="node_update",
                        data=json.dumps(payload, default=str),
                    )

            snapshot = await container.graph.aget_state(run_config)
            values = dict(snapshot.values) if snapshot and snapshot.values else {}
            pending_intr: dict[str, Any] | None = None
            if snapshot and snapshot.tasks:
                for task in snapshot.tasks:
                    if task.interrupts:
                        pending_intr = dict(task.interrupts[0].value)
                        break

            final_status = "completed"
            if pending_intr is not None:
                final_status = "pending_approval"
            elif values.get("escalation_reason"):
                final_status = "escalated"

            yield ServerSentEvent(
                event="final",
                data=json.dumps(
                    {
                        "thread_id": thread_id,
                        "correlation_id": correlation_id,
                        "status": final_status,
                        "intent": values.get("intent"),
                        "resolution": values.get("resolution"),
                        "escalation_reason": values.get("escalation_reason"),
                        "pending_interrupt": pending_intr,
                    },
                    default=str,
                ),
            )
        except Exception as exc:
            yield ServerSentEvent(
                event="error",
                data=json.dumps({"code": "STREAM_ERROR", "message": str(exc)}),
            )

    return EventSourceResponse(event_generator())


@router.get("/{thread_id}", response_model=ThreadStateResponse)
async def get_thread_state(
    thread_id: str,
    user: AuthenticatedUser = Depends(resolve_user),
    container: AppContainer = Depends(get_container),
) -> ThreadStateResponse:
    """Return current checkpointed state and message history for a thread."""
    run_config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    snapshot = await container.graph.aget_state(run_config)
    if not snapshot or not snapshot.values:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Thread '{thread_id}' not found.",
        )

    values = dict(snapshot.values)
    if user.role == "customer":
        bound = user.customer_id or user.sub
        if values.get("customer_id") != bound:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Cannot inspect another customer's thread.",
            )

    pending_intr: dict[str, Any] | None = None
    if snapshot.tasks:
        for task in snapshot.tasks:
            if task.interrupts:
                pending_intr = dict(task.interrupts[0].value)
                break

    serialized_msgs: list[dict[str, Any]] = []
    for m in values.get("messages", []):
        if isinstance(m, HumanMessage):
            role = "customer"
        elif isinstance(m, AIMessage):
            role = "assistant"
        elif isinstance(m, ToolMessage):
            role = "tool"
        else:
            role = "system"
        serialized_msgs.append(
            {
                "role": role,
                "content": extract_text_content(m.content),
                "tool_calls": getattr(m, "tool_calls", []),
                "name": getattr(m, "name", None),
            }
        )

    return ThreadStateResponse(
        thread_id=thread_id,
        intent=values.get("intent"),
        approval_status=values.get("approval_status"),
        approval_id=values.get("approval_id"),
        resolution=values.get("resolution"),
        escalation_reason=values.get("escalation_reason"),
        pending_interrupt=pending_intr,
        messages=serialized_msgs,
    )
