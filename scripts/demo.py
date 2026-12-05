"""End-to-end demo script: order lookup, refund pause, approve flow, and reject flow."""

from __future__ import annotations

import argparse
import asyncio
import json
import uuid
from typing import Any

import httpx
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from src.agent.demo_llm import DemoSupportChatModel
from src.agent.mcp_client import InProcessFastMCPBackend, SupportMCPClient
from src.api.deps import build_app_container
from src.api.main import create_app
from src.core.config import Settings
from src.core.db import create_engine_and_sessionmaker, init_db
from src.mcp_server.server import create_mcp_server

from scripts.seed_db import seed_session


def _parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    ev = "message"
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("event:"):
            ev = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            raw = line.split(":", 1)[1].strip()
            events.append((ev, json.loads(raw)))
    return events


async def run_demo_against_client(client: httpx.AsyncClient) -> None:
    """Execute the 4 required acceptance flows against any httpx.AsyncClient."""
    cust_headers = {"X-API-Key": "dev-customer-key"}
    approver_headers = {"X-API-Key": "dev-approver-key"}
    suffix = uuid.uuid4().hex[:6]

    print("\n=== 1. Order Status Lookup (Read-Only, Auto-Allowed) ===")
    r1 = await client.post(
        f"/v1/threads/demo-order-{suffix}/messages",
        headers=cust_headers,
        json={"message": "Where is my order ORD-1001?"},
    )
    r1.raise_for_status()
    ev1 = _parse_sse(r1.text)
    final1 = next(d for e, d in ev1 if e == "final")
    print(f"Status: {final1['status']}")
    print(f"Reply: {final1['resolution']}\n")

    print("=== 2. Refund Request -> Pauses for Human Approval ===")
    r2 = await client.post(
        f"/v1/threads/demo-refund-{suffix}/messages",
        headers=cust_headers,
        json={"message": "Please refund $50 for damaged order ORD-1003", "ticket_id": "TKT-5002"},
    )
    r2.raise_for_status()
    ev2 = _parse_sse(r2.text)
    intr = next(d for e, d in ev2 if e == "interrupt")
    apr_id = intr["approval_id"]
    print(f"Paused! Approval ID: {apr_id}, Action: {intr['action']}, Args: {intr['args']}\n")

    print("=== 3. Approve Flow -> Executes Refund & Resumes ===")
    pending = await client.get("/v1/approvals?status=pending", headers=approver_headers)
    pending.raise_for_status()
    print(f"Pending approvals in queue: {len(pending.json())}")
    r3 = await client.post(
        f"/v1/approvals/{apr_id}/decision",
        headers=approver_headers,
        json={"decision": "approve", "reason": "Damage photo verified"},
    )
    r3.raise_for_status()
    print(f"Resumed Status: {r3.json()['resumed_status']}")
    print(f"Reply: {r3.json()['resolution']}\n")

    print("=== 4. Reject Flow -> Declines Cancellation Safely ===")
    r4 = await client.post(
        f"/v1/threads/demo-reject-{suffix}/messages",
        headers=cust_headers,
        json={"message": "Cancel order ORD-1002"},
    )
    r4.raise_for_status()
    ev4 = _parse_sse(r4.text)
    intr4 = next(d for e, d in ev4 if e == "interrupt")
    rej_id = intr4["approval_id"]
    r5 = await client.post(
        f"/v1/approvals/{rej_id}/decision",
        headers=approver_headers,
        json={"decision": "reject", "reason": "Carrier pickup already scheduled"},
    )
    r5.raise_for_status()
    print(f"Resumed Status: {r5.json()['resumed_status']}")
    print(f"Reply: {r5.json()['resolution']}\n")


async def run_in_process_demo() -> None:
    """Run the full demo in-process without external Postgres/Docker."""
    engine, _ = create_engine_and_sessionmaker("sqlite+aiosqlite:///:memory:")
    await init_db(engine)
    factory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    async with factory() as session:
        await seed_session(session)

    mcp_server = create_mcp_server(session_factory=factory, enable_auth=False)
    mcp_client = SupportMCPClient(InProcessFastMCPBackend(mcp_server), retry_base_delay=0.0)
    await mcp_client.discover()
    container = await build_app_container(
        settings=Settings(),
        session_factory=factory,
        mcp_client=mcp_client,
        checkpointer=InMemorySaver(),
        llm=DemoSupportChatModel(),
    )
    app = create_app(container_override=container)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://demo") as client:
            await run_demo_against_client(client)
    await engine.dispose()


async def run_live_demo(api_url: str) -> None:
    """Run demo against a running FastAPI stack (e.g., docker compose up)."""
    async with httpx.AsyncClient(base_url=api_url, timeout=30.0) as client:
        ready = await client.get("/readyz")
        ready.raise_for_status()
        await run_demo_against_client(client)


def main() -> None:
    parser = argparse.ArgumentParser(description="ShopEase Support Agent E2E Demo")
    parser.add_argument(
        "--api-url",
        default="http://localhost:8000",
        help="Running FastAPI base URL",
    )
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Run self-contained demo without Docker/Postgres",
    )
    args = parser.parse_args()
    if args.in_process:
        asyncio.run(run_in_process_demo())
    else:
        asyncio.run(run_live_demo(args.api_url))


if __name__ == "__main__":
    main()
