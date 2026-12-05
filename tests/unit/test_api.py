"""Phase 5 tests: FastAPI gateway, auth, rate limiting, SSE streaming, approvals, restart."""

from __future__ import annotations

import json
from typing import Any

import httpx
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from src.agent.demo_llm import DemoSupportChatModel
from src.agent.mcp_client import InProcessFastMCPBackend, SupportMCPClient
from src.api.deps import build_app_container
from src.api.main import create_app
from src.api.security import create_access_token
from src.core.config import Settings
from src.core.models import Order
from src.mcp_server.server import create_mcp_server


def _parse_sse_events(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    current_event = "message"
    for line in raw_text.splitlines():
        line = line.strip()
        if line.startswith("event:"):
            current_event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            payload = line.split(":", 1)[1].strip()
            try:
                events.append((current_event, json.loads(payload)))
            except json.JSONDecodeError:
                events.append((current_event, {"raw": payload}))
    return events


async def _make_test_app(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    checkpointer: InMemorySaver | None = None,
    rate_limit: int = 60,
) -> Any:
    settings = Settings(rate_limit_per_minute=rate_limit)
    mcp_server = create_mcp_server(session_factory=session_factory, enable_auth=False)
    mcp_client = SupportMCPClient(InProcessFastMCPBackend(mcp_server), retry_base_delay=0.0)
    await mcp_client.discover()
    container = await build_app_container(
        settings=settings,
        session_factory=session_factory,
        mcp_client=mcp_client,
        checkpointer=checkpointer or InMemorySaver(),
        llm=DemoSupportChatModel(),
    )
    return create_app(container_override=container)


async def test_healthz_readyz_and_auth_enforcement(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    app = await _make_test_app(session_factory)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            assert (await client.get("/healthz")).status_code == 200
            ready = await client.get("/readyz")
            assert ready.status_code == 200
            assert ready.json()["mcp_tools_loaded"] == 9

            # Missing auth -> 401
            unauth = await client.post(
                "/v1/threads/th-1/messages",
                json={"message": "Check order ORD-1001"},
            )
            assert unauth.status_code == 401

            # Customer cannot access approvals queue -> 403
            cust_jwt = create_access_token(
                sub="cust_101", role="customer", customer_id="cust_101", settings=Settings()
            )
            forbidden = await client.get(
                "/v1/approvals",
                headers={"Authorization": f"Bearer {cust_jwt}"},
            )
            assert forbidden.status_code == 403

            # Customer cannot spoof another customer_id -> 403
            spoof = await client.post(
                "/v1/threads/th-spoof/messages",
                headers={"X-API-Key": "dev-customer-key"},
                json={"message": "Check ORD-2001", "customer_id": "cust_102"},
            )
            assert spoof.status_code == 403


async def test_rate_limiting_returns_429(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    app = await _make_test_app(session_factory, rate_limit=2)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            for i in range(2):
                resp = await client.post(
                    f"/v1/threads/th-rl-{i}/messages",
                    headers={"X-API-Key": "dev-customer-key"},
                    json={"message": "Where is ORD-1001?"},
                )
                assert resp.status_code == 200

            limited = await client.post(
                "/v1/threads/th-rl-3/messages",
                headers={"X-API-Key": "dev-customer-key"},
                json={"message": "Where is ORD-1001?"},
            )
            assert limited.status_code == 429
            assert "Retry-After" in limited.headers


async def test_sse_order_lookup_and_hitl_restart_flow(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    shared_checkpointer = InMemorySaver()
    app1 = await _make_test_app(session_factory, checkpointer=shared_checkpointer)

    async with app1.router.lifespan_context(app1):
        transport1 = httpx.ASGITransport(app=app1)
        async with httpx.AsyncClient(transport=transport1, base_url="http://test") as client1:
            # 1. Read-only order lookup over SSE
            sse_resp = await client1.post(
                "/v1/threads/th-api-order/messages",
                headers={"X-API-Key": "dev-customer-key"},
                json={"message": "Where is my order ORD-1001?"},
            )
            assert sse_resp.status_code == 200
            events = _parse_sse_events(sse_resp.text)
            final_ev = next(data for ev, data in events if ev == "final")
            assert final_ev["status"] == "completed"
            assert "ORD-1001" in final_ev["resolution"]
            assert "1Z999AA10123456784" in final_ev["resolution"]

            # 2. Refund request pauses for HITL approval
            refund_sse = await client1.post(
                "/v1/threads/th-api-refund/messages",
                headers={"X-API-Key": "dev-customer-key"},
                json={"message": "Please refund $75 for damaged ORD-1003", "ticket_id": "TKT-5002"},
            )
            assert refund_sse.status_code == 200
            refund_events = _parse_sse_events(refund_sse.text)
            intr_ev = next(data for ev, data in refund_events if ev == "interrupt")
            approval_id = intr_ev["approval_id"]
            assert intr_ev["action"] == "issue_refund"

    # Simulate API kill & restart: instantiate brand new app2 sharing DB + checkpointer.
    app2 = await _make_test_app(session_factory, checkpointer=shared_checkpointer)
    async with app2.router.lifespan_context(app2):
        transport2 = httpx.ASGITransport(app=app2)
        async with httpx.AsyncClient(transport=transport2, base_url="http://test") as client2:
            pending = await client2.get(
                "/v1/approvals?status=pending",
                headers={"X-API-Key": "dev-approver-key"},
            )
            assert pending.status_code == 200
            ids = [row["id"] for row in pending.json()]
            assert approval_id in ids

            decision_resp = await client2.post(
                f"/v1/approvals/{approval_id}/decision",
                headers={"X-API-Key": "dev-approver-key"},
                json={"decision": "approve", "reason": "Verified photo of damaged item"},
            )
            assert decision_resp.status_code == 200
            body = decision_resp.json()
            assert body["resumed_status"] == "completed"
            assert "$75.00" in body["resolution"]

            # Reject flow: cancel_order rejected -> order stays 'processing'
            cancel_sse = await client2.post(
                "/v1/threads/th-api-reject/messages",
                headers={"X-API-Key": "dev-customer-key"},
                json={"message": "Cancel order ORD-1002"},
            )
            cancel_events = _parse_sse_events(cancel_sse.text)
            cancel_apr_id = next(data for ev, data in cancel_events if ev == "interrupt")[
                "approval_id"
            ]

            reject_resp = await client2.post(
                f"/v1/approvals/{cancel_apr_id}/decision",
                headers={"X-API-Key": "dev-approver-key"},
                json={"decision": "reject", "reason": "Carrier pickup already scheduled"},
            )
            assert reject_resp.status_code == 200
            assert "not approved" in reject_resp.json()["resolution"]

    async with session_factory() as session:
        ord_1003 = await session.scalar(select(Order).where(Order.id == "ORD-1003"))
        ord_1002 = await session.scalar(select(Order).where(Order.id == "ORD-1002"))
        assert ord_1003 is not None and float(ord_1003.refunded_amount) == 75.0
        assert ord_1002 is not None and ord_1002.status == "processing"


async def test_customer_directory_and_creation(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    app = await _make_test_app(session_factory)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Customer key can read directory, but cannot create new customers (403).
            dir_resp = await client.get(
                "/v1/customers",
                headers={"X-API-Key": "dev-customer-key"},
            )
            assert dir_resp.status_code == 200
            initial = dir_resp.json()
            assert any(c["id"] == "cust_101" for c in initial["customers"])

            forbidden = await client.post(
                "/v1/customers",
                headers={"X-API-Key": "dev-customer-key"},
                json={"name": "Saksham Jain", "email": "saksham@example.com"},
            )
            assert forbidden.status_code == 403

            # Approver key creates a new customer with starter order & ticket.
            created = await client.post(
                "/v1/customers",
                headers={"X-API-Key": "dev-approver-key"},
                json={
                    "name": "Saksham Jain",
                    "email": "saksham@example.com",
                    "tier": "vip",
                    "create_starter_order": True,
                    "starter_order_amount": 129.0,
                },
            )
            assert created.status_code == 201
            payload = created.json()
            assert payload["customer"]["name"] == "Saksham Jain"
            assert payload["customer"]["tier"] == "vip"
            assert payload["order_id"] is not None
            assert payload["ticket_id"] is not None

            refreshed = await client.get(
                "/v1/customers",
                headers={"X-API-Key": "dev-approver-key"},
            )
            assert refreshed.status_code == 200
            ref_body = refreshed.json()
            assert any(c["name"] == "Saksham Jain" for c in ref_body["customers"])
            assert any(o["id"] == payload["order_id"] for o in ref_body["orders"])
            assert any(t["id"] == payload["ticket_id"] for t in ref_body["tickets"])

