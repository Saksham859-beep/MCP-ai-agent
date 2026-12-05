"""Phase 2 unit tests: FastMCP server tools, validation, idempotency, resources, prompts, auth."""

from __future__ import annotations

import json
from typing import Any

import httpx
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from src.mcp_server.server import create_mcp_server


def _extract_tool_payload(result: Any) -> dict[str, Any]:
    """Normalize FastMCP call_tool return value (content blocks or tuple)."""
    content_blocks = result[0] if isinstance(result, tuple) else result
    text = content_blocks[0].text
    return dict(json.loads(text))


async def test_mcp_discovery_tools_resources_prompts(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    mcp = create_mcp_server(session_factory=session_factory, enable_auth=False)

    tools = await mcp.list_tools()
    tool_map = {t.name: t for t in tools}
    assert set(tool_map.keys()) == {
        "get_ticket",
        "search_tickets",
        "add_ticket_note",
        "get_order_status",
        "list_customer_orders",
        "cancel_order",
        "update_shipping_address",
        "issue_refund",
        "escalate_to_human",
    }
    assert tool_map["get_ticket"].annotations is not None
    assert tool_map["get_ticket"].annotations.readOnlyHint is True
    assert tool_map["issue_refund"].annotations is not None
    assert tool_map["issue_refund"].annotations.destructiveHint is True
    assert tool_map["issue_refund"].annotations.idempotentHint is True

    resources = await mcp.list_resources()
    uris = {str(r.uri) for r in resources}
    assert "policy://refund" in uris
    assert "policy://cancellation" in uris

    refund_policy = await mcp.read_resource("policy://refund")
    assert "30 days" in str(list(refund_policy)[0].content)

    faq = await mcp.read_resource("kb://faq/shipping")
    assert "3-5 business days" in str(list(faq)[0].content)

    prompts = await mcp.list_prompts()
    assert {p.name for p in prompts} == {"triage_ticket", "draft_customer_reply"}
    prompt_res = await mcp.get_prompt("triage_ticket", {"ticket_subject": "Late order"})
    assert "Late order" in str(prompt_res.messages[0].content)


async def test_mcp_ownership_and_state_validation(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    mcp = create_mcp_server(session_factory=session_factory, enable_auth=False)

    # Customer 102 cannot read Customer 101's ticket or order.
    forbidden_ticket = _extract_tool_payload(
        await mcp.call_tool("get_ticket", {"ticket_id": "TKT-5001", "customer_id": "cust_102"})
    )
    assert forbidden_ticket["ok"] is False
    assert forbidden_ticket["error"]["code"] == "FORBIDDEN"
    assert forbidden_ticket["error"]["retryable"] is False

    forbidden_order = _extract_tool_payload(
        await mcp.call_tool(
            "get_order_status", {"order_id": "ORD-1001", "customer_id": "cust_102"}
        )
    )
    assert forbidden_order["ok"] is False
    assert forbidden_order["error"]["code"] == "FORBIDDEN"

    # Cannot cancel or change address on already shipped order ORD-1001.
    cancel_shipped = _extract_tool_payload(
        await mcp.call_tool(
            "cancel_order",
            {
                "order_id": "ORD-1001",
                "customer_id": "cust_101",
                "reason": "Changed mind",
                "idempotency_key": "cancel-shipped-1",
            },
        )
    )
    assert cancel_shipped["ok"] is False
    assert cancel_shipped["error"]["code"] == "INVALID_STATE"

    addr_shipped = _extract_tool_payload(
        await mcp.call_tool(
            "update_shipping_address",
            {
                "order_id": "ORD-1001",
                "customer_id": "cust_101",
                "address": "999 New Street, Dallas, TX 75201",
            },
        )
    )
    assert addr_shipped["ok"] is False
    assert addr_shipped["error"]["code"] == "INVALID_STATE"


async def test_mcp_refund_validation_and_idempotency(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    mcp = create_mcp_server(session_factory=session_factory, enable_auth=False)

    # Over-refund fails.
    over_refund = _extract_tool_payload(
        await mcp.call_tool(
            "issue_refund",
            {
                "order_id": "ORD-1003",
                "customer_id": "cust_101",
                "amount": 999.0,
                "reason": "Too high",
                "idempotency_key": "ref-over-1",
            },
        )
    )
    assert over_refund["ok"] is False
    assert over_refund["error"]["code"] == "INVALID_AMOUNT"

    # Valid partial refund succeeds.
    first_refund = _extract_tool_payload(
        await mcp.call_tool(
            "issue_refund",
            {
                "order_id": "ORD-1003",
                "customer_id": "cust_101",
                "amount": 50.0,
                "reason": "Damaged cable",
                "idempotency_key": "ref-50-key",
            },
        )
    )
    assert first_refund["ok"] is True
    assert first_refund["data"]["refunded_amount"] == 50.0
    assert first_refund["data"]["idempotent_replay"] is False

    # Replaying same idempotency key does NOT double-refund.
    replay_refund = _extract_tool_payload(
        await mcp.call_tool(
            "issue_refund",
            {
                "order_id": "ORD-1003",
                "customer_id": "cust_101",
                "amount": 50.0,
                "reason": "Damaged cable",
                "idempotency_key": "ref-50-key",
            },
        )
    )
    assert replay_refund["ok"] is True
    assert replay_refund["data"]["total_refunded"] == 50.0
    assert replay_refund["data"]["idempotent_replay"] is True

    # Reusing key with different args causes conflict.
    conflict = _extract_tool_payload(
        await mcp.call_tool(
            "issue_refund",
            {
                "order_id": "ORD-1003",
                "customer_id": "cust_101",
                "amount": 60.0,
                "reason": "Damaged cable",
                "idempotency_key": "ref-50-key",
            },
        )
    )
    assert conflict["ok"] is False
    assert conflict["error"]["code"] == "IDEMPOTENCY_CONFLICT"


async def test_mcp_ticket_note_cancel_address_escalate(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    mcp = create_mcp_server(session_factory=session_factory, enable_auth=False)

    note_res = _extract_tool_payload(
        await mcp.call_tool(
            "add_ticket_note",
            {
                "ticket_id": "TKT-5001",
                "customer_id": "cust_101",
                "note": "Checked UPS tracking.",
                "idempotency_key": "note-k1",
            },
        )
    )
    assert note_res["ok"] is True
    assert note_res["data"]["total_notes"] == 2

    addr_res = _extract_tool_payload(
        await mcp.call_tool(
            "update_shipping_address",
            {
                "order_id": "ORD-1002",
                "customer_id": "cust_101",
                "address": "100 Congress Ave, Austin, TX 78701",
            },
        )
    )
    assert addr_res["ok"] is True
    assert "100 Congress Ave" in addr_res["data"]["shipping_address"]

    cancel_res = _extract_tool_payload(
        await mcp.call_tool(
            "cancel_order",
            {
                "order_id": "ORD-1002",
                "customer_id": "cust_101",
                "reason": "Ordered by mistake",
                "idempotency_key": "cancel-1002",
            },
        )
    )
    assert cancel_res["ok"] is True
    assert cancel_res["data"]["status"] == "cancelled"

    esc_res = _extract_tool_payload(
        await mcp.call_tool(
            "escalate_to_human",
            {
                "ticket_id": "TKT-5001",
                "customer_id": "cust_101",
                "summary": "Customer requested human specialist.",
            },
        )
    )
    assert esc_res["ok"] is True
    assert esc_res["data"]["status"] == "escalated"


async def test_mcp_http_bearer_auth(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    mcp = create_mcp_server(
        session_factory=session_factory,
        bearer_token="secret-mcp-token",
        enable_auth=True,
        stateless_http=True,
    )
    app = mcp.streamable_http_app()

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            health = await client.get("/health")
            assert health.status_code == 200

            unauth = await client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
            assert unauth.status_code == 401

            bad = await client.post(
                "/mcp",
                headers={"Authorization": "Bearer wrong-token"},
                json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            )
            assert bad.status_code == 401

            good = await client.post(
                "/mcp",
                headers={
                    "Authorization": "Bearer secret-mcp-token",
                    "Accept": "application/json, text/event-stream",
                },
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {},
                        "clientInfo": {"name": "pytest", "version": "1.0"},
                    },
                },
            )
            assert good.status_code == 200
