"""Phase 3 unit tests: MCP client discovery, tool wrapping, timeouts, and retries."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from src.agent.mcp_client import (
    InProcessFastMCPBackend,
    MCPPromptMetadata,
    MCPResourceMetadata,
    MCPToolMetadata,
    MCPTransientError,
    SupportMCPClient,
)
from src.mcp_server.server import create_mcp_server


class FlakyMCPBackend:
    """Fake MCP backend for deterministic timeout and retry tests."""

    def __init__(self, failures_before_success: int = 0, mode: str = "transient") -> None:
        self.calls = 0
        self._failures_before_success = failures_before_success
        self._mode = mode

    async def list_tools(self) -> list[MCPToolMetadata]:
        return [
            MCPToolMetadata(
                name="get_order_status",
                description="Get order status",
                input_schema={
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string"},
                        "customer_id": {"type": "string"},
                    },
                    "required": ["order_id", "customer_id"],
                },
                read_only_hint=True,
            )
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        if self.calls <= self._failures_before_success:
            if self._mode == "timeout":
                await asyncio.sleep(0.2)
            elif self._mode == "retryable_payload":
                return {
                    "ok": False,
                    "error": {"code": "RATE_LIMITED", "message": "Try again", "retryable": True},
                }
            elif self._mode == "non_retryable":
                return {
                    "ok": False,
                    "error": {"code": "FORBIDDEN", "message": "Denied", "retryable": False},
                }
            else:
                raise MCPTransientError("temporary upstream glitch")
        return {"ok": True, "data": {"order_id": arguments["order_id"], "status": "shipped"}}

    async def list_resources(self) -> list[MCPResourceMetadata]:
        return [MCPResourceMetadata(uri="policy://refund", name="refund_policy")]

    async def list_resource_templates(self) -> list[MCPResourceMetadata]:
        return [MCPResourceMetadata(uri="kb://faq/{faq_id}", name="faq_article")]

    async def read_resource(self, uri: str) -> str:
        return f"Policy for {uri}"

    async def list_prompts(self) -> list[MCPPromptMetadata]:
        return [MCPPromptMetadata(name="triage_ticket")]

    async def get_prompt(
        self, name: str, arguments: dict[str, str] | None = None
    ) -> list[dict[str, str]]:
        return [{"role": "user", "content": f"Prompt {name}"}]


async def test_mcp_client_discovers_and_wraps_tools(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    mcp_server = create_mcp_server(session_factory=session_factory, enable_auth=False)
    client = SupportMCPClient(InProcessFastMCPBackend(mcp_server), retry_base_delay=0.0)

    discovery = await client.discover()
    assert len(discovery["tools"]) == 9
    assert len(discovery["resources"]) == 2
    assert len(discovery["resource_templates"]) == 1
    assert len(discovery["prompts"]) == 2

    allowlist = {"get_order_status", "get_ticket"}
    tools = await client.build_langchain_tools(allowlist=allowlist)
    tool_names = {t.name for t in tools}
    assert tool_names == {"get_order_status", "get_ticket", "read_policy_resource"}

    order_tool = next(t for t in tools if t.name == "get_order_status")
    raw_order = await order_tool.ainvoke({"order_id": "ORD-1001", "customer_id": "cust_101"})
    parsed = json.loads(raw_order)
    assert parsed["ok"] is True
    assert parsed["data"]["status"] == "shipped"

    policy_tool = next(t for t in tools if t.name == "read_policy_resource")
    raw_policy = await policy_tool.ainvoke({"uri": "policy://refund"})
    parsed_policy = json.loads(raw_policy)
    assert "30 days" in parsed_policy["data"]["content"]


async def test_mcp_client_retries_transient_then_succeeds() -> None:
    backend = FlakyMCPBackend(failures_before_success=2, mode="transient")
    client = SupportMCPClient(backend, max_attempts=3, retry_base_delay=0.0)

    result, attempts = await client.call_tool(
        "get_order_status", {"order_id": "ORD-1", "customer_id": "cust_1"}
    )
    assert result["ok"] is True
    assert attempts == 3
    assert backend.calls == 3


async def test_mcp_client_caps_retries_at_three_on_persistent_failure() -> None:
    backend = FlakyMCPBackend(failures_before_success=99, mode="retryable_payload")
    client = SupportMCPClient(backend, max_attempts=3, retry_base_delay=0.0)

    result, attempts = await client.call_tool(
        "get_order_status", {"order_id": "ORD-1", "customer_id": "cust_1"}
    )
    assert result["ok"] is False
    assert result["error"]["code"] == "RATE_LIMITED"
    assert attempts == 3
    assert backend.calls == 3


async def test_mcp_client_timeout_triggers_bounded_retry() -> None:
    backend = FlakyMCPBackend(failures_before_success=99, mode="timeout")
    client = SupportMCPClient(
        backend, timeout_seconds=0.03, max_attempts=3, retry_base_delay=0.0
    )

    result, attempts = await client.call_tool(
        "get_order_status", {"order_id": "ORD-1", "customer_id": "cust_1"}
    )
    assert result["ok"] is False
    assert result["error"]["code"] == "TIMEOUT"
    assert attempts == 3
    assert backend.calls == 3


async def test_mcp_client_does_not_retry_non_retryable_errors() -> None:
    backend = FlakyMCPBackend(failures_before_success=99, mode="non_retryable")
    client = SupportMCPClient(backend, max_attempts=3, retry_base_delay=0.0)

    result, attempts = await client.call_tool(
        "get_order_status", {"order_id": "ORD-1", "customer_id": "cust_1"}
    )
    assert result["ok"] is False
    assert result["error"]["code"] == "FORBIDDEN"
    assert attempts == 1
    assert backend.calls == 1
