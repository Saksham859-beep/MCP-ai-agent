"""Async MCP client with discovery, LangGraph tool wrapping, timeouts, and retries."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from datetime import timedelta
from typing import Any, Protocol, runtime_checkable

from langchain_core.tools import BaseTool, StructuredTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.sessions import Connection, StdioConnection, StreamableHttpConnection
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field, create_model

from src.core.config import Settings, get_settings
from src.core.telemetry import get_tracer

logger = logging.getLogger(__name__)


class MCPTransientError(Exception):
    """Raised on retryable transport, timeout, or server transient errors."""


class MCPToolMetadata(BaseModel):
    """Discovered MCP tool metadata including schema and advisory annotations."""

    name: str
    description: str
    input_schema: dict[str, Any] = Field(default_factory=dict)
    read_only_hint: bool = False
    destructive_hint: bool = False
    idempotent_hint: bool = False


class MCPResourceMetadata(BaseModel):
    """Discovered MCP resource metadata."""

    uri: str
    name: str
    description: str = ""
    mime_type: str | None = None


class MCPPromptMetadata(BaseModel):
    """Discovered MCP prompt template metadata."""

    name: str
    description: str = ""
    arguments: list[str] = Field(default_factory=list)


@runtime_checkable
class MCPBackend(Protocol):
    """Transport-agnostic backend interface for MCP operations."""

    async def list_tools(self) -> list[MCPToolMetadata]: ...

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]: ...

    async def list_resources(self) -> list[MCPResourceMetadata]: ...

    async def list_resource_templates(self) -> list[MCPResourceMetadata]: ...

    async def read_resource(self, uri: str) -> str: ...

    async def list_prompts(self) -> list[MCPPromptMetadata]: ...

    async def get_prompt(
        self, name: str, arguments: dict[str, str] | None = None
    ) -> list[dict[str, str]]: ...


class AdapterMCPBackend:
    """Production MCP backend using langchain-mcp-adapters MultiServerMCPClient."""

    def __init__(self, connection: Connection, server_name: str = "shopease") -> None:
        self._server_name = server_name
        self._client = MultiServerMCPClient(connections={server_name: connection})

    async def list_tools(self) -> list[MCPToolMetadata]:
        async with self._client.session(self._server_name) as session:
            result = await session.list_tools()
            tools: list[MCPToolMetadata] = []
            for t in result.tools:
                ann = t.annotations
                tools.append(
                    MCPToolMetadata(
                        name=t.name,
                        description=t.description or "",
                        input_schema=dict(t.inputSchema or {}),
                        read_only_hint=bool(ann.readOnlyHint) if ann else False,
                        destructive_hint=bool(ann.destructiveHint) if ann else False,
                        idempotent_hint=bool(ann.idempotentHint) if ann else False,
                    )
                )
            return tools

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        async with self._client.session(self._server_name) as session:
            res = await session.call_tool(name, arguments)
            if res.isError:
                text = " ".join(getattr(c, "text", str(c)) for c in res.content)
                return {
                    "ok": False,
                    "error": {"code": "MCP_CALL_ERROR", "message": text, "retryable": True},
                }
            if res.structuredContent is not None:
                return dict(res.structuredContent)
            if res.content:
                first = res.content[0]
                raw = getattr(first, "text", None)
                if isinstance(raw, str):
                    try:
                        parsed = json.loads(raw)
                        if isinstance(parsed, dict):
                            return parsed
                    except json.JSONDecodeError:
                        return {"ok": True, "data": {"text": raw}}
            return {"ok": True, "data": {}}

    async def list_resources(self) -> list[MCPResourceMetadata]:
        async with self._client.session(self._server_name) as session:
            res = await session.list_resources()
            return [
                MCPResourceMetadata(
                    uri=str(r.uri),
                    name=r.name,
                    description=r.description or "",
                    mime_type=r.mimeType,
                )
                for r in res.resources
            ]

    async def list_resource_templates(self) -> list[MCPResourceMetadata]:
        async with self._client.session(self._server_name) as session:
            res = await session.list_resource_templates()
            return [
                MCPResourceMetadata(
                    uri=str(t.uriTemplate),
                    name=t.name,
                    description=t.description or "",
                    mime_type=t.mimeType,
                )
                for t in res.resourceTemplates
            ]

    async def read_resource(self, uri: str) -> str:
        from pydantic import AnyUrl

        async with self._client.session(self._server_name) as session:
            res = await session.read_resource(AnyUrl(uri))
            parts = [getattr(c, "text", str(c)) for c in res.contents]
            return "\n".join(parts)

    async def list_prompts(self) -> list[MCPPromptMetadata]:
        async with self._client.session(self._server_name) as session:
            res = await session.list_prompts()
            return [
                MCPPromptMetadata(
                    name=p.name,
                    description=p.description or "",
                    arguments=[a.name for a in (p.arguments or [])],
                )
                for p in res.prompts
            ]

    async def get_prompt(
        self, name: str, arguments: dict[str, str] | None = None
    ) -> list[dict[str, str]]:
        async with self._client.session(self._server_name) as session:
            res = await session.get_prompt(name, arguments=arguments)
            return [
                {
                    "role": str(m.role),
                    "content": str(getattr(m.content, "text", m.content)),
                }
                for m in res.messages
            ]


class InProcessFastMCPBackend:
    """In-process FastMCP backend for fast, deterministic integration tests."""

    def __init__(self, mcp_server: FastMCP) -> None:
        self._mcp = mcp_server

    async def list_tools(self) -> list[MCPToolMetadata]:
        tools = await self._mcp.list_tools()
        return [
            MCPToolMetadata(
                name=t.name,
                description=t.description or "",
                input_schema=dict(t.inputSchema or {}),
                read_only_hint=bool(t.annotations.readOnlyHint) if t.annotations else False,
                destructive_hint=bool(t.annotations.destructiveHint) if t.annotations else False,
                idempotent_hint=bool(t.annotations.idempotentHint) if t.annotations else False,
            )
            for t in tools
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        result = await self._mcp.call_tool(name, arguments)
        blocks = result[0] if isinstance(result, tuple) else result
        if isinstance(blocks, dict):
            return dict(blocks)
        raw = getattr(blocks[0], "text", None)
        if isinstance(raw, str):
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        return {"ok": True, "data": {}}

    async def list_resources(self) -> list[MCPResourceMetadata]:
        resources = await self._mcp.list_resources()
        return [
            MCPResourceMetadata(
                uri=str(r.uri),
                name=r.name,
                description=r.description or "",
                mime_type=r.mimeType,
            )
            for r in resources
        ]

    async def list_resource_templates(self) -> list[MCPResourceMetadata]:
        templates = await self._mcp.list_resource_templates()
        return [
            MCPResourceMetadata(
                uri=str(t.uriTemplate),
                name=t.name,
                description=t.description or "",
                mime_type=t.mimeType,
            )
            for t in templates
        ]

    async def read_resource(self, uri: str) -> str:
        contents = await self._mcp.read_resource(uri)
        return "\n".join(str(item.content) for item in contents)

    async def list_prompts(self) -> list[MCPPromptMetadata]:
        prompts = await self._mcp.list_prompts()
        return [
            MCPPromptMetadata(
                name=p.name,
                description=p.description or "",
                arguments=[a.name for a in (p.arguments or [])],
            )
            for p in prompts
        ]

    async def get_prompt(
        self, name: str, arguments: dict[str, str] | None = None
    ) -> list[dict[str, str]]:
        res = await self._mcp.get_prompt(name, arguments=arguments)
        return [
            {
                "role": str(m.role),
                "content": str(getattr(m.content, "text", m.content)),
            }
            for m in res.messages
        ]


def _json_schema_to_pydantic_model(tool_name: str, schema: dict[str, Any]) -> type[BaseModel]:
    """Build a Pydantic v2 model dynamically from an MCP tool JSON schema."""
    properties: dict[str, Any] = schema.get("properties", {})
    required: set[str] = set(schema.get("required", []))
    fields: dict[str, Any] = {}

    type_map: dict[str, type[Any]] = {
        "string": str,
        "integer": int,
        "number": float,
        "boolean": bool,
        "array": list,
        "object": dict,
    }

    for field_name, spec in properties.items():
        json_type = spec.get("type", "string")
        if isinstance(json_type, list):
            non_null = [t for t in json_type if t != "null"]
            py_type = type_map.get(non_null[0] if non_null else "string", Any)
        else:
            py_type = type_map.get(json_type, Any)

        description = spec.get("description", "")
        if field_name in required:
            fields[field_name] = (py_type, Field(..., description=description))
        else:
            default_val = spec.get("default")
            fields[field_name] = (
                py_type | None,
                Field(default=default_val, description=description),
            )

    model_name = f"{tool_name.title().replace('_', '')}Args"
    return create_model(model_name, **fields)


class ResourceReadInput(BaseModel):
    """Input schema for reading a ShopEase policy or FAQ resource."""

    uri: str = Field(
        ...,
        description=(
            "Resource URI, e.g. 'policy://refund', 'policy://cancellation', "
            "or 'kb://faq/shipping'."
        ),
    )


class SupportMCPClient:
    """Resilient async MCP client with discovery, LangGraph wrapping, timeout, and retries."""

    def __init__(
        self,
        backend: MCPBackend,
        *,
        timeout_seconds: float = 10.0,
        max_attempts: int = 3,
        retry_base_delay: float = 0.2,
    ) -> None:
        self._backend = backend
        self._timeout = timeout_seconds
        self._max_attempts = max(1, max_attempts)
        self._retry_base_delay = retry_base_delay
        self._tool_metadata: dict[str, MCPToolMetadata] = {}
        self._resources: list[MCPResourceMetadata] = []
        self._resource_templates: list[MCPResourceMetadata] = []
        self._prompts: list[MCPPromptMetadata] = []

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        transport: str = "streamable_http",
    ) -> SupportMCPClient:
        """Create a production MCP client from Settings."""
        cfg = settings or get_settings()
        conn: Connection
        if transport == "stdio":
            conn = StdioConnection(
                transport="stdio",
                command="python",
                args=["-m", "src.mcp_server.server", "--transport", "stdio"],
            )
        else:
            conn = StreamableHttpConnection(
                transport="streamable_http",
                url=cfg.mcp_server_url,
                headers={"Authorization": f"Bearer {cfg.mcp_bearer_token.get_secret_value()}"},
                timeout=timedelta(seconds=cfg.mcp_request_timeout_seconds),
            )
        return cls(
            AdapterMCPBackend(conn),
            timeout_seconds=cfg.mcp_request_timeout_seconds,
            max_attempts=cfg.mcp_max_retries,
            retry_base_delay=cfg.mcp_retry_base_delay_seconds,
        )

    @property
    def discovered_tools(self) -> dict[str, MCPToolMetadata]:
        """Return cached tool metadata keyed by tool name."""
        return dict(self._tool_metadata)

    @property
    def discovered_resources(self) -> list[MCPResourceMetadata]:
        """Return cached resource metadata."""
        return list(self._resources)

    @property
    def discovered_resource_templates(self) -> list[MCPResourceMetadata]:
        """Return cached resource template metadata."""
        return list(self._resource_templates)

    @property
    def discovered_prompts(self) -> list[MCPPromptMetadata]:
        """Return cached prompt metadata."""
        return list(self._prompts)

    async def discover(self) -> dict[str, Any]:
        """Discover tools, resources, resource templates, and prompts from the MCP server."""
        tools = await self._with_timeout(self._backend.list_tools())
        resources = await self._with_timeout(self._backend.list_resources())
        templates = await self._with_timeout(self._backend.list_resource_templates())
        prompts = await self._with_timeout(self._backend.list_prompts())

        self._tool_metadata = {t.name: t for t in tools}
        self._resources = resources
        self._resource_templates = templates
        self._prompts = prompts
        return {
            "tools": [t.model_dump() for t in tools],
            "resources": [r.model_dump() for r in resources],
            "resource_templates": [t.model_dump() for t in templates],
            "prompts": [p.model_dump() for p in prompts],
        }

    async def _with_timeout(self, coro: Awaitable[Any]) -> Any:
        return await asyncio.wait_for(coro, timeout=self._timeout)

    async def call_tool(
        self, name: str, arguments: dict[str, Any]
    ) -> tuple[dict[str, Any], int]:
        """Invoke an MCP tool with timeout and bounded exponential-backoff retries.

        Returns:
            Tuple of (response_dict, attempts_used).
        """
        tracer = get_tracer("shopease.mcp_client")
        with tracer.start_as_current_span("mcp.call_tool") as span:
            span.set_attribute("mcp.tool_name", name)
            result, attempts = await self._call_tool_with_retries(name, arguments)
            span.set_attribute("mcp.attempts", attempts)
            span.set_attribute("mcp.ok", bool(result.get("ok", False)))
            return result, attempts

    async def _call_tool_with_retries(
        self, name: str, arguments: dict[str, Any]
    ) -> tuple[dict[str, Any], int]:
        last_error: dict[str, Any] | None = None

        for attempt in range(1, self._max_attempts + 1):
            try:
                raw_result = await self._with_timeout(self._backend.call_tool(name, arguments))
                if not isinstance(raw_result, dict):
                    return {"ok": True, "data": {"result": raw_result}}, attempt

                if raw_result.get("ok") is False:
                    err = raw_result.get("error", {})
                    if bool(err.get("retryable", False)) and attempt < self._max_attempts:
                        last_error = raw_result
                        await self._sleep_backoff(attempt)
                        continue
                return raw_result, attempt
            except TimeoutError:
                last_error = {
                    "ok": False,
                    "error": {
                        "code": "TIMEOUT",
                        "message": f"MCP tool '{name}' timed out after {self._timeout}s.",
                        "retryable": True,
                    },
                }
            except (MCPTransientError, OSError, ConnectionError) as exc:
                last_error = {
                    "ok": False,
                    "error": {
                        "code": "TRANSIENT_ERROR",
                        "message": str(exc),
                        "retryable": True,
                    },
                }
            except Exception as exc:
                return {
                    "ok": False,
                    "error": {
                        "code": "UNEXPECTED_ERROR",
                        "message": str(exc),
                        "retryable": False,
                    },
                }, attempt

            if attempt < self._max_attempts:
                await self._sleep_backoff(attempt)

        assert last_error is not None
        return last_error, self._max_attempts

    async def _sleep_backoff(self, attempt: int) -> None:
        if self._retry_base_delay > 0:
            await asyncio.sleep(self._retry_base_delay * (2 ** (attempt - 1)))

    async def read_resource(self, uri: str) -> str:
        """Read a resource by URI with timeout."""
        result = await self._with_timeout(self._backend.read_resource(uri))
        return str(result)

    async def get_prompt(
        self, name: str, arguments: dict[str, str] | None = None
    ) -> list[dict[str, str]]:
        """Fetch a rendered prompt template from the MCP server."""
        result = await self._with_timeout(self._backend.get_prompt(name, arguments))
        return list(result)

    async def build_langchain_tools(
        self, allowlist: set[str] | None = None
    ) -> list[BaseTool]:
        """Discover MCP tools and wrap allowed tools + resource reader for LangGraph."""
        if not self._tool_metadata:
            await self.discover()

        wrapped: list[BaseTool] = []
        for name, meta in self._tool_metadata.items():
            if allowlist is not None and name not in allowlist:
                continue

            args_model = _json_schema_to_pydantic_model(name, meta.input_schema)
            runner = self._make_tool_coroutine(name)
            wrapped.append(
                StructuredTool.from_function(
                    coroutine=runner,
                    name=name,
                    description=meta.description,
                    args_schema=args_model,
                )
            )

        async def _read_policy_resource(uri: str) -> str:
            text = await self.read_resource(uri)
            return json.dumps({"ok": True, "data": {"uri": uri, "content": text}})

        wrapped.append(
            StructuredTool.from_function(
                coroutine=_read_policy_resource,
                name="read_policy_resource",
                description=(
                    "Read a ShopEase policy or FAQ resource URI such as 'policy://refund', "
                    "'policy://cancellation', or 'kb://faq/shipping'."
                ),
                args_schema=ResourceReadInput,
            )
        )
        return wrapped

    def _make_tool_coroutine(
        self, tool_name: str
    ) -> Callable[..., Awaitable[str]]:
        async def _invoke(**kwargs: Any) -> str:
            cleaned = {k: v for k, v in kwargs.items() if v is not None}
            result, _ = await self.call_tool(tool_name, cleaned)
            return json.dumps(result)

        return _invoke
