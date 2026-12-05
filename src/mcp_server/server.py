"""FastMCP server entrypoint supporting stdio and authenticated streamable HTTP."""

from __future__ import annotations

import argparse
from typing import Any

from mcp.server.auth.settings import AuthSettings
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import AnyHttpUrl
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from src.core.config import get_settings
from src.core.db import get_session_factory
from src.mcp_server.auth import StaticBearerTokenVerifier
from src.mcp_server.prompts.templates import register_prompts
from src.mcp_server.resources.policies import register_resources
from src.mcp_server.service import SupportDataService
from src.mcp_server.tools.orders import register_order_tools
from src.mcp_server.tools.refunds import register_refund_and_escalation_tools
from src.mcp_server.tools.tickets import register_ticket_tools


def create_mcp_server(
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    *,
    bearer_token: str | None = None,
    host: str | None = None,
    port: int | None = None,
    enable_auth: bool = True,
    stateless_http: bool = False,
) -> FastMCP:
    """Create and configure the ShopEase FastMCP server."""
    settings = get_settings()
    resolved_host = host or settings.mcp_server_host
    resolved_port = port or settings.mcp_server_port
    resolved_token = bearer_token or settings.mcp_bearer_token.get_secret_value()

    token_verifier = StaticBearerTokenVerifier(resolved_token) if enable_auth else None
    auth_settings = (
        AuthSettings(
            issuer_url=AnyHttpUrl(f"http://localhost:{resolved_port}"),
            resource_server_url=AnyHttpUrl(f"http://localhost:{resolved_port}/mcp"),
            validate_token_resource=False,
        )
        if enable_auth
        else None
    )

    mcp = FastMCP(
        name="ShopEase Support MCP Server",
        instructions=(
            "Tools, policy resources, and prompts for ShopEase customer support operations. "
            "Sensitive tools require human approval enforced by the client policy gate."
        ),
        host=resolved_host,
        port=resolved_port,
        streamable_http_path="/mcp",
        stateless_http=stateless_http,
        token_verifier=token_verifier,
        auth=auth_settings,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=False,
        ),
    )

    factory = session_factory or get_session_factory()
    service = SupportDataService(factory)

    register_ticket_tools(mcp, service)
    register_order_tools(mcp, service)
    register_refund_and_escalation_tools(mcp, service)
    register_resources(mcp)
    register_prompts(mcp)

    @mcp.custom_route("/health", methods=["GET"])  # type: ignore[untyped-decorator]
    async def health(_request: Request) -> Response:
        return JSONResponse({"status": "ok", "service": "mcp-server"})

    return mcp


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for running the FastMCP server."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description="ShopEase FastMCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
        help="MCP transport protocol",
    )
    parser.add_argument("--host", default=settings.mcp_server_host)
    parser.add_argument("--port", type=int, default=settings.mcp_server_port)
    parser.add_argument("--no-auth", action="store_true", help="Disable HTTP bearer auth")
    args: Any = parser.parse_args(argv)

    server = create_mcp_server(
        host=args.host,
        port=args.port,
        enable_auth=not args.no_auth,
    )
    server.run(transport=args.transport)


if __name__ == "__main__":
    main()
