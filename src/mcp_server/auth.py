"""Bearer token verification for FastMCP streamable HTTP transport."""

from __future__ import annotations

import hmac

from mcp.server.auth.provider import AccessToken, TokenVerifier


class StaticBearerTokenVerifier(TokenVerifier):
    """Constant-time bearer token verifier for service-to-service MCP auth."""

    def __init__(self, expected_token: str) -> None:
        if not expected_token:
            raise ValueError("MCP bearer token must not be empty")
        self._expected_token = expected_token

    async def verify_token(self, token: str) -> AccessToken | None:
        """Verify incoming bearer token using constant-time comparison."""
        if not token:
            return None
        if hmac.compare_digest(token, self._expected_token):
            return AccessToken(
                token=token,
                client_id="shopease-agent",
                scopes=["mcp:tools", "mcp:resources", "mcp:prompts"],
            )
        return None
