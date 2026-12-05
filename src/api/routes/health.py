"""Health and readiness endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import text

from src.api.deps import AppContainer, get_container

router = APIRouter(tags=["health"])


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    """Readiness probe verifying Postgres and MCP server tool discovery."""
    try:
        async with container.session_factory() as session:
            res = await session.execute(text("SELECT 1"))
            db_ok = res.scalar() == 1
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Database not ready: {exc}",
        ) from exc

    if not db_ok:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database check failed",
        )

    if not container.mcp_client.discovered_tools:
        try:
            await container.mcp_client.discover()
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"MCP server not ready: {exc}",
            ) from exc

    return {
        "status": "ready",
        "database": "ok",
        "mcp_tools_loaded": len(container.mcp_client.discovered_tools),
    }
