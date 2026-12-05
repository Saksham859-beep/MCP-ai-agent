"""FastAPI application entrypoint with lifespan-managed Postgres checkpointer & MCP client."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from scripts.seed_db import seed_session

from src.agent.mcp_client import SupportMCPClient
from src.api.deps import AppContainer, build_app_container
from src.api.routes.approvals import router as approvals_router
from src.api.routes.audit import router as audit_router
from src.api.routes.customers import router as customers_router
from src.api.routes.health import router as health_router
from src.api.routes.threads import router as threads_router
from src.core.config import Settings, get_settings
from src.core.db import get_session_factory, init_db
from src.core.logging import configure_logging
from src.core.telemetry import configure_langsmith, configure_telemetry


def create_app(container_override: AppContainer | None = None) -> FastAPI:
    """Create and configure the ShopEase FastAPI application."""
    settings: Settings = container_override.settings if container_override else get_settings()
    if container_override is None:
        configure_logging(settings.log_level)
        configure_langsmith(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if container_override is not None:
            app.state.container = container_override
            yield
            return

        await init_db()
        session_factory = get_session_factory()
        async with session_factory() as session:
            await seed_session(session)

        mcp_client = SupportMCPClient.from_settings(settings)
        with contextlib.suppress(Exception):
            # Allow startup; /readyz surfaces readiness until MCP server finishes booting.
            await mcp_client.discover()

        async with AsyncPostgresSaver.from_conn_string(
            settings.checkpointer_database_url
        ) as checkpointer:
            await checkpointer.setup()
            app.state.container = await build_app_container(
                settings=settings,
                session_factory=session_factory,
                mcp_client=mcp_client,
                checkpointer=checkpointer,
            )
            yield

    app = FastAPI(
        title="ShopEase MCP Support Agent API",
        version="0.1.0",
        description="Production customer-support agent gateway with SSE streaming and HITL.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health_router)
    app.include_router(customers_router)
    app.include_router(threads_router)
    app.include_router(approvals_router)
    app.include_router(audit_router)

    if settings.otel_enabled and container_override is None:
        configure_telemetry(app, settings)

    return app


app = create_app()


def main() -> None:
    """Run FastAPI with SelectorEventLoop for Windows + psycopg async compatibility."""
    config = uvicorn.Config(app, host="0.0.0.0", port=8000)
    server = uvicorn.Server(config)
    asyncio.run(server.serve(), loop_factory=asyncio.SelectorEventLoop)


if __name__ == "__main__":
    main()
