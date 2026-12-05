"""Shared pytest fixtures for unit and integration tests."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest
from scripts.seed_db import seed_session
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker
from src.core.db import create_engine_and_sessionmaker, init_db


@pytest.fixture
async def db_engine() -> AsyncIterator[AsyncEngine]:
    """Provide an isolated in-memory async SQLite engine with schema created."""
    engine, _ = create_engine_and_sessionmaker("sqlite+aiosqlite:///:memory:")
    await init_db(engine)
    yield engine
    await engine.dispose()


@pytest.fixture
async def session_factory(
    db_engine: AsyncEngine,
) -> async_sessionmaker[AsyncSession]:
    """Provide a seeded async sessionmaker bound to the test engine."""
    _, factory = create_engine_and_sessionmaker("sqlite+aiosqlite:///:memory:")
    # Rebind to db_engine directly so all sessions share the same in-memory DB.
    factory = async_sessionmaker(db_engine, expire_on_commit=False, class_=AsyncSession)
    async with factory() as session:
        await seed_session(session)
    return factory
