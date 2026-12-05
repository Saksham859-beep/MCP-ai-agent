"""Async SQLAlchemy engine, session factory, and database initialization helpers."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from src.core.config import get_settings
from src.core.models import Base


def create_engine_and_sessionmaker(
    database_url: str | None = None,
) -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]:
    """Create an async SQLAlchemy engine and session factory."""
    url = database_url or get_settings().database_url
    engine = create_async_engine(url, pool_pre_ping=True, future=True)
    session_factory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    return engine, session_factory


_default_engine: AsyncEngine | None = None
_default_session_factory: async_sessionmaker[AsyncSession] | None = None


def get_engine() -> AsyncEngine:
    """Return singleton async engine."""
    global _default_engine, _default_session_factory
    if _default_engine is None:
        _default_engine, _default_session_factory = create_engine_and_sessionmaker()
    return _default_engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Return singleton async session factory."""
    global _default_engine, _default_session_factory
    if _default_session_factory is None:
        _default_engine, _default_session_factory = create_engine_and_sessionmaker()
    return _default_session_factory


@asynccontextmanager
async def session_scope(
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> AsyncIterator[AsyncSession]:
    """Async transactional session context manager."""
    factory = session_factory or get_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def init_db(engine: AsyncEngine | None = None) -> None:
    """Create tables if they do not exist (useful for SQLite/unit tests)."""
    target_engine = engine or get_engine()
    async with target_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def check_db_health(engine: AsyncEngine | None = None) -> bool:
    """Verify database connectivity with SELECT 1."""
    target_engine = engine or get_engine()
    async with target_engine.connect() as conn:
        result = await conn.execute(text("SELECT 1"))
        return result.scalar() == 1
