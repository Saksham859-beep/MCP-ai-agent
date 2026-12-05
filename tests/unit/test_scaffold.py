"""Phase 1 tests: configuration, ORM schema, and idempotent seed script."""

from __future__ import annotations

from scripts.seed_db import seed_session
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from src.core.config import Settings
from src.core.models import Customer, Order, Ticket


def test_settings_parses_api_keys() -> None:
    settings = Settings()
    keys = settings.parsed_api_keys()
    assert "dev-customer-key" in keys
    assert keys["dev-customer-key"]["role"] == "customer"
    assert keys["dev-approver-key"]["role"] == "approver"


async def test_seed_is_idempotent(session_factory: async_sessionmaker[AsyncSession]) -> None:
    async with session_factory() as session:
        await seed_session(session)
        customers = (await session.scalars(select(Customer))).all()
        orders = (await session.scalars(select(Order))).all()
        tickets = (await session.scalars(select(Ticket))).all()

    assert len(customers) == 2
    assert len(orders) == 4
    assert len(tickets) == 3
