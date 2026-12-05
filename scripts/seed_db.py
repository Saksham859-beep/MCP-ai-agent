"""Idempotent database seed script for ShopEase customers, orders, and tickets."""

from __future__ import annotations

import asyncio
from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from src.core.db import get_session_factory, init_db
from src.core.models import Customer, Order, Ticket

SEED_CUSTOMERS: list[dict[str, Any]] = [
    {
        "id": "cust_101",
        "name": "Aarav Mehta",
        "email": "aarav.mehta@example.com",
        "phone": "+1-555-0101",
        "tier": "vip",
    },
    {
        "id": "cust_102",
        "name": "Maya Lin",
        "email": "maya.lin@example.com",
        "phone": "+1-555-0102",
        "tier": "standard",
    },
]

SEED_ORDERS: list[dict[str, Any]] = [
    {
        "id": "ORD-1001",
        "customer_id": "cust_101",
        "status": "shipped",
        "total_amount": Decimal("149.99"),
        "refunded_amount": Decimal("0.00"),
        "currency": "USD",
        "shipping_address": "742 Evergreen Terrace, Austin, TX 78701",
        "tracking_number": "1Z999AA10123456784",
        "carrier": "UPS",
        "items_json": [
            {"sku": "WH-200", "name": "Noise-Cancelling Headphones", "qty": 1, "price": 149.99}
        ],
    },
    {
        "id": "ORD-1002",
        "customer_id": "cust_101",
        "status": "processing",
        "total_amount": Decimal("75.00"),
        "refunded_amount": Decimal("0.00"),
        "currency": "USD",
        "shipping_address": "742 Evergreen Terrace, Austin, TX 78701",
        "tracking_number": None,
        "carrier": None,
        "items_json": [
            {"sku": "KB-88", "name": "Mechanical Keycap Set", "qty": 1, "price": 75.00}
        ],
    },
    {
        "id": "ORD-1003",
        "customer_id": "cust_101",
        "status": "delivered",
        "total_amount": Decimal("240.00"),
        "refunded_amount": Decimal("0.00"),
        "currency": "USD",
        "shipping_address": "742 Evergreen Terrace, Austin, TX 78701",
        "tracking_number": "FDX-88421001",
        "carrier": "FedEx",
        "items_json": [
            {"sku": "MON-27", "name": "USB-C Dock Pro", "qty": 1, "price": 240.00}
        ],
    },
    {
        "id": "ORD-2001",
        "customer_id": "cust_102",
        "status": "processing",
        "total_amount": Decimal("59.50"),
        "refunded_amount": Decimal("0.00"),
        "currency": "USD",
        "shipping_address": "221B Baker St, Seattle, WA 98101",
        "tracking_number": None,
        "carrier": None,
        "items_json": [
            {"sku": "LS-12", "name": "Laptop Stand Aluminum", "qty": 1, "price": 59.50}
        ],
    },
]

SEED_TICKETS: list[dict[str, Any]] = [
    {
        "id": "TKT-5001",
        "customer_id": "cust_101",
        "order_id": "ORD-1001",
        "subject": "Where is my headphones package?",
        "status": "open",
        "priority": "medium",
        "notes": [
            {
                "id": "note-1",
                "author": "system",
                "content": "Customer inquired about shipping timeline.",
                "created_at": "2026-12-01T10:00:00Z",
            }
        ],
    },
    {
        "id": "TKT-5002",
        "customer_id": "cust_101",
        "order_id": "ORD-1003",
        "subject": "USB-C Dock arrived damaged, requesting refund",
        "status": "open",
        "priority": "high",
        "notes": [],
    },
    {
        "id": "TKT-5003",
        "customer_id": "cust_102",
        "order_id": "ORD-2001",
        "subject": "Need to change address on Laptop Stand order",
        "status": "open",
        "priority": "medium",
        "notes": [],
    },
]


async def seed_session(session: AsyncSession) -> None:
    """Insert default ShopEase records if missing."""
    for cust_data in SEED_CUSTOMERS:
        existing_c = await session.scalar(select(Customer).where(Customer.id == cust_data["id"]))
        if existing_c is None:
            session.add(Customer(**cust_data))

    await session.flush()

    for order_data in SEED_ORDERS:
        existing_o = await session.scalar(select(Order).where(Order.id == order_data["id"]))
        if existing_o is None:
            session.add(Order(**order_data))

    await session.flush()

    for ticket_data in SEED_TICKETS:
        existing_t = await session.scalar(select(Ticket).where(Ticket.id == ticket_data["id"]))
        if existing_t is None:
            session.add(Ticket(**ticket_data))

    await session.commit()


async def main() -> None:
    """Run seed against configured database."""
    await init_db()
    factory = get_session_factory()
    async with factory() as session:
        await seed_session(session)


if __name__ == "__main__":
    asyncio.run(main())
