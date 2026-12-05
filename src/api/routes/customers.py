"""Customer, order, and ticket listing and creation endpoints for UI & operators."""

from __future__ import annotations

import uuid
from decimal import Decimal
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import select

from src.api.deps import AppContainer, get_container
from src.api.security import AuthenticatedUser, require_approver, resolve_user
from src.core.models import Customer, Order, Ticket

router = APIRouter(prefix="/v1/customers", tags=["customers"])


class CreateCustomerRequest(BaseModel):
    """Payload to register a new customer with an optional starter order & ticket."""

    id: str | None = Field(default=None, max_length=64)
    name: str = Field(..., min_length=2, max_length=255)
    email: str = Field(..., min_length=5, max_length=255)
    phone: str | None = Field(default=None, max_length=64)
    tier: str = Field(default="vip", pattern="^(standard|vip)$")
    create_starter_order: bool = True
    starter_order_amount: float = Field(default=149.99, gt=0.0, le=10000.0)
    starter_shipping_address: str = Field(
        default="100 Innovation Way, Austin, TX 78701", min_length=5, max_length=500
    )


@router.get("")
async def list_customers_overview(
    _user: AuthenticatedUser = Depends(resolve_user),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    """Return customers, orders, and tickets for the Control Center UI."""
    async with container.session_factory() as session:
        customers = (await session.scalars(select(Customer).order_by(Customer.id))).all()
        orders = (await session.scalars(select(Order).order_by(Order.id))).all()
        tickets = (await session.scalars(select(Ticket).order_by(Ticket.id))).all()
        return {
            "customers": [
                {
                    "id": c.id,
                    "name": c.name,
                    "email": c.email,
                    "phone": c.phone,
                    "tier": c.tier,
                }
                for c in customers
            ],
            "orders": [
                {
                    "id": o.id,
                    "customer_id": o.customer_id,
                    "status": o.status,
                    "total_amount": float(o.total_amount),
                    "refunded_amount": float(o.refunded_amount),
                }
                for o in orders
            ],
            "tickets": [
                {
                    "id": t.id,
                    "customer_id": t.customer_id,
                    "order_id": t.order_id,
                    "subject": t.subject,
                    "status": t.status,
                }
                for t in tickets
            ],
        }


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_customer(
    body: CreateCustomerRequest,
    _user: AuthenticatedUser = Depends(require_approver),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    """Create a new customer (and optional starter order/ticket) in Postgres."""
    async with container.session_factory() as session:
        existing_email = await session.scalar(
            select(Customer).where(Customer.email == body.email.strip())
        )
        if existing_email is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Customer with email '{body.email}' already exists.",
            )

        cust_id = (body.id or f"cust_{uuid.uuid4().hex[:6]}").strip()
        existing_id = await session.scalar(select(Customer).where(Customer.id == cust_id))
        if existing_id is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Customer ID '{cust_id}' already exists.",
            )

        customer = Customer(
            id=cust_id,
            name=body.name.strip(),
            email=body.email.strip(),
            phone=body.phone,
            tier=body.tier,
        )
        session.add(customer)
        await session.flush()

        created_order_id: str | None = None
        created_ticket_id: str | None = None
        if body.create_starter_order:
            suffix = uuid.uuid4().hex[:4].upper()
            created_order_id = f"ORD-{suffix}"
            created_ticket_id = f"TKT-{suffix}"
            session.add(
                Order(
                    id=created_order_id,
                    customer_id=cust_id,
                    status="processing",
                    total_amount=Decimal(f"{body.starter_order_amount:.2f}"),
                    refunded_amount=Decimal("0.00"),
                    currency="USD",
                    shipping_address=body.starter_shipping_address.strip(),
                    items_json=[
                        {
                            "sku": "PRO-100",
                            "name": "ShopEase Starter Bundle",
                            "qty": 1,
                            "price": body.starter_order_amount,
                        }
                    ],
                )
            )
            await session.flush()
            session.add(
                Ticket(
                    id=created_ticket_id,
                    customer_id=cust_id,
                    order_id=created_order_id,
                    subject=f"Welcome support ticket for {customer.name}",
                    status="open",
                    priority="medium",
                    notes=[],
                )
            )

        await session.commit()
        return {
            "customer": {
                "id": customer.id,
                "name": customer.name,
                "email": customer.email,
                "tier": customer.tier,
            },
            "order_id": created_order_id,
            "ticket_id": created_ticket_id,
        }
