"""Order-related MCP tools."""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import ValidationError

from src.mcp_server.schemas import (
    CancelOrderInput,
    GetOrderStatusInput,
    ListCustomerOrdersInput,
    UpdateShippingAddressInput,
    make_error_response,
)
from src.mcp_server.service import SupportDataService


def register_order_tools(mcp: FastMCP, service: SupportDataService) -> None:
    """Register order lookup, cancellation, and shipping-address tools on FastMCP."""

    @mcp.tool(
        name="get_order_status",
        description=(
            "Get order status, tracking number, carrier, items, and totals for order_id "
            "owned by customer_id."
        ),
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
        ),
    )
    async def get_order_status(order_id: str, customer_id: str) -> dict[str, Any]:
        try:
            payload = GetOrderStatusInput(order_id=order_id, customer_id=customer_id)
        except ValidationError as exc:
            return make_error_response("VALIDATION_ERROR", str(exc), retryable=False)
        return await service.get_order_status(payload)

    @mcp.tool(
        name="list_customer_orders",
        description="List up to 20 recent orders belonging to customer_id.",
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
        ),
    )
    async def list_customer_orders(customer_id: str, limit: int = 20) -> dict[str, Any]:
        try:
            payload = ListCustomerOrdersInput(customer_id=customer_id, limit=limit)
        except ValidationError as exc:
            return make_error_response("VALIDATION_ERROR", str(exc), retryable=False)
        return await service.list_customer_orders(payload)

    @mcp.tool(
        name="cancel_order",
        description=(
            "Cancel an order before it has shipped. Sensitive destructive action requiring "
            "human approval and a unique idempotency_key."
        ),
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=True,
            idempotentHint=True,
        ),
    )
    async def cancel_order(
        order_id: str,
        customer_id: str,
        reason: str,
        idempotency_key: str,
    ) -> dict[str, Any]:
        try:
            payload = CancelOrderInput(
                order_id=order_id,
                customer_id=customer_id,
                reason=reason,
                idempotency_key=idempotency_key,
            )
        except ValidationError as exc:
            return make_error_response("VALIDATION_ERROR", str(exc), retryable=False)
        return await service.cancel_order(payload)

    @mcp.tool(
        name="update_shipping_address",
        description=(
            "Update shipping address on an order before dispatch (processing/packed). "
            "Sensitive action requiring human approval."
        ),
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=False,
        ),
    )
    async def update_shipping_address(
        order_id: str,
        customer_id: str,
        address: str,
    ) -> dict[str, Any]:
        try:
            payload = UpdateShippingAddressInput(
                order_id=order_id, customer_id=customer_id, address=address
            )
        except ValidationError as exc:
            return make_error_response("VALIDATION_ERROR", str(exc), retryable=False)
        return await service.update_shipping_address(payload)
