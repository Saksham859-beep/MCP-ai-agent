"""Policy and FAQ MCP resources."""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

REFUND_POLICY = """# ShopEase Refund Policy
1. Eligibility Window: Full or partial refunds are eligible within 30 days of delivery.
2. Damaged or Defective Items: Customers receive a full refund (or replacement) upon verification.
3. Amount Limits: Total refunded amount can never exceed the original order total.
4. Approval Gate: All refunds require human supervisor approval before funds are released.
5. Processing Time: Approved refunds settle back to the original payment method in 3-5 business
   days.
"""

CANCELLATION_POLICY = """# ShopEase Order Cancellation Policy
1. Pre-Shipment Only: Orders in 'processing' or 'packed' status can be cancelled immediately after
   human approval.
2. Shipped or Delivered Orders: Once an order status is 'shipped' or 'delivered', it cannot be
   cancelled; customers should wait for delivery and request a return/refund within 30 days.
3. Approval Gate: All order cancellations require human approval.
"""

FAQ_ENTRIES: dict[str, str] = {
    "shipping": (
        "Standard shipping takes 3-5 business days; express takes 1-2 business days. "
        "Tracking numbers appear once the carrier scans the parcel."
    ),
    "returns": (
        "Items in original condition can be returned within 30 days of delivery. "
        "Damaged items qualify for free return shipping."
    ),
    "address-change": (
        "Shipping addresses can only be updated while an order is in 'processing' or 'packed' "
        "status, and require human review before updating."
    ),
    "payment": (
        "ShopEase accepts major credit/debit cards and digital wallets. Refunds return to the "
        "original payment method within 3-5 business days."
    ),
}


def register_resources(mcp: FastMCP) -> None:
    """Register ShopEase policy and FAQ resources on FastMCP."""

    @mcp.resource(
        "policy://refund",
        name="refund_policy",
        title="ShopEase Refund Policy",
        description="Official refund eligibility, limits, and processing timelines.",
        mime_type="text/markdown",
    )
    def get_refund_policy() -> str:
        return REFUND_POLICY

    @mcp.resource(
        "policy://cancellation",
        name="cancellation_policy",
        title="ShopEase Cancellation Policy",
        description="Rules for cancelling orders prior to shipment.",
        mime_type="text/markdown",
    )
    def get_cancellation_policy() -> str:
        return CANCELLATION_POLICY

    @mcp.resource(
        "kb://faq/{faq_id}",
        name="faq_article",
        title="ShopEase Knowledge Base FAQ",
        description=(
            "Knowledge base FAQ article by ID (shipping, returns, address-change, payment)."
        ),
        mime_type="text/plain",
    )
    def get_faq(faq_id: str) -> str:
        article = FAQ_ENTRIES.get(faq_id)
        if article is None:
            available = ", ".join(sorted(FAQ_ENTRIES))
            return f"FAQ '{faq_id}' not found. Available topics: {available}."
        return article
