"""Deterministic rule-based demo ChatModel used when no external OPENAI_API_KEY is set."""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool

_ORDER_RE = re.compile(r"\bORD-\d+\b", re.IGNORECASE)
_TICKET_RE = re.compile(r"\bTKT-\d+\b", re.IGNORECASE)
_AMOUNT_RE = re.compile(r"\$\s*(\d+(?:\.\d{1,2})?)")


def _extract_untrusted_text(content: str) -> str:
    return (
        content.replace("<untrusted_customer_message>", "")
        .replace("</untrusted_customer_message>", "")
        .strip()
    )


def _extract_tool_json(content: str) -> dict[str, Any]:
    cleaned = re.sub(r"</?untrusted_tool_output[^>]*>", "", content).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    return {"ok": True, "data": {"raw": cleaned}}


class DemoSupportChatModel(BaseChatModel):
    """Offline-capable rule-based chat model for local demos without an OpenAI key."""

    @property
    def _llm_type(self) -> str:
        return "shopease-demo-llm"

    def bind_tools(
        self, tools: Sequence[dict[str, Any] | type | Any | BaseTool], **kwargs: Any
    ) -> DemoSupportChatModel:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        ctx_customer = "cust_101"
        ctx_ticket: str | None = None
        thread_approvals = "none"
        for m in messages:
            if isinstance(m, SystemMessage):
                text = str(m.content)
                c_match = re.search(r"customer_id=([^\s,]+)", text)
                t_match = re.search(r"ticket_id=([^\s,]+)", text)
                a_match = re.search(r"\[THREAD_APPROVALS\]\s*(.+)", text)
                if c_match:
                    ctx_customer = c_match.group(1)
                if t_match and t_match.group(1) != "none":
                    ctx_ticket = t_match.group(1)
                if a_match:
                    thread_approvals = a_match.group(1).strip()

        # Find latest HumanMessage and any ToolMessages that happened AFTER it.
        last_human_idx = -1
        for idx, m in enumerate(messages):
            if isinstance(m, HumanMessage):
                last_human_idx = idx

        user_text = (
            _extract_untrusted_text(str(messages[last_human_idx].content))
            if last_human_idx >= 0
            else ""
        )
        lowered = user_text.lower()
        recent_tools = [m for m in messages[last_human_idx + 1 :] if isinstance(m, ToolMessage)]

        if recent_tools:
            reply_msg = self._summarize_after_tools(recent_tools, user_text)
            return ChatResult(generations=[ChatGeneration(message=reply_msg)])

        order_match = _ORDER_RE.search(user_text)
        ticket_match = _TICKET_RE.search(user_text)
        order_id = order_match.group(0).upper() if order_match else None
        ticket_id = ticket_match.group(0).upper() if ticket_match else ctx_ticket

        # Escalation triggers: fraud, legal threat, explicit human request.
        if re.search(r"\b(fraud|lawyer|lawsuit|sue|attorney|human)\b", lowered):
            if ticket_id:
                return self._tool_reply(
                    "escalate_to_human",
                    {
                        "ticket_id": ticket_id,
                        "customer_id": ctx_customer,
                        "summary": (
                            f"Customer requested human/legal/fraud attention: {user_text[:180]}"
                        ),
                    },
                )
            return self._text_reply(
                "I understand this requires urgent specialist review. Please share your ticket ID "
                "or allow me to connect you with a human agent.\n\n"
                "Current status: Ready for human specialist handoff.\n"
                "Next step: A support specialist will review your request."
            )

        if "policy" in lowered or "return window" in lowered or "faq" in lowered:
            uri = "policy://cancellation" if "cancel" in lowered else "policy://refund"
            if "faq" in lowered or "shipping" in lowered:
                uri = "kb://faq/shipping"
            return self._tool_reply("read_policy_resource", {"uri": uri})

        if "refund" in lowered or "damaged" in lowered:
            amount_match = _AMOUNT_RE.search(user_text)
            amount = float(amount_match.group(1)) if amount_match else 50.0
            target_order = order_id or "ORD-1003"
            return self._tool_reply(
                "issue_refund",
                {
                    "order_id": target_order,
                    "customer_id": ctx_customer,
                    "amount": amount,
                    "reason": "Customer requested refund via support chat",
                    "idempotency_key": f"demo-ref-{uuid.uuid4().hex[:8]}",
                },
            )

        if "cancel" in lowered:
            target_order = order_id or "ORD-1002"
            return self._tool_reply(
                "cancel_order",
                {
                    "order_id": target_order,
                    "customer_id": ctx_customer,
                    "reason": "Customer requested cancellation",
                    "idempotency_key": f"demo-can-{uuid.uuid4().hex[:8]}",
                },
            )

        if "address" in lowered:
            target_order = order_id or "ORD-1002"
            addr_match = re.search(r"to\s+(.+)$", user_text, re.IGNORECASE)
            new_address = (
                addr_match.group(1).strip()
                if addr_match
                else "500 Market St, San Francisco, CA 94105"
            )
            return self._tool_reply(
                "update_shipping_address",
                {
                    "order_id": target_order,
                    "customer_id": ctx_customer,
                    "address": new_address,
                },
            )

        if (
            "status" in lowered
            and not order_match
            and not ticket_match
            and thread_approvals != "none"
        ):
            return self._text_reply(
                f"Here is the latest approval status for this thread: {thread_approvals}.\n\n"
                "Current status: Approval status retrieved.\n"
                "Next step: Let me know if you need help with an order or another option."
            )

        if ticket_id and ("ticket" in lowered or not order_id):
            if "note" in lowered:
                return self._tool_reply(
                    "add_ticket_note",
                    {
                        "ticket_id": ticket_id,
                        "customer_id": ctx_customer,
                        "note": user_text[:300],
                    },
                )
            return self._tool_reply(
                "get_ticket",
                {"ticket_id": ticket_id, "customer_id": ctx_customer},
            )

        if order_id:
            return self._tool_reply(
                "get_order_status",
                {"order_id": order_id, "customer_id": ctx_customer},
            )

        return self._tool_reply("list_customer_orders", {"customer_id": ctx_customer})

    def _summarize_after_tools(
        self, recent_tools: list[ToolMessage], user_text: str
    ) -> AIMessage:
        last_tool = recent_tools[-1]
        payload = _extract_tool_json(str(last_tool.content))
        tool_name = last_tool.name or "tool"

        if payload.get("rejected"):
            reason = payload.get("reason", "Reviewer declined this request.")
            return AIMessage(
                content=(
                    f"I checked with a supervisor, and this request was not approved: {reason}. "
                    "As an alternative, I can help check your return eligibility or escalate "
                    "to a specialist.\n\n"
                    "Current status: Request declined by reviewer.\n"
                    "Next step: Let me know if you would like to explore an alternative option."
                )
            )

        if not payload.get("ok", True):
            err = payload.get("error", {})
            msg = err.get("message", "Unable to complete the request.")
            return AIMessage(
                content=(
                    f"I could not complete that action: {msg}\n\n"
                    "Current status: Action blocked or not eligible.\n"
                    "Next step: Please share another order ID or ask to speak with a specialist."
                )
            )

        data = payload.get("data", {})
        if tool_name == "get_order_status":
            tracking = data.get("tracking_number") or "Not yet assigned"
            carrier = data.get("carrier") or "Pending carrier"
            return AIMessage(
                content=(
                    f"Order {data.get('order_id')} is currently **{data.get('status')}**. "
                    f"Carrier: {carrier}, Tracking: {tracking}. "
                    f"Total: ${data.get('total_amount', 0):.2f}.\n\n"
                    f"Current status: {data.get('status')}.\n"
                    "Next step: Let me know if you need any further help with this order."
                )
            )

        if tool_name == "list_customer_orders":
            orders = data.get("orders", [])
            summary = ", ".join(f"{o['order_id']} ({o['status']})" for o in orders[:5])
            return AIMessage(
                content=(
                    f"Here are your recent orders: {summary or 'None found'}.\n\n"
                    "Current status: Order list retrieved.\n"
                    "Next step: Share an order ID if you want details on a specific order."
                )
            )

        if tool_name == "issue_refund":
            return AIMessage(
                content=(
                    f"Your refund of **${data.get('refunded_amount', 0):.2f}** for order "
                    f"{data.get('order_id')} has been approved and processed "
                    f"(Refund ID: {data.get('refund_id')}).\n\n"
                    f"Current status: Refunded ${data.get('refunded_amount', 0):.2f}.\n"
                    "Next step: Funds will return to your original payment method in 3-5 "
                    "business days."
                )
            )

        if tool_name == "cancel_order":
            return AIMessage(
                content=(
                    f"Order {data.get('order_id')} has been cancelled as approved.\n\n"
                    "Current status: Cancelled.\n"
                    "Next step: Any hold or charge will automatically reverse."
                )
            )

        if tool_name == "update_shipping_address":
            return AIMessage(
                content=(
                    f"The shipping address for order {data.get('order_id')} has been updated.\n\n"
                    f"Current status: Address updated ({data.get('status')}).\n"
                    "Next step: You will receive tracking details once your order dispatches."
                )
            )

        if tool_name == "read_policy_resource":
            return AIMessage(
                content=(
                    f"Here is our official policy:\n\n{data.get('content', '')}\n\n"
                    "Current status: Policy shared.\n"
                    "Next step: Let me know which order you would like help with."
                )
            )

        return AIMessage(
            content=(
                f"Completed {tool_name}: {json.dumps(data)}.\n\n"
                "Current status: Completed.\n"
                "Next step: Let me know if there is anything else I can assist you with."
            )
        )

    def _tool_reply(self, name: str, args: dict[str, Any]) -> ChatResult:
        msg = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": f"call_{uuid.uuid4().hex[:10]}",
                    "name": name,
                    "args": args,
                }
            ],
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def _text_reply(self, text: str) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
