"""Node 2: classify_intent — structured intent classification."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from src.agent.state import AgentState, IntentType


class IntentClassification(BaseModel):
    """Structured intent classification output."""

    intent: IntentType


def classify_intent_deterministic(text: str) -> IntentType:
    """Deterministic intent classifier covering ShopEase support categories."""
    lowered = text.lower()
    if any(k in lowered for k in ("refund", "money back", "damaged", "defective", "overcharged")):
        return "refund"
    if any(k in lowered for k in ("cancel", "cancellation")):
        return "cancel"
    if any(k in lowered for k in ("address", "shipping address", "deliver to", "wrong address")):
        return "address_change"
    if any(k in lowered for k in ("order", "tracking", "package", "shipped", "where is my")):
        return "order_status"
    if any(k in lowered for k in ("ticket", "case", "tkt-")):
        return "ticket_status"
    if any(k in lowered for k in ("policy", "return window", "faq", "how long", "shipping cost")):
        return "general_faq"
    return "other"


async def classify_intent_node(state: AgentState) -> dict[str, Any]:
    """Classify the latest customer utterance into one of the 7 supported intents."""
    latest_text = ""
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            latest_text = str(msg.content)
            break

    intent = classify_intent_deterministic(latest_text)
    return {"intent": intent}
