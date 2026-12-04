"""Classify each incoming customer message with structured output before the agent runs."""

from typing import Literal

from pydantic import BaseModel, Field

from app.providers import Provider

TRIAGE_PROMPT = """Classify this NovaMart customer support message. needs_human is true only when
the customer explicitly asks for a human, threatens legal action, reports a safety issue or
suspected fraud on their account, or is in clear distress. Ordinary frustration is not enough."""


class Triage(BaseModel):
    intent: Literal[
        "order_status",
        "cancel_order",
        "refund",
        "return",
        "payment_issue",
        "account_security",
        "policy_question",
        "other",
    ]
    priority: Literal["low", "medium", "high", "urgent"]
    sentiment: Literal["positive", "neutral", "frustrated", "angry"]
    needs_human: bool
    summary: str = Field(description="One sentence summary of what the customer wants.")


async def triage(provider: Provider, message: str) -> Triage:
    result = await provider.structured(TRIAGE_PROMPT, message, Triage, effort="low")
    if result.parsed is None:  # refusal or unparseable: let a person look at it
        return Triage(
            intent="other",
            priority="high",
            sentiment="neutral",
            needs_human=True,
            summary="Message could not be classified automatically.",
        )
    return result.parsed
