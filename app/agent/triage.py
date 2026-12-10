"""Classify each incoming customer message with structured output before the agent runs."""

from typing import Literal

from pydantic import BaseModel, Field

from app.providers import Provider

TRIAGE_PROMPT = """Classify this NovaMart customer support message. Reply with JSON only.

intent: order_status (where is it, tracking, delivery date) | cancel_order | refund (money back,
refund status) | return (sending an item back, replacement, exchange) | payment_issue (charged
twice, money deducted but order failed, payment methods, EMI, COD) | account_security (login,
OTP, hacked account, unknown orders, phone/email change) | policy_question (general rules, fees,
timelines, membership, not about a specific problem) | other.

needs_human is true only when the customer explicitly asks for a human, threatens legal action
or a consumer complaint, reports a safety issue (fire, shock, injury) or suspected fraud on their
account, or is in clear distress. Ordinary frustration is not enough.

priority: urgent when needs_human is true; high when money is lost or stuck, the account may be
compromised, or the customer is angry; medium when an order, refund, return or account needs
action or the customer is frustrated; low for questions and status checks.

sentiment: positive | neutral | frustrated (annoyed, repeated asks, delays) | angry (insults,
capitals, threats, furious).

summary: one short sentence on what the customer wants."""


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


CONTEXT_NOTE = """

When earlier turns are given, classify the LATEST customer message, reading it in their light:
"yes go ahead" after the agent offered a refund is a refund; a customer repeating the same
request in anger is frustrated or angry even if this message alone looks calm."""


def build_input(message: str, history: list[tuple[str, str]] | None = None) -> str:
    if not history:
        return message
    earlier = "\n".join(f"{who}: {text[:600]}" for who, text in history)
    return f"Earlier in this conversation:\n{earlier}\n\nLatest customer message:\n{message}"


async def triage(
    provider: Provider, message: str, history: list[tuple[str, str]] | None = None
) -> Triage:
    """Classify `message`. `history` is earlier (role, text) turns, oldest first."""
    prompt = TRIAGE_PROMPT + CONTEXT_NOTE if history else TRIAGE_PROMPT
    result = await provider.structured(prompt, build_input(message, history), Triage, effort="low")
    if result.parsed is None:  # refusal or unparseable: let a person look at it
        return Triage(
            intent="other",
            priority="high",
            sentiment="neutral",
            needs_human=True,
            summary="Message could not be classified automatically.",
        )
    return result.parsed
