"""Classify each incoming customer message with structured output before the agent runs."""

from typing import Literal

import anthropic
from pydantic import BaseModel, Field

from app.config import get_settings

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


async def triage(client: anthropic.AsyncAnthropic, message: str) -> Triage:
    s = get_settings()
    response = await client.beta.messages.parse(
        model=s.llm_model,
        max_tokens=2000,
        system=TRIAGE_PROMPT,
        messages=[{"role": "user", "content": message}],
        output_format=Triage,
        output_config={"effort": "low"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if response.stop_reason == "refusal" or response.parsed_output is None:
        return Triage(
            intent="other",
            priority="high",
            sentiment="neutral",
            needs_human=True,
            summary="Message could not be classified automatically.",
        )
    return response.parsed_output
