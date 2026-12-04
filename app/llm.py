"""Grounded answer generation with Claude."""

from dataclasses import dataclass
from functools import lru_cache

import anthropic

from app.config import get_settings
from app.retrieval import Hit

SYSTEM_PROMPT = """You are the customer support assistant for NovaMart, an Indian online store.
Answer only from the policy excerpts provided in the user's message. Each excerpt has an id like
[refunds#2]. Cite the ids you relied on in square brackets right after the sentence they support.
If the excerpts do not contain the answer, say you don't know and offer to connect the customer
with a human agent. Never invent policies, amounts, or timelines.
Keep answers short and friendly."""


@dataclass
class Answer:
    text: str
    stop_reason: str | None
    input_tokens: int
    output_tokens: int


@lru_cache
def _client() -> anthropic.Anthropic:
    return anthropic.Anthropic()


def build_user_message(question: str, hits: list[Hit]) -> str:
    excerpts = "\n\n".join(f"[{h.citation}] {h.content}" for h in hits)
    return f"<policy_excerpts>\n{excerpts}\n</policy_excerpts>\n\nCustomer question: {question}"


def answer(question: str, hits: list[Hit]) -> Answer:
    s = get_settings()
    response = _client().beta.messages.create(
        model=s.llm_model,
        max_tokens=4000,
        system=SYSTEM_PROMPT,
        output_config={"effort": s.llm_effort},
        messages=[{"role": "user", "content": build_user_message(question, hits)}],
        # If a safety classifier declines, the API retries on a suitable fallback model.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if response.stop_reason == "refusal":
        text = "Sorry, I can't help with that here. Let me connect you with a human agent."
    else:
        text = "".join(b.text for b in response.content if b.type == "text").strip()
    return Answer(
        text=text,
        stop_reason=response.stop_reason,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
    )
