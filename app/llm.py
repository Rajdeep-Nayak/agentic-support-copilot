"""Grounded answer generation for the /ask endpoint."""

from functools import lru_cache

from app.citations import normalise
from app.config import get_settings
from app.guardrails import check_output
from app.providers import AssistantTurn, Provider, get_provider
from app.retrieval import Hit
from app.telemetry import TracedProvider

SYSTEM_PROMPT = """You are the customer support assistant for NovaMart, an Indian online store.
Answer only from the policy excerpts in the user's message. Never invent policies, amounts, or
timelines. If the excerpts do not contain the answer, say you don't know and offer to connect the
customer with a human agent; that reply needs no citation.

Citations are required. Each excerpt starts with an id such as [refunds#2]. Every sentence that
states a policy fact (a rule, amount, time limit, fee, or eligibility condition) must end with the
id of the excerpt that supports it, copied exactly, in plain square brackets. Cite one id per
bracket: write [refunds#2][returns#1], not [refunds#2, returns#1]. Use no other citation style.

Shape of a good answer: "<first policy fact> [refunds#2]. <second fact> [returns#1][shipping#0]."

Keep answers short and friendly."""

REFUSAL_REPLY = "Sorry, I can't help with that here. Let me connect you with a human agent."


def build_user_message(question: str, hits: list[Hit]) -> str:
    excerpts = "\n\n".join(f"[{h.citation}] {h.content}" for h in hits)
    return f"<policy_excerpts>\n{excerpts}\n</policy_excerpts>\n\nCustomer question: {question}"


@lru_cache
def _default_provider() -> Provider:
    return TracedProvider(get_provider(), "answer")


async def answer(question: str, hits: list[Hit], provider: Provider | None = None) -> AssistantTurn:
    provider = provider or _default_provider()
    turn = await provider.complete(
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_user_message(question, hits)}],
        effort=get_settings().llm_effort,
        max_tokens=4000,
    )
    if turn.stop_reason == "refusal":
        turn.content = [{"type": "text", "text": REFUSAL_REPLY}]
    for block in turn.content:
        if block.get("type") == "text":
            block["text"] = check_output(normalise(block["text"])).text
    return turn
