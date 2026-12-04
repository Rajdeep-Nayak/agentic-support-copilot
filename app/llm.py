"""Grounded answer generation for the /ask endpoint."""

from app.config import get_settings
from app.providers import AssistantTurn, Provider, get_provider
from app.retrieval import Hit

SYSTEM_PROMPT = """You are the customer support assistant for NovaMart, an Indian online store.
Answer only from the policy excerpts provided in the user's message. Each excerpt has an id like
[refunds#2]. Cite the ids you relied on in square brackets right after the sentence they support.
If the excerpts do not contain the answer, say you don't know and offer to connect the customer
with a human agent. Never invent policies, amounts, or timelines.
Keep answers short and friendly."""

REFUSAL_REPLY = "Sorry, I can't help with that here. Let me connect you with a human agent."


def build_user_message(question: str, hits: list[Hit]) -> str:
    excerpts = "\n\n".join(f"[{h.citation}] {h.content}" for h in hits)
    return f"<policy_excerpts>\n{excerpts}\n</policy_excerpts>\n\nCustomer question: {question}"


async def answer(question: str, hits: list[Hit], provider: Provider | None = None) -> AssistantTurn:
    provider = provider or get_provider()
    turn = await provider.complete(
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_user_message(question, hits)}],
        effort=get_settings().llm_effort,
        max_tokens=4000,
    )
    if turn.stop_reason == "refusal":
        turn.content = [{"type": "text", "text": REFUSAL_REPLY}]
    return turn
