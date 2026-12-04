"""Wraps a model provider so every call's tokens, served model and latency are recorded.

The eval hands the wrapped provider to the app's real entry points (the agent graph and
app.llm.answer), so evals exercise exactly what production runs."""

from dataclasses import dataclass, field

from app.providers import AssistantTurn, Provider

# $ per million tokens (input, output). Free-tier models cost nothing but have rate limits.
PRICES = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}
FREE_PREFIXES = ("gemini-",)


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    if model.startswith(FREE_PREFIXES):
        return 0.0
    price = PRICES.get(model)
    if price is None:
        return None
    return (input_tokens * price[0] + output_tokens * price[1]) / 1e6


@dataclass
class Recorder:
    calls: list[AssistantTurn] = field(default_factory=list)

    def take(self) -> list[AssistantTurn]:
        calls, self.calls = self.calls, []
        return calls


class RecordingProvider:
    def __init__(self, inner: Provider, rec: Recorder):
        self._inner, self._rec = inner, rec
        self.name, self.model = inner.name, inner.model

    async def complete(self, *args, **kwargs):
        turn = await self._inner.complete(*args, **kwargs)
        self._rec.calls.append(turn)
        return turn

    async def structured(self, *args, **kwargs):
        result = await self._inner.structured(*args, **kwargs)
        self._rec.calls.append(result.turn)
        return result

    async def aclose(self) -> None:
        close = getattr(self._inner, "aclose", None)
        if close:
            await close()
