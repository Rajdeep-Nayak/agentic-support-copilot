"""Model providers behind one small interface.

The app keeps conversation state in the Anthropic Messages format (content blocks: text,
tool_use, tool_result). Each provider takes that format in and returns an `AssistantTurn` in
the same format, so the agent graph, triage, /ask and the eval judge never see provider details.

- `anthropic`: Claude through the official SDK. The default whenever ANTHROPIC_API_KEY is set.
- `openai_compat`: any OpenAI-compatible Chat Completions API. Gemini's free tier is the
  preset; Groq, OpenRouter and a local Ollama work the same way with LLM_BASE_URL and LLM_MODEL.
"""

import asyncio
import json
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from app.config import get_settings

M = TypeVar("M", bound=BaseModel)


@dataclass
class AssistantTurn:
    content: list[dict]  # Anthropic-format blocks
    stop_reason: str  # end_turn | tool_use | max_tokens | refusal
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    latency_s: float = 0.0

    @property
    def text(self) -> str:
        return "".join(b.get("text", "") for b in self.content if b.get("type") == "text").strip()


@dataclass
class Structured:
    parsed: BaseModel | None
    turn: AssistantTurn


class Provider(Protocol):
    name: str
    model: str

    async def complete(
        self,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        effort: str = "medium",
        max_tokens: int = 16000,
    ) -> AssistantTurn: ...

    async def structured(
        self,
        system: str,
        user: str,
        schema: type[M],
        effort: str = "low",
        max_tokens: int = 4000,
    ) -> Structured: ...


# --- Anthropic ---------------------------------------------------------------------------------


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, model: str, client: Any = None):
        import anthropic

        self.model = model
        self._client = client or anthropic.AsyncAnthropic(max_retries=4)
        # If a safety classifier declines, the API retries on a suitable fallback model.
        self._fallback = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}

    @staticmethod
    def _turn(response: Any, latency: float) -> AssistantTurn:
        usage = response.usage
        return AssistantTurn(
            # Thinking blocks must be sent back unchanged on the next request: keep them all.
            content=[b.model_dump(mode="json", exclude_none=True) for b in response.content],
            stop_reason=response.stop_reason or "end_turn",
            model=getattr(response, "model", ""),
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
            latency_s=latency,
        )

    async def complete(self, system, messages, tools=None, effort="medium", max_tokens=16000):
        start = time.perf_counter()
        response = await self._client.beta.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=messages,
            output_config={"effort": effort},
            **({"tools": tools} if tools else {}),
            **self._fallback,
        )
        return self._turn(response, time.perf_counter() - start)

    async def aclose(self) -> None:
        await self._client.close()

    async def structured(self, system, user, schema, effort="low", max_tokens=4000):
        start = time.perf_counter()
        response = await self._client.beta.messages.parse(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_format=schema,
            output_config={"effort": effort},
            **self._fallback,
        )
        turn = self._turn(response, time.perf_counter() - start)
        ok = response.stop_reason != "refusal"
        return Structured(response.parsed_output if ok else None, turn)


# --- OpenAI-compatible (Gemini free tier, Groq, OpenRouter, Ollama) -----------------------------

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_DEFAULT_MODEL = "gemini-3.8-flash"

_FINISH = {"tool_calls": "tool_use", "length": "max_tokens", "content_filter": "refusal"}


def _schema_for_openai(schema: dict) -> dict:
    """Gemini's compatibility layer rejects some JSON Schema keywords: drop them."""
    out = {k: v for k, v in schema.items() if k not in ("additionalProperties", "title")}
    if "properties" in out:
        out["properties"] = {k: _schema_for_openai(v) for k, v in out["properties"].items()}
    if "items" in out and isinstance(out["items"], dict):
        out["items"] = _schema_for_openai(out["items"])
    return out


def to_openai_messages(system: str, messages: list[dict]) -> list[dict]:
    out: list[dict] = [{"role": "system", "content": system}]
    for m in messages:
        content = m["content"]
        if isinstance(content, str):
            out.append({"role": m["role"], "content": content})
            continue
        if m["role"] == "assistant":
            text = "".join(b.get("text", "") for b in content if b["type"] == "text")
            calls = [
                {
                    "id": b["id"],
                    "type": "function",
                    "function": {"name": b["name"], "arguments": json.dumps(b["input"])},
                }
                for b in content
                if b["type"] == "tool_use"
            ]
            msg: dict = {"role": "assistant", "content": text or None}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        else:
            for b in content:
                if b["type"] == "tool_result":
                    body = b.get("content", "")
                    if b.get("is_error"):
                        body = f"ERROR: {body}"
                    out.append(
                        {
                            "role": "tool",
                            "tool_call_id": b["tool_use_id"],
                            "content": body if isinstance(body, str) else json.dumps(body),
                        }
                    )
                elif b["type"] == "text":
                    out.append({"role": "user", "content": b["text"]})
    return out


def from_openai_choice(choice: Any) -> tuple[list[dict], str]:
    msg, blocks = choice.message, []
    if msg.content:
        blocks.append({"type": "text", "text": msg.content})
    for call in msg.tool_calls or []:
        try:
            args = json.loads(call.function.arguments or "{}")
        except json.JSONDecodeError:
            args = {"_unparseable_arguments": call.function.arguments}
        blocks.append(
            {"type": "tool_use", "id": call.id, "name": call.function.name, "input": args}
        )
    stop = _FINISH.get(choice.finish_reason or "", "end_turn")
    if any(b["type"] == "tool_use" for b in blocks):
        stop = "tool_use"
    return blocks, stop


class _Throttle:
    """Spaces requests out so free tiers' requests-per-minute limits aren't hit."""

    def __init__(self, min_interval_s: float):
        self._interval, self._next, self._lock = min_interval_s, 0.0, asyncio.Lock()

    async def wait(self) -> None:
        if self._interval <= 0:
            return
        async with self._lock:
            now = time.monotonic()
            if now < self._next:
                await asyncio.sleep(self._next - now)
            self._next = max(now, self._next) + self._interval


class OpenAICompatProvider:
    name = "openai_compat"

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str,
        min_interval_s: float = 0.0,
        client: Any = None,
    ):
        import openai

        self.model = model
        self._client = client or openai.AsyncOpenAI(
            base_url=base_url, api_key=api_key, max_retries=6
        )
        self._throttle = _Throttle(min_interval_s)

    async def aclose(self) -> None:
        await self._client.close()

    async def _create(self, **kwargs) -> tuple[Any, float]:
        await self._throttle.wait()
        start = time.perf_counter()
        response = await self._client.chat.completions.create(model=self.model, **kwargs)
        return response, time.perf_counter() - start

    @staticmethod
    def _turn(response: Any, blocks: list[dict], stop: str, latency: float) -> AssistantTurn:
        usage = response.usage
        return AssistantTurn(
            content=blocks,
            stop_reason=stop,
            model=response.model or "",
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_s=latency,
        )

    async def complete(self, system, messages, tools=None, effort="medium", max_tokens=16000):
        kwargs: dict = {"messages": to_openai_messages(system, messages), "max_tokens": max_tokens}
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": _schema_for_openai(t["input_schema"]),
                    },
                }
                for t in tools
            ]
        response, latency = await self._create(**kwargs)
        blocks, stop = from_openai_choice(response.choices[0])
        return self._turn(response, blocks, stop, latency)

    async def structured(self, system, user, schema, effort="low", max_tokens=4000):
        response, latency = await self._create(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=max_tokens,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "schema": _schema_for_openai(schema.model_json_schema()),
                },
            },
        )
        blocks, stop = from_openai_choice(response.choices[0])
        turn = self._turn(response, blocks, stop, latency)
        try:
            parsed = schema.model_validate_json(_strip_fences(turn.text))
        except ValidationError:
            parsed = None
        return Structured(parsed, turn)


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text.strip()


# --- Selection ---------------------------------------------------------------------------------


def resolve_provider_name() -> str:
    choice = get_settings().llm_provider
    if choice != "auto":
        return choice
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.environ.get("LLM_API_KEY") or os.environ.get("GEMINI_API_KEY"):
        return "openai_compat"
    return "anthropic"  # fails with a clear auth error on first use


def make_provider(role: str = "main") -> Provider:
    """role is 'main' (agent, triage, /ask) or 'judge' (evals)."""
    s = get_settings()
    name = resolve_provider_name()
    if name == "anthropic":
        model = (s.judge_model or "claude-haiku-5-5") if role == "judge" else s.llm_model
        return AnthropicProvider(model)
    if name == "openai_compat":
        api_key = os.environ.get("LLM_API_KEY") or os.environ.get("GEMINI_API_KEY", "")
        model = (s.judge_model or s.compat_model) if role == "judge" else s.compat_model
        return OpenAICompatProvider(model, s.compat_base_url, api_key, s.compat_min_interval_s)
    raise ValueError(f"unknown LLM_PROVIDER {name!r}")


@lru_cache
def get_provider() -> Provider:
    return make_provider("main")


__all__ = [
    "AnthropicProvider",
    "AssistantTurn",
    "GEMINI_BASE_URL",
    "GEMINI_DEFAULT_MODEL",
    "OpenAICompatProvider",
    "Provider",
    "Structured",
    "get_provider",
    "make_provider",
]
