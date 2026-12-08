"""Format translation for OpenAI-compatible providers (Gemini, Groq, Ollama)."""

import asyncio
import json
from types import SimpleNamespace

from pydantic import BaseModel

from app.providers import OpenAICompatProvider, from_openai_choice, to_openai_messages


def test_messages_translate_tool_round_trip():
    messages = [
        {"role": "user", "content": "Where is NM1001?"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "", "signature": "x"},
                {"type": "text", "text": "Checking."},
                {
                    "type": "tool_use",
                    "id": "t1",
                    "name": "get_order",
                    "input": {"order_id": "NM1001"},
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": '{"status": "delivered"}'},
                {"type": "tool_result", "tool_use_id": "t2", "content": "nope", "is_error": True},
            ],
        },
    ]
    out = to_openai_messages("sys", messages)
    assert out[0] == {"role": "system", "content": "sys"}
    assert out[2]["content"] == "Checking."  # thinking blocks dropped
    assert out[2]["tool_calls"][0]["function"] == {
        "name": "get_order",
        "arguments": json.dumps({"order_id": "NM1001"}),
    }
    assert out[3] == {"role": "tool", "tool_call_id": "t1", "content": '{"status": "delivered"}'}
    assert out[4]["content"].startswith("ERROR:")


def _choice(content=None, calls=None, finish="stop"):
    tool_calls = [
        SimpleNamespace(id=i, function=SimpleNamespace(name=n, arguments=a))
        for i, n, a in (calls or [])
    ]
    return SimpleNamespace(
        message=SimpleNamespace(content=content, tool_calls=tool_calls), finish_reason=finish
    )


def test_tool_calls_come_back_as_tool_use_blocks():
    blocks, stop = from_openai_choice(
        _choice(None, [("c1", "get_order", '{"order_id": "A"}')], "tool_calls")
    )
    assert stop == "tool_use"
    assert blocks == [
        {"type": "tool_use", "id": "c1", "name": "get_order", "input": {"order_id": "A"}}
    ]


def test_bad_tool_json_is_kept_not_crashed():
    blocks, _ = from_openai_choice(_choice(None, [("c1", "get_order", "{oops")], "tool_calls"))
    assert blocks[0]["input"] == {"_unparseable_arguments": "{oops"}


def test_finish_reasons_map():
    assert from_openai_choice(_choice("hi", None, "length"))[1] == "max_tokens"
    assert from_openai_choice(_choice("hi", None, "content_filter"))[1] == "refusal"
    assert from_openai_choice(_choice("hi"))[1] == "end_turn"


class Out(BaseModel):
    ok: bool


class FakeOpenAI:
    def __init__(self, content):
        async def create(**kwargs):
            self.kwargs = kwargs
            return SimpleNamespace(
                choices=[_choice(content)],
                model="gemini-test",
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2),
            )

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))


def test_structured_output_parses_and_strips_fences():
    fake = FakeOpenAI('```json\n{"ok": true}\n```')
    provider = OpenAICompatProvider("gemini-test", "http://x", "k", client=fake)
    result = asyncio.run(provider.structured("s", "u", Out))
    assert result.parsed == Out(ok=True)
    assert result.turn.input_tokens == 10
    schema = fake.kwargs["response_format"]["json_schema"]["schema"]
    assert "title" not in schema and "additionalProperties" not in schema


def test_structured_output_invalid_json_gives_none():
    provider = OpenAICompatProvider("m", "http://x", "k", client=FakeOpenAI("not json"))
    assert asyncio.run(provider.structured("s", "u", Out)).parsed is None


def _rate_limit(body, headers=None):
    import httpx
    import openai

    req = httpx.Request("POST", "https://x/v1/chat/completions")
    resp = httpx.Response(429, request=req, headers=headers or {})
    return openai.RateLimitError("Error code: 429", response=resp, body=body)


def test_daily_quota_is_told_apart_from_per_minute_limits():
    from app.providers import is_daily_quota, retry_after_s

    gemini = [{"error": {"details": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel"}]}}]
    groq = {"error": {"message": "Rate limit reached on tokens per day (TPD): Limit 200000"}}
    per_minute = {"error": {"message": "Rate limit reached on tokens per minute (TPM)"}}
    assert is_daily_quota(_rate_limit(gemini))
    assert is_daily_quota(_rate_limit(groq))
    assert not is_daily_quota(_rate_limit(per_minute))
    assert retry_after_s(_rate_limit(per_minute, {"retry-after": "7"}), 0) == 7.0
    assert retry_after_s(_rate_limit(per_minute, {"retry-after": "9999"}), 0) == 65.0


def test_daily_quota_fails_fast_without_retrying():
    import pytest

    from app.providers import QuotaExhausted

    calls = []

    async def create(**kw):
        calls.append(kw)
        raise _rate_limit({"error": {"message": "requests per day (RPD) exceeded"}})

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    provider = OpenAICompatProvider("m", "https://x/v1", "k", 0, client=client)
    with pytest.raises(QuotaExhausted):
        asyncio.run(provider.complete("sys", [{"role": "user", "content": "hi"}]))
    assert len(calls) == 1


def test_presets_pick_groq_over_gemini_with_separate_judge(monkeypatch):
    from app.config import get_settings
    from app.providers import GROQ_BASE_URL, make_provider

    for k in ("ANTHROPIC_API_KEY", "LLM_API_KEY", "COMPAT_MODEL", "COMPAT_BASE_URL", "JUDGE_MODEL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "auto")
    monkeypatch.setenv("GEMINI_API_KEY", "g")
    monkeypatch.setenv("GROQ_API_KEY", "q")
    get_settings.cache_clear()
    try:
        main, judge = make_provider("main"), make_provider("judge")
        assert main.model == "openai/gpt-oss-120b" and judge.model == "openai/gpt-oss-20b"
        assert str(main._client.base_url).rstrip("/") == GROQ_BASE_URL
    finally:
        get_settings.cache_clear()


def test_groq_json_validate_failure_is_retried():
    import httpx
    import openai

    calls = []
    ok = SimpleNamespace(
        model="m",
        usage=None,
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content="hi", tool_calls=None),
            )
        ],
    )

    async def create(**kw):
        calls.append(kw)
        if len(calls) == 1:
            req = httpx.Request("POST", "https://x/v1/chat/completions")
            body = {"code": "json_validate_failed", "message": "Failed to validate JSON"}
            raise openai.BadRequestError(
                "Error code: 400", response=httpx.Response(400, request=req), body=body
            )
        return ok

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    provider = OpenAICompatProvider("m", "https://x/v1", "k", 0, client=client)
    turn = asyncio.run(provider.complete("sys", [{"role": "user", "content": "hi"}]))
    assert turn.text == "hi" and len(calls) == 2


def test_router_falls_back_to_main_and_targets_vllm_when_set(monkeypatch):
    from app.config import get_settings
    from app.providers import make_provider

    for k in ("ANTHROPIC_API_KEY", "LLM_API_KEY", "GEMINI_API_KEY", "ROUTER_BASE_URL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "auto")
    monkeypatch.setenv("GROQ_API_KEY", "q")
    get_settings.cache_clear()
    try:
        assert make_provider("router").model == make_provider("main").model
        monkeypatch.setenv("ROUTER_BASE_URL", "http://localhost:8002/v1")
        get_settings.cache_clear()
        router = make_provider("router")
        assert router.model == "novamart-router"
        assert str(router._client.base_url).rstrip("/") == "http://localhost:8002/v1"
        assert router.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}
    finally:
        get_settings.cache_clear()


def test_extra_body_is_sent_to_the_server():
    calls = []
    ok = SimpleNamespace(
        model="m",
        usage=None,
        choices=[
            SimpleNamespace(
                finish_reason="stop", message=SimpleNamespace(content="{}", tool_calls=None)
            )
        ],
    )

    async def create(**kw):
        calls.append(kw)
        return ok

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    p = OpenAICompatProvider("m", "u", "k", 0, client=client, extra_body={"a": 1})
    asyncio.run(p.complete("s", [{"role": "user", "content": "hi"}]))
    assert calls[0]["extra_body"] == {"a": 1}
