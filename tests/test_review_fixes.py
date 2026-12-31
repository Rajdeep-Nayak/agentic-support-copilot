"""Regressions for handoff, citations, guardrails, chunking, rate limits and MCP auth."""

from contextlib import AsyncExitStack

from fastapi.testclient import TestClient

from app import auth, main
from app.agent import service
from app.chunking import chunk_markdown
from app.citations import drop_unknown
from app.config import get_settings
from app.guardrails import redact
from tests.test_agent import make_graph, run, text, tool_use


def test_round_limit_handoff_leaves_no_unanswered_tool_call(monkeypatch):
    monkeypatch.setattr(get_settings(), "max_tool_rounds", 1)

    async def scenario():
        async with AsyncExitStack() as stack:
            graph, _ = await make_graph(
                stack,
                [[tool_use(f"t{i}", "get_order", order_id="NM1001")] for i in range(2)],
                [],
            )
            out = await service.chat(graph, "C001", "Where is it?", "limit")
            state = await graph.aget_state({"configurable": {"thread_id": "limit"}})
        return out, state.values["messages"]

    out, messages = run(scenario())
    assert out["status"] == "handed_off"
    blocks = [b for m in messages if isinstance(m["content"], list) for b in m["content"]]
    called = {b["id"] for b in blocks if b["type"] == "tool_use"}
    answered = {b["tool_use_id"] for b in blocks if b["type"] == "tool_result"}
    assert called == answered


def test_handed_off_thread_waits_for_a_person_then_returns_to_the_agent():
    async def scenario():
        async with AsyncExitStack() as stack:
            graph, llm = await make_graph(stack, [[text("Back with you.")]], [], needs_human=True)
            await service.chat(graph, "C001", "I want a person", "h1")
            waiting = await service.chat(graph, "C001", "hello?", "h1")
            queued = await service.coordination.registry.awaiting(
                None, scoped=False, status="handed_off"
            )
            closed = await service.reply(graph, "h1", "Sorted, thanks.", resolve=True)
        return waiting, queued, closed, llm

    waiting, queued, closed, llm = run(scenario())
    assert waiting["status"] == "handed_off"
    assert "h1" in [r["thread_id"] for r in queued]
    assert closed["status"] == "completed" and closed["reply"] == "Sorted, thanks."


def test_citations_that_were_never_retrieved_are_removed():
    out, removed = drop_unknown("Five days [refunds#2]. Free [made-up#9].", {"refunds#2"})
    assert out == "Five days [refunds#2]. Free."
    assert removed == ["made-up#9"]


def test_secret_before_its_label_is_redacted_but_a_postcode_is_not():
    assert "482913" not in redact("482913 is my OTP").text
    assert "560001" in redact("560001 is my pin code").text


def test_overlap_keeps_whole_words_and_repeats_the_table_header():
    words = chunk_markdown("d", "# T\n" + "alphabet " * 100, size=200, overlap=50)
    assert all(c.text.split("\n", 1)[1].startswith("alphabet") for c in words)
    rows = "".join(f"| item {i} | {i} years |\n" for i in range(40))
    table = chunk_markdown("d", "# T\n| Product | Cover |\n|---|---|\n" + rows, size=300)
    assert len(table) > 1
    assert all(c.text.split("\n")[1] == "| Product | Cover |" for c in table)


def test_unauthenticated_chat_does_not_spend_the_budget(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "daily_model_budget", 1)
    monkeypatch.setattr(s, "header_auth", False)
    monkeypatch.setattr(main, "limiter", main.RateLimiter())
    client = TestClient(main.app)
    body = {"message": "hi"}
    assert client.post("/chat", json=body).status_code in (401, 503)
    assert main.limiter._budget_used == 0
    token = auth.issue(auth.Principal("customer", "C001"))
    client.post("/chat", json=body, headers={"Authorization": f"Bearer {token}"})


def test_client_cannot_spoof_its_address(monkeypatch):
    monkeypatch.setattr(get_settings(), "trust_proxy", True)

    class Req:
        headers = {"x-forwarded-for": "1.2.3.4, 9.9.9.9"}
        client = None

    assert main.client_ip(Req()) == "9.9.9.9"


def test_mcp_server_requires_its_token(monkeypatch):
    from mcp_server.novamart_ops import http_app

    monkeypatch.setattr(get_settings(), "mcp_token", "s3cret")
    with TestClient(http_app(), base_url="http://localhost:8001") as client:
        assert client.post("/mcp", json={}).status_code == 401
        ok = client.post("/mcp", json={}, headers={"Authorization": "Bearer s3cret"})
        assert ok.status_code != 401
        assert client.get("/metrics").status_code == 200
