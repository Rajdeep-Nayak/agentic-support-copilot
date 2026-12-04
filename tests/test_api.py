from contextlib import contextmanager

from fastapi.testclient import TestClient

from app import main
from app.llm import build_user_message
from app.providers import AssistantTurn
from app.retrieval import Hit

HIT = Hit(1, "refunds", 2, "Refund timelines", "UPI: 2 to 3 business days.", 0.9)


def test_ask_returns_answer_with_sources(monkeypatch):
    @contextmanager
    def fake_connect():
        yield None

    monkeypatch.setattr(main.db, "connect", fake_connect)
    monkeypatch.setattr(main.retrieval, "search", lambda conn, q: [HIT])

    async def fake_answer(q, hits):
        return AssistantTurn(
            [{"type": "text", "text": "2 to 3 days [refunds#2]"}], "end_turn", "test-model", 100, 12
        )

    monkeypatch.setattr(main.llm, "answer", fake_answer)

    res = TestClient(main.app).post("/ask", json={"question": "How long do UPI refunds take?"})
    assert res.status_code == 200
    body = res.json()
    assert body["answer"].endswith("[refunds#2]")
    assert body["sources"][0]["id"] == "refunds#2"


def test_ask_rejects_empty_question():
    res = TestClient(main.app).post("/ask", json={"question": ""})
    assert res.status_code == 422


def test_prompt_contains_citation_ids():
    msg = build_user_message("refund time?", [HIT])
    assert "[refunds#2]" in msg and "Customer question: refund time?" in msg
