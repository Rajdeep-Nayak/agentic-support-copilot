"""Demo sessions, tokens and scoping through the HTTP API."""

import pytest
from fastapi.testclient import TestClient

from app import auth, main
from app.auth import Principal
from app.config import get_settings
from tests.conftest import requires_db


@pytest.fixture
def settings(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "demo_mode", True)
    monkeypatch.setattr(s, "header_auth", False)
    monkeypatch.setattr(s, "rate_sessions_per_hour", 0)
    return s


def bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def test_supervisor_scope():
    demo = Principal("supervisor", "demo", "abc")
    assert demo.can_see("abc:C001") and not demo.can_see("xyz:C001")
    assert not demo.can_see("C001") and not demo.can_see(None)
    assert Principal("supervisor", "operator").can_see("anything")
    assert Principal("customer", "abc:C001").can_see("abc:C001")


def test_tokens_round_trip_and_reject_tampering():
    token = auth.issue(Principal("customer", "abc:C001"))
    assert auth.verify(token) == Principal("customer", "abc:C001")
    with pytest.raises(auth.InvalidToken):
        auth.verify(token[:-2] + ("A" if token[-1] != "A" else "B") + token[-1])
    with pytest.raises(auth.InvalidToken):
        auth.verify(auth.issue(Principal("customer", "C001"), ttl_s=-10))


def test_header_auth_can_be_switched_off(settings):
    res = TestClient(main.app).get("/me/orders", headers={"X-Customer-Id": "C001"})
    assert res.status_code == 401


def test_customer_token_cannot_act_as_supervisor(settings):
    token = auth.issue(Principal("customer", "C001"))
    assert TestClient(main.app).get("/approvals", headers=bearer(token)).status_code == 403


def test_demo_sessions_are_disabled_by_default(monkeypatch):
    monkeypatch.setattr(get_settings(), "demo_mode", False)
    assert TestClient(main.app).post("/demo/session").status_code == 404


@requires_db
def test_each_visitor_gets_a_private_sandbox(settings):
    from app import db
    from app.ops import store

    with db.connect() as conn:
        store.init_schema(conn)
    client = TestClient(main.app)
    a, b = client.post("/demo/session").json(), client.post("/demo/session").json()
    assert a["sandbox"] != b["sandbox"]
    assert [c["id"] for c in a["customers"]] == ["C001", "C002", "C003"]

    a_c001 = bearer(a["customers"][0]["token"])
    orders = client.get("/me/orders", headers=a_c001).json()
    assert {o["order_id"] for o in orders} == {"NM1001", "NM1002", "NM1003"}

    a_c003 = bearer(a["customers"][2]["token"])
    # Visitor A refunds in their sandbox; visitor B's copy of the same order is untouched.
    with db.connect() as conn:
        store.issue_refund(conn, f"{a['sandbox']}:C003", "NM3002", 500, "test")
    b_orders = client.get("/me/orders", headers=bearer(b["customers"][2]["token"])).json()
    assert next(o for o in b_orders if o["order_id"] == "NM3002")["refunded_inr"] == 0
    a_orders = client.get("/me/orders", headers=a_c003).json()
    assert next(o for o in a_orders if o["order_id"] == "NM3002")["refunded_inr"] == 500


def test_rate_limit_returns_429_with_retry_after(monkeypatch, settings):
    monkeypatch.setattr(settings, "rate_sessions_per_hour", 1)
    monkeypatch.setattr(main, "limiter", main.RateLimiter())
    monkeypatch.setattr(main.store, "seed", lambda *a, **k: None)
    monkeypatch.setattr(main.store, "purge_sandboxes", lambda *a, **k: 0)
    monkeypatch.setattr(main.store, "list_customers", lambda *a, **k: [])

    class NoDb:
        def __enter__(self):
            return None

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(main.db, "connect", NoDb)
    client = TestClient(main.app)
    assert client.post("/demo/session").status_code == 200
    res = client.post("/demo/session")
    assert res.status_code == 429 and int(res.headers["Retry-After"]) > 0
