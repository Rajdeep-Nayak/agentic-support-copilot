"""Runs against a real Postgres when DATABASE_URL points at one (CI service, docker compose)."""

import pytest

from tests.conftest import requires_db

pytestmark = requires_db


@pytest.mark.parametrize(
    "question, expected_doc",
    [
        ("How long does a UPI refund take?", "refunds"),
        ("Can I return opened lipstick?", "returns"),
        ("What is the delivery fee for a 300 rupee order?", "shipping"),
        ("Money was deducted but my order failed", "payments"),
        ("Someone placed an order from my account", "account-security"),
    ],
)
def test_hybrid_search_finds_the_right_policy(question, expected_doc):
    from app import db, ingest, retrieval

    ingest.ingest()
    with db.connect() as conn:
        hits = retrieval.search(conn, question, top_k=3)
    assert expected_doc in [h.doc_id for h in hits]
