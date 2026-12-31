"""Business rules for orders and refunds, against a real Postgres."""

import pytest

from app import db
from app.ops import store
from tests.conftest import requires_db

pytestmark = requires_db


@pytest.fixture
def conn():
    with db.connect() as c:
        store.init_schema(c)
        store.seed(c)
        c.commit()  # release the TRUNCATE lock so other connections (the MCP server) can read
        yield c


def test_customer_cannot_see_another_customers_order(conn):
    with pytest.raises(store.OpsError, match="No order NM2002"):
        store.get_order(conn, "C001", "NM2002")


def test_list_orders_is_scoped_to_customer(conn):
    ids = {o["order_id"] for o in store.list_orders(conn, "C001")}
    assert ids == {"NM1001", "NM1002", "NM1003"}


def test_refund_cannot_exceed_remaining_amount(conn):
    store.issue_refund(conn, "C003", "NM3002", 2000, "returned")
    with pytest.raises(store.OpsError, match="exceeds"):
        store.issue_refund(conn, "C003", "NM3002", 600, "again")
    assert store.get_order(conn, "C003", "NM3002")["refunded_inr"] == 2000


def test_refund_not_allowed_before_delivery(conn):
    with pytest.raises(store.OpsError, match="refunds start after delivery"):
        store.issue_refund(conn, "C001", "NM1002", 100, "changed mind")


def test_cancel_prepaid_order_refunds_in_full(conn):
    result = store.cancel_order(conn, "C001", "NM1002", "ordered by mistake")
    assert result["status"] == "cancelled"
    assert result["refund"]["amount_inr"] == 1899


def test_cancel_cod_order_has_no_refund(conn):
    assert store.cancel_order(conn, "C002", "NM2001", "no longer needed")["refund"] is None


def test_cancelled_cod_order_cannot_be_refunded(conn):
    store.cancel_order(conn, "C002", "NM2001", "no longer needed")
    with pytest.raises(store.OpsError, match="never paid"):
        store.issue_refund(conn, "C002", "NM2001", 100, "money back")


def test_replacement_only_and_return_window_are_enforced(conn):
    with pytest.raises(store.OpsError, match="replaced, not refunded"):
        store.issue_refund(conn, "C001", "NM1001", 100, "broken")
    conn.execute(
        "UPDATE orders SET category = 'home', delivered_at = now() - interval '30 days'"
        " WHERE customer_id = 'C001' AND id = 'NM1003'"
    )
    with pytest.raises(store.OpsError, match="window"):
        store.issue_refund(conn, "C001", "NM1003", 100, "late")


def test_replayed_tool_call_refunds_once(conn):
    first = store.issue_refund(conn, "C003", "NM3002", 500, "partial", "th:3:call_1")
    again = store.issue_refund(conn, "C003", "NM3002", 500, "partial", "th:3:call_1")
    assert again == first
    assert store.get_order(conn, "C003", "NM3002")["refunded_inr"] == 500


def test_delivered_order_cannot_be_cancelled(conn):
    with pytest.raises(store.OpsError, match="can no longer be cancelled"):
        store.cancel_order(conn, "C001", "NM1001", "too late")


def test_mcp_server_returns_business_rule_errors_as_text(conn):
    import asyncio

    from mcp.client.client import Client

    from mcp_server.novamart_ops import build_server

    async def call():
        async with Client(build_server()) as client:
            return await client.call_tool(
                "issue_refund",
                {"customer_id": "C001", "order_id": "NM1002", "amount_inr": 100, "reason": "x"},
            )

    result = asyncio.run(call())
    assert result.is_error
    assert "refunds start after delivery" in result.content[0].text
