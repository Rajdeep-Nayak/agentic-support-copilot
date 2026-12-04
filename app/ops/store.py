"""Orders, customers and refunds: the system of record the agent's tools act on.

Every write enforces its business rules here, in the database layer, so a confused or
prompt-injected model can't bypass them by calling a tool with odd arguments."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import psycopg
from psycopg.rows import dict_row

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    id         TEXT PRIMARY KEY,
    name       TEXT NOT NULL,
    email      TEXT NOT NULL,
    is_plus    BOOLEAN NOT NULL DEFAULT FALSE
);
CREATE TABLE IF NOT EXISTS orders (
    id             TEXT PRIMARY KEY,
    customer_id    TEXT NOT NULL REFERENCES customers(id),
    item           TEXT NOT NULL,
    category       TEXT NOT NULL,
    amount_inr     NUMERIC(10, 2) NOT NULL CHECK (amount_inr > 0),
    payment_method TEXT NOT NULL,
    status         TEXT NOT NULL CHECK (status IN
                     ('placed', 'shipped', 'delivered', 'cancelled', 'returned')),
    placed_at      TIMESTAMPTZ NOT NULL,
    promised_by    DATE NOT NULL,
    delivered_at   TIMESTAMPTZ
);
CREATE TABLE IF NOT EXISTS refunds (
    id          BIGSERIAL PRIMARY KEY,
    order_id    TEXT NOT NULL REFERENCES orders(id),
    amount_inr  NUMERIC(10, 2) NOT NULL CHECK (amount_inr > 0),
    reason      TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""


class OpsError(Exception):
    """A business-rule violation. The message is safe to show to the model and customer."""


def init_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA)


def _order_row(conn: psycopg.Connection, order_id: str, customer_id: str) -> dict:
    with conn.cursor(row_factory=dict_row) as cur:
        row = cur.execute(
            "SELECT * FROM orders WHERE id = %s AND customer_id = %s FOR UPDATE",
            (order_id, customer_id),
        ).fetchone()
    if row is None:  # same answer for "missing" and "someone else's" so ids can't be probed
        raise OpsError(f"No order {order_id} found on this customer's account.")
    return row


def _refunded_total(conn: psycopg.Connection, order_id: str) -> Decimal:
    (total,) = conn.execute(
        "SELECT COALESCE(SUM(amount_inr), 0) FROM refunds WHERE order_id = %s", (order_id,)
    ).fetchone()
    return Decimal(total)


def _public(order: dict, refunded: Decimal) -> dict:
    return {
        "order_id": order["id"],
        "item": order["item"],
        "category": order["category"],
        "amount_inr": float(order["amount_inr"]),
        "payment_method": order["payment_method"],
        "status": order["status"],
        "placed_at": order["placed_at"].date().isoformat(),
        "promised_by": order["promised_by"].isoformat(),
        "delivered_at": order["delivered_at"].date().isoformat() if order["delivered_at"] else None,
        "refunded_inr": float(refunded),
    }


def get_order(conn: psycopg.Connection, customer_id: str, order_id: str) -> dict:
    order = _order_row(conn, order_id, customer_id)
    return _public(order, _refunded_total(conn, order_id))


def list_orders(conn: psycopg.Connection, customer_id: str, limit: int = 10) -> list[dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        rows = cur.execute(
            "SELECT * FROM orders WHERE customer_id = %s ORDER BY placed_at DESC LIMIT %s",
            (customer_id, limit),
        ).fetchall()
    return [_public(r, _refunded_total(conn, r["id"])) for r in rows]


def cancel_order(conn: psycopg.Connection, customer_id: str, order_id: str, reason: str) -> dict:
    order = _order_row(conn, order_id, customer_id)
    if order["status"] not in ("placed", "shipped"):
        raise OpsError(f"Order {order_id} is {order['status']} and can no longer be cancelled.")
    conn.execute("UPDATE orders SET status = 'cancelled' WHERE id = %s", (order_id,))
    refund = None
    if order["payment_method"] != "COD":  # prepaid orders are refunded in full on cancellation
        amount = Decimal(order["amount_inr"])
        refund = _insert_refund(conn, order_id, amount, f"Cancelled: {reason}")
    return {"order_id": order_id, "status": "cancelled", "refund": refund}


def issue_refund(
    conn: psycopg.Connection, customer_id: str, order_id: str, amount_inr: float, reason: str
) -> dict:
    order = _order_row(conn, order_id, customer_id)
    amount = Decimal(str(amount_inr)).quantize(Decimal("0.01"))
    if amount <= 0:
        raise OpsError("Refund amount must be positive.")
    if order["status"] not in ("delivered", "returned", "cancelled"):
        raise OpsError(f"Order {order_id} is {order['status']}; refunds start after delivery.")
    remaining = Decimal(order["amount_inr"]) - _refunded_total(conn, order_id)
    if amount > remaining:
        raise OpsError(
            f"Refund of ₹{amount} exceeds the ₹{remaining} still refundable on {order_id}."
        )
    return _insert_refund(conn, order_id, amount, reason)


def _insert_refund(conn: psycopg.Connection, order_id: str, amount: Decimal, reason: str) -> dict:
    (refund_id,) = conn.execute(
        "INSERT INTO refunds (order_id, amount_inr, reason) VALUES (%s, %s, %s) RETURNING id",
        (order_id, amount, reason),
    ).fetchone()
    return {"refund_id": refund_id, "order_id": order_id, "amount_inr": float(amount)}


def seed(conn: psycopg.Connection, today: datetime | None = None) -> None:
    """Load a small, realistic demo dataset. Safe to run repeatedly."""
    now = today or datetime.now(UTC)

    def ago(days: int) -> datetime:
        return now - timedelta(days=days)

    customers = [
        ("C001", "Aarav Sharma", "aarav@example.com", True),
        ("C002", "Priya Iyer", "priya@example.com", False),
        ("C003", "Rohan Das", "rohan@example.com", False),
    ]
    # id, customer, item, category, amount, payment, status, placed, promised, delivered
    orders = [
        (
            "NM1001",
            "C001",
            "boAt Airdopes 141",
            "electronics",
            1299,
            "UPI",
            "delivered",
            ago(6),
            ago(3).date(),
            ago(3),
        ),
        (
            "NM1002",
            "C001",
            "Cotton kurta set",
            "fashion",
            1899,
            "card",
            "shipped",
            ago(2),
            (now + timedelta(days=2)).date(),
            None,
        ),
        (
            "NM1003",
            "C001",
            "Mixer grinder 750W",
            "appliances",
            6499,
            "card",
            "delivered",
            ago(20),
            ago(15).date(),
            ago(15),
        ),
        (
            "NM2001",
            "C002",
            "Running shoes",
            "footwear",
            3499,
            "COD",
            "placed",
            ago(1),
            (now + timedelta(days=4)).date(),
            None,
        ),
        (
            "NM2002",
            "C002",
            'Samsung 55" 4K TV',
            "electronics",
            42999,
            "card",
            "delivered",
            ago(9),
            ago(5).date(),
            ago(5),
        ),
        (
            "NM3001",
            "C003",
            "Basmati rice 5kg",
            "grocery",
            649,
            "UPI",
            "shipped",
            ago(9),
            ago(4).date(),
            None,
        ),
    ]
    conn.execute("TRUNCATE refunds, orders, customers RESTART IDENTITY")
    with conn.cursor() as cur:
        cur.executemany("INSERT INTO customers VALUES (%s, %s, %s, %s)", customers)
        cur.executemany(
            "INSERT INTO orders VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)", orders
        )
