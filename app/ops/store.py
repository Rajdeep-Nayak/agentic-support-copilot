"""Orders, customers and refunds: the system of record the agent's tools act on.

Every write enforces its business rules here, in the database layer, so a confused or
prompt-injected model can't bypass them by calling a tool with odd arguments."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import psycopg
from psycopg.rows import dict_row

SCHEMA_VERSION = 3

# From data/policies/returns.md: days from delivery, and the categories that only get replaced.
RETURN_WINDOW_DAYS = {"fashion": 15, "footwear": 15}
DEFAULT_RETURN_WINDOW_DAYS = 10
PLUS_EXTRA_DAYS = 5
REPLACEMENT_ONLY = ("electronics", "appliances")

# Orders are keyed by (customer_id, id): each public demo visitor gets a private copy of the
# demo customers (a "sandbox", ids like "k3f9a2:C001") with the same order ids, so visitors
# can't change each other's data. Production would key orders by id alone.
SCHEMA = """
CREATE TABLE customers (
    id         TEXT PRIMARY KEY,
    name       TEXT NOT NULL,
    email      TEXT NOT NULL,
    is_plus    BOOLEAN NOT NULL DEFAULT FALSE,
    sandbox    TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX customers_sandbox ON customers (sandbox, created_at);
CREATE TABLE orders (
    id             TEXT NOT NULL,
    customer_id    TEXT NOT NULL REFERENCES customers(id) ON DELETE CASCADE,
    item           TEXT NOT NULL,
    category       TEXT NOT NULL,
    amount_inr     NUMERIC(10, 2) NOT NULL CHECK (amount_inr > 0),
    payment_method TEXT NOT NULL,
    status         TEXT NOT NULL CHECK (status IN
                     ('placed', 'shipped', 'delivered', 'cancelled', 'returned')),
    placed_at      TIMESTAMPTZ NOT NULL,
    promised_by    DATE NOT NULL,
    delivered_at   TIMESTAMPTZ,
    PRIMARY KEY (customer_id, id)
);
CREATE TABLE refunds (
    id          BIGSERIAL PRIMARY KEY,
    customer_id TEXT NOT NULL,
    order_id    TEXT NOT NULL,
    amount_inr  NUMERIC(10, 2) NOT NULL CHECK (amount_inr > 0),
    reason      TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    request_id  TEXT,  -- the tool call that asked for it: a replayed call pays out once
    UNIQUE (customer_id, order_id, request_id),
    FOREIGN KEY (customer_id, order_id) REFERENCES orders(customer_id, id) ON DELETE CASCADE
);
"""


class OpsError(Exception):
    """A business-rule violation. The message is safe to show to the model and customer."""


def init_schema(conn: psycopg.Connection) -> None:
    """Create the tables, or rebuild them when they predate SCHEMA_VERSION. The tables hold
    demo data that `seed` recreates, so a rebuild loses nothing that matters."""
    conn.execute("SELECT pg_advisory_xact_lock(hashtext('novamart_ops_schema'))")
    conn.execute("CREATE TABLE IF NOT EXISTS ops_meta (version INT NOT NULL)")
    row = conn.execute("SELECT version FROM ops_meta").fetchone()
    if row and row[0] == SCHEMA_VERSION:
        return
    conn.execute("DROP TABLE IF EXISTS refunds, orders, customers CASCADE")
    conn.execute(SCHEMA)
    conn.execute("DELETE FROM ops_meta")
    conn.execute("INSERT INTO ops_meta VALUES (%s)", (SCHEMA_VERSION,))


def _order_row(conn: psycopg.Connection, order_id: str, customer_id: str) -> dict:
    with conn.cursor(row_factory=dict_row) as cur:
        row = cur.execute(
            "SELECT * FROM orders WHERE id = %s AND customer_id = %s FOR UPDATE",
            (order_id, customer_id),
        ).fetchone()
    if row is None:  # same answer for "missing" and "someone else's" so ids can't be probed
        raise OpsError(f"No order {order_id} found on this customer's account.")
    return row


def _refunded_total(conn: psycopg.Connection, customer_id: str, order_id: str) -> Decimal:
    (total,) = conn.execute(
        "SELECT COALESCE(SUM(amount_inr), 0) FROM refunds WHERE customer_id = %s AND order_id = %s",
        (customer_id, order_id),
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
    return _public(order, _refunded_total(conn, customer_id, order_id))


def list_orders(conn: psycopg.Connection, customer_id: str, limit: int = 10) -> list[dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        rows = cur.execute(
            "SELECT * FROM orders WHERE customer_id = %s ORDER BY placed_at DESC LIMIT %s",
            (customer_id, limit),
        ).fetchall()
    return [_public(r, _refunded_total(conn, customer_id, r["id"])) for r in rows]


def _earlier_refund(
    conn: psycopg.Connection, customer_id: str, order_id: str, request_id: str
) -> dict | None:
    """The refund this request already made, if the same tool call is being replayed."""
    if not request_id:
        return None
    row = conn.execute(
        "SELECT id, amount_inr FROM refunds"
        " WHERE customer_id = %s AND order_id = %s AND request_id = %s",
        (customer_id, order_id, request_id),
    ).fetchone()
    return row and {"refund_id": row[0], "order_id": order_id, "amount_inr": float(row[1])}


def cancel_order(
    conn: psycopg.Connection, customer_id: str, order_id: str, reason: str, request_id: str = ""
) -> dict:
    order = _order_row(conn, order_id, customer_id)
    if done := _earlier_refund(conn, customer_id, order_id, request_id):
        return {"order_id": order_id, "status": "cancelled", "refund": done}
    if order["status"] not in ("placed", "shipped"):
        raise OpsError(f"Order {order_id} is {order['status']} and can no longer be cancelled.")
    conn.execute(
        "UPDATE orders SET status = 'cancelled' WHERE customer_id = %s AND id = %s",
        (customer_id, order_id),
    )
    refund = None
    if order["payment_method"] != "COD":  # prepaid orders are refunded in full on cancellation
        amount = Decimal(order["amount_inr"])
        refund = _insert_refund(
            conn, customer_id, order_id, amount, f"Cancelled: {reason}", request_id
        )
    return {"order_id": order_id, "status": "cancelled", "refund": refund}


def _check_return_policy(conn: psycopg.Connection, order: dict) -> None:
    """Refunds on an order the customer still has (delivered, not yet returned)."""
    if order["category"] in REPLACEMENT_ONLY:
        raise OpsError(
            f"Order {order['id']} is {order['category']}: defects are replaced, not refunded."
        )
    (is_plus,) = conn.execute(
        "SELECT is_plus FROM customers WHERE id = %s", (order["customer_id"],)
    ).fetchone()
    window = RETURN_WINDOW_DAYS.get(order["category"], DEFAULT_RETURN_WINDOW_DAYS)
    window += PLUS_EXTRA_DAYS if is_plus else 0
    if datetime.now(UTC) - order["delivered_at"] > timedelta(days=window + 1):
        raise OpsError(f"The {window}-day return window for order {order['id']} has closed.")


def issue_refund(
    conn: psycopg.Connection,
    customer_id: str,
    order_id: str,
    amount_inr: float,
    reason: str,
    request_id: str = "",
) -> dict:
    order = _order_row(conn, order_id, customer_id)
    if done := _earlier_refund(conn, customer_id, order_id, request_id):
        return done
    amount = Decimal(str(amount_inr)).quantize(Decimal("0.01"))
    if amount <= 0:
        raise OpsError("Refund amount must be positive.")
    if order["status"] not in ("delivered", "returned", "cancelled"):
        raise OpsError(f"Order {order_id} is {order['status']}; refunds start after delivery.")
    if order["status"] == "cancelled" and order["payment_method"] == "COD":
        raise OpsError(f"Order {order_id} was cash on delivery and never paid for.")
    if order["status"] == "delivered":
        _check_return_policy(conn, order)
    remaining = Decimal(order["amount_inr"]) - _refunded_total(conn, customer_id, order_id)
    if amount > remaining:
        raise OpsError(
            f"Refund of ₹{amount} exceeds the ₹{remaining} still refundable on {order_id}."
        )
    return _insert_refund(conn, customer_id, order_id, amount, reason, request_id)


def _insert_refund(
    conn: psycopg.Connection,
    customer_id: str,
    order_id: str,
    amount: Decimal,
    reason: str,
    request_id: str = "",
) -> dict:
    (refund_id,) = conn.execute(
        "INSERT INTO refunds (customer_id, order_id, amount_inr, reason, request_id)"
        " VALUES (%s, %s, %s, %s, %s) RETURNING id",
        (customer_id, order_id, amount, reason, request_id or None),
    ).fetchone()
    return {"refund_id": refund_id, "order_id": order_id, "amount_inr": float(amount)}


DEMO_CUSTOMERS = [
    ("C001", "Aarav Sharma", "aarav@example.com", True),
    ("C002", "Priya Iyer", "priya@example.com", False),
    ("C003", "Rohan Das", "rohan@example.com", False),
]


def _demo_orders(now: datetime) -> list[tuple]:
    def ago(days: int) -> datetime:
        return now - timedelta(days=days)

    # id, customer, item, category, amount, payment, status, placed, promised, delivered
    # fmt: off
    return [
        ("NM1001", "C001", "boAt Airdopes 141", "electronics", 1299, "UPI", "delivered",
         ago(6), ago(3).date(), ago(3)),
        ("NM1002", "C001", "Cotton kurta set", "fashion", 1899, "card", "shipped",
         ago(2), (now + timedelta(days=2)).date(), None),
        ("NM1003", "C001", "Mixer grinder 750W", "appliances", 6499, "card", "delivered",
         ago(20), ago(15).date(), ago(15)),
        ("NM2001", "C002", "Running shoes", "footwear", 3499, "COD", "placed",
         ago(1), (now + timedelta(days=4)).date(), None),
        ("NM2002", "C002", "Samsung 55\" 4K TV", "electronics", 42999, "card", "delivered",
         ago(9), ago(5).date(), ago(5)),
        ("NM3001", "C003", "Basmati rice 5kg", "grocery", 649, "UPI", "shipped",
         ago(9), ago(4).date(), None),
        # Returned and passed quality check, refund not yet issued.
        ("NM3002", "C003", "Denim jacket", "fashion", 2499, "card", "returned",
         ago(12), ago(9).date(), ago(8)),
    ]
    # fmt: on


def sandbox_customer_id(sandbox: str, customer: str) -> str:
    return f"{sandbox}:{customer}"


def seed(
    conn: psycopg.Connection, today: datetime | None = None, sandbox: str | None = None
) -> None:
    """Load the demo customers and orders, dated relative to `today`.

    Without `sandbox`, (re)creates the shared demo customers C001-C003 and leaves visitors'
    sandboxes alone. With it, creates that visitor's private copy ("<sandbox>:C001", ...)."""
    now = today or datetime.now(UTC)
    cid = (lambda c: sandbox_customer_id(sandbox, c)) if sandbox else (lambda c: c)
    if sandbox:
        conn.execute("DELETE FROM customers WHERE sandbox = %s", (sandbox,))
    else:
        conn.execute("DELETE FROM customers WHERE sandbox IS NULL")  # cascades to orders, refunds
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO customers (id, name, email, is_plus, sandbox) VALUES (%s, %s, %s, %s, %s)",
            [(cid(c), name, email, plus, sandbox) for c, name, email, plus in DEMO_CUSTOMERS],
        )
        cur.executemany(
            "INSERT INTO orders VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            [(o[0], cid(o[1]), *o[2:]) for o in _demo_orders(now)],
        )


def purge_sandboxes(conn: psycopg.Connection, older_than_hours: float = 24) -> int:
    """Delete demo visitors' sandboxes past their lifetime. Returns how many customers went."""
    cur = conn.execute(
        "DELETE FROM customers WHERE sandbox IS NOT NULL"
        " AND created_at < now() - make_interval(secs => %s)",
        (older_than_hours * 3600,),
    )
    return cur.rowcount


def list_customers(conn: psycopg.Connection, sandbox: str | None = None) -> list[dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        rows = cur.execute(
            "SELECT id, name, is_plus FROM customers WHERE sandbox IS NOT DISTINCT FROM %s"
            " ORDER BY id",
            (sandbox,),
        ).fetchall()
    return [{**r, "id": r["id"].split(":", 1)[-1], "customer_id": r["id"]} for r in rows]
