"""NovaMart operations exposed as an MCP server.

Run it standalone with `python -m mcp_server.novamart_ops` (streamable HTTP on :8001/mcp).
Any MCP client can use these tools; the support agent is just one of them.

Tools that change data carry `destructive_hint=True`. The agent reads that annotation to
decide which calls need a human's approval, so the approval policy lives with the tool.
Every tool takes `customer_id`; the agent injects it from the authenticated session and
hides it from the model, so the model can never act on another customer's orders."""

import os
import secrets
from collections.abc import Iterator
from contextlib import contextmanager

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.responses import Response

from app import db, retrieval
from app.config import get_settings
from app.ops import store

READ_ONLY = ToolAnnotations(read_only_hint=True)
DESTRUCTIVE = ToolAnnotations(destructive_hint=True, idempotent_hint=False)


@contextmanager
def ops() -> Iterator:
    """A database connection whose business-rule errors reach the model as readable text.
    Any other exception stays a generic error, so internals never leak to the client."""
    try:
        with db.connect() as conn:
            yield conn
    except store.OpsError as exc:
        raise ToolError(str(exc)) from exc


def build_server() -> MCPServer:
    server = MCPServer(
        "novamart-ops",
        instructions="Look up and act on NovaMart orders, and search NovaMart support policies.",
    )

    @server.tool(annotations=READ_ONLY)
    def search_policies(customer_id: str, query: str) -> list[dict]:
        """Search NovaMart's support policies (refunds, returns, shipping, payments, account
        security). Returns the most relevant excerpts with ids like 'refunds#2' to cite."""
        with db.connect() as conn:
            hits = retrieval.search(conn, query)
        return [{"id": h.citation, "heading": h.heading, "text": h.content} for h in hits]

    @server.tool(annotations=READ_ONLY)
    def list_customer_orders(customer_id: str) -> list[dict]:
        """List the customer's 10 most recent orders with status, amount and refunds so far."""
        with ops() as conn:
            return store.list_orders(conn, customer_id)

    @server.tool(annotations=READ_ONLY)
    def get_order(customer_id: str, order_id: str) -> dict:
        """Get one order's details: item, amount, payment method, status, delivery dates and
        how much has already been refunded."""
        with ops() as conn:
            return store.get_order(conn, customer_id, order_id)

    @server.tool(annotations=DESTRUCTIVE)
    def cancel_order(customer_id: str, order_id: str, reason: str, request_id: str = "") -> dict:
        """Cancel an order that has not been delivered yet. Prepaid orders are refunded in
        full automatically. Requires human approval."""
        with ops() as conn:
            return store.cancel_order(conn, customer_id, order_id, reason, request_id)

    @server.tool(annotations=DESTRUCTIVE)
    def issue_refund(
        customer_id: str, order_id: str, amount_inr: float, reason: str, request_id: str = ""
    ) -> dict:
        """Refund part or all of a delivered, returned or cancelled order to the original
        payment method. The amount can't exceed what is still refundable. Requires human
        approval."""
        with ops() as conn:
            return store.issue_refund(conn, customer_id, order_id, amount_inr, reason, request_id)

    return server


def http_app():
    """The streamable-HTTP ASGI app, served at /mcp."""
    from mcp.server.transport_security import TransportSecuritySettings

    # DNS-rebinding protection stays on: only these Host headers are served. Another container
    # reaching this one by service name (docker compose: "mcp:*") must be listed explicitly.
    extra = [h.strip() for h in os.environ.get("MCP_ALLOWED_HOSTS", "").split(",") if h.strip()]
    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=["127.0.0.1:*", "localhost:*", "[::1]:*", *extra],
        allowed_origins=["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"],
    )
    app = build_server().streamable_http_app(transport_security=security)
    return _guard(app, get_settings().mcp_token)


def _guard(app, token: str):
    """Require `Authorization: Bearer <token>` when a token is configured: whoever can call
    these tools can act on any customer's orders. /metrics (counts only) stays open."""
    expected = f"Bearer {token}".encode()

    async def guarded(scope, receive, send):
        if scope["type"] == "http":
            if scope["path"] == "/metrics":
                response = Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
                return await response(scope, receive, send)
            given = dict(scope["headers"]).get(b"authorization", b"")
            if token and not secrets.compare_digest(given, expected):
                return await Response("unauthorized", status_code=401)(scope, receive, send)
        return await app(scope, receive, send)

    return guarded


if __name__ == "__main__":
    import uvicorn

    from app.telemetry import setup_tracing

    setup_tracing("novamart-ops-mcp")  # no-op unless OTEL_EXPORTER_OTLP_ENDPOINT is set
    port = int(os.environ.get("MCP_PORT", "8001"))
    host = os.environ.get("MCP_HOST", "127.0.0.1")
    if host not in ("127.0.0.1", "localhost", "::1") and not get_settings().mcp_token:
        raise SystemExit("Set MCP_TOKEN before listening beyond localhost.")
    uvicorn.run(http_app(), host=host, port=port)
