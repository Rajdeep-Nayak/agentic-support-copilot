"""Run the whole app in one container: `python -m app.serve`.

Hosts like Hugging Face Spaces give one container and one public port. This prepares the
database (schema, policy chunks, demo customers), starts the MCP tool server on localhost
(in a thread, to share memory), waits for it, then serves the API and web UI on $PORT. docker
compose runs the same pieces as separate services instead."""

import asyncio
import logging
import os
import secrets
import socket
import sys
import threading
import time

import uvicorn

log = logging.getLogger("serve")


# Env vars that tell us we're on a hosting platform, where localhost has no Postgres.
HOSTED_MARKERS = ("RENDER", "SPACE_ID", "FLY_APP_NAME", "RAILWAY_ENVIRONMENT", "K_SERVICE")


def describe_database(url: str) -> str:
    """host:port/dbname with no credentials, safe to log."""
    from psycopg.conninfo import conninfo_to_dict

    try:
        info = conninfo_to_dict(url)
    except Exception:  # noqa: BLE001
        return "<unparseable DATABASE_URL>"
    return f"{info.get('host', '?')}:{info.get('port', 5432)}/{info.get('dbname', '?')}"


def check_database_config() -> None:
    from app.config import get_settings

    url = get_settings().database_url
    target = describe_database(url)
    host = target.split(":", 1)[0]
    hosted = next((m for m in HOSTED_MARKERS if os.environ.get(m)), None)
    if hosted and host in ("localhost", "127.0.0.1", "::1"):
        raise SystemExit(
            f"DATABASE_URL points at {target}, but this is a hosted container ({hosted} is set) "
            "with no Postgres inside it. Set DATABASE_URL in the service's environment to your "
            "Neon (or other) connection string, e.g. "
            "postgresql://user:pass@ep-xxx.region.aws.neon.tech/neondb?sslmode=require"
        )
    if "DATABASE_URL" not in os.environ and not os.path.exists(".env"):
        log.warning("DATABASE_URL is not set; using the local default %s", target)
    if "-pooler." in host:
        log.warning(
            "DATABASE_URL uses a -pooler host (PgBouncer). It works, but the direct host is "
            "recommended: drop '-pooler' from %s",
            host,
        )
    log.info("database: %s", target)


def prepare_database() -> None:
    from app import db, ingest
    from app.agent.threads import PG_SCHEMA
    from app.ops import store

    check_database_config()
    # The pool logs every failed attempt with psycopg's multi-line error; one line per retry
    # from us is enough.
    logging.getLogger("psycopg.pool").setLevel(logging.ERROR)
    for attempt in range(30):  # a serverless Postgres may take a few seconds to wake
        try:
            with db.connect() as conn:
                db.init_schema(conn)
                store.init_schema(conn)
                store.seed(conn)
                conn.execute(PG_SCHEMA)
            break
        except Exception as exc:  # noqa: BLE001
            reason = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
            log.warning("database not ready (attempt %d/30): %s", attempt + 1, reason)
            time.sleep(min(2 + attempt, 10))
    else:
        raise SystemExit(f"database unreachable at {describe_database(db_url())}")
    log.info("%d policy chunks ready", ingest.ingest(skip_unchanged=True))


def db_url() -> str:
    from app.config import get_settings

    return get_settings().database_url


def wait_for_port(port: int, timeout_s: float = 60) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        with socket.socket() as s:
            s.settimeout(1)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.5)
    raise SystemExit(f"MCP server did not start on port {port}")


def start_mcp(port: int) -> None:
    """The MCP tool server on localhost, in a thread of this process rather than a second one:
    it then shares the embedding model and the interpreter, which on a 512 MiB host is the
    difference between fitting and not."""
    from mcp_server.novamart_ops import http_app

    config = uvicorn.Config(http_app(), host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    threading.Thread(target=server.run, name="mcp", daemon=True).start()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    # The MCP server is only reachable from this container; the token also keeps out anything
    # else running in it. Set before the settings are first read.
    os.environ.setdefault("MCP_TOKEN", secrets.token_urlsafe(32))
    mcp_port = int(os.environ.get("MCP_PORT", "8001"))
    os.environ.setdefault("MCP_URL", f"http://127.0.0.1:{mcp_port}/mcp")
    prepare_database()
    start_mcp(mcp_port)
    wait_for_port(mcp_port)
    config = uvicorn.Config(
        "app.main:app",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "7860")),
        # Off: it would take the client IP from the spoofable first X-Forwarded-For entry.
        # app.main.client_ip reads that header itself when TRUST_PROXY is set.
        proxy_headers=False,
        loop="none",
    )
    # psycopg's async mode can't use Windows' default Proactor loop.
    factory = asyncio.SelectorEventLoop if sys.platform == "win32" else None
    asyncio.run(uvicorn.Server(config).serve(), loop_factory=factory)


if __name__ == "__main__":
    main()
