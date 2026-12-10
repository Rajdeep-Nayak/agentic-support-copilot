"""Run the whole app in one container: `python -m app.serve`.

Hosts like Hugging Face Spaces give one container and one public port. This prepares the
database (schema, policy chunks, demo customers), starts the MCP tool server on localhost,
waits for it, then serves the API and web UI on $PORT. docker compose runs the same pieces as
separate services instead."""

import asyncio
import logging
import os
import socket
import subprocess
import sys
import time

import uvicorn

log = logging.getLogger("serve")


def prepare_database() -> None:
    from app import db, ingest
    from app.agent.threads import PG_SCHEMA
    from app.ops import store

    for attempt in range(30):  # a serverless Postgres may take a few seconds to wake
        try:
            with db.connect() as conn:
                db.init_schema(conn)
                store.init_schema(conn)
                store.seed(conn)
                conn.execute(PG_SCHEMA)
            break
        except Exception as exc:  # noqa: BLE001
            log.warning("database not ready (%s), retrying", exc)
            time.sleep(min(2 + attempt, 10))
    else:
        raise SystemExit("database unreachable")
    log.info("ingested %d policy chunks", ingest.ingest())


def wait_for_port(port: int, timeout_s: float = 60) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        with socket.socket() as s:
            s.settimeout(1)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.5)
    raise SystemExit(f"MCP server did not start on port {port}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    prepare_database()
    mcp_port = int(os.environ.get("MCP_PORT", "8001"))
    os.environ.setdefault("MCP_URL", f"http://127.0.0.1:{mcp_port}/mcp")
    mcp = subprocess.Popen(
        [sys.executable, "-m", "mcp_server.novamart_ops"],
        env={**os.environ, "MCP_HOST": "127.0.0.1", "MCP_PORT": str(mcp_port)},
    )
    try:
        wait_for_port(mcp_port)
        config = uvicorn.Config(
            "app.main:app",
            host="0.0.0.0",
            port=int(os.environ.get("PORT", "7860")),
            proxy_headers=True,
            forwarded_allow_ips="*",
            loop="none",
        )
        # psycopg's async mode can't use Windows' default Proactor loop.
        factory = asyncio.SelectorEventLoop if sys.platform == "win32" else None
        asyncio.run(uvicorn.Server(config).serve(), loop_factory=factory)
    finally:
        mcp.terminate()


if __name__ == "__main__":
    main()
