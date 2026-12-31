"""Coordination around conversations: who may run a thread right now, and which threads wait
for a supervisor.

- Locks: one turn at a time per thread. Two concurrent requests on the same conversation would
  both run the graph from the same checkpoint and could request the same refund twice. Postgres
  advisory locks make that hold across processes and replicas; the in-memory version serves
  tests and evals.
- Registry: a row per thread with its status and pending actions, updated after every turn and
  decision, so supervisors get a queue (GET /approvals) instead of needing thread ids. The
  checkpointer stays the source of truth; this is an index over it.
"""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Protocol

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool


class Busy(Exception):
    """Another request is already running this thread."""


class ThreadLocks(Protocol):
    def hold(self, thread_id: str) -> AsyncIterator[None]: ...


class LocalLocks:
    def __init__(self) -> None:
        self._held: set[str] = set()

    @asynccontextmanager
    async def hold(self, thread_id: str):
        if thread_id in self._held:
            raise Busy(thread_id)
        self._held.add(thread_id)
        try:
            yield
        finally:
            self._held.discard(thread_id)


class PgLocks:
    """Transaction-level advisory lock, in a transaction held open on a pooled connection for
    the turn. Ending the transaction releases it, as does the connection dropping, so a crashed
    process never leaves a thread stuck.

    Not a session-level lock: behind PgBouncer in transaction mode (Neon's -pooler endpoint)
    the unlock can run on a different server session than the lock, which leaves the thread
    locked for good. A transaction stays on one server session, so this works either way."""

    def __init__(self, pool: AsyncConnectionPool):
        self._pool = pool

    @asynccontextmanager
    async def hold(self, thread_id: str):
        async with self._pool.connection() as conn, conn.transaction():
            cur = await conn.execute(
                "SELECT pg_try_advisory_xact_lock(hashtextextended(%s, 0)) AS got",
                (f"thread:{thread_id}",),
            )
            row = await cur.fetchone()
            got = row["got"] if isinstance(row, dict) else row[0]
            if not got:
                raise Busy(thread_id)
            yield


class ThreadRegistry(Protocol):
    async def record(self, summary: dict, preview: str | None = None) -> None: ...

    async def awaiting(
        self, sandbox: str | None, scoped: bool, limit: int = 50, status: str = "awaiting_approval"
    ) -> list[dict]: ...

    async def orphans(self) -> list[str]: ...

    async def forget(self, thread_id: str) -> None: ...


class MemoryRegistry:
    def __init__(self) -> None:
        self.rows: dict[str, dict] = {}
        self._lock = asyncio.Lock()

    async def record(self, summary: dict, preview: str | None = None) -> None:
        async with self._lock:
            old = self.rows.get(summary["thread_id"], {})
            self.rows[summary["thread_id"]] = {
                "thread_id": summary["thread_id"],
                "customer_id": summary.get("customer_id"),
                "status": summary["status"],
                "pending_actions": summary["pending_actions"],
                "triage": summary.get("triage"),
                "preview": preview if preview is not None else old.get("preview"),
                "updated_at": datetime.now(UTC).isoformat(),
            }

    async def orphans(self) -> list[str]:
        return []  # nothing outlives the process

    async def forget(self, thread_id: str) -> None:
        self.rows.pop(thread_id, None)

    async def awaiting(
        self, sandbox: str | None, scoped: bool, limit: int = 50, status: str = "awaiting_approval"
    ) -> list[dict]:
        rows = [
            r
            for r in self.rows.values()
            if r["status"] == status
            and (not scoped or (r["customer_id"] or "").startswith(f"{sandbox}:"))
        ]
        return sorted(rows, key=lambda r: r["updated_at"])[:limit]


PG_SCHEMA = """
CREATE TABLE IF NOT EXISTS agent_threads (
    thread_id       TEXT PRIMARY KEY,
    customer_id     TEXT NOT NULL,
    status          TEXT NOT NULL,
    pending_actions JSONB NOT NULL DEFAULT '[]',
    triage          JSONB,
    preview         TEXT,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS agent_threads_status ON agent_threads (status, updated_at);
"""


class PgRegistry:
    def __init__(self, pool: AsyncConnectionPool):
        self._pool = pool

    async def setup(self) -> "PgRegistry":
        async with self._pool.connection() as conn:
            # One statement per call: prepared statements (prepare_threshold=0) refuse scripts.
            for statement in filter(str.strip, PG_SCHEMA.split(";")):
                await conn.execute(statement)
        return self

    async def record(self, summary: dict, preview: str | None = None) -> None:
        async with self._pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO agent_threads
                    (thread_id, customer_id, status, pending_actions, triage, preview)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (thread_id) DO UPDATE SET
                    status = EXCLUDED.status,
                    pending_actions = EXCLUDED.pending_actions,
                    triage = EXCLUDED.triage,
                    preview = COALESCE(EXCLUDED.preview, agent_threads.preview),
                    updated_at = now()
                """,
                (
                    summary["thread_id"],
                    summary["customer_id"],
                    summary["status"],
                    json.dumps(summary["pending_actions"]),
                    json.dumps(summary.get("triage")),
                    preview,
                ),
            )

    async def orphans(self) -> list[str]:
        """Threads of demo visitors whose sandbox has been purged."""
        async with self._pool.connection() as conn:
            cur = conn.cursor(row_factory=dict_row)
            await cur.execute(
                "SELECT thread_id FROM agent_threads t WHERE position(':' in t.customer_id) > 0"
                " AND NOT EXISTS (SELECT 1 FROM customers c WHERE c.id = t.customer_id)"
                " LIMIT 500"
            )
            return [r["thread_id"] for r in await cur.fetchall()]

    async def forget(self, thread_id: str) -> None:
        async with self._pool.connection() as conn:
            await conn.execute("DELETE FROM agent_threads WHERE thread_id = %s", (thread_id,))

    async def awaiting(
        self, sandbox: str | None, scoped: bool, limit: int = 50, status: str = "awaiting_approval"
    ) -> list[dict]:
        sql = (
            "SELECT thread_id, customer_id, status, pending_actions, triage, preview, updated_at"
            " FROM agent_threads WHERE status = %s"
        )
        params: list = [status]
        if scoped:
            sql += " AND customer_id LIKE %s"
            params.append(f"{sandbox}:%")
        sql += " ORDER BY updated_at LIMIT %s"
        params.append(limit)
        async with self._pool.connection() as conn:
            cur = conn.cursor(row_factory=dict_row)
            await cur.execute(sql, params)
            rows = await cur.fetchall()
        return [{**r, "updated_at": r["updated_at"].isoformat()} for r in rows]
