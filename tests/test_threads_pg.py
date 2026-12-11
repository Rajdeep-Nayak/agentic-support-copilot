"""Postgres-backed thread locks and approvals index, configured exactly as the app does."""

import asyncio

import pytest
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.agent.threads import Busy, PgLocks, PgRegistry
from app.config import get_settings
from tests.conftest import requires_db

pytestmark = requires_db


def run(coro_fn):
    async def main():
        pool = AsyncConnectionPool(
            get_settings().database_url,
            min_size=1,
            max_size=4,
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
            open=False,
        )
        await pool.open(wait=True)
        try:
            return await coro_fn(pool)
        finally:
            await pool.close()

    # psycopg's async mode needs a selector loop (Windows defaults to Proactor)
    return asyncio.run(main(), loop_factory=asyncio.SelectorEventLoop)


def test_advisory_lock_refuses_a_second_holder_and_releases():
    async def scenario(pool):
        locks = PgLocks(pool)
        async with locks.hold("pg-t1"):
            with pytest.raises(Busy):
                async with locks.hold("pg-t1"):
                    pass
            async with locks.hold("pg-t2"):  # other threads are independent
                pass
        async with locks.hold("pg-t1"):  # released after the turn
            return True

    assert run(scenario)


def test_advisory_lock_released_by_another_task_and_on_error():
    """The service takes the lock in the request and releases it in the worker task."""

    async def scenario(pool):
        locks = PgLocks(pool)
        held = locks.hold("pg-t3")
        await held.__aenter__()
        await asyncio.create_task(held.__aexit__(None, None, None))
        with pytest.raises(RuntimeError):
            async with locks.hold("pg-t3"):
                raise RuntimeError("turn failed")
        async with locks.hold("pg-t3"):
            return True

    assert run(scenario)


def test_registry_scopes_the_queue_to_a_sandbox():
    async def scenario(pool):
        reg = await PgRegistry(pool).setup()
        pending = [{"id": "a1", "tool": "issue_refund", "args": {"order_id": "NM1001"}}]
        base = {"pending_actions": pending, "triage": None, "status": "awaiting_approval"}
        await reg.record({**base, "thread_id": "pg-q1", "customer_id": "sbxA:C001"}, "hi")
        await reg.record({**base, "thread_id": "pg-q2", "customer_id": "sbxB:C001"}, "yo")
        mine = await reg.awaiting("sbxA", scoped=True)
        await reg.record(
            {
                **base,
                "thread_id": "pg-q1",
                "customer_id": "sbxA:C001",
                "status": "completed",
                "pending_actions": [],
            }
        )
        after = await reg.awaiting("sbxA", scoped=True)
        return mine, after

    mine, after = run(scenario)
    assert [r["thread_id"] for r in mine] == ["pg-q1"]
    assert mine[0]["pending_actions"][0]["id"] == "a1" and mine[0]["preview"] == "hi"
    assert after == []
