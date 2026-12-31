"""Turns graph runs into API responses and event streams, and owns the long-lived agent
resources (MCP connection, checkpointer, thread locks and registry)."""

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command
from mcp.client.client import Client
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app import guardrails, telemetry
from app.agent.graph import build_graph
from app.agent.threads import (
    Busy,
    LocalLocks,
    MemoryRegistry,
    PgLocks,
    PgRegistry,
    ThreadLocks,
    ThreadRegistry,
)
from app.agent.tools import ToolGateway
from app.config import get_settings
from app.providers import make_provider
from app.telemetry import TracedProvider, collect_steps

log = logging.getLogger(__name__)


class ThreadError(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code, self.detail = status_code, detail


@dataclass
class Coordination:
    locks: ThreadLocks = field(default_factory=LocalLocks)
    registry: ThreadRegistry = field(default_factory=MemoryRegistry)


# Tests and evals use the in-memory defaults; open_agent switches to Postgres.
coordination = Coordination()


def _mcp_transport(url: str, token: str) -> Any:
    if not token:
        return url
    http = create_mcp_http_client(headers={"Authorization": f"Bearer {token}"})
    return streamable_http_client(url, http_client=http)


async def sweep(graph: Any) -> int:
    """Delete the conversations of purged demo sandboxes, checkpoints included."""
    ids = await coordination.registry.orphans()
    for thread_id in ids:
        await graph.checkpointer.adelete_thread(thread_id)
        await coordination.registry.forget(thread_id)
    return len(ids)


async def open_agent(stack: AsyncExitStack, mcp_target: Any = None, checkpointer: Any = None):
    """Connect to the MCP server and checkpoint store, and compile the graph."""
    s = get_settings()
    mcp_client = await stack.enter_async_context(
        Client(mcp_target or _mcp_transport(s.mcp_url, s.mcp_token))
    )
    gateway = await ToolGateway(mcp_client).load()
    if checkpointer is None:
        # One pool for checkpoints and the approvals index. A single shared connection
        # (from_conn_string) would serialise every conversation's checkpoint reads and writes.
        pool = AsyncConnectionPool(
            s.database_url,
            min_size=2,
            max_size=s.db_pool_size * 2,
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
            check=AsyncConnectionPool.check_connection,
            open=False,
        )
        await pool.open(wait=True, timeout=30)
        stack.push_async_callback(pool.close)
        checkpointer = AsyncPostgresSaver(pool)
        await checkpointer.setup()
        # Locks get their own pool: each is held for a whole turn, and turns must never wait
        # on each other's locks for the connection they need to save a checkpoint.
        lock_pool = AsyncConnectionPool(
            s.database_url,
            min_size=1,
            max_size=s.max_concurrent_turns,
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
            check=AsyncConnectionPool.check_connection,
            open=False,
        )
        await lock_pool.open(wait=True, timeout=30)
        stack.push_async_callback(lock_pool.close)
        coordination.locks = PgLocks(lock_pool)
        coordination.registry = await PgRegistry(pool).setup()
    main = TracedProvider(make_provider("main"), "agent")
    router = TracedProvider(make_provider("router"), "triage")
    for p in (main, router):
        stack.push_async_callback(p.aclose)
    return build_graph(gateway, main, checkpointer, router)


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if b.get("type") == "text").strip()


async def _summarise(graph: Any, thread_id: str) -> dict:
    snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
    values = snapshot.values or {}
    pending = [a for i in snapshot.interrupts for a in i.value["pending_actions"]]
    last = next((m for m in reversed(values.get("messages", [])) if m["role"] == "assistant"), None)
    return {
        "thread_id": thread_id,
        "customer_id": values.get("customer_id"),
        "status": "awaiting_approval" if pending else values.get("status", "completed"),
        "reply": None if pending or last is None else _text(last["content"]),
        "pending_actions": pending,
        "triage": values.get("triage"),
        "actions": values.get("actions", []),
    }


def _sources(content: str) -> dict:
    """Policy excerpts in a search_policies result, so the UI can show what a citation says."""
    try:
        data = json.loads(content)
    except (TypeError, ValueError):
        return {}
    if isinstance(data, dict) and isinstance(data.get("result"), list):
        data = data["result"]  # MCP wraps list results in {"result": [...]}
    if isinstance(data, list) and data and isinstance(data[0], dict) and "id" in data[0]:
        return {
            "sources": [
                {"id": d["id"], "heading": d.get("heading", ""), "text": d.get("text", "")[:500]}
                for d in data
            ]
        }
    return {}


def _events_from_update(chunk: dict) -> list[tuple[str, dict]]:
    """Map one LangGraph `updates` chunk onto UI events."""
    events: list[tuple[str, dict]] = []
    for node, update in chunk.items():
        if node == "__interrupt__":
            pending = [a for i in update for a in i.value["pending_actions"]]
            events.append(("awaiting_approval", {"pending_actions": pending}))
        elif node == "triage" and update:
            events.append(("triage", update["triage"]))
        elif node == "agent" and update:
            content = update["messages"][0]["content"]
            calls = [
                {"tool": b["name"], "args": b["input"]}
                for b in content
                if b.get("type") == "tool_use"
            ]
            text = _text(content)
            if calls:
                events.append(("tool_calls", {"text": text, "calls": calls}))
            elif text:
                events.append(("reply", {"text": text}))
        elif node == "tools" and update:
            results = update["messages"][0]["content"]
            events.append(
                (
                    "tool_results",
                    {
                        "results": [
                            {**a, "preview": r["content"][:400], **_sources(r["content"])}
                            for a, r in zip(update["actions"], results, strict=True)
                        ]
                    },
                )
            )
        elif node == "handoff":
            events.append(("handoff", {}))
    return events


async def _run(graph: Any, thread_id: str, prepare: Callable[[], Awaitable[tuple]]):
    """Run the graph to its next stop and yield (event, data) pairs as it goes.

    `prepare` runs once the thread's lock is held, so what it checks can't change underneath
    it. It returns (graph input, registry preview).

    The run happens in its own task, holding the thread's lock, and always finishes and
    records its result even if the caller stops listening (a closed browser tab must not leave
    a half-run turn behind). The caller just reads from the queue."""
    config = {"configurable": {"thread_id": thread_id}}
    queue: asyncio.Queue = asyncio.Queue()
    done = object()

    async def worker(lock: AsyncIterator) -> None:
        try:
            with collect_steps() as steps:
                async for chunk in graph.astream(graph_input, config, stream_mode="updates"):
                    for event in _events_from_update(chunk):
                        queue.put_nowait(event)
                summary = await _summarise(graph, thread_id)
            summary["trace"] = steps
            telemetry.TURNS.labels(summary["status"]).inc()
            try:
                await coordination.registry.record(summary, preview)
            except Exception:  # the queue is an index; never fail the turn over it
                log.exception("could not record thread %s in the registry", thread_id)
            queue.put_nowait(("done", summary))
        except Exception as exc:  # noqa: BLE001
            queue.put_nowait(("error", {"exception": exc}))
        finally:
            await lock.__aexit__(None, None, None)
            queue.put_nowait(done)

    lock = coordination.locks.hold(thread_id)
    try:
        await lock.__aenter__()
    except Busy as exc:
        raise ThreadError(409, "This conversation is already working on a reply.") from exc
    try:
        graph_input, preview = await prepare()
    except BaseException:
        await lock.__aexit__(None, None, None)
        raise
    task = asyncio.create_task(worker(lock))
    yield "started", {}
    try:
        while (item := await queue.get()) is not done:
            yield item
    finally:
        if not task.done():
            log.info("listener left thread %s; the turn finishes in the background", thread_id)


async def chat_events(
    graph: Any, customer_id: str, message: str, thread_id: str | None
) -> AsyncIterator[tuple[str, dict]]:
    """Validate, then stream the turn. Raises ThreadError before the first event."""
    thread_id = thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    checked = guardrails.check_input(message)

    async def prepare() -> tuple:
        snapshot = await graph.aget_state(config)
        if snapshot.values:
            if snapshot.values.get("customer_id") != customer_id:
                raise ThreadError(404, "Conversation not found.")
            if snapshot.interrupts:
                raise ThreadError(409, "This conversation is waiting for a supervisor's decision.")
        for kind in checked.redacted:
            telemetry.GUARDRAIL.labels(f"input_{kind}").inc()
        if checked.injection:
            telemetry.GUARDRAIL.labels("injection_flag").inc()
            log.warning("possible prompt injection on thread %s", thread_id)
        graph_input = {
            "customer_id": customer_id,
            "messages": [{"role": "user", "content": checked.text}],
        }
        return graph_input, checked.text[:200]

    events = _run(graph, thread_id, prepare)
    await anext(events)  # takes the thread's lock: a busy thread fails here, before streaming

    async def stream():
        yield "thread", {"thread_id": thread_id}
        if checked.redacted or checked.injection:
            yield "guardrail", {"redacted": checked.redacted, "injection_flag": checked.injection}
        async for event in events:
            yield event

    return stream()


async def _collect(events: AsyncIterator[tuple[str, dict]]) -> dict:
    summary: dict | None = None
    async for name, data in events:
        if name == "error":
            raise data["exception"]
        if name == "done":
            summary = data
    assert summary is not None
    return summary


async def chat(graph: Any, customer_id: str, message: str, thread_id: str | None) -> dict:
    return await _collect(await chat_events(graph, customer_id, message, thread_id))


EDITABLE_ARGS = {"amount_inr", "reason"}  # what a supervisor may change when approving


async def decide_events(
    graph: Any, thread_id: str, decisions: dict[str, dict]
) -> AsyncIterator[tuple[str, dict]]:
    config = {"configurable": {"thread_id": thread_id}}

    async def prepare() -> tuple:
        snapshot = await graph.aget_state(config)
        pending = {a["id"]: a for i in snapshot.interrupts for a in i.value["pending_actions"]}
        if not pending:
            raise ThreadError(409, "Nothing in this conversation is waiting for approval.")
        if set(decisions) != set(pending):
            raise ThreadError(422, f"Decide every pending action exactly once: {sorted(pending)}.")
        for action_id, d in decisions.items():
            edits = d.get("args") or {}
            if edits and not d.get("approved"):
                raise ThreadError(422, "Changes can only accompany an approval.")
            unknown = set(edits) - (EDITABLE_ARGS & set(pending[action_id]["args"]))
            if unknown:
                raise ThreadError(422, f"These arguments can't be changed: {sorted(unknown)}.")
            if "amount_inr" in edits and not (
                isinstance(edits["amount_inr"], int | float) and edits["amount_inr"] > 0
            ):
                raise ThreadError(422, "amount_inr must be a positive number.")
            decision = (
                "approved_with_changes"
                if edits
                else "approved"
                if d.get("approved")
                else "declined"
            )
            telemetry.APPROVALS.labels(decision).inc()
        return Command(resume=decisions), None

    events = _run(graph, thread_id, prepare)
    await anext(events)

    async def stream():
        async for event in events:
            yield event

    return stream()


async def decide(graph: Any, thread_id: str, decisions: dict[str, dict]) -> dict:
    return await _collect(await decide_events(graph, thread_id, decisions))


async def reply(graph: Any, thread_id: str, message: str, resolve: bool) -> dict:
    """A support person answers a handed-off conversation."""
    config = {"configurable": {"thread_id": thread_id}}
    try:
        async with coordination.locks.hold(thread_id):
            snapshot = await graph.aget_state(config)
            if snapshot.interrupts or (snapshot.values or {}).get("status") != "handed_off":
                raise ThreadError(409, "This conversation isn't waiting for a support person.")
            text = guardrails.check_output(message).text
            await graph.aupdate_state(
                config,
                {
                    "status": "completed" if resolve else "handed_off",
                    "messages": [
                        {"role": "assistant", "content": [{"type": "text", "text": text}]}
                    ],
                },
                as_node="handoff",
            )
            summary = await _summarise(graph, thread_id)
            await coordination.registry.record(summary)
            return summary
    except Busy as exc:
        raise ThreadError(409, "This conversation is already working on a reply.") from exc


async def get_thread(graph: Any, thread_id: str) -> dict:
    snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
    if not snapshot.values:
        raise ThreadError(404, "Conversation not found.")
    summary = await _summarise(graph, thread_id)
    summary["messages"] = [
        {"role": m["role"], "text": _text(m["content"])}
        for m in snapshot.values.get("messages", [])
        if (m["role"] == "user" and isinstance(m["content"], str)) or m["role"] == "assistant"
        if _text(m["content"])
    ]
    return summary
