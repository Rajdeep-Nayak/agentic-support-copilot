"""Turns graph runs into API responses, and owns the long-lived agent resources."""

import uuid
from contextlib import AsyncExitStack
from typing import Any

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command
from mcp.client.client import Client

from app.agent.graph import build_graph
from app.agent.tools import ToolGateway
from app.config import get_settings
from app.providers import get_provider, make_provider


class ThreadError(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code, self.detail = status_code, detail


async def open_agent(stack: AsyncExitStack, mcp_target: Any = None, checkpointer: Any = None):
    """Connect to the MCP server and checkpoint store, and compile the graph."""
    s = get_settings()
    mcp_client = await stack.enter_async_context(Client(mcp_target or s.mcp_url))
    gateway = await ToolGateway(mcp_client).load()
    if checkpointer is None:
        checkpointer = await stack.enter_async_context(
            AsyncPostgresSaver.from_conn_string(s.database_url)
        )
        await checkpointer.setup()
    return build_graph(gateway, get_provider(), checkpointer, make_provider("router"))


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
        "status": "awaiting_approval" if pending else values.get("status", "completed"),
        "reply": None if pending or last is None else _text(last["content"]),
        "pending_actions": pending,
        "triage": values.get("triage"),
        "actions": values.get("actions", []),
    }


async def chat(graph: Any, customer_id: str, message: str, thread_id: str | None) -> dict:
    thread_id = thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = await graph.aget_state(config)
    if snapshot.values:
        if snapshot.values.get("customer_id") != customer_id:
            raise ThreadError(404, "Conversation not found.")
        if snapshot.interrupts:
            raise ThreadError(409, "This conversation is waiting for a supervisor's decision.")
    await graph.ainvoke(
        {"customer_id": customer_id, "messages": [{"role": "user", "content": message}]}, config
    )
    return await _summarise(graph, thread_id)


async def decide(graph: Any, thread_id: str, decisions: dict[str, dict]) -> dict:
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = await graph.aget_state(config)
    pending = {a["id"] for i in snapshot.interrupts for a in i.value["pending_actions"]}
    if not pending:
        raise ThreadError(409, "Nothing in this conversation is waiting for approval.")
    if set(decisions) != pending:
        raise ThreadError(422, f"Decide every pending action exactly once: {sorted(pending)}.")
    await graph.ainvoke(Command(resume=decisions), config)
    return await _summarise(graph, thread_id)


async def get_thread(graph: Any, thread_id: str) -> dict:
    snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
    if not snapshot.values:
        raise ThreadError(404, "Conversation not found.")
    return await _summarise(graph, thread_id)
