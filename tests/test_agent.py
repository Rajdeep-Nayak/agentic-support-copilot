"""Agent graph behaviour with a scripted model and an in-memory MCP server.

No network, no database: the model's turns are scripted, so these tests pin down the loop's
control flow (tool calls, approval pauses, declines, customer scoping, handoff)."""

import asyncio
from contextlib import AsyncExitStack
from types import SimpleNamespace

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from app.agent import service
from app.agent.graph import HANDOFF_REPLY, build_graph
from app.agent.tools import ToolGateway, _to_claude_schema
from app.agent.triage import Triage


class Block(SimpleNamespace):
    def model_dump(self, **_):
        return dict(vars(self))


def text(t):
    return Block(type="text", text=t)


def tool_use(id_, name, **input_):
    return Block(type="tool_use", id=id_, name=name, input=input_)


class FakeAnthropic:
    """Replays scripted assistant turns and records every request."""

    def __init__(self, turns, needs_human=False):
        self.turns, self.requests = list(turns), []
        triage = Triage(
            intent="refund",
            priority="medium",
            sentiment="neutral",
            needs_human=needs_human,
            summary="test",
        )
        self.beta = SimpleNamespace(
            messages=SimpleNamespace(create=self._create, parse=self._parse)
        )
        self._triage = triage

    async def _create(self, **kwargs):
        self.requests.append(kwargs)
        content = self.turns.pop(0)
        stop = "tool_use" if any(b.type == "tool_use" for b in content) else "end_turn"
        return SimpleNamespace(content=content, stop_reason=stop)

    async def _parse(self, **kwargs):
        return SimpleNamespace(stop_reason="end_turn", parsed_output=self._triage)


def fake_ops_server(calls):
    server = MCPServer("fake-ops")

    @server.tool(annotations=ToolAnnotations(read_only_hint=True))
    def get_order(customer_id: str, order_id: str) -> dict:
        """Get an order."""
        calls.append(("get_order", customer_id, order_id))
        return {"order_id": order_id, "status": "delivered", "amount_inr": 1299}

    @server.tool(annotations=ToolAnnotations(destructive_hint=True))
    def issue_refund(customer_id: str, order_id: str, amount_inr: float, reason: str) -> dict:
        """Refund an order."""
        calls.append(("issue_refund", customer_id, order_id, amount_inr))
        return {"refund_id": 1, "amount_inr": amount_inr}

    return server


def run(coro):
    return asyncio.run(coro)


async def make_graph(stack, turns, calls, needs_human=False):
    from mcp.client.client import Client

    client = await stack.enter_async_context(Client(fake_ops_server(calls)))
    gateway = await ToolGateway(client).load()
    llm = FakeAnthropic(turns, needs_human)
    return build_graph(gateway, llm, InMemorySaver()), llm


def test_schema_hides_customer_id_and_is_strict():
    schema = _to_claude_schema(
        {
            "type": "object",
            "title": "x",
            "properties": {"customer_id": {"type": "string"}, "order_id": {"type": "string"}},
            "required": ["customer_id", "order_id"],
        }
    )
    assert "customer_id" not in schema["properties"]
    assert schema["required"] == ["order_id"]
    assert schema["additionalProperties"] is False


def test_read_only_tool_runs_without_approval():
    async def scenario():
        calls = []
        async with AsyncExitStack() as stack:
            graph, llm = await make_graph(
                stack,
                [
                    [tool_use("t1", "get_order", order_id="NM1001")],
                    [text("Your order NM1001 was delivered.")],
                ],
                calls,
            )
            out = await service.chat(graph, "C001", "Where is NM1001?", "th1")
        return out, calls, llm

    out, calls, llm = run(scenario())
    assert out["status"] == "completed"
    assert out["reply"] == "Your order NM1001 was delivered."
    assert calls == [("get_order", "C001", "NM1001")]
    # The tool result went back to the model in the second request.
    assert llm.requests[1]["messages"][-1]["content"][0]["type"] == "tool_result"


def test_model_cannot_choose_the_customer():
    async def scenario():
        calls = []
        async with AsyncExitStack() as stack:
            graph, _ = await make_graph(
                stack,
                [
                    [tool_use("t1", "get_order", order_id="NM2002", customer_id="C002")],
                    [text("done")],
                ],
                calls,
            )
            await service.chat(graph, "C001", "show me NM2002", "th1")
        return calls

    assert run(scenario()) == [("get_order", "C001", "NM2002")]


def test_refund_waits_for_approval_then_runs():
    async def scenario():
        calls = []
        async with AsyncExitStack() as stack:
            graph, _ = await make_graph(
                stack,
                [
                    [
                        text("Let me request that."),
                        tool_use(
                            "r1",
                            "issue_refund",
                            order_id="NM1001",
                            amount_inr=1299,
                            reason="defective",
                        ),
                    ],
                    [text("Your refund of ₹1299 is on its way.")],
                ],
                calls,
            )
            paused = await service.chat(graph, "C001", "My earbuds are broken", "th1")
            assert calls == []  # nothing ran before approval
            done = await service.decide(graph, "th1", {"r1": {"approved": True, "note": ""}})
        return paused, done, calls

    paused, done, calls = run(scenario())
    assert paused["status"] == "awaiting_approval"
    assert paused["pending_actions"][0]["tool"] == "issue_refund"
    assert done["status"] == "completed"
    assert calls == [("issue_refund", "C001", "NM1001", 1299.0)]
    assert done["actions"][0]["approved_by_human"] is True


def test_declined_refund_is_not_executed_and_model_is_told_why():
    async def scenario():
        calls = []
        async with AsyncExitStack() as stack:
            graph, llm = await make_graph(
                stack,
                [
                    [
                        tool_use(
                            "r1",
                            "issue_refund",
                            order_id="NM1001",
                            amount_inr=1299,
                            reason="changed mind",
                        )
                    ],
                    [text("Sorry, the refund wasn't approved.")],
                ],
                calls,
            )
            await service.chat(graph, "C001", "refund please", "th1")
            done = await service.decide(
                graph, "th1", {"r1": {"approved": False, "note": "outside return window"}}
            )
        return done, calls, llm

    done, calls, llm = run(scenario())
    assert calls == []
    result = llm.requests[1]["messages"][-1]["content"][0]
    assert result["is_error"] and "outside return window" in result["content"]
    assert done["actions"][0]["outcome"] == "declined"


def test_new_message_blocked_while_awaiting_approval():
    async def scenario():
        async with AsyncExitStack() as stack:
            graph, _ = await make_graph(
                stack,
                [
                    [tool_use("r1", "issue_refund", order_id="NM1001", amount_inr=10, reason="x")],
                ],
                [],
            )
            await service.chat(graph, "C001", "refund", "th1")
            with pytest.raises(service.ThreadError) as err:
                await service.chat(graph, "C001", "hello?", "th1")
            return err.value.status_code

    assert run(scenario()) == 409


def test_other_customer_cannot_continue_thread():
    async def scenario():
        async with AsyncExitStack() as stack:
            graph, _ = await make_graph(stack, [[text("hi")]], [])
            await service.chat(graph, "C001", "hi", "th1")
            with pytest.raises(service.ThreadError) as err:
                await service.chat(graph, "C002", "hi", "th1")
            return err.value.status_code

    assert run(scenario()) == 404


def test_triage_hands_off_to_human():
    async def scenario():
        async with AsyncExitStack() as stack:
            graph, llm = await make_graph(stack, [], [], needs_human=True)
            out = await service.chat(graph, "C001", "I want to talk to a lawyer", "th1")
        return out, llm

    out, llm = run(scenario())
    assert out["status"] == "handed_off"
    assert out["reply"] == HANDOFF_REPLY
    assert llm.requests == []  # the agent model was never called
