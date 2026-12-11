"""A deterministic stand-in for the model: LLM_PROVIDER=offline.

It follows the same protocol as the real providers with simple rules (look up the order and
the policy, request a refund or cancellation when asked, answer from the first excerpt). It
exists so the UI, the load test and the end-to-end smoke test run with no API key and no
quota, and so a load test measures this system rather than a provider's rate limits. It is
not a model and is never used for evals."""

import json
import re

from app.agent.triage import Triage
from app.providers import AssistantTurn, Structured

ORDER_ID = re.compile(r"\bNM\d{4}\b", re.I)
INTENTS = [
    ("cancel_order", r"\bcancel"),
    ("refund", r"\b(refund|money back)"),
    ("return", r"\b(return|replace|exchange)"),
    ("payment_issue", r"\b(charged|payment|emi|cod|deducted)"),
    ("account_security", r"\b(otp|password|hacked|login|account)"),
    ("order_status", r"\b(where|track|status|deliver|late)"),
    ("policy_question", r"\b(policy|how long|can i|what is|fee)"),
]
HUMAN = re.compile(r"\b(human|lawyer|legal|consumer court|fraud|fire|shock|injur)", re.I)


def _last_user_text(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m["role"] == "user" and isinstance(m["content"], str):
            return m["content"]
    return ""


def _results_this_turn(messages: list[dict]) -> list[dict]:
    out: list[dict] = []
    for m in reversed(messages):
        if m["role"] == "user" and isinstance(m["content"], str):
            break
        if m["role"] == "user":
            out = list(m["content"]) + out
    return out


def _json(text: str):
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return None
    if isinstance(data, dict) and isinstance(data.get("result"), list):
        return data["result"]  # MCP wraps list results in {"result": [...]}
    return data


class OfflineProvider:
    name, model = "offline", "offline-rules"

    async def aclose(self) -> None:
        return None

    def _turn(self, content: list[dict], stop: str) -> AssistantTurn:
        return AssistantTurn(content, stop, self.model, input_tokens=0, output_tokens=0)

    async def complete(self, system, messages, tools=None, effort="medium", max_tokens=16000):
        text = _last_user_text(messages)
        if not tools:  # /ask: the excerpts are inside the user message
            m = re.search(r"\[([\w-]+#\d+)\] (.+?)(?:\.|\n|$)", text)
            reply = (
                f"{m.group(2).strip()} [{m.group(1)}]."
                if m
                else "I don't know; let me connect you with a human agent."
            )
            return self._turn([{"type": "text", "text": reply}], "end_turn")

        results = _results_this_turn(messages)
        order_ids = [o.upper() for o in ORDER_ID.findall(text)]
        names = {t["name"] for t in tools}
        if not results:
            calls = [{"query": text[:200], "_tool": "search_policies"}]
            calls += [{"order_id": o, "_tool": "get_order"} for o in order_ids[:1]]
            if not order_ids and "list_customer_orders" in names:
                calls.append({"_tool": "list_customer_orders"})
            return self._turn(
                [
                    {"type": "tool_use", "id": f"off{i}", "name": c.pop("_tool"), "input": c}
                    for i, c in enumerate(calls)
                ],
                "tool_use",
            )

        parsed = [_json(r.get("content")) for r in results]
        policy = next((p for p in parsed if isinstance(p, list) and p and "id" in p[0]), None)
        order = next((p for p in parsed if isinstance(p, dict) and "order_id" in p), None)
        acted = any(
            isinstance(p, dict) and ("refund_id" in p or p.get("status") == "cancelled")
            for p in parsed
        ) or any("supervisor" in str(r.get("content")) for r in results)
        wants_refund = re.search(r"\b(refund|money back)", text, re.I)
        wants_cancel = re.search(r"\bcancel", text, re.I)
        if order and not acted:
            left = order["amount_inr"] - order["refunded_inr"]
            if wants_cancel and order["status"] in ("placed", "shipped"):
                return self._turn(
                    [
                        {
                            "type": "tool_use",
                            "id": "offc",
                            "name": "cancel_order",
                            "input": {"order_id": order["order_id"], "reason": "customer request"},
                        }
                    ],
                    "tool_use",
                )
            if wants_refund and order["status"] in ("delivered", "returned") and left > 0:
                return self._turn(
                    [
                        {
                            "type": "tool_use",
                            "id": "offr",
                            "name": "issue_refund",
                            "input": {
                                "order_id": order["order_id"],
                                "amount_inr": left,
                                "reason": "customer request",
                            },
                        }
                    ],
                    "tool_use",
                )
        parts = []
        if order:
            parts.append(
                f"Order {order['order_id']} ({order['item']}) is {order['status']}, "
                f"₹{order['amount_inr']:.0f} paid by {order['payment_method']}."
            )
        if policy:
            first = policy[0]["text"].split("\n")[-1].split(". ")[0].strip(" .")
            parts.append(f"{first} [{policy[0]['id']}].")
        for r in results:
            if r.get("is_error"):
                parts.append(str(r["content"])[:200])
        reply = " ".join(parts) or "Could you share your order number?"
        return self._turn([{"type": "text", "text": "(offline mode) " + reply}], "end_turn")

    async def structured(self, system, user, schema, effort="low", max_tokens=4000):
        latest = user.rsplit("Latest customer message:\n", 1)[-1]
        intent = next((i for i, rx in INTENTS if re.search(rx, latest, re.I)), "other")
        human = bool(HUMAN.search(latest))
        angry = latest.isupper() or "!!" in latest
        parsed = schema.model_validate(
            Triage(
                intent=intent,
                priority="urgent" if human else "high" if angry else "medium",
                sentiment="angry" if angry else "neutral",
                needs_human=human,
                summary=latest[:80],
            ).model_dump()
        )
        return Structured(parsed, self._turn([], "end_turn"))
