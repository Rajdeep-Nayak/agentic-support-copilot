"""Load test: concurrent visitors running the real demo flow against a running server.

    python -m loadtest.run --base http://localhost:7860 --users 20 --duration 60

Each virtual user opens a demo session (its own sandbox), then loops: a policy question on
/ask, a streamed /chat turn that requests a refund, the supervisor's approval, and an orders
read. Start the server with LLM_PROVIDER=offline to measure this system (retrieval, MCP tool
calls, Postgres, checkpointing, streaming) rather than a model provider's latency and quota;
with a real model the same script measures the end-to-end experience.

Prints latency percentiles per step, throughput and errors, and writes them as JSON."""

import argparse
import asyncio
import json
import random
import statistics
import time
import uuid
from collections import defaultdict
from pathlib import Path

import httpx

QUESTIONS = [
    "How long does a UPI refund take?",
    "Can I return electronics after 10 days?",
    "What happens if my order is late?",
    "Is cash on delivery available for orders above 50000?",
]


class Stats:
    def __init__(self):
        self.lat: dict[str, list[float]] = defaultdict(list)
        self.errors: dict[str, int] = defaultdict(int)
        self.error_samples: dict[str, str] = {}

    def ok(self, name: str, seconds: float) -> None:
        self.lat[name].append(seconds)

    def fail(self, name: str, why: str) -> None:
        self.errors[name] += 1
        self.error_samples.setdefault(name, why[:300])

    def report(self, wall_s: float, users: int) -> dict:
        def pct(xs: list[float], q: float) -> float:
            xs = sorted(xs)
            return round(xs[min(len(xs) - 1, int(q * len(xs)))] * 1000, 1)

        steps = {
            name: {
                "n": len(xs),
                "p50_ms": pct(xs, 0.5),
                "p95_ms": pct(xs, 0.95),
                "p99_ms": pct(xs, 0.99),
                "mean_ms": round(statistics.fmean(xs) * 1000, 1),
            }
            for name, xs in sorted(self.lat.items())
            if xs
        }
        total = sum(len(x) for x in self.lat.values())
        failed = sum(self.errors.values())
        return {
            "users": users,
            "wall_s": round(wall_s, 1),
            "requests": total + failed,
            "errors": failed,
            "error_rate": round(failed / max(1, total + failed), 4),
            "throughput_rps": round((total + failed) / wall_s, 2),
            "steps": steps,
            "error_samples": self.error_samples,
        }


async def timed(stats: Stats, name: str, coro):
    start = time.perf_counter()
    try:
        result = await coro
    except Exception as exc:  # noqa: BLE001
        stats.fail(name, f"{type(exc).__name__}: {exc}")
        return None
    stats.ok(name, time.perf_counter() - start)
    return result


async def checked(response_coro):
    r = await response_coro
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
    return r


async def stream_turn(client: httpx.AsyncClient, path: str, body: dict, token: str) -> dict:
    """POST an SSE endpoint and return the final `done` payload."""
    headers = {"Authorization": f"Bearer {token}"}
    async with client.stream("POST", path, json=body, headers=headers) as r:
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code}: {(await r.aread())[:200]!r}")
        event, done = None, None
        async for line in r.aiter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: ") and event in ("done", "error"):
                data = json.loads(line[6:])
                if event == "error":
                    raise RuntimeError(data.get("message", "stream error"))
                done = data
    if done is None:
        raise RuntimeError("stream ended without a done event")
    return done


async def user(client: httpx.AsyncClient, stats: Stats, deadline: float) -> None:
    session = await timed(stats, "session", checked(client.post("/demo/session")))
    if session is None:
        return
    s = session.json()
    customer = next(c for c in s["customers"] if c["id"] == "C001")
    sup = {"Authorization": f"Bearer {s['supervisor_token']}"}
    auth = {"Authorization": f"Bearer {customer['token']}"}
    while time.monotonic() < deadline:
        await timed(
            stats,
            "ask",
            checked(client.post("/ask", json={"question": random.choice(QUESTIONS)})),
        )
        thread = f"load-{uuid.uuid4().hex[:12]}"
        msg = {"thread_id": thread, "message": "My earbuds NM1001 broke, I want my money back"}
        done = await timed(
            stats, "chat_turn", stream_turn(client, "/chat/stream", msg, customer["token"])
        )
        if done and done["status"] == "awaiting_approval":
            decisions = {
                a["id"]: {"approved": True, "args": {"amount_inr": 1}}
                for a in done["pending_actions"]
            }
            await timed(
                stats,
                "approve_turn",
                stream_turn(
                    client,
                    f"/threads/{thread}/decisions/stream",
                    {"decisions": decisions},
                    s["supervisor_token"],
                ),
            )
        await timed(stats, "orders", checked(client.get("/me/orders", headers=auth)))
        await timed(stats, "approvals", checked(client.get("/approvals", headers=sup)))


async def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--base", default="http://localhost:7860")
    ap.add_argument("--users", type=int, default=10)
    ap.add_argument("--duration", type=float, default=60, help="seconds")
    ap.add_argument("--out", default="loadtest/results.json")
    args = ap.parse_args()

    stats = Stats()
    limits = httpx.Limits(max_connections=args.users * 2)
    async with httpx.AsyncClient(base_url=args.base, timeout=120, limits=limits) as client:
        start = time.monotonic()
        deadline = start + args.duration
        await asyncio.gather(*(user(client, stats, deadline) for _ in range(args.users)))
        wall = time.monotonic() - start
    report = stats.report(wall, args.users)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), "utf-8")
    print(
        f"{args.users} users, {report['wall_s']} s, {report['requests']} requests, "
        f"{report['throughput_rps']} req/s, error rate {report['error_rate']}"
    )
    print(f"{'step':<14}{'n':>6}{'p50 ms':>10}{'p95 ms':>10}{'p99 ms':>10}")
    for name, v in report["steps"].items():
        print(f"{name:<14}{v['n']:>6}{v['p50_ms']:>10}{v['p95_ms']:>10}{v['p99_ms']:>10}")
    for name, why in report["error_samples"].items():
        print(f"error in {name}: {why}")


if __name__ == "__main__":
    asyncio.run(main())
