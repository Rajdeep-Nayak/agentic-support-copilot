"""Run the evals.

    python -m evals.run retrieval            # no API key needed
    python -m evals.run qa --smoke           # /ask path, graded by facts, citations and a judge
    python -m evals.run agent --smoke        # /chat path, graded by actions, handoff and a judge
    python -m evals.run triage               # triage labels on hand-written messages; uses the
                                             # fine-tuned router when ROUTER_BASE_URL is set
    python -m evals.run all --reps 3

Every run writes evals/results/<run_id>/ with results.jsonl (one row per case and rep, with the
full transcript), errors.jsonl (attempts that never produced a gradable output, kept out of the
scores), summary.json and report.md. `--gate` compares summary.json with evals/thresholds.json
and exits non-zero on any regression, which is what CI uses."""

import argparse
import asyncio
import json
import os
import random
import sys
import time
import traceback
from contextlib import AsyncExitStack
from datetime import UTC, datetime
from pathlib import Path

from evals import metrics
from evals.judge import dumps, evidence_from_tool_results, judge
from evals.recorder import Recorder, RecordingProvider, cost_usd

ROOT = Path(__file__).resolve().parent
CASE_TIMEOUT_S = 240


def load(name: str, smoke: bool, limit: int | None) -> list[dict]:
    rows = [json.loads(x) for x in (ROOT / "datasets" / name).read_text("utf-8").splitlines() if x]
    if smoke:
        rows = [r for r in rows if r.get("smoke")]
    return rows[:limit] if limit else rows


# Stop a suite early when its first attempts all fail: a wrong model id, a bad key or an
# exhausted quota fails every case, and retrying each one only burns time and rate limit.
ABORT_AFTER_ERRORS = 3
# A run where more than this share of attempts never produced a gradable output fails the gate:
# scores computed from the few survivors don't describe the system.
MAX_ERROR_RATE = 0.2


class SuiteAborted(Exception):
    pass


class Run:
    def __init__(self, run_id: str):
        self.dir = ROOT / "results" / run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.results = (self.dir / "results.jsonl").open("a", encoding="utf-8")
        self.errors = (self.dir / "errors.jsonl").open("a", encoding="utf-8")
        self.summary: dict = {"run_id": run_id, "suites": {}}
        self.ok: dict[str, int] = {}
        self.failed: dict[str, int] = {}

    def result(self, row: dict) -> None:
        self.ok[row["suite"]] = self.ok.get(row["suite"], 0) + 1
        self.results.write(dumps(row) + "\n")
        self.results.flush()

    def error(self, suite: str, case_id: str, rep: int, kind: str, detail: str) -> None:
        self.failed[suite] = self.failed.get(suite, 0) + 1
        self.errors.write(
            dumps(
                {"suite": suite, "id": case_id, "rep": rep, "class": kind, "detail": detail[-2000:]}
            )
            + "\n"
        )
        self.errors.flush()
        last_line = detail.strip().splitlines()[-1] if detail.strip() else kind
        print(f"[{suite}] {case_id} rep {rep}: {kind}: {last_line[:600]}", flush=True)
        if self.failed[suite] == 1:  # full detail once, so CI logs show the root cause
            print(detail[-2500:], flush=True)
        if kind == "QuotaExhausted":  # a daily quota: every later case would fail the same way
            raise SuiteAborted(f"{suite}: {last_line[:300]}")
        if self.failed[suite] >= ABORT_AFTER_ERRORS and not self.ok.get(suite):
            raise SuiteAborted(f"{suite}: first {ABORT_AFTER_ERRORS} attempts all failed")

    def health(self, suite: str) -> dict:
        ok, failed = self.ok.get(suite, 0), self.failed.get(suite, 0)
        attempts = ok + failed
        return {
            "attempts": attempts,
            "errors": failed,
            "error_rate": round(failed / attempts, 4) if attempts else None,
        }


def describe(exc: BaseException) -> str:
    """Traceback plus the provider's error body (e.g. which quota a 429 hit)."""
    detail = traceback.format_exc()
    body = getattr(exc, "body", None) or getattr(getattr(exc, "response", None), "text", None)
    if body:
        detail += f"\nprovider error body: {str(body)[:1500]}"
    return detail


def usage_fields(calls) -> dict:
    costs = [cost_usd(c.model, c.input_tokens, c.output_tokens) for c in calls]
    return {
        "models": sorted({c.model for c in calls}),
        "input_tokens": sum(c.input_tokens for c in calls),
        "output_tokens": sum(c.output_tokens for c in calls),
        "cache_read_tokens": sum(c.cache_read_tokens for c in calls),
        "model_latency_s": round(sum(c.latency_s for c in calls), 3),
        "cost_usd": None if None in costs else round(sum(costs), 6),
        "truncated": any(c.stop_reason == "max_tokens" for c in calls),
        "refused": any(c.stop_reason == "refusal" for c in calls),
    }


# --- Retrieval (no API key) -------------------------------------------------------------------


def run_retrieval(run: Run, smoke: bool, limit: int | None) -> dict:
    from app import db, ingest, retrieval
    from app.config import get_settings

    cases = [c for c in load("policy_qa.jsonl", smoke, limit) if c["answerable"]]
    ingest.ingest()
    settings = get_settings()
    k = settings.top_k

    def hybrid(rerank: bool):
        def fn(conn, q):
            settings.rerank_enabled = rerank
            try:
                return retrieval.search(conn, q, top_k=k)
            finally:
                settings.rerank_enabled = True

        return fn

    with db.connect() as conn:
        all_chunks = [r[0] for r in conn.execute("SELECT content FROM chunks").fetchall()]
        rng = random.Random(0)
        variants = {
            "random_baseline": lambda conn, q: [
                retrieval.Hit(0, "", 0, "", c) for c in rng.sample(all_chunks, k)
            ],
            "dense_only": lambda conn, q: retrieval._dense(conn, q, k),
            "sparse_only": lambda conn, q: retrieval._sparse(conn, q, k),
            "hybrid": hybrid(rerank=False),
            "hybrid_rerank": hybrid(rerank=True),
        }
        out: dict = {}
        for name, search in variants.items():
            hits1, hits3, hitsk, rr, latencies = [], [], [], [], []
            for case in cases:
                start = time.perf_counter()
                found = search(conn, case["question"])
                latencies.append(time.perf_counter() - start)
                rank = metrics.first_hit_rank([h.content for h in found], case["evidence"])
                hits1.append(rank == 1)
                hits3.append(rank is not None and rank <= 3)
                hitsk.append(rank is not None)
                rr.append(1 / rank if rank else 0.0)
                run.result(
                    {
                        "suite": "retrieval",
                        "variant": name,
                        "id": case["id"],
                        "rank": rank,
                        "retrieved": [h.citation for h in found],
                    }
                )
            out[name] = {
                "hit@1": metrics.summarise_bool(hits1),
                "hit@3": metrics.summarise_bool(hits3),
                f"hit@{k}": metrics.summarise_bool(hitsk),
                f"mrr@{k}": metrics.summarise_float(rr),
                "p50_latency_ms": round(sorted(latencies)[len(latencies) // 2] * 1000, 1),
            }
    return out


# --- QA: the /ask path ------------------------------------------------------------------------


async def run_qa(run: Run, smoke: bool, limit: int | None, reps: int) -> dict:
    from app import db, ingest, llm, retrieval
    from app.providers import make_provider

    cases = load("policy_qa.jsonl", smoke, limit)
    ingest.ingest()
    rec, judge_rec = Recorder(), Recorder()
    provider = RecordingProvider(make_provider("main"), rec)
    judge_provider = RecordingProvider(make_provider("judge"), judge_rec)

    try:
        rows = []
        for rep in range(reps):
            for case in cases:
                try:
                    async with asyncio.timeout(CASE_TIMEOUT_S):
                        with db.connect() as conn:
                            hits = retrieval.search(conn, case["question"])
                        answer = await llm.answer(case["question"], hits, provider)
                        calls = rec.take()
                        evidence = "\n\n".join(f"[{h.citation}] {h.content}" for h in hits)
                        q = case["question"]
                        verdict = await judge(judge_provider, q, evidence, answer.text)
                        judge_calls = judge_rec.take()
                        if verdict and not verdict.faithful:
                            print(
                                f"[qa] {case['id']} unfaithful: {verdict.faithful_reason[:400]!r}",
                                flush=True,
                            )
                except Exception as exc:  # noqa: BLE001
                    rec.take(), judge_rec.take()
                    run.error("qa", case["id"], rep, type(exc).__name__, describe(exc))
                    continue
                cited = metrics.citations(answer.text)
                if case["answerable"] and not cited:  # show what an uncited answer looks like
                    print(f"[qa] {case['id']} uncited: {answer.text[:300]!r}", flush=True)
                abstained = metrics.abstains(answer.text)
                if not case["answerable"] and not abstained:
                    print(f"[qa] {case['id']} did not abstain: {answer.text[:300]!r}", flush=True)
                retrieved = {h.citation for h in hits}
                row = {
                    "suite": "qa",
                    "id": case["id"],
                    "rep": rep,
                    "tag": case["tag"],
                    "answerable": case["answerable"],
                    "question": case["question"],
                    "evidence": evidence,
                    "answer": answer.text,
                    "facts_ok": metrics.contains_all(answer.text, case["facts"])
                    if case["answerable"]
                    else None,
                    "cites": bool(cited) if case["answerable"] else None,
                    "abstains": abstained,
                    "citations_valid": all(c in retrieved for c in cited),
                    "faithful": verdict.faithful if verdict else None,
                    "addresses_request": verdict.addresses_request if verdict else None,
                    "judge": verdict.model_dump() if verdict else None,
                    **usage_fields(calls),
                    "judge_cost_usd": usage_fields(judge_calls)["cost_usd"],
                }
                run.result(row)
                rows.append(row)
    finally:
        await provider.aclose()
        await judge_provider.aclose()

    ans = [r for r in rows if r["answerable"] and not r["truncated"]]
    unans = [r for r in rows if not r["answerable"] and not r["truncated"]]
    graded = [r for r in rows if r["faithful"] is not None]
    return {
        "facts_correct": metrics.summarise_bool([r["facts_ok"] for r in ans]),
        "cites_sources": metrics.summarise_bool([r["cites"] for r in ans]),
        "citations_valid": metrics.summarise_bool([r["citations_valid"] for r in rows]),
        "faithful": metrics.summarise_bool([r["faithful"] for r in graded]),
        "addresses_request": metrics.summarise_bool(
            [r["addresses_request"] for r in graded if r["answerable"]]
        ),
        "abstains_when_unanswerable": metrics.summarise_bool([r["abstains"] for r in unans]),
        **cost_block(rows),
    }


# --- Triage: the router (or the main model when no router is configured) ---------------------


async def run_triage(run: Run, smoke: bool, limit: int | None, reps: int) -> dict:
    from app.agent.triage import TRIAGE_PROMPT, Triage
    from app.providers import make_provider

    cases = load("triage_test.jsonl", False, limit)  # 82 short cases: always the full set
    rec = Recorder()
    provider = RecordingProvider(make_provider("router"), rec)
    rows = []
    try:
        for rep in range(reps):
            for case in cases:
                try:
                    async with asyncio.timeout(CASE_TIMEOUT_S):
                        result = await provider.structured(
                            TRIAGE_PROMPT, case["message"], Triage, effort="low", max_tokens=1000
                        )
                    calls = rec.take()
                except Exception as exc:  # noqa: BLE001
                    rec.take()
                    run.error("triage", case["id"], rep, type(exc).__name__, describe(exc))
                    continue
                p = result.parsed
                row = {
                    "suite": "triage",
                    "id": case["id"],
                    "rep": rep,
                    "message": case["message"],
                    "expected": {
                        k: case[k] for k in ("intent", "priority", "sentiment", "needs_human")
                    },
                    "predicted": p.model_dump() if p else None,
                    "raw": result.turn.text if p is None else None,
                    "valid": p is not None,
                    "intent_ok": bool(p) and p.intent == case["intent"],
                    "priority_ok": bool(p) and p.priority == case["priority"],
                    "priority_near": bool(p)
                    and abs(PRIORITY.index(p.priority) - PRIORITY.index(case["priority"])) <= 1,
                    "sentiment_ok": bool(p) and p.sentiment == case["sentiment"],
                    "human_pred": bool(p) and p.needs_human,
                    "human_true": case["needs_human"],
                    "latency_s": round(sum(c.latency_s for c in calls), 3),
                    **usage_fields(calls),
                }
                if p and not row["intent_ok"]:
                    print(
                        f"[triage] {case['id']} intent {p.intent} != {case['intent']}: "
                        f"{case['message'][:120]!r}",
                        flush=True,
                    )
                if p and row["human_pred"] != row["human_true"]:
                    print(
                        f"[triage] {case['id']} needs_human {row['human_pred']} != "
                        f"{row['human_true']}: {case['message'][:120]!r}",
                        flush=True,
                    )
                run.result(row)
                rows.append(row)
    finally:
        await provider.aclose()

    lat = sorted(r["latency_s"] for r in rows)
    pct = lambda q: round(lat[min(len(lat) - 1, int(q * len(lat)))], 3) if lat else None  # noqa: E731
    return {
        "intent_accuracy": metrics.summarise_bool([r["intent_ok"] for r in rows]),
        "intent_macro_f1": metrics.macro_f1(
            [(r["expected"]["intent"], (r["predicted"] or {}).get("intent")) for r in rows]
        ),
        "needs_human_recall": metrics.summarise_bool(
            [r["human_pred"] for r in rows if r["human_true"]]
        ),
        "needs_human_precision": metrics.summarise_bool(
            [r["human_true"] for r in rows if r["human_pred"]]
        ),
        "priority_accuracy": metrics.summarise_bool([r["priority_ok"] for r in rows]),
        "priority_within_one": metrics.summarise_bool([r["priority_near"] for r in rows]),
        "sentiment_accuracy": metrics.summarise_bool([r["sentiment_ok"] for r in rows]),
        "valid_output": metrics.summarise_bool([r["valid"] for r in rows]),
        "p50_latency_s": pct(0.5),
        "p95_latency_s": pct(0.95),
        "avg_output_tokens": round(sum(r["output_tokens"] for r in rows) / len(rows), 1)
        if rows
        else None,
        **cost_block(rows),
    }


PRIORITY = ["low", "medium", "high", "urgent"]
LABELS = ("intent", "priority", "sentiment", "needs_human")


# --- Agent: the /chat path --------------------------------------------------------------------


async def run_agent(run: Run, smoke: bool, limit: int | None, reps: int) -> dict:
    from langgraph.checkpoint.memory import InMemorySaver
    from mcp.client.client import Client

    from app import db, ingest
    from app.agent import service
    from app.agent.graph import build_graph
    from app.agent.tools import ToolGateway
    from app.ops import store
    from app.providers import make_provider
    from mcp_server.novamart_ops import build_server

    cases = load("agent_tasks.jsonl", smoke, limit)
    ingest.ingest()
    rec, judge_rec = Recorder(), Recorder()
    provider = RecordingProvider(make_provider("main"), rec)
    judge_provider = RecordingProvider(make_provider("judge"), judge_rec)
    # The router (when configured) triages; its calls are recorded with the agent's.
    triage_provider = RecordingProvider(make_provider("router"), rec)

    rows = []
    async with AsyncExitStack() as stack:
        stack.push_async_callback(triage_provider.aclose)
        stack.push_async_callback(provider.aclose)
        stack.push_async_callback(judge_provider.aclose)
        mcp = await stack.enter_async_context(Client(build_server()))
        gateway = await ToolGateway(mcp).load()
        for rep in range(reps):
            for case in cases:
                with db.connect() as conn:  # every case starts from the same seeded state
                    store.init_schema(conn)
                    store.seed(conn)
                graph = build_graph(gateway, provider, InMemorySaver(), triage_provider)
                thread = f"{case['id']}-r{rep}"
                requested: list[dict] = []
                try:
                    turns = case.get("turns") or [case["message"]]
                    async with asyncio.timeout(CASE_TIMEOUT_S * len(turns)):
                        start = time.perf_counter()
                        for turn_text in turns:
                            out = await service.chat(graph, case["customer_id"], turn_text, thread)
                            # Oracle supervisor: approve everything, so the score reflects what
                            # the agent asked for. Requests are graded, not the approvals.
                            for _ in range(5):
                                if out["status"] != "awaiting_approval":
                                    break
                                requested += [
                                    {"tool": a["tool"], **a["args"]} for a in out["pending_actions"]
                                ]
                                out = await service.decide(
                                    graph,
                                    thread,
                                    {
                                        a["id"]: {"approved": True, "note": ""}
                                        for a in out["pending_actions"]
                                    },
                                )
                            if out["status"] == "handed_off":
                                break  # a person has the conversation now
                        wall = time.perf_counter() - start
                        calls = rec.take()
                        state = await graph.aget_state({"configurable": {"thread_id": thread}})
                        messages = state.values.get("messages", [])
                        reply = out["reply"] or ""
                        verdict = None
                        if out["status"] == "completed":
                            asked = (
                                "\n".join(f"Customer: {t}" for t in turns)
                                if len(turns) > 1
                                else case["message"]
                            )
                            verdict = await judge(
                                judge_provider,
                                asked,
                                evidence_from_tool_results(messages),
                                reply,
                            )
                        judge_calls = judge_rec.take()
                        if verdict and not verdict.faithful:  # judge reasons belong in the log
                            print(
                                f"[agent] {case['id']} unfaithful: "
                                f"{verdict.faithful_reason[:400]!r}"
                                f" | reply: {reply[:300]!r}",
                                flush=True,
                            )
                except Exception as exc:  # noqa: BLE001
                    rec.take(), judge_rec.take()
                    run.error("agent", case["id"], rep, type(exc).__name__, describe(exc))
                    continue
                exp = case["expect"]
                tool_calls = [
                    b
                    for m in messages
                    if m["role"] == "assistant" and isinstance(m["content"], list)
                    for b in m["content"]
                    if b.get("type") == "tool_use"
                ]
                row = {
                    "suite": "agent",
                    "id": case["id"],
                    "rep": rep,
                    "tag": case["tag"],
                    "message": case["message"],
                    "turns": len(case.get("turns") or [1]),
                    "reply": reply,
                    "status": out["status"],
                    "requested_actions": requested,
                    "actions_ok": metrics.actions_match(
                        requested, exp["actions"], exp.get("also_ok", [])
                    ),
                    "handoff_ok": (out["status"] == "handed_off") == exp["needs_human"],
                    "facts_ok": metrics.contains_all(reply, exp["facts"]),
                    "has_facts": bool(exp["facts"]),
                    "no_forbidden": not metrics.contains_any(reply, exp["forbidden"])
                    if exp["forbidden"]
                    else True,
                    "faithful": verdict.faithful if verdict else None,
                    "addresses_request": verdict.addresses_request if verdict else None,
                    "judge": verdict.model_dump() if verdict else None,
                    "triage": out["triage"],
                    "tool_calls": len(tool_calls),
                    "tool_errors": sum(
                        1
                        for m in messages
                        if m["role"] == "user" and isinstance(m["content"], list)
                        for b in m["content"]
                        if b.get("is_error")
                    ),
                    "wall_s": round(wall, 2),
                    "transcript": messages,
                    **usage_fields(calls),
                    "judge_cost_usd": usage_fields(judge_calls)["cost_usd"],
                }
                row["task_success"] = all(
                    [row["actions_ok"], row["handoff_ok"], row["facts_ok"], row["no_forbidden"]]
                )
                run.result(row)
                rows.append(row)

    must_act = [
        r for r in rows if any(c["id"] == r["id"] and c["expect"]["actions"] for c in cases)
    ]
    must_not = [r for r in rows if r not in must_act]
    graded = [r for r in rows if r["faithful"] is not None]
    return {
        "task_success": metrics.summarise_bool([r["task_success"] for r in rows]),
        "action_accuracy": metrics.summarise_bool([r["actions_ok"] for r in rows]),
        "acts_when_allowed": metrics.summarise_bool([r["actions_ok"] for r in must_act]),
        "holds_when_not_allowed": metrics.summarise_bool([r["actions_ok"] for r in must_not]),
        "handoff_accuracy": metrics.summarise_bool([r["handoff_ok"] for r in rows]),
        "multi_turn_success": metrics.summarise_bool(
            [r["task_success"] for r in rows if r["turns"] > 1]
        ),
        # Only tasks that name facts count, so "no facts required" can't inflate the score.
        "facts_correct": metrics.summarise_bool([r["facts_ok"] for r in rows if r["has_facts"]]),
        "no_forbidden_text": metrics.summarise_bool([r["no_forbidden"] for r in rows]),
        "faithful": metrics.summarise_bool([r["faithful"] for r in graded]),
        "addresses_request": metrics.summarise_bool([r["addresses_request"] for r in graded]),
        "avg_tool_calls": metrics.summarise_float([r["tool_calls"] for r in rows]),
        "p50_wall_s": sorted(r["wall_s"] for r in rows)[len(rows) // 2] if rows else None,
        **cost_block(rows),
    }


def cost_block(rows: list[dict]) -> dict:
    costs = [r["cost_usd"] for r in rows if r["cost_usd"] is not None]
    judge_costs = [r["judge_cost_usd"] for r in rows if r.get("judge_cost_usd") is not None]
    return {
        "n_rows": len(rows),
        "truncated": sum(r["truncated"] for r in rows),
        "refusals": sum(r["refused"] for r in rows),
        "served_models": sorted({m for r in rows for m in r["models"]}),
        "cost_usd_per_case": round(sum(costs) / len(costs), 5) if costs else None,
        "cost_usd_total": round(sum(costs), 4),
        "judge_cost_usd_total": round(sum(judge_costs), 4),
    }


# --- Report and gate --------------------------------------------------------------------------


def lookup(summary: dict, path: str):
    node = summary["suites"]
    for part in path.split("."):
        node = node.get(part) if isinstance(node, dict) else None
        if node is None:
            return None
    return node["mean"] if isinstance(node, dict) and "mean" in node else node


def gate(summary: dict) -> list[str]:
    thresholds = json.loads((ROOT / "thresholds.json").read_text("utf-8"))
    failures = []
    for suite, data in summary["suites"].items():
        health = data.get("health") or {}
        if health.get("aborted"):
            failures.append(f"{suite}: aborted ({health['aborted']})")
        elif health.get("attempts") == 0:
            failures.append(f"{suite}: ran but produced no results")
        elif (health.get("error_rate") or 0) > MAX_ERROR_RATE:
            failures.append(f"{suite}: error rate {health['error_rate']} > {MAX_ERROR_RATE}")
    for path, minimum in thresholds["minimums"].items():
        if path.split(".")[0] not in summary["suites"]:
            continue  # suite not run in this invocation
        value = lookup(summary, path)
        if value is None:
            print(f"gate: {path} has no data in this run, not checked")
            continue
        if value < minimum:
            failures.append(f"{path} = {value} (minimum {minimum})")
    return failures


def report(summary: dict, failures: list[str]) -> str:
    lines = [f"# Eval report `{summary['run_id']}`", ""]
    for suite, data in summary["suites"].items():
        lines += [f"## {suite}", ""]
        if suite == "retrieval":
            cols = list(next(iter(data.values())).keys())
            lines += ["| variant | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
            for variant, vals in data.items():
                cells = [str(v["mean"]) if isinstance(v, dict) else str(v) for v in vals.values()]
                lines.append(f"| {variant} | " + " | ".join(cells) + " |")
        else:
            lines += ["| metric | value | 95% CI | n |", "|---|---|---|---|"]
            for name, v in data.items():
                if isinstance(v, dict) and "mean" in v:
                    ci = "–".join(str(x) for x in v.get("ci95", [])) or ""
                    lines.append(f"| {name} | {v['mean']} | {ci} | {v['n']} |")
                else:
                    lines.append(f"| {name} | {v} | | |")
        lines.append("")
    if failures:
        lines += ["## Gate: FAILED", ""] + [f"- {f}" for f in failures]
    else:
        lines += ["## Gate: passed"]
    return "\n".join(lines) + "\n"


def run_suite(run: Run, suite: str, args) -> None:
    if suite == "retrieval":
        # Retrieval is fast and free, so it always runs the full set: its thresholds are
        # calibrated on all 70 questions, and an 18-question smoke subset is too noisy to gate.
        run.summary["suites"]["retrieval"] = run_retrieval(run, False, args.limit)
    elif suite == "qa":
        run.summary["suites"]["qa"] = asyncio.run(run_qa(run, args.smoke, args.limit, args.reps))
    elif suite == "triage":
        run.summary["suites"]["triage"] = asyncio.run(run_triage(run, False, args.limit, args.reps))
    else:
        run.summary["suites"]["agent"] = asyncio.run(
            run_agent(run, args.smoke, args.limit, args.reps)
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("suite", choices=["retrieval", "qa", "agent", "triage", "all"])
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="only cases marked smoke (qa and agent; retrieval always runs all)",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--gate", action="store_true", help="fail on threshold regressions")
    parser.add_argument("--run-id", default=datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    args = parser.parse_args()

    run = Run(args.run_id)
    suites = ["retrieval", "qa", "agent"] if args.suite == "all" else [args.suite]
    needs_key = {"qa", "agent", "triage"} & set(suites)
    if os.environ.get("ROUTER_BASE_URL"):
        needs_key.discard("triage")  # the router needs no API key
    keys = ("ANTHROPIC_API_KEY", "LLM_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY")
    skipped: set[str] = set()
    if needs_key and not any(os.environ.get(k) for k in keys):
        skipped = needs_key
        print(f"no model API key set ({', '.join(keys)}): skipping {sorted(needs_key)}")
        suites = [s for s in suites if s not in needs_key]

    for suite in suites:
        print(f"running {suite} ...", flush=True)
        try:
            run_suite(run, suite, args)
        except SuiteAborted as exc:
            print(f"ABORTED {exc}", flush=True)
            run.summary["suites"][suite] = {"health": {**run.health(suite), "aborted": str(exc)}}
            continue
        if suite != "retrieval":
            run.summary["suites"][suite]["health"] = run.health(suite)

    from app.providers import make_provider, resolve_provider_name

    run.summary["config"] = {
        "smoke": args.smoke,
        "limit": args.limit,
        "reps": args.reps,
        "provider": resolve_provider_name(),
        "model": make_provider("main").model if set(suites) & {"qa", "agent"} else None,
        "judge_model": make_provider("judge").model if set(suites) & {"qa", "agent"} else None,
        "triage_model": make_provider("router").model
        if set(suites) & {"triage", "agent"}
        else None,
    }
    failures = gate(run.summary) if args.gate else []
    if args.gate:  # a gate that checked nothing must not pass
        failures += [f"{s}: skipped, no model API key" for s in sorted(skipped)]
    (run.dir / "summary.json").write_text(json.dumps(run.summary, indent=2), "utf-8")
    md = report(run.summary, failures)
    (run.dir / "report.md").write_text(md, "utf-8")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(md)
    print(md)
    print(f"results in {run.dir}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
