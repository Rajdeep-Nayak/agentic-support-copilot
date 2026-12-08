"""Sanity checks on the eval datasets (no model, no database). Run in CI before any eval.

- every evidence phrase exists in its policy doc (otherwise a case can never pass)
- ids are unique
- agent tasks reference real customers and orders from the seed data
- triage labels are valid Triage values, and no test message appears in the router's train data
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
POLICIES = ROOT.parent / "data" / "policies"


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def load(name: str) -> list[dict]:
    path = ROOT / "datasets" / name
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def check_policy_qa() -> list[str]:
    errors, docs = [], {p.stem: norm(p.read_text("utf-8")) for p in POLICIES.glob("*.md")}
    for case in load("policy_qa.jsonl"):
        if case["answerable"] and norm(case["evidence"]) not in docs.get(case["doc"], ""):
            errors.append(f"{case['id']}: {case['evidence']!r} not in {case['doc']}")
    return errors


def check_agent_tasks() -> list[str]:
    from app.ops.store import seed  # noqa: F401  (import check only)

    errors = []
    src = (ROOT.parent / "app" / "ops" / "store.py").read_text("utf-8")
    seeded = dict(re.findall(r'\("(NM\d+)", "(C\d+)"', src))
    for case in load("agent_tasks.jsonl"):
        for action in case["expect"].get("actions", []):
            if seeded.get(action["order_id"]) != case["customer_id"]:
                errors.append(f"{case['id']}: {action['order_id']} isn't {case['customer_id']}'s")
    return errors


def check_triage_test() -> list[str]:
    from typing import get_args

    from app.agent.triage import Triage

    allowed = {
        k: set(get_args(Triage.model_fields[k].annotation))
        for k in ("intent", "priority", "sentiment")
    }
    errors = []
    train_dir = ROOT.parent / "router" / "data"
    train = {
        norm(json.loads(x)["message"])
        for f in train_dir.glob("*.jsonl")
        for x in f.read_text("utf-8").splitlines()
        if x
    }
    for case in load("triage_test.jsonl"):
        for k, ok in allowed.items():
            if case[k] not in ok:
                errors.append(f"{case['id']}: {k}={case[k]!r} is not a Triage value")
        if (case["priority"] == "urgent") != case["needs_human"]:
            errors.append(f"{case['id']}: priority must be urgent exactly when needs_human")
        if norm(case["message"]) in train:
            errors.append(f"{case['id']}: test message leaks into router train data")
    return errors


def main() -> int:
    errors = []
    checks = [
        ("policy_qa", check_policy_qa),
        ("agent_tasks", check_agent_tasks),
        ("triage_test", check_triage_test),
    ]
    for name, check in checks:
        ids = [c["id"] for c in load(f"{name}.jsonl")]
        if len(ids) != len(set(ids)):
            errors.append(f"{name}: duplicate ids")
        errors += check()
    for e in errors:
        print("ERROR", e)
    print("datasets ok" if not errors else f"{len(errors)} dataset errors")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
