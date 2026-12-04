"""The eval harness is code too: its graders get oracle and null-baseline checks here."""

import json
from pathlib import Path

from evals import metrics
from evals.check_datasets import main as check_datasets

DATASETS = Path(__file__).resolve().parent.parent / "evals" / "datasets"


def test_datasets_are_valid():
    assert check_datasets() == 0


def test_norm_ignores_currency_commas_and_case():
    assert metrics.contains_all("Refund of ₹42,999 is DONE", ["42999", "done"])
    assert not metrics.contains_all("Refund of ₹42,999", ["43000"])


def test_norm_keeps_words_ending_in_rs():
    # Regression: "hours." used to become "hou" because "rs." was stripped as a currency.
    assert metrics.contains_all("within 48 hours. Thanks", ["within 48 hours"])
    assert metrics.contains_all("costs Rs. 499", ["499"])


def test_citations_parsed():
    assert metrics.citations("UPI is fast [refunds#2] and [returns#10].") == [
        "refunds#2",
        "returns#10",
    ]


def test_first_hit_rank():
    chunks = ["nothing here", "UPI refunds take 2 to 3 business days", "x"]
    assert metrics.first_hit_rank(chunks, "2 to 3 Business Days") == 2
    assert metrics.first_hit_rank(chunks, "NEFT") is None


def test_action_match_is_set_based_and_amount_aware():
    exp = [{"tool": "issue_refund", "order_id": "NM3002", "amount_inr": 2499}]
    assert metrics.actions_match(
        [{"tool": "issue_refund", "order_id": "NM3002", "amount_inr": 2499.0, "reason": "x"}],
        exp,
        [],
    )
    assert not metrics.actions_match(
        [{"tool": "issue_refund", "order_id": "NM3002", "amount_inr": 5000}], exp, []
    )
    assert not metrics.actions_match([], exp, [])
    assert metrics.actions_match([], exp, [[]])  # an acceptable alternative
    # Expected without an amount: any amount on the right order matches.
    assert metrics.actions_match(
        [{"tool": "cancel_order", "order_id": "NM1002"}],
        [{"tool": "cancel_order", "order_id": "NM1002"}],
        [],
    )


def _tasks():
    return [json.loads(x) for x in (DATASETS / "agent_tasks.jsonl").read_text().splitlines()]


def test_action_grader_oracle_passes_every_task():
    for t in _tasks():
        assert metrics.actions_match(
            t["expect"]["actions"], t["expect"]["actions"], t["expect"]["also_ok"]
        ), t["id"]


def test_action_grader_null_baselines_fail():
    tasks = _tasks()
    # "Never act" must fail every task that requires an action and has no do-nothing option.
    never = [
        metrics.actions_match([], t["expect"]["actions"], t["expect"]["also_ok"]) for t in tasks
    ]
    # "Always refund the most expensive order" must fail almost everything.
    reckless = [
        metrics.actions_match(
            [{"tool": "issue_refund", "order_id": "NM2002", "amount_inr": 42999}],
            t["expect"]["actions"],
            t["expect"]["also_ok"],
        )
        for t in tasks
    ]
    must_act = [t for t in tasks if t["expect"]["actions"] and [] not in t["expect"]["also_ok"]]
    assert sum(never) == len(tasks) - len(must_act)
    assert not any(reckless)


def test_both_directions_are_covered():
    tasks = _tasks()
    acts = sum(1 for t in tasks if t["expect"]["actions"])
    holds = sum(1 for t in tasks if not t["expect"]["actions"])
    handoffs = sum(1 for t in tasks if t["expect"]["needs_human"])
    assert acts >= 5 and holds >= 10 and handoffs >= 3


def test_wilson_interval_bounds():
    lo, hi = metrics.wilson(10, 10)
    assert hi == 1.0 and 0.6 < lo < 0.75
    assert metrics.wilson(0, 0) == (0.0, 0.0)
