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


def _run(tmp_path, monkeypatch):
    from evals import run as R

    monkeypatch.setattr(R, "ROOT", tmp_path)
    (tmp_path / "thresholds.json").write_text('{"minimums": {"qa.faithful": 0.9}}')
    return R, R.Run("t")


def test_suite_aborts_when_first_attempts_all_fail(tmp_path, monkeypatch, capsys):
    import pytest

    R, run = _run(tmp_path, monkeypatch)
    run.error("qa", "a", 0, "NotFoundError", "Traceback...\nNotFoundError: model not found")
    run.error("qa", "b", 0, "NotFoundError", "x")
    with pytest.raises(R.SuiteAborted):
        run.error("qa", "c", 0, "NotFoundError", "x")
    assert "model not found" in capsys.readouterr().out  # root cause reaches the CI log


def test_no_abort_once_a_case_has_succeeded(tmp_path, monkeypatch):
    R, run = _run(tmp_path, monkeypatch)
    run.result({"suite": "qa"})
    for i in range(5):
        run.error("qa", str(i), 0, "Timeout", "x")
    assert run.health("qa") == {"attempts": 6, "errors": 5, "error_rate": 0.8333}


def test_gate_fails_on_errors_even_when_metrics_are_empty(tmp_path, monkeypatch):
    # Regression: a run where every case errored passed the gate because no metric had data.
    R, _ = _run(tmp_path, monkeypatch)
    aborted = {"suites": {"qa": {"health": {"attempts": 3, "errors": 3, "aborted": "x"}}}}
    assert R.gate(aborted)
    noisy = {
        "suites": {
            "qa": {
                "faithful": {"mean": 1.0},
                "health": {"attempts": 10, "errors": 5, "error_rate": 0.5},
            }
        }
    }
    assert any("error rate" in f for f in R.gate(noisy))
    healthy = {
        "suites": {
            "qa": {
                "faithful": {"mean": 0.95},
                "health": {"attempts": 10, "errors": 1, "error_rate": 0.1},
            }
        }
    }
    assert R.gate(healthy) == []


def test_daily_quota_aborts_immediately_even_after_successes(tmp_path, monkeypatch):
    import pytest

    R, run = _run(tmp_path, monkeypatch)
    run.result({"suite": "qa"})
    with pytest.raises(R.SuiteAborted, match="daily"):
        run.error("qa", "a", 0, "QuotaExhausted", "QuotaExhausted: daily quota used up")


def test_abstain_detector():
    assert metrics.abstains("I’m sorry, but I don’t have that information. Let me connect you.")
    assert metrics.abstains("That isn't covered in our policies; a human agent can help.")
    assert not metrics.abstains("We don't have a fee for that [shipping#2].")  # cites: answered
    assert not metrics.abstains("Yes, we deliver there in 5 to 10 days.")


def test_macro_f1():
    assert metrics.macro_f1([("a", "a"), ("b", "b")]) == 1.0
    assert metrics.macro_f1([("a", "b"), ("b", "a")]) == 0.0
    assert metrics.macro_f1([("a", "a"), ("a", None), ("b", "b")]) == round((2 / 3 + 1) / 2, 4)


def test_triage_suite_scores_an_oracle_perfectly(tmp_path, monkeypatch):
    import asyncio
    from pathlib import Path

    from app.agent.triage import Triage
    from app.providers import AssistantTurn, Structured

    data = Path(__file__).resolve().parent.parent / "evals/datasets/triage_test.jsonl"
    cases = {c["message"]: c for c in (json.loads(x) for x in data.read_text().splitlines())}
    R, run = _run(tmp_path, monkeypatch)

    class Oracle:
        name = model = "oracle"

        async def structured(self, system, user, schema, effort="low", max_tokens=4000):
            c = cases[user]
            labels = {k: c[k] for k in ("intent", "priority", "sentiment", "needs_human")}
            turn = AssistantTurn([], "end_turn", self.model, latency_s=0.01)
            return Structured(Triage(**labels, summary="x"), turn)

        async def aclose(self):
            pass

    monkeypatch.setattr("app.providers.make_provider", lambda role="main": Oracle())
    monkeypatch.setattr(R, "load", lambda name, smoke, limit: list(cases.values()))
    out = asyncio.run(R.run_triage(run, False, None, 1))
    assert out["intent_accuracy"]["mean"] == 1.0
    assert out["intent_macro_f1"] == 1.0
    assert out["needs_human_recall"]["mean"] == 1.0
    assert out["valid_output"]["mean"] == 1.0


def test_kappa_and_calibration_scoring(tmp_path, monkeypatch):
    from evals import calibrate_judge as cj

    assert cj.kappa([(True, True), (False, False)] * 5) == 1.0
    assert cj.kappa([(True, False), (False, True)] * 5) < 0

    run = tmp_path / "results" / "r1"
    run.mkdir(parents=True)
    rows = [
        {
            "suite": "qa",
            "id": f"q{i}",
            "rep": 0,
            "faithful": i % 3 != 0,
            "question": "q",
            "evidence": "e",
            "answer": "a",
        }
        for i in range(12)
    ]
    (run / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows), "utf-8")
    monkeypatch.setattr(cj, "ROOT", tmp_path)
    monkeypatch.setattr(cj, "OUT", tmp_path / "calibration")
    path = cj.sample("r1", 8)
    labelled = [json.loads(x) for x in path.read_text("utf-8").splitlines()]
    assert len(labelled) == 8 and all(r["human_faithful"] is None for r in labelled)
    assert "faithful" not in labelled[0]  # the judge's verdict isn't shown to the labeller
    truth = {f"r1/qa/{r['id']}/0": r["faithful"] for r in rows}
    for r in labelled:  # a human who agrees with the judge everywhere
        r["human_faithful"] = truth[r["key"]]
    path.write_text("\n".join(json.dumps(r) for r in labelled), "utf-8")
    report = cj.score(path)
    assert report["agreement"] == 1.0 and report["kappa"] == 1.0
    assert report["recall_unfaithful"] == 1.0
