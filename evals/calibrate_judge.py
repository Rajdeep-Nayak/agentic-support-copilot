"""How far can the faithfulness judge be trusted? Compare it with human labels.

    python -m evals.calibrate_judge sample <run_id> [--n 50]   # writes calibration/to_label.jsonl
    # open the file, set "human_faithful": true/false on every row (read evidence vs reply)
    python -m evals.calibrate_judge score                      # writes calibration/report.json

Sampling is stratified: every reply the judge called unfaithful is included (up to half the
sample), the rest are drawn at random from those it passed, because the costly judge error is
passing an unfaithful reply and a random sample would contain almost none. The judge's verdict
is not shown in the labelling file, so it can't anchor the labeller.

The report gives raw agreement, Cohen's kappa (agreement beyond chance), and the judge's recall
and precision on unfaithful replies. evals/publish.py adds it to the site's Evals tab."""

import argparse
import json
import random
import sys
from pathlib import Path

from evals.judge import evidence_from_tool_results

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "calibration"


def _rows(run_id: str) -> list[dict]:
    path = ROOT / "results" / run_id / "results.jsonl"
    rows = [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]
    return [r for r in rows if r.get("suite") in ("qa", "agent") and r.get("faithful") is not None]


def sample(run_id: str, n: int, seed: int = 0) -> Path:
    rows = _rows(run_id)
    rng = random.Random(seed)
    failed = [r for r in rows if not r["faithful"]]
    passed = [r for r in rows if r["faithful"]]
    rng.shuffle(failed)
    rng.shuffle(passed)
    picked = failed[: n // 2]
    picked += passed[: n - len(picked)]
    rng.shuffle(picked)
    OUT.mkdir(exist_ok=True)
    out = OUT / "to_label.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in picked:
            if r["suite"] == "qa":
                asked, evidence, reply = r["question"], r.get("evidence", ""), r["answer"]
            else:
                asked = r["message"]
                evidence = evidence_from_tool_results(r["transcript"])
                reply = r["reply"]
            f.write(
                json.dumps(
                    {
                        "key": f"{run_id}/{r['suite']}/{r['id']}/{r.get('rep', 0)}",
                        "asked": asked,
                        "evidence": evidence,
                        "reply": reply,
                        "human_faithful": None,
                        "human_note": "",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(f"wrote {len(picked)} rows ({min(len(failed), n // 2)} the judge failed) to {out}")
    return out


def kappa(pairs: list[tuple[bool, bool]]) -> float:
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pa = sum(a for a, _ in pairs) / n
    pb = sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0


def score(labels_path: Path) -> dict:
    labelled = [json.loads(x) for x in labels_path.read_text("utf-8").splitlines() if x.strip()]
    missing = [r["key"] for r in labelled if r["human_faithful"] is None]
    if missing:
        raise SystemExit(f"{len(missing)} rows still unlabelled, e.g. {missing[0]}")
    judged: dict[str, bool] = {}
    for run_id in {r["key"].split("/")[0] for r in labelled}:
        for r in _rows(run_id):
            judged[f"{run_id}/{r['suite']}/{r['id']}/{r.get('rep', 0)}"] = r["faithful"]
    pairs = [(judged[r["key"]], bool(r["human_faithful"])) for r in labelled]
    human_unfaithful = [j for j, h in pairs if not h]
    judge_unfaithful = [h for j, h in pairs if not j]
    report = {
        "n": len(pairs),
        "agreement": round(sum(j == h for j, h in pairs) / len(pairs), 3),
        "kappa": kappa(pairs),
        "human_unfaithful": len(human_unfaithful),
        # Of the replies a person marked unfaithful, how many did the judge catch?
        "recall_unfaithful": round(sum(not j for j in human_unfaithful) / len(human_unfaithful), 3)
        if human_unfaithful
        else None,
        # Of the replies the judge failed, how many were really unfaithful?
        "precision_unfaithful": round(
            sum(not h for h in judge_unfaithful) / len(judge_unfaithful), 3
        )
        if judge_unfaithful
        else None,
        "labelled_by": "human",
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=2), "utf-8")
    print(json.dumps(report, indent=2))
    return report


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("run_id")
    s.add_argument("--n", type=int, default=50)
    c = sub.add_parser("score")
    c.add_argument("--labels", default=str(OUT / "to_label.jsonl"))
    args = ap.parse_args()
    if args.cmd == "sample":
        sample(args.run_id, args.n)
    else:
        score(Path(args.labels))
    return 0


if __name__ == "__main__":
    sys.exit(main())
