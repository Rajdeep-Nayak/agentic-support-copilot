"""Publish eval results to the website's Evals tab.

    python -m evals.publish <run_id> [<run_id> ...]

Merges the suites of the given runs (later runs win for a suite they share) with the gate
thresholds, the judge calibration report (if present) and the load test, and writes
app/web/evals.json, which the site serves as is. Commit that file with the README table."""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEB = ROOT.parent / "app" / "web" / "evals.json"


def main(run_ids: list[str]) -> int:
    if not run_ids:
        print(__doc__)
        return 2
    suites: dict = {}
    config: dict = {}
    runs: dict = {}
    for run_id in run_ids:
        summary = json.loads((ROOT / "results" / run_id / "summary.json").read_text("utf-8"))
        for name, data in summary["suites"].items():
            if (data.get("health") or {}).get("aborted"):
                print(f"skipping {name} from {run_id}: the run aborted")
                continue
            suites[name] = data
            runs[name] = run_id
        config.update({k: v for k, v in (summary.get("config") or {}).items() if v})
    out = {
        "generated_at": datetime.now(UTC).isoformat(),
        "runs": runs,
        "config": config,
        "suites": suites,
        "thresholds": json.loads((ROOT / "thresholds.json").read_text("utf-8"))["minimums"],
        "notes": [],
    }
    calibration = ROOT / "calibration" / "report.json"
    if calibration.exists():
        out["judge_calibration"] = json.loads(calibration.read_text("utf-8"))
    load = ROOT.parent / "loadtest" / "results-offline-10users.json"
    if load.exists():
        out["load_test"] = json.loads(load.read_text("utf-8"))
    WEB.write_text(json.dumps(out, indent=2), "utf-8")
    print(f"wrote {WEB} with suites {sorted(suites)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
