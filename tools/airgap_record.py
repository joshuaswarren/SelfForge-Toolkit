#!/usr/bin/env python3
"""Write the receipt that a scheduled five-component smoke commits, pass or fail.

    NEEDS='{"five-component-smoke": {"result": "success"}, "airgap-verdict": {"result": "success"}}' \\
      python3 tools/airgap_record.py airgap-verdict.json --out RECEIPT.json

Run in GitHub Actions: NEEDS is `toJSON(needs)`, and the run is read from the
GITHUB_* variables. The receipt is PASS only if both jobs succeeded and
tools/airgap_verdict.py gave all five projects a PASS with zero outbound calls.
Anything else, such as a verdict file that is missing, is a FAIL with the
reasons in `problems`. Prints one line for the commit message.

Exit codes: 0 the receipt was written, whatever it says; 2 bad arguments.
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from airgap_verdict import RECEIPTS, load

JOBS = ("five-component-smoke", "airgap-verdict")
VERDICT_SCHEMA = "selfforge-airgap-verdict/1"


def problems(jobs: dict, verdict: dict | None, unreadable: str | None) -> list[str]:
    """Every reason why this run is not a pass."""
    found = [f"job {name}: {result}" for name, result in jobs.items() if result != "success"]
    if verdict is None:
        return [*found, unreadable]
    if verdict.get("schema") != VERDICT_SCHEMA:
        return [*found, f"verdict schema is {verdict.get('schema')!r}, not {VERDICT_SCHEMA!r}"]
    components = verdict.get("components")
    components = components if isinstance(components, dict) else {}
    for name in RECEIPTS:
        row = components.get(name)
        if not isinstance(row, dict):
            found.append(f"{name}: not in the verdict")
        elif row.get("verdict") != "PASS" or row.get("problem"):
            found.append(f"{name}: {row.get('problem') or row.get('verdict')}")
        elif type(row.get("outbound_cloud_calls")) is not int or row["outbound_cloud_calls"]:  # type(): False == 0
            found.append(f"{name}: outbound_cloud_calls is {row.get('outbound_cloud_calls')!r}, not 0")
    calls = verdict.get("outbound_cloud_calls")
    if type(calls) is not int or calls:
        found.append(f"outbound_cloud_calls is {calls!r}, not 0")
    if verdict.get("verdict") != "PASS":
        found.append(f"the combined verdict is {verdict.get('verdict')!r}")
    return found


def receipt(needs: dict, path: Path, env: dict) -> dict:
    jobs = {name: needs.get(name, {}).get("result", "missing") for name in JOBS}
    verdict, unreadable = load(path)
    found = problems(jobs, verdict, unreadable)
    repository, run_id = env["GITHUB_REPOSITORY"], env["GITHUB_RUN_ID"]
    return {
        "schema": "selfforge-scheduled-airgap-receipt/1",
        "verdict": "FAIL" if found else "PASS",
        "outbound_cloud_calls": (verdict or {}).get("outbound_cloud_calls"),
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "repository": repository,
        "commit": env["GITHUB_SHA"],
        "event": env["GITHUB_EVENT_NAME"],
        "run_id": int(run_id),
        "run_attempt": int(env["GITHUB_RUN_ATTEMPT"]),
        "ci_run_url": f"https://github.com/{repository}/actions/runs/{run_id}",
        "jobs": jobs,
        "problems": found,
        "components": (verdict or {}).get("components"),
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("verdict", type=Path, metavar="VERDICT.json")
    parser.add_argument("--out", type=Path, required=True, metavar="RECEIPT.json")
    args = parser.parse_args(argv)
    result = receipt(json.loads(os.environ["NEEDS"]), args.verdict, os.environ)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{result['verdict']}: five-component smoke, {result['event']} run {result['run_id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
