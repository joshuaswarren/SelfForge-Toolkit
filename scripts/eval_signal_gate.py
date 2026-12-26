#!/usr/bin/env python3
"""Refuse an eval run whose controls, canaries or regression whitelist do not hold.

    python3 scripts/eval_signal_gate.py --suite suite.jsonl \
        --results results.jsonl --whitelist whitelist.json

Inputs
    --suite      JSONL, one row per case:
                 {"case_id": str, "kind": "case" | "control" | "canary"}
    --results    JSONL, one row per sample: {"case_id": str,
                 "passed": bool | null, "model": str (optional)}. Use null for
                 a sample that was not graded.
    --whitelist  JSON: {"schema": "selfforge-regression-whitelist/1",
                 "entries": [{"case_id": str, "caught_on": "YYYY-MM-DD",
                 "evidence": "https://... or a commit", "reason": str}]}

The report goes to stdout as JSON, each problem to stderr. The rules are in
``selfforge/eval_signal.py``. Expiry uses today's UTC date and has no override.

Exit status: 0 the run can be trusted; 1 refused; 2 bad input.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfforge import eval_signal  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check an eval run's controls, canaries and regression whitelist")
    ap.add_argument("--suite", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--whitelist", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        report = eval_signal.check(
            eval_signal.read_jsonl(args.suite), eval_signal.read_jsonl(args.results),
            eval_signal.read_json(args.whitelist), datetime.now(timezone.utc).date())
    except (OSError, ValueError) as e:
        ap.error(str(e))
    print(json.dumps(report, indent=2))
    for problem in report["problems"]:
        print(f"refused: {problem}", file=sys.stderr)
    return 0 if report["trusted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
