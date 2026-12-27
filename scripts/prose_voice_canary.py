#!/usr/bin/env python3
"""Gate a prose-voice canary run at the configured 95% pass rate.

    python3 scripts/prose_voice_canary.py --results results.jsonl

The prose-voice canary is a fixed set of voice samples a checkpoint writes,
each graded pass or fail against the voice contract. If fewer than 95% pass,
the grader or the prompt is assumed broken — not the model — and no score
that rode along with the run can be trusted. The threshold lives once in
``selfforge/thresholds.py`` so the runner and its tests cannot drift apart.

Input
    --results   JSONL, one row per sample: {"passed": bool | null}. Use null
                for a sample that was not graded; an ungraded sample is not a
                pass. Extra keys (sample id, prose, grader note) are allowed.

The report goes to stdout as JSON. Exit status: 0 the canary is healthy
(pass rate >= 95%); 1 unhealthy, including an empty run; 2 bad input.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfforge import eval_signal  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Gate a prose-voice canary run at the configured pass-rate threshold")
    ap.add_argument("--results", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        report = eval_signal.prose_voice_canary_report(eval_signal.read_jsonl(args.results))
    except (OSError, ValueError) as e:
        ap.error(str(e))
    print(json.dumps(report, indent=2))
    if not report["healthy"]:
        print(
            f"refused: prose-voice canary passed {report['passed']} of {report['total']} samples "
            f"({report['pass_rate']:.1%}); the threshold is {report['threshold']:.0%} — "
            "the grader or prompt is broken, not the model",
            file=sys.stderr,
        )
    return 0 if report["healthy"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
