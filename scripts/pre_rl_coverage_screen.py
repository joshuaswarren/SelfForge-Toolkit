#!/usr/bin/env python3
"""Pre-RL base-coverage screen: find tasks the starting policy never solves.

A binary-reward group with no success has zero advantage everywhere, so RL
rollouts on that task are generated and then thrown away. Run the starting
policy k or more times per task first, then route each task:

    rl               at least one pass: RL has something to reinforce
    sft_cold_start   zero passes in k or more graded attempts (pass@k = 0)
    needs_rollouts   zero passes, but fewer than k graded attempts

Zero passes do not prove that a task is impossible. For each such task the
report gives the 95% upper bound on the true pass rate: 0 of 8 only shows that
it is below about 31%, 0 of 32 below about 9%. Raise --k to tighten it.

This screen does not judge difficulty above zero. To also drop tasks that
always pass, apply ``prime_rl_icepop.pass_rate_curriculum_filter`` to the rl
output.

Background: https://www.primeintellect.ai/rl-glossary/cold-start

Inputs (JSONL)
    --tasks     one row per task with a unique "task_id"; rows are copied
                unchanged to the route files
    --rollouts  one row per attempt: {"task_id": str, "passed": bool | null,
                "model": str (optional)}. Use null for an attempt that was not
                graded (timeout, sandbox error). It is counted separately and
                never as a failure.

Exit status: 0 routed; 1 routed, but no task passed even once (check the grader
and the prompt format before spending SFT compute); 2 bad input.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

SCHEMA = "pre-rl-coverage-screen/1"
DEFAULT_K = 8
ROUTES = ("rl", "sft_cold_start", "needs_rollouts")


def zero_pass_upper95(attempts: int) -> float:
    """Exact one-sided 95% upper bound on the pass rate after 0 passes."""
    return 1.0 - 0.05 ** (1.0 / attempts) if attempts else 1.0


def screen(task_ids: Iterable[str], rollouts: Iterable[Mapping[str, Any]],
           k: int = DEFAULT_K) -> dict[str, Any]:
    """Count graded attempts per task and pick a route for each one."""
    from rl_release_gate import pass_at_k  # imports torch; read_jsonl users do not need it
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    counts: dict[str, dict[str, int]] = {}
    for task_id in task_ids:
        if not isinstance(task_id, str) or not task_id:
            raise ValueError(f"task_id must be a non-empty string, got {task_id!r}")
        if task_id in counts:
            raise ValueError(f"duplicate task_id {task_id!r}")
        counts[task_id] = {"attempts": 0, "passes": 0, "ungraded": 0}
    if not counts:
        raise ValueError("no tasks to screen")

    models: set[str | None] = set()
    for row in rollouts:
        task_id, passed = row.get("task_id"), row.get("passed")
        if task_id not in counts:
            raise ValueError(f"rollout for unknown task_id {task_id!r}")
        if "passed" not in row or not (passed is None or isinstance(passed, bool)):
            raise ValueError(f"{task_id}: 'passed' must be true, false or null")
        models.add(row.get("model"))
        if passed is None:
            counts[task_id]["ungraded"] += 1
        else:
            counts[task_id]["attempts"] += 1
            counts[task_id]["passes"] += passed
    if len(models) > 1:
        raise ValueError("rollouts mix models: "
                         + ", ".join(sorted(str(m) for m in models)))

    tasks = {}
    for task_id, c in counts.items():
        n, passes = c["attempts"], c["passes"]
        if passes:
            route = "rl"
        else:
            route = "sft_cold_start" if n >= k else "needs_rollouts"
        tasks[task_id] = {
            **c, "route": route,
            # Undefined below k attempts: the estimator would silently use n.
            "pass_at_k": pass_at_k(n, passes, k) if n >= k else None,
            "pass_rate_upper95": None if passes else zero_pass_upper95(n),
        }
    return {
        "schema": SCHEMA, "k": k, "model": next(iter(models), None),
        "counts": {r: sum(t["route"] == r for t in tasks.values()) for r in ROUTES},
        "ungraded_attempts": sum(c["ungraded"] for c in counts.values()),
        "any_pass": any(c["passes"] for c in counts.values()),
        "tasks": tasks,
    }


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{number}: {e}") from e
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            yield row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Route tasks the base model never solves to SFT before RL")
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--rollouts", type=Path, required=True)
    ap.add_argument("--k", type=int, default=DEFAULT_K,
                    help="graded attempts needed before zero passes counts as zero support")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        rows = list(read_jsonl(args.tasks))
        report = screen([r.get("task_id") for r in rows], read_jsonl(args.rollouts), args.k)
    except (OSError, ValueError) as e:
        ap.error(str(e))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for route in ROUTES:
        (args.out_dir / f"{route}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows
                    if report["tasks"][r["task_id"]]["route"] == route), encoding="utf-8")
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    c = report["counts"]
    print(f"{c['rl']} to RL, {c['sft_cold_start']} to SFT cold start, "
          f"{c['needs_rollouts']} need more rollouts -> {args.out_dir}")
    if not report["any_pass"]:
        print("no task passed even once: check the grader and the prompt format first",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
