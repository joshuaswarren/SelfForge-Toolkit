#!/usr/bin/env python3
"""Pick a Gen-7 multi-effort checkpoint from paired agent evals (workbook #331).

Training curves cannot show whether a shorter rollout still solves its task, so
each saved step runs the same benchmarks as the base model at every effort.
``--attempts`` holds one graded attempt per line. Agent timeouts are failures;
leave out attempts that the infrastructure broke:

    {"policy": "step-140", "benchmark": "terminal-bench-2.1", "effort": "low",
     "task_id": "build-17", "attempt": 0, "solved": true,
     "output_tokens": 9120, "tool_calls": 21}

Prints a JSON report. Exits 0 with a choice, 1 when no checkpoint is eligible
and 2 on bad input.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from bisect import bisect_right
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean, median

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gated_erl import paired_bootstrap_gate  # noqa: E402
from gen7_qwen4 import EFFORTS, MODES  # noqa: E402

SCHEMA = "gen7-checkpoint-select/1"
# Solve-rate points or token ratios this close are equal. One attempt moves a setting's rate by
# 100 / (tasks * attempts) points; sums of thirds differ by about 1e-14 with the tasks they fall on.
LEVEL = 1e-9
# The training step in a checkpoint's name: step-90, checkpoint-90, global_step90, ckpt_90, iter90.
STEP = re.compile(r"(?:step|checkpoint|ckpt|iter|iteration)[-_ =]?(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class Attempt:
    solved: bool
    output_tokens: int
    tool_calls: int


@dataclass(frozen=True)
class Setting:
    """One checkpoint against the base model on one benchmark at one effort."""

    benchmark: str
    effort: str
    tasks: int                 # tasks with every attempt graded for both models
    coverage: float            # share of the setting's known tasks that is
    delta: float | None        # mean solve rate minus the base's, in points
    lo: float | None           # 95% paired bootstrap interval of delta
    hi: float | None
    shared: int                # tasks both models solve at least once
    token_ratio: float | None  # output tokens per solved attempt, over the base's
    tool_ratio: float | None


def load_attempts(lines) -> dict:
    """``{policy: {(benchmark, effort): {task_id: [Attempt, ...]}}}``."""
    runs = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    seen = set()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as err:  # its own "line 1" counts within this line
            raise ValueError(f"line {number}: not JSON: {err}") from err
        if not isinstance(row, dict):
            raise ValueError(f"line {number}: malformed attempt")
        names = [row.get(k) for k in ("policy", "benchmark", "effort", "task_id")]
        counts = [row.get(k) for k in ("attempt", "output_tokens", "tool_calls")]
        # type() and not isinstance(): a JSON true is an int to isinstance.
        if (not all(isinstance(n, str) and n for n in names) or type(row.get("solved")) is not bool
                or any(type(n) is not int or n < 0 for n in counts)):
            raise ValueError(f"line {number}: malformed attempt")
        policy, benchmark, effort, task = names
        if effort not in EFFORTS:
            raise ValueError(f"line {number}: effort {effort!r} is not one of {EFFORTS}")
        if (*names, counts[0]) in seen:
            raise ValueError(f"line {number}: duplicate attempt")
        seen.add((*names, counts[0]))
        runs[policy][benchmark, effort][task].append(Attempt(row["solved"], *counts[1:]))
    return runs


def _complete(tasks: dict, n: int) -> set:
    if type(n) is not int or n < 1:
        raise ValueError("attempts_per_task must be a positive integer")
    if any(len(attempts) > n for attempts in tasks.values()):
        raise ValueError(f"a task has more than {n} attempts; pass --attempts-per-task")
    return {task for task, attempts in tasks.items() if len(attempts) == n}


def _per_solve(tasks: dict, shared: list, field: str) -> float:
    """Mean over tasks of the task's mean over its solved attempts, so each task counts once in both arms."""
    return fmean(fmean(getattr(a, field) for a in tasks[t] if a.solved) for t in shared)


def compare(base: dict, candidate: dict, benchmark: str, effort: str, known: int,
            attempts_per_task: int = 3) -> Setting:
    """Pair both arms on the tasks fully graded for both. ``known`` counts the setting's tasks."""
    tasks = sorted(_complete(base, attempts_per_task) & _complete(candidate, attempts_per_task))
    if not tasks:
        return Setting(benchmark, effort, 0, 0.0, None, None, None, 0, None, None)
    rate = [{t: fmean(a.solved for a in arm[t]) for t in tasks} for arm in (candidate, base)]
    gate = paired_bootstrap_gate(*rate, n_boot=2000)
    shared = [t for t in tasks if rate[0][t] and rate[1][t]]
    ratios = [None, None]
    if shared:
        for i, field in enumerate(("output_tokens", "tool_calls")):
            spent = _per_solve(base, shared, field)
            ratios[i] = _per_solve(candidate, shared, field) / spent if spent else None
    return Setting(benchmark, effort, len(tasks), len(tasks) / known, 100 * gate.diff,
                   100 * gate.lo, 100 * gate.hi, len(shared), *ratios)


def refusals(settings: list[Setting], mode: str, max_drop: float, min_coverage: float) -> list[str]:
    """Every reason a checkpoint may not ship. An empty list means eligible."""
    reasons = [] if settings else ["no setting was compared"]
    for s in settings:
        where = f"{s.benchmark}/{s.effort}"
        if not s.tasks or s.coverage < min_coverage:
            reasons.append(f"{where}: {s.coverage:.0%} of tasks graded for both models")
            continue
        # NaN fails every comparison below, so it would pass as eligible.
        if not all(math.isfinite(v) for v in (s.delta, s.lo, s.hi, s.token_ratio, s.tool_ratio) if v is not None):
            reasons.append(f"{where}: a measured value is not finite")
            continue
        if s.delta < -max_drop - LEVEL:
            reasons.append(f"{where}: solve rate {s.delta:+.1f} points")
        if s.hi < -LEVEL:
            reasons.append(f"{where}: solve rate interval [{s.lo:+.1f}, {s.hi:+.1f}] is below zero")
        if mode == "compression":
            for name, ratio in (("output tokens", s.token_ratio), ("tool calls", s.tool_ratio)):
                if ratio is None or ratio >= 1 - LEVEL:
                    reasons.append(f"{where}: no saving in {name} per solved attempt")
    return reasons


def _best(policies: list[str], value, sign: int = 1) -> list[str]:
    """The policies level with the largest ``sign * value``."""
    top = max(sign * value(p) for p in policies)
    return [p for p in policies if sign * value(p) >= top - LEVEL]


def _step_order(policy: str) -> tuple[int, int, list, str]:
    """Sort key that reads numbers as numbers: step-90 comes before step-100.

    Names that state a step come first, by that step: the 7 in ``gen7-final`` and the 1 in
    ``seed1-step-100`` are none. Then other names with a number, then those without, such as ``final``.
    The name itself comes last, so step-90 and step-090 have a fixed order too.
    """
    parts = [int(part) if i % 2 else part for i, part in enumerate(re.split(r"(\d+)", policy))]
    steps = STEP.findall(policy)
    if steps:
        return 0, int(steps[-1]), parts, policy
    return 1 if len(parts) > 1 else 2, 0, parts, policy


def select(results: dict[str, list[Setting]], mode: str, *, max_drop: float = 5.0,
           tie_points: float = 1.5, min_coverage: float = 0.9) -> dict:
    """Choose one checkpoint, or none.

    ``capability`` takes the best mean solve-rate change, then the smallest
    worst drop. ``compression`` needs fewer tokens and tool calls in every
    setting, then takes the fewest tokens within ``tie_points`` of the best
    mean. The three limits are our choice, set so that the published results
    of the Pi and OpenCode adapters lead to the released step 140 in both.

    Checkpoints still level after that go to the earliest step, and the rest
    are listed under ``tied``. Two values are level within ``LEVEL``, so
    neither rounding nor the order of ``results`` decides.
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode: {mode}")
    if not (0 <= max_drop < math.inf and 0 <= tie_points < math.inf and 0 <= min_coverage <= 1):
        raise ValueError("max_drop and tie_points must be finite and at least 0 and min_coverage between 0 and 1")
    table = {}
    for policy, settings in results.items():
        deltas = [s.delta for s in settings if s.delta is not None]
        ratios = [s.token_ratio for s in settings if s.token_ratio is not None]
        table[policy] = {
            "mean_delta": fmean(deltas) if deltas else None,
            "worst_delta": min(deltas, default=None),
            "mean_token_ratio": fmean(ratios) if ratios else None,
            "refused": refusals(settings, mode, max_drop, min_coverage),
            "settings": [asdict(s) for s in settings],
        }
    level = [p for p, row in table.items() if not row["refused"]]
    if not level:
        return {"chosen": None, "tied": [], "candidates": table}
    if mode == "compression":
        bar = max(table[p]["mean_delta"] for p in level) - tie_points
        level = [p for p in level if table[p]["mean_delta"] >= bar - LEVEL]
        level = _best(level, lambda p: table[p]["mean_token_ratio"], -1)
    for key in ("mean_delta", "worst_delta"):
        level = _best(level, lambda p: table[p][key])
    chosen, *tied = sorted(level, key=_step_order)
    return {"chosen": chosen, "tied": tied, "candidates": table}


def budget_curve(attempts: list[Attempt], budgets: list[int]) -> dict:
    """CDF of solves over output tokens: the share of all attempts solved within each budget.

    Failed attempts stay in the denominator, so the curve ends at the solve rate.
    """
    if not attempts:
        raise ValueError("a budget curve needs attempts")
    solved = [a for a in attempts if a.solved]
    tokens = sorted(a.output_tokens for a in solved)
    return {"attempts": len(attempts),
            "solved_within": {b: bisect_right(tokens, b) / len(attempts) for b in budgets},
            "solve_rate": len(solved) / len(attempts),
            "median_solved_tokens": median(tokens) if solved else None,
            "median_solved_tool_calls": median(a.tool_calls for a in solved) if solved else None}


def budget_curves(base: dict, candidate: dict, benchmark: str, budgets: list[int],
                  attempts_per_task: int = 3) -> dict:
    """Base and candidate curves at each effort, all on the tasks complete in every one of those runs."""
    arms = {"base": base, "candidate": candidate}
    tasks = set.intersection(*(_complete(arm.get((benchmark, e), {}), attempts_per_task)
                               for arm in arms.values() for e in EFFORTS))
    if not tasks:
        return {"tasks": 0}
    return {"tasks": len(tasks)} | {
        effort: {name: budget_curve([a for t in tasks for a in arm[benchmark, effort][t]], budgets)
                 for name, arm in arms.items()}
        for effort in EFFORTS}


def report(runs: dict, mode: str, *, base: str = "base", budgets: list[int],
           attempts_per_task: int = 3, **limits) -> dict:
    if base not in runs or len(runs) < 2:
        raise ValueError(f"need attempts for {base!r} and at least one checkpoint")
    # A negative budget reads as "nothing solved" for both models, and NaN as "everything solved".
    for budget in budgets:
        if type(budget) is not int or budget < 0:
            raise ValueError(f"a token budget must be a whole number of at least 0, got {budget!r}")
    benchmarks = sorted({benchmark for run in runs.values() for benchmark, _ in run})
    keys = [(benchmark, effort) for benchmark in benchmarks for effort in EFFORTS]
    known = {key: set().union(*(run.get(key, {}) for run in runs.values())) for key in keys}
    for key in keys:
        if not _complete(runs[base].get(key, {}), attempts_per_task):
            raise ValueError(f"no complete {base!r} task for {'/'.join(key)}")
    checkpoints = sorted(set(runs) - {base})
    results = {p: [compare(runs[base][key], runs[p].get(key, {}), *key, len(known[key]), attempts_per_task)
                   for key in keys] for p in checkpoints}
    chosen = select(results, mode, **limits)
    for policy, row in chosen["candidates"].items():
        row["budget_curves"] = {b: budget_curves(runs[base], runs[policy], b, budgets, attempts_per_task)
                                for b in benchmarks}
    return {"schema": SCHEMA, "mode": mode, "base": base, **chosen}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Pick a multi-effort checkpoint from paired agent evals")
    p.add_argument("--attempts", type=Path, required=True, help="JSONL, one graded attempt per line")
    p.add_argument("--mode", choices=MODES, required=True, help="the branch of the recipe that was trained")
    p.add_argument("--base", default="base", help="policy name of the base model")
    p.add_argument("--attempts-per-task", type=int, default=3)
    p.add_argument("--budgets", type=int, nargs="+", default=[10_000, 30_000, 100_000],
                   help="output-token budgets at which to read the solve CDF")
    p.add_argument("--max-drop", type=float, default=5.0, help="largest solve-rate drop in any setting, in points")
    p.add_argument("--tie-points", type=float, default=1.5,
                   help="compression: mean solve rates this close count as equal")
    p.add_argument("--min-coverage", type=float, default=0.9,
                   help="share of a setting's tasks that must be graded for both models")
    args = p.parse_args(argv)
    try:
        with args.attempts.open() as lines:
            out = report(load_attempts(lines), args.mode, base=args.base, budgets=args.budgets,
                         attempts_per_task=args.attempts_per_task, max_drop=args.max_drop,
                         tie_points=args.tie_points, min_coverage=args.min_coverage)
    # A count too large for a float, or JSON nested too deep. A traceback exits 1, which means "none is eligible".
    except (OSError, ValueError, OverflowError, RecursionError) as err:
        print(f"gen7_checkpoint_select: {err}", file=sys.stderr)
        return 2
    print(json.dumps(out, indent=1))
    return 0 if out["chosen"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
