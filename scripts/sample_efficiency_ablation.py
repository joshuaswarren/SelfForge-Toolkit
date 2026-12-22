#!/usr/bin/env python3
"""Fixed-budget causal-localization versus sparse-reward ablation (#16160/#16167).

Each training cell consumes exactly 100, 500, or 2,000 traces. Both arms use
identical nested trace selections and fresh learners; only credit assignment
changes. Sparse outcome reward copies the terminal binary outcome to every
step. Causal error localization targets only the annotated faulty steps as
errors and leaves correct steps with positive targets.

Input is JSONL containing OptBench-v5h (``v5-hld-*``) or OptBench-Apple
(``oa-*``) eval rows augmented with a ``steps`` list. Each step has a reusable
``action_id`` and a boolean ``causal_error``. Failed traces must contain at
least one causal error; successful traces cannot contain one. This clean-room
harness does not infer missing causal labels.

The default learner is a deterministic online action-value estimator, not a
neural benchmark. Metrics explicitly measure step-label recovery, not downstream
OptBench gains. Synthetic runs are CPU-only, download no weights, and exist to
validate the harness rather than claim a real OptBench improvement. Eval-row
``schema`` is optional because the emitters store it in run summaries; the
per-row ``dataset`` is required. Real JSONL runs require task-disjoint holdouts.

Usage:
    python3 scripts/sample_efficiency_ablation.py --synthetic
    python3 scripts/sample_efficiency_ablation.py \
        --train train.jsonl --holdout holdout.jsonl --output report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA = "selfforge-causal-sample-efficiency/1"
BUDGETS = (100, 500, 2000)
ARMS = ("causal_localization", "sparse_outcome")
V5H = "optbench-v5h"
APPLE = "optbench-apple"
V5H_TASK_ID = re.compile(r"^v5-hld-\d{3}$")
APPLE_TASK_ID = re.compile(r"^oa-(?:pub|hld|cfm)-\d{3}$")


@dataclass(frozen=True)
class Step:
    action_id: str
    causal_error: bool


@dataclass(frozen=True)
class Trace:
    trace_id: str
    task_id: str
    benchmark: str
    outcome: float
    steps: tuple[Step, ...]


def _benchmark(row: Mapping[str, Any]) -> str:
    task_id = row.get("task_id")
    if not isinstance(task_id, str):
        raise ValueError("task_id must be a string")
    if V5H_TASK_ID.fullmatch(task_id):
        if row.get("schema") not in (None, "optbench-v5-eval/1"):
            raise ValueError(f"{task_id}: wrong OptBench-v5h eval schema")
        if row.get("dataset") != "joshuaswarren/OptBench-v5":
            raise ValueError(f"{task_id}: OptBench-v5h row has the wrong dataset")
        return V5H
    if APPLE_TASK_ID.fullmatch(task_id):
        if row.get("schema") not in (None, "optbench-apple-eval/1"):
            raise ValueError(f"{task_id}: wrong OptBench-Apple eval schema")
        if row.get("dataset") != "joshuaswarren/OptBench-Apple":
            raise ValueError(f"{task_id}: OptBench-Apple row has the wrong dataset")
        return APPLE
    raise ValueError(f"{task_id!r}: not an OptBench-v5h or OptBench-Apple task id")


def _outcome(row: Mapping[str, Any]) -> float:
    value = row.get("outcome", row.get("reward"))
    if value is None:
        if isinstance(row.get("solved"), bool):
            value = row["solved"]
        elif row.get("verdict") in ("pass", "fail"):
            value = row["verdict"] == "pass"
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)) and math.isfinite(value) and value in (0, 1):
        return float(value)
    raise ValueError(
        "outcome must be a binary reward, solved bool, or pass/fail verdict"
    )


def trace_from_row(row: Mapping[str, Any], fallback_id: str) -> Trace:
    benchmark = _benchmark(row)
    outcome = _outcome(row)
    raw_steps = row.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        raise ValueError(f"{fallback_id}: steps must be a non-empty list")
    steps = []
    for index, raw in enumerate(raw_steps):
        if not isinstance(raw, Mapping):
            raise ValueError(f"{fallback_id}: step {index} must be an object")
        action_id = raw.get("action_id", raw.get("action"))
        if not isinstance(action_id, str) or not action_id.strip():
            raise ValueError(f"{fallback_id}: step {index} needs a non-empty action_id")
        if "causal_error" not in raw or not isinstance(raw["causal_error"], bool):
            raise ValueError(
                f"{fallback_id}: step {index} causal_error must be an explicit bool"
            )
        causal_error = raw["causal_error"]
        steps.append(Step(action_id.strip(), causal_error))
    if outcome == 0 and not any(step.causal_error for step in steps):
        raise ValueError(f"{fallback_id}: failed trace lacks a causal error step")
    if outcome == 1 and any(step.causal_error for step in steps):
        raise ValueError(
            f"{fallback_id}: successful trace cannot have a causal error step"
        )
    trace_id = row.get("trace_id", row.get("id", fallback_id))
    if not isinstance(trace_id, str) or not trace_id.strip():
        raise ValueError(f"{fallback_id}: trace_id must be a non-empty string")
    return Trace(
        trace_id.strip(), str(row["task_id"]), benchmark, outcome, tuple(steps)
    )


def load_traces(path: str | Path) -> list[Trace]:
    traces = []
    seen = set()
    for line_number, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        fallback = f"{path}:{line_number}"
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{fallback}: invalid JSON: {exc.msg}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{fallback}: expected a JSON object")
        trace = trace_from_row(row, fallback)
        if trace.trace_id in seen:
            raise ValueError(f"{fallback}: duplicate trace_id {trace.trace_id!r}")
        seen.add(trace.trace_id)
        traces.append(trace)
    if not traces:
        raise ValueError(f"{path}: no traces")
    return traces


def nested_plan(
    traces: Sequence[Trace], budgets: Sequence[int] = BUDGETS, seed: int = 0
) -> dict[int, list[int]]:
    ordered_budgets = tuple(sorted(set(budgets)))
    if not ordered_budgets or any(budget <= 0 for budget in ordered_budgets):
        raise ValueError("budgets must be positive")
    if ordered_budgets[-1] > len(traces):
        raise ValueError(
            f"pool of {len(traces)} traces cannot fill budget {ordered_budgets[-1]}"
        )
    order = sorted(
        range(len(traces)),
        key=lambda index: (
            hashlib.sha256(f"{seed}:{traces[index].trace_id}".encode()).hexdigest(),
            traces[index].trace_id,
        ),
    )
    return {budget: order[:budget] for budget in ordered_budgets}


def credit_targets(trace: Trace, arm: str) -> list[tuple[str, str, float]]:
    if arm == "sparse_outcome":
        return [
            (trace.benchmark, step.action_id, trace.outcome) for step in trace.steps
        ]
    if arm == "causal_localization":
        return [
            (trace.benchmark, step.action_id, float(not step.causal_error))
            for step in trace.steps
        ]
    raise ValueError(f"unknown ablation arm {arm!r}")


class ActionValueLearner:
    """Deterministic running-mean action values; no model or weight downloads."""

    def __init__(self) -> None:
        self._values: dict[tuple[str, str], tuple[int, float]] = {}

    def update(self, benchmark: str, action_id: str, target: float) -> None:
        key = (benchmark, action_id)
        count, mean = self._values.get(key, (0, 0.0))
        self._values[key] = (count + 1, mean + (target - mean) / (count + 1))

    def predict(self, benchmark: str, action_id: str) -> float:
        return self._values.get((benchmark, action_id), (0, 0.5))[1]


def _evaluate(learner: ActionValueLearner, holdout: Sequence[Trace]) -> dict[str, Any]:
    totals: dict[str, dict[str, float]] = {}
    for trace in holdout:
        for step in trace.steps:
            target = float(not step.causal_error)
            prediction = learner.predict(trace.benchmark, step.action_id)
            bucket = totals.setdefault(
                trace.benchmark, {"steps": 0, "correct": 0, "brier": 0.0}
            )
            bucket["steps"] += 1
            bucket["correct"] += float((prediction >= 0.5) == bool(target))
            bucket["brier"] += (prediction - target) ** 2
    if not totals:
        raise ValueError("holdout must contain steps")
    by_benchmark = {
        benchmark: {
            "steps": int(values["steps"]),
            "step_label_accuracy": values["correct"] / values["steps"],
            "step_label_brier": values["brier"] / values["steps"],
        }
        for benchmark, values in sorted(totals.items())
    }
    return {
        "by_benchmark": by_benchmark,
        "macro_step_label_accuracy": sum(
            row["step_label_accuracy"] for row in by_benchmark.values()
        )
        / len(by_benchmark),
        "macro_step_label_brier": sum(
            row["step_label_brier"] for row in by_benchmark.values()
        )
        / len(by_benchmark),
    }


def run_ablation(
    train: Sequence[Trace],
    holdout: Sequence[Trace],
    *,
    budgets: Sequence[int] = BUDGETS,
    seed: int = 0,
    source: str = "jsonl",
    require_task_disjoint: bool = False,
) -> dict[str, Any]:
    if source not in ("jsonl", "synthetic"):
        raise ValueError("source must be 'jsonl' or 'synthetic'")
    trace_overlap = {trace.trace_id for trace in train} & {
        trace.trace_id for trace in holdout
    }
    if trace_overlap:
        raise ValueError(f"train/holdout trace_id overlap: {sorted(trace_overlap)[:3]}")
    if require_task_disjoint:
        task_overlap = {trace.task_id for trace in train} & {
            trace.task_id for trace in holdout
        }
        if task_overlap:
            raise ValueError(
                f"train/holdout task_id overlap: {sorted(task_overlap)[:3]}"
            )
    plans = nested_plan(train, budgets, seed)
    results = []
    for budget, indices in plans.items():
        for arm in ARMS:
            learner = ActionValueLearner()
            for index in indices:
                for benchmark, action_id, target in credit_targets(train[index], arm):
                    learner.update(benchmark, action_id, target)
            results.append(
                {
                    "arm": arm,
                    "budget": budget,
                    "traces_used": len(indices),
                    "steps_seen": sum(len(train[index].steps) for index in indices),
                    **_evaluate(learner, holdout),
                }
            )
    winners = {}
    for budget in plans:
        cells = [row for row in results if row["budget"] == budget]
        best = min(row["macro_step_label_brier"] for row in cells)
        winners[str(budget)] = sorted(
            row["arm"] for row in cells if row["macro_step_label_brier"] == best
        )
    return {
        "schema": SCHEMA,
        "source": source,
        "seed": seed,
        "budgets": list(plans),
        "arms": list(ARMS),
        "train_pool": len(train),
        "holdout_traces": len(holdout),
        "results": results,
        "lowest_step_label_brier_by_budget": winners,
        "note": (
            "Synthetic step-label recovery validates the harness; it is not a real OptBench result."
            if source == "synthetic"
            else "Step-label recovery on supplied JSONL traces; no downstream OptBench claim."
        ),
    }


def synthetic_traces(
    n: int = 2000, *, seed: int = 0, holdout: bool = False
) -> list[Trace]:
    """Balanced deterministic traces over both task schemas and three action types."""
    if n <= 0:
        raise ValueError("synthetic trace count must be positive")
    traces = []
    prefix = "holdout" if holdout else "train"
    for index in range(n):
        benchmark = V5H if index % 2 == 0 else APPLE
        task_number = index % 42 + 1 if benchmark == V5H else index % 93 + 1
        task_id = (
            f"v5-hld-{task_number:03d}"
            if benchmark == V5H
            else f"oa-hld-{task_number:03d}"
        )
        failed = (index + seed) % 3 == 0
        error_action = ("unsafe_math", "unsafe_memory")[(index // 2 + seed) % 2]
        steps = tuple(
            Step(action, causal_error=failed and action == error_action)
            for action in ("setup", "unsafe_math", "unsafe_memory", "writeback")
        )
        traces.append(
            Trace(
                f"{prefix}-{seed}-{index}", task_id, benchmark, float(not failed), steps
            )
        )
    return traces


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--train", type=Path, help="training trace JSONL")
    source.add_argument(
        "--synthetic",
        action="store_true",
        help="use 2,000 deterministic synthetic traces",
    )
    parser.add_argument(
        "--holdout", type=Path, help="holdout trace JSONL (required with --train)"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.synthetic:
        if args.holdout:
            parser.error("--holdout is only used with --train")
        train = synthetic_traces(2000, seed=args.seed)
        holdout = synthetic_traces(128, seed=args.seed + 1, holdout=True)
    else:
        if not args.holdout:
            parser.error("--train requires --holdout")
        try:
            train = load_traces(args.train)
            holdout = load_traces(args.holdout)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    try:
        report = run_ablation(
            train,
            holdout,
            seed=args.seed,
            source="synthetic" if args.synthetic else "jsonl",
            require_task_disjoint=not args.synthetic,
        )
    except ValueError as exc:
        parser.error(str(exc))
    rendered = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
