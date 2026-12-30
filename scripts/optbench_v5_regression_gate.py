#!/usr/bin/env python3
"""Fail-closed OptBench-v5 regression gate for Gen-8 candidates.

Compare two ``optbench_v5_eval.py`` JSONL receipts: Gen-7 is the baseline and
Gen-8 is the candidate. Promotion requires matching task coverage, complete
candidate traces, no loss of measured-speedup coverage, and no increase in
sample variance of per-task speedups beyond the configured ratio.

Variance uses the same tasks on both sides. A reused task ID with different
workload metadata fails the gate and is excluded from the variance comparison.
Missing candidate speedups also fail the gate, so a candidate cannot reduce
variance by omitting difficult measurements.

Usage:
    python3 scripts/optbench_v5_regression_gate.py \
        --gen7 receipts/gen7.jsonl --gen8 receipts/gen8.jsonl
    python3 scripts/optbench_v5_regression_gate.py \
        --gen7 receipts/gen7.jsonl --gen8 receipts/gen8.jsonl \
        --max-variance-ratio 1.1 --output receipts/regression-gate.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optbench_v5_hf as hf_export  # noqa: E402

SCHEMA = "optbench-v5-regression-gate/1"
DEFAULT_MAX_VARIANCE_RATIO = 1.0
DEFAULT_MIN_TRACE_COMPLETENESS = 1.0
WORKLOAD_FIELDS = ("dataset", "tier", "family", "variant", "regime")
REQUIRED_TRACE_FIELDS = (
    "dataset", "license", "task_id", "tier", "family", "variant", "regime",
    "verdict", "solved", "gen_s", "wall_s", "turns", "prompt_tokens",
    "completion_tokens", "reasoning_tokens", "total_tokens", "tokens_estimated",
)


def load_rows(path: str | Path) -> list[dict[str, Any]]:
    """Load a JSONL receipt, rejecting malformed or non-object rows."""
    rows = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number}: receipt row must be a JSON object")
        rows.append(row)
    return rows


def _valid_speedup(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def trace_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Count rows carrying the complete OptBench-v5 accounting trace."""
    complete = 0
    row_issues = []
    for line_number, row in enumerate(rows, 1):
        issues = [
            f"missing {field}" for field in REQUIRED_TRACE_FIELDS if row.get(field) is None
        ]
        issues.extend(hf_export.validate_result_row(row))
        if isinstance(row.get("solved"), bool) and row.get("verdict") is not None:
            if row["solved"] != (row["verdict"] == "pass"):
                issues.append("solved and verdict disagree")
        if row.get("speedup") is not None and not _valid_speedup(row["speedup"]):
            issues.append("speedup must be a positive finite number when present")
        if issues:
            row_issues.append({
                "row": line_number,
                "task_id": row.get("task_id"),
                "issues": issues,
            })
        else:
            complete += 1

    task_ids = [row.get("task_id") for row in rows]
    duplicates = sorted({task_id for task_id in task_ids if task_ids.count(task_id) > 1})
    structural_issues = [f"duplicate task_id {task_id!r}" for task_id in duplicates]
    total = len(rows)
    return {
        "rows": total,
        "complete_rows": complete,
        "completeness": complete / total if total else 0.0,
        "row_issues": row_issues,
        "structural_issues": structural_issues,
    }


def _speedups(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Index usable speedups; duplicate IDs remain a trace/structural failure."""
    values = {}
    for row in rows:
        task_id = row.get("task_id")
        if isinstance(task_id, str) and task_id not in values and _valid_speedup(row.get("speedup")):
            values[task_id] = float(row["speedup"])
    return values


def _tasks(rows: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    return {row["task_id"]: row for row in rows if isinstance(row.get("task_id"), str)}


def compare_candidates(
    gen8_rows: Sequence[Mapping[str, Any]],
    gen7_rows: Sequence[Mapping[str, Any]],
    *,
    max_variance_ratio: float = DEFAULT_MAX_VARIANCE_RATIO,
    min_trace_completeness: float = DEFAULT_MIN_TRACE_COMPLETENESS,
) -> dict[str, Any]:
    """Return the promotion report; ``ok`` is true only when every gate passes."""
    if not math.isfinite(max_variance_ratio) or max_variance_ratio <= 0:
        raise ValueError("max_variance_ratio must be a positive finite number")
    if not math.isfinite(min_trace_completeness) or not 0 <= min_trace_completeness <= 1:
        raise ValueError("min_trace_completeness must be between 0 and 1")

    gen8_trace = trace_summary(gen8_rows)
    gen7_trace = trace_summary(gen7_rows)
    violations = []

    required_completeness = max(min_trace_completeness, gen7_trace["completeness"])
    if gen8_trace["completeness"] < required_completeness:
        violations.append(
            f"Gen-8 trace completeness {gen8_trace['completeness']:.4f} < required "
            f"{required_completeness:.4f}"
        )
    for label, trace in (("Gen-8", gen8_trace), ("Gen-7", gen7_trace)):
        violations.extend(f"{label}: {issue}" for issue in trace["structural_issues"])

    gen8_tasks, gen7_tasks = _tasks(gen8_rows), _tasks(gen7_rows)
    gen8_ids, gen7_ids = gen8_tasks.keys(), gen7_tasks.keys()
    shared_ids = gen8_ids & gen7_ids
    if not shared_ids:
        violations.append("no shared OptBench-v5 task IDs")
    if gen8_ids != gen7_ids:
        violations.append(
            f"task coverage differs: {len(gen8_ids - gen7_ids)} Gen-8-only, "
            f"{len(gen7_ids - gen8_ids)} Gen-7-only"
        )

    paired_ids = set()
    for task_id in sorted(shared_ids):
        changed = [field for field in WORKLOAD_FIELDS if gen8_tasks[task_id].get(field) != gen7_tasks[task_id].get(field)]
        if changed:
            violations.append(f"workload differs for {task_id}: {', '.join(changed)}")
        else:
            paired_ids.add(task_id)

    gen8_speedups = _speedups(gen8_rows)
    gen7_speedups = _speedups(gen7_rows)
    paired_speedup_ids = sorted(paired_ids & gen8_speedups.keys() & gen7_speedups.keys())
    gen8_values = [gen8_speedups[task_id] for task_id in paired_speedup_ids]
    gen7_values = [gen7_speedups[task_id] for task_id in paired_speedup_ids]
    missing_gen8_speedups = sorted(gen7_speedups.keys() - gen8_speedups.keys())
    if missing_gen8_speedups:
        violations.append(
            f"Gen-8 lacks {len(missing_gen8_speedups)} speedups present in Gen-7: "
            + ", ".join(missing_gen8_speedups)
        )

    n_speedups = len(paired_speedup_ids)
    gen8_variance = None
    gen7_variance = None
    variance_ratio = None
    variance_ok = False
    try:
        if n_speedups >= 2:
            gen8_variance = statistics.variance(gen8_values)
            gen7_variance = statistics.variance(gen7_values)
    except OverflowError:
        violations.append("speedup variance overflowed; cannot compare the receipts")
    if n_speedups < 2:
        violations.append("speedup variance needs at least two paired measurements")
    elif gen8_variance is None or gen7_variance is None:
        pass  # The overflow violation above already failed the gate.
    elif gen7_variance == 0:
        variance_ok = gen8_variance == 0
        variance_ratio = 1.0 if variance_ok else None
        if not variance_ok:
            violations.append("Gen-8 speedup variance increased from a zero-variance Gen-7 baseline")
    else:
        variance_ratio = gen8_variance / gen7_variance
        variance_ok = math.isfinite(variance_ratio) and variance_ratio <= max_variance_ratio
        if not variance_ok:
            if math.isfinite(variance_ratio):
                violations.append(
                    f"Gen-8/Gen-7 speedup variance ratio {variance_ratio:.6g} > "
                    f"allowed {max_variance_ratio:.6g}"
                )
            else:
                violations.append("Gen-8/Gen-7 speedup variance ratio is not finite")
                variance_ratio = None

    denominator = len(paired_ids)
    speedup = {
        "n_paired": n_speedups,
        "gen8_coverage": n_speedups / denominator if denominator else 0.0,
        "gen7_coverage": (
            len(gen7_speedups.keys() & paired_ids) / denominator if denominator else 0.0
        ),
        "missing_gen8_task_ids": missing_gen8_speedups,
        "gen8_mean": statistics.mean(gen8_values) if gen8_values else None,
        "gen7_mean": statistics.mean(gen7_values) if gen7_values else None,
        "gen8_variance": gen8_variance,
        "gen7_variance": gen7_variance,
        "variance_ratio": variance_ratio,
        "max_variance_ratio": max_variance_ratio,
        "ok": variance_ok and not missing_gen8_speedups,
    }
    return {
        "schema": SCHEMA,
        "ok": not violations and speedup["ok"],
        "comparison": {"gen7": "baseline", "gen8": "candidate"},
        "tasks": {
            "gen7": len(gen7_ids),
            "gen8": len(gen8_ids),
            "paired": len(paired_ids),
            "gen7_only": sorted(gen7_ids - gen8_ids),
            "gen8_only": sorted(gen8_ids - gen7_ids),
        },
        "trace_completeness": {
            "gen7": gen7_trace,
            "gen8": gen8_trace,
            "required_gen8": required_completeness,
            "ok": gen8_trace["completeness"] >= required_completeness,
        },
        "speedup": speedup,
        "violations": violations,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gen7", type=Path, required=True, help="Gen-7 baseline JSONL receipt")
    parser.add_argument("--gen8", type=Path, required=True, help="Gen-8 candidate JSONL receipt")
    parser.add_argument("--max-variance-ratio", type=float, default=DEFAULT_MAX_VARIANCE_RATIO)
    parser.add_argument("--min-trace-completeness", type=float, default=DEFAULT_MIN_TRACE_COMPLETENESS)
    parser.add_argument("--output", type=Path, help="also write the full JSON report here")
    args = parser.parse_args(argv)
    try:
        report = compare_candidates(
            load_rows(args.gen8), load_rows(args.gen7),
            max_variance_ratio=args.max_variance_ratio,
            min_trace_completeness=args.min_trace_completeness,
        )
    except (OSError, ValueError) as exc:
        report = {"schema": SCHEMA, "ok": False, "violations": [f"input error: {exc}"]}
    rendered = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
