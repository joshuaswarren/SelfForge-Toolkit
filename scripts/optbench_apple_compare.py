#!/usr/bin/env python3
"""Pairwise OptBench-Apple receipt comparison (WB #296).

Reads two ``optbench_apple_eval.py --out`` receipt JSONLs (one task per line,
``solved`` boolean plus token/wall-time accounting), joins rows on
``task_id``, and reports:

* the pairwise 2x2 complementarity table (both-solved / A-only / B-only /
  neither) with the task ids in each discordant cell;
* the paired B - A solve-rate delta and 95% family-bootstrap interval;
* the exact two-sided McNemar p-value over the discordant pairs
  (binomial test with p=0.5, no normal approximation);
* verifier-cascade token and wall-time cost per run, split by solved vs
  failed, plus paired per-task deltas so a capped run's failure-loop
  savings are visible next to its solve count.

Usage::

    python3 scripts/optbench_apple_compare.py run_a.jsonl run_b.jsonl \
        [--label-a NAME] [--label-b NAME] [--audit report.json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optbench_apple as apple  # noqa: E402  (the shared row_solved scorer)
import optbench_apple_diagnostics as diag  # noqa: E402

COST_FIELDS = (
    "prompt_tokens",
    "completion_tokens",
    "reasoning_tokens",
    "total_tokens",
    "gen_s",
    "wall_s",
)


def load_rows(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open() as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise SystemExit(f"{path}:{lineno}: invalid JSON ({exc})") from exc
            if not isinstance(row, dict):
                raise SystemExit(f"{path}:{lineno}: row is not a JSON object")
            tid = row.get("task_id")
            if not tid:
                raise SystemExit(f"{path}:{lineno}: row has no task_id")
            if tid in rows:
                raise SystemExit(f"{path}:{lineno}: duplicate task_id {tid}")
            rows[tid] = row
    return rows


def mcnemar_exact_two_sided(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value for discordant counts b and c.

    Under H0 each discordant pair flips a fair coin, so the smaller tail is
    doubled and capped at 1.0. ``b`` counts tasks only A solved, ``c`` tasks
    only B solved.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # P(X <= k) for X ~ Binomial(n, 0.5), exact integer arithmetic.
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def _agg(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    out: dict[str, float | int] = {"n": len(rows)}
    for f in COST_FIELDS:
        vals = [float(r.get(f) or 0.0) for r in rows]
        out[f"{f}_total"] = round(sum(vals), 3)
        out[f"{f}_mean"] = round(sum(vals) / len(vals), 3) if vals else 0.0
    return out


def cost_report(rows: dict[str, dict[str, Any]], label: str) -> dict[str, Any]:
    solved = [r for r in rows.values() if apple.row_solved(r)]
    failed = [r for r in rows.values() if not apple.row_solved(r)]
    return {
        "label": label,
        "n_tasks": len(rows),
        "n_solved": len(solved),
        "all": _agg(list(rows.values())),
        "solved": _agg(solved),
        "failed": _agg(failed),
    }


def paired_deltas(a: dict[str, dict[str, Any]],
                  b: dict[str, dict[str, Any]],
                  common: set[str]) -> dict[str, Any]:
    """Mean per-task (B - A) cost deltas over paired tasks."""
    out: dict[str, Any] = {}
    for f in COST_FIELDS:
        diffs = [float(b[t].get(f) or 0.0) - float(a[t].get(f) or 0.0)
                 for t in common]
        out[f] = {
            "mean_delta": round(sum(diffs) / len(diffs), 3) if diffs else 0.0,
            "total_delta": round(sum(diffs), 3),
        }
    return out


def paired_solve_delta(a: diag.Receipt, b: diag.Receipt, common: list[str]) -> dict[str, Any]:
    differences = []
    for task in common:
        family = a[task].get("family")
        if family != b[task].get("family"):
            raise ValueError(f"{task}: mismatched family")
        group = family.strip() if isinstance(family, str) else ""
        differences.append((group, apple.row_solved(b[task]) - apple.row_solved(a[task])))
    result = diag.clustered_mean(differences)
    if any(not group for group, _ in differences):
        # Legacy receipts lack cluster IDs; a single artificial family gives false precision.
        result.update(ci95=None, n_families=None, bootstraps=0)
    return result


def compare(a_rows: dict[str, dict[str, Any]],
            b_rows: dict[str, dict[str, Any]],
            label_a: str, label_b: str) -> dict[str, Any]:
    common = sorted(set(a_rows) & set(b_rows))
    a_only = sorted(t for t in common
                    if apple.row_solved(a_rows[t]) and not apple.row_solved(b_rows[t]))
    b_only = sorted(t for t in common
                    if apple.row_solved(b_rows[t]) and not apple.row_solved(a_rows[t]))
    both = sorted(t for t in common
                  if apple.row_solved(a_rows[t]) and apple.row_solved(b_rows[t]))
    neither = sorted(t for t in common
                     if not apple.row_solved(a_rows[t])
                     and not apple.row_solved(b_rows[t]))
    return {
        "paired_tasks": len(common),
        "labels": {"a": label_a, "b": label_b},
        "unpaired_a_only": sorted(set(a_rows) - set(b_rows)),
        "unpaired_b_only": sorted(set(b_rows) - set(a_rows)),
        # Fixed cell keys: labels are display values only, so two receipts
        # with the same file stem cannot collapse a table cell.
        "table_2x2": {
            "both": {"n": len(both), "task_ids": both},
            "a_only": {"n": len(a_only), "task_ids": a_only},
            "b_only": {"n": len(b_only), "task_ids": b_only},
            "neither": {"n": len(neither), "task_ids": neither},
        },
        "mcnemar": {
            "b_a_only": len(a_only),
            "c_b_only": len(b_only),
            "p_value_two_sided_exact": round(
                mcnemar_exact_two_sided(len(a_only), len(b_only)), 6),
        },
        "cost_a": cost_report(a_rows, label_a),
        "cost_b": cost_report(b_rows, label_b),
        "paired_solve_delta_b_minus_a": paired_solve_delta(a_rows, b_rows, common),
        "paired_cost_delta_b_minus_a": paired_deltas(
            a_rows, b_rows, set(common)),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("receipt_a", type=Path)
    ap.add_argument("receipt_b", type=Path)
    ap.add_argument("--label-a", default=None)
    ap.add_argument("--label-b", default=None)
    ap.add_argument("--audit", type=Path, default=None,
                    help="contamination audit report.json; drop tasks that are not clean")
    args = ap.parse_args(argv)

    label_a = args.label_a or args.receipt_a.stem
    label_b = args.label_b or args.receipt_b.stem
    a_rows, b_rows = load_rows(args.receipt_a), load_rows(args.receipt_b)
    excluded = None
    try:
        if args.audit:
            excluded = diag.audit_exclusions([*a_rows, *b_rows], diag.load_audit(args.audit))
            a_rows = {t: r for t, r in a_rows.items() if t not in excluded}
            b_rows = {t: r for t, r in b_rows.items() if t not in excluded}
        report = compare(a_rows, b_rows, label_a, label_b)
    except (OSError, ValueError) as e:
        ap.error(str(e))
    if excluded is not None:
        report["audit_excluded"] = excluded
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
