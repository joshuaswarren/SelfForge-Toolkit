#!/usr/bin/env python3
"""GPQA-D / LCB retention-floor gate for the MemoraX writer (WB #355).

The small writer is trained ON memory-writing; the floor proves it did not
forget how to think. After each pipeline stage, general-capability evals
(GPQA-Diamond and LiveCodeBench) run against the checkpoint and this gate
compares the scores to pinned floors — a regression below floor fails the
stage and stops promotion, exit code 1.

Input JSONL, one eval row per line:

    {"suite": "gpqa-d" | "lcb", "checkpoint": "sft", "score": 0.0}

Floors come from flags:

    python3 retention_floor.py --in evals.jsonl \
        --floor gpqa-d=0.30 --floor lcb=0.10 --checkpoint sft

The gate compares the MEAN score per suite for the named checkpoint (or
the NEWEST-STAGE checkpoint in the file when --checkpoint is omitted:
sft < qgrpo < egrpo). Every suite in SUITES must carry a floor AND rows
for that checkpoint — a suite with no floor flag, or no rows, is a FAIL;
a missing floor check is not a pass. ``--selftest`` runs a smoke check.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, Iterable, Mapping

SCHEMA = "retention-floor/1"

SUITES = ("gpqa-d", "lcb")

# Pipeline stage order — later is newer. Both the yaml stage names and the
# short checkpoint labels are ranked.
STAGE_RANK = {
    "sft": 0,
    "qgrpo": 1,
    "quality_grpo": 1,
    "egrpo": 2,
    "efficiency_grpo": 2,
}


def collect_scores(
    rows: Iterable[Mapping[str, Any]], checkpoint: str | None
) -> dict[str, list[float]]:
    """Group suite scores for a checkpoint; None -> newest-stage checkpoint."""
    materialized = list(rows)
    target = checkpoint
    if target is None:
        cps = [r["checkpoint"] for r in materialized if isinstance(r.get("checkpoint"), str)]
        if cps:
            target = cps[max(
                range(len(cps)), key=lambda i: (STAGE_RANK.get(cps[i], -1), i)
            )]
    suites: dict[str, list[float]] = {s: [] for s in SUITES}
    for i, row in enumerate(materialized):
        if target is not None and row.get("checkpoint") != target:
            continue
        suite = row.get("suite")
        score = row.get("score")
        if suite not in SUITES:
            continue
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError(f"row {i}: score must be a finite number")
        if not 0.0 <= float(score) <= 1.0:
            raise ValueError(f"row {i}: score {score!r} outside [0, 1]")
        suites[suite].append(float(score))
    return suites


def evaluate_floors(
    suites: Mapping[str, list[float]], floors: Mapping[str, float]
) -> dict[str, object]:
    """Build the gate report; a suite with no floor, no scores, or below floor fails."""
    report: dict[str, object] = {"schema": SCHEMA, "suites": {}, "pass": True}
    detail: dict[str, object] = {}
    for suite in sorted(set(SUITES) | set(floors)):
        scores = suites.get(suite, [])
        floor = floors.get(suite)
        if floor is None:
            detail[suite] = {"pass": False, "reason": "no floor"}
            report["pass"] = False
            continue
        if not scores:
            detail[suite] = {"floor": floor, "pass": False, "reason": "no scores"}
            report["pass"] = False
            continue
        mean = sum(scores) / len(scores)
        ok = mean >= floor
        detail[suite] = {"floor": floor, "mean": mean, "n": len(scores), "pass": ok}
        if not ok:
            report["pass"] = False
    report["suites"] = detail
    return report


def _selftest() -> None:
    rows = [
        {"suite": "gpqa-d", "checkpoint": "sft", "score": 0.31},
        {"suite": "lcb", "checkpoint": "sft", "score": 0.12},
        {"suite": "gpqa-d", "checkpoint": "qgrpo", "score": 0.29},
        {"suite": "lcb", "checkpoint": "qgrpo", "score": 0.11},
    ]
    floors = {"gpqa-d": 0.30, "lcb": 0.10}
    rep = evaluate_floors(collect_scores(rows, "sft"), floors)
    assert rep["pass"] is True
    rep = evaluate_floors(collect_scores(rows, "qgrpo"), floors)
    assert rep["pass"] is False  # gpqa-d 0.29 < 0.30
    rep = evaluate_floors(collect_scores(rows, "egrpo"), floors)
    assert rep["pass"] is False  # missing checkpoint is a fail
    print("selftest ok")


def _parse_floor(spec: str) -> tuple[str, float]:
    suite, _, value = spec.partition("=")
    if suite not in SUITES or not value:
        raise argparse.ArgumentTypeError(
            f"--floor must look like {SUITES}=<score>, got {spec!r}"
        )
    return suite, float(value)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="inp", help="eval rows JSONL")
    ap.add_argument("--checkpoint", help="checkpoint name to gate (default: latest)")
    ap.add_argument("--floor", action="append", type=_parse_floor, required=False,
                    help="suite=floor, repeatable")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        _selftest()
        return 0
    if not args.inp or not args.floor:
        ap.error("--in and at least one --floor are required")
    with open(args.inp, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    report = evaluate_floors(collect_scores(rows, args.checkpoint), dict(args.floor))
    print(json.dumps(report))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
