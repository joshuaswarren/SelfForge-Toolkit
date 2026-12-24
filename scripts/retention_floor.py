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

Edges:

  * A mean AT the floor passes. The comparison is made in decimal, on the
    numbers as they are written: in binary floating point three scores of
    0.7 have a mean of 0.6999999999999998, and ten of 0.1 one of
    0.09999999999999999, and both failed a floor they are equal to.
  * A floor must be above 0 and at most 1, and a suite gets one floor.
    ``--floor gpqa-d=0`` (or a negative one) passed every score, and a
    second ``--floor`` for a suite replaced the first without a word.
  * Without --checkpoint, the stage names above pick the newest. When the
    file names several checkpoints and none is a stage name, nothing says
    which is newest: the gate took the last row's, and now asks for
    --checkpoint.
"""
from __future__ import annotations

import argparse
import decimal
import json
import math
import sys
from decimal import Decimal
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
    for i, row in enumerate(materialized):
        if not isinstance(row, Mapping):
            raise ValueError(f"row {i}: not an object")
        if row.get("checkpoint") is not None and not isinstance(row["checkpoint"], str):
            raise ValueError(f"row {i}: checkpoint must be a name, got {row['checkpoint']!r}")
    target = checkpoint
    if target is None:
        cps = [r["checkpoint"] for r in materialized if isinstance(r.get("checkpoint"), str)]
        if cps:
            target = cps[max(
                range(len(cps)), key=lambda i: (STAGE_RANK.get(cps[i], -1), i)
            )]
            if target not in STAGE_RANK and len(set(cps)) > 1:
                raise ValueError(
                    f"the file names {len(set(cps))} checkpoints and none is a stage name "
                    f"({', '.join(sorted(set(STAGE_RANK)))}): name the one to gate with --checkpoint"
                )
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


def _decimal(value: float) -> Decimal:
    """The number as it is written: repr gives the shortest decimal that reads back as this float."""
    return Decimal(repr(float(value)))


def mean_at_or_above(scores: list[float], floor: float) -> bool:
    """mean(scores) >= floor, exactly, in decimal.

    `sum(scores) / len(scores) >= floor` in binary floating point is False for three scores of 0.7 against a
    floor of 0.7. No division is made here: the sum is compared with the floor times the count."""
    with decimal.localcontext() as context:
        context.prec = 80  # exact for any count of scores a file can hold
        return sum(map(_decimal, scores), Decimal(0)) >= _decimal(floor) * len(scores)


def decimal_mean(scores: list[float]) -> float:
    """The mean that the report shows: 0.7 for three scores of 0.7, not 0.6999999999999998 beside a pass."""
    with decimal.localcontext() as context:
        context.prec = 80
        return float(sum(map(_decimal, scores), Decimal(0)) / len(scores))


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
        if isinstance(floor, bool) or not isinstance(floor, (int, float)) or not 0.0 < floor <= 1.0:
            # also nan. A floor of 0 or below would pass every score: that is no floor.
            detail[suite] = {"floor": floor, "pass": False, "reason": "floor must be above 0 and at most 1"}
            report["pass"] = False
            continue
        if not scores:
            detail[suite] = {"floor": floor, "pass": False, "reason": "no scores"}
            report["pass"] = False
            continue
        mean = decimal_mean(scores)
        ok = mean_at_or_above(scores, floor)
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
    try:
        floor = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--floor {spec!r}: {value!r} is not a number") from None
    # `not 0 < floor <= 1` is also True for nan. A floor of 0 or below passes every score.
    if not 0.0 < floor <= 1.0:
        raise argparse.ArgumentTypeError(
            f"--floor {spec!r}: a floor is a score above 0 and at most 1; "
            f"0 or less would pass every checkpoint"
        )
    return suite, floor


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
    twice = sorted({suite for suite, _ in args.floor if [s for s, _ in args.floor].count(suite) > 1})
    if twice:
        ap.error(f"--floor is given more than once for {', '.join(twice)}: the last one would replace the others")
    with open(args.inp, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    report = evaluate_floors(collect_scores(rows, args.checkpoint), dict(args.floor))
    print(json.dumps(report))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
