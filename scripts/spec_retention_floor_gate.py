#!/usr/bin/env python3
"""Hard per-benchmark retention floor and tau-stratified acceptance gate (workbook #355, transfer #3).

Neutrino-2 lost 6.82 points of GPQA-Diamond (85.61% -> 78.79%, 92.0% kept)
and 3.33 of IFEval, and still advertised 98.8% retention — because a
nine-benchmark mean lets saturated GSM8K and MATH-500 votes drown one
frontier collapse. It also reported zero LiveCodeBench, SWE-bench, or
Terminal-Bench runs, and headlined 102.1 tok/s at structured-output
acceptance `tau=8.28` where the live mean is `tau=3.27` and math is `tau=4.97`.

This gate makes both moves impossible for our own spec heads:

    spec_retention_floor_gate.py gate --results scoreboard.json
    spec_retention_floor_gate.py tau --acceptance acceptance.json --depth 8 --draft-cost 0.05

`gate` requires the hard-reasoning benchmarks to be present and holds each
benchmark to its own floor — the mean is reported for context and is never
 consulted for the verdict. A missing required benchmark refuses (exit 44)
rather than passing by absence. `tau` stratifies acceptance lengths by
regime (structured / math / live), refuses mixed or unlabeled rows, and
estimates per-regime speedup with a documented memory-bound model.
Exit 0 pass, 1 fail, 44 refused.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path


def _finite(v) -> bool:
    # a JSON integer too large for a float raises OverflowError, not ValueError
    try:
        return math.isfinite(v)
    except OverflowError:
        return False


SCHEMA = "selfforge-spec-retention-floor/1"
REFUSE = 44

REGIMES = ("structured", "math", "live")
# The benchmarks a frontier drop must not hide behind: the workbook names
# GPQA-Diamond (the -6.82 pp catch) and LiveCodeBench (never evaluated).
REQUIRED_BENCHMARKS = ("gpqa_diamond", "livecodebench")
DEFAULT_FLOORS: dict[str, float] = {"gpqa_diamond": 0.97, "livecodebench": 0.97, "*": 0.95}
# The evidence this gate exists for: 78.79 / 85.61 = 0.9202 retained.
EVIDENCE_RETAINED = 0.9202

BONUS_TOKEN = 1  # a verify step always emits one bonus token


def _rows(results: dict[str, object]) -> list[dict[str, object]]:
    rows = results.get("benchmarks") if isinstance(results, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("results need a non-empty \"benchmarks\" list")
    for row in rows:
        if not isinstance(row, dict) or not {"name", "base", "candidate"} <= set(row):
            raise ValueError("every benchmark row needs name, base, candidate")
    return rows


def floor_for(name: str, floors: dict[str, float]) -> float:
    """Per-benchmark floor; the exact name wins, then the `*` default."""
    if not isinstance(floors, dict):
        raise ValueError("floors must be a mapping")
    if name in floors:
        value = floors[name]
    elif "*" in floors:
        value = floors["*"]
    else:
        raise ValueError(f"no floor for {name!r} and no \"*\" default")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not _finite(value) or value <= 0:
        raise ValueError(f"floor for {name!r} must be a finite number > 0, got {value!r}")
    return float(value)


def retained(row: dict[str, object]) -> float:
    base, candidate = row["base"], row["candidate"]
    for label, value in (("base", base), ("candidate", candidate)):
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not _finite(value) or value < 0:
            raise ValueError(f"{row['name']}: {label} score must be a finite number >= 0")
    if base == 0:
        raise ValueError(f"{row['name']}: a zero base score has no retention to defend")
    ratio = candidate / base  # type: ignore[operator]
    if not _finite(ratio):
        raise ValueError(f"{row['name']}: retention ratio is not finite")
    return ratio


def gate(results: dict[str, object], floors: dict[str, float] | None = None) -> dict[str, object]:
    """Per-benchmark verdict. The mean is context, never the verdict."""
    floors = DEFAULT_FLOORS if floors is None else floors
    rows = _rows(results)
    by_name: dict[str, dict[str, object]] = {}
    for row in rows:
        name = str(row["name"])
        if name in by_name:
            raise ValueError(f"{name}: benchmark listed twice")
        by_name[name] = row

    problems: list[str] = []
    evaluated: list[dict[str, object]] = []
    for name in REQUIRED_BENCHMARKS:
        if name not in by_name:
            problems.append(
                f"required benchmark {name} was not evaluated — absence is how a "
                "frontier drop hides (Neutrino-2 reported zero LiveCodeBench runs)"
            )
    for name, row in by_name.items():
        keep = retained(row)
        floor = floor_for(name, floors)
        entry = {
            "name": name, "base": row["base"], "candidate": row["candidate"],
            "retained": round(keep, 4), "floor": floor, "passed": keep >= floor,
        }
        if not entry["passed"]:
            # Points, not the ratio delta: the workbook's catch is GPQA-Diamond
            # -6.82 pp (85.61 -> 78.79), which is 92.0% retained.
            drop_pp = round(float(row["base"]) - float(row["candidate"]), 2)
            entry["drop_pp"] = drop_pp
            problems.append(
                f"{name} retained {keep * 100:.2f}% below the {floor * 100:.2f}% floor "
                f"(-{drop_pp} pp drop, {row['base']} -> {row['candidate']}): a "
                "per-benchmark floor exists so this cannot hide inside a "
                "multi-benchmark average"
            )
        evaluated.append(entry)

    means = [float(e["retained"]) for e in evaluated]
    return {
        "schema": SCHEMA,
        "pass": not problems,
        "problems": problems,
        "benchmarks": sorted(evaluated, key=lambda e: str(e["name"])),
        "mean_retained": round(statistics.mean(means), 4) if means else None,
        "mean_is_not_the_verdict": True,
    }


def tau_by_regime(acceptance: list[dict[str, object]]) -> dict[str, object]:
    """Mean accepted-draft-token length per regime, with the spread named.

    Acceptance lives next to the regime it was measured in: a structured-
    output run (constrained grammar) accepts far more per step than live
    chat. One pooled mean is the headline trick this report exists to catch.
    """
    if not isinstance(acceptance, list) or not acceptance:
        raise ValueError("acceptance rows are empty")
    buckets: dict[str, list[float]] = {regime: [] for regime in REGIMES}
    for row in acceptance:
        if not isinstance(row, dict):
            raise ValueError(f"acceptance row must be an object, got {type(row).__name__}")
        regime = row.get("regime")
        if regime not in buckets:
            raise ValueError(
                f"acceptance row regime {regime!r} is not one of {REGIMES} — "
                "unlabeled acceptance is how a structured tau becomes a headline"
            )
        value = row.get("accepted")
        # NaN/Infinity are not measurements (the memorax_cli.unit_score rule):
        # json.loads admits the bare literals, and an inf accepted-draft count
        # would make the regime's mean_tau and every speedup estimate inf,
        # while a nan tau makes _headline_audit's comparison silently pass.
        if not isinstance(value, (int, float)) or isinstance(value, bool) \
                or not _finite(value) or value < 0:
            raise ValueError("acceptance rows need a finite numeric accepted >= 0")
        buckets[str(regime)].append(float(value))
    report: dict[str, object] = {"schema": SCHEMA, "regimes": {}}
    means: dict[str, float] = {}
    for regime in REGIMES:
        values = buckets[regime]
        mean = statistics.mean(values) if values else None
        if mean is not None:
            means[regime] = mean
        report["regimes"][regime] = {
            "mean_tau": round(mean, 4) if mean is not None else None,
            "samples": len(values),
            "min": min(values) if values else None,
            "max": max(values) if values else None,
        }
    if "structured" in means and "live" in means and means["live"] > 0:
        ratio = means["structured"] / means["live"]
        if not _finite(ratio):
            raise ValueError("structured_over_live ratio is not finite")
        report["structured_over_live"] = round(ratio, 4)
    return report


def estimated_speedup(tau: float, depth: int, draft_cost: float) -> float:
    """Memory-bound speculative speedup for one verify step.

    A step drafts `depth` tokens (cost `depth * draft_cost` in target-token
    units), verifies them in one target pass, and emits `tau + 1` tokens:
    the accepted drafts plus the bonus token. So
    `speedup = (1 + tau) / (1 + depth * draft_cost)`. This is an estimate
    for planning, not a substitute for measuring.
    """
    if (isinstance(tau, bool) or not isinstance(tau, (int, float))
            or not _finite(tau) or tau < 0):
        raise ValueError("tau must be a finite number >= 0")
    if isinstance(depth, bool) or not isinstance(depth, int) or not _finite(depth) or depth < 1:
        raise ValueError("depth must be a finite integer >= 1")
    if (isinstance(draft_cost, bool) or not isinstance(draft_cost, (int, float))
            or not _finite(draft_cost) or draft_cost < 0):
        raise ValueError("draft_cost must be a finite number >= 0")
    denom = BONUS_TOKEN + depth * draft_cost
    if not _finite(denom) or denom <= 0:
        raise ValueError("estimated_speedup denominator is not finite")
    speedup = (tau + BONUS_TOKEN) / denom
    if not _finite(speedup):
        raise ValueError("estimated_speedup is not finite")
    return speedup


def tau_report(acceptance: list[dict[str, object]], depth: int, draft_cost: float) -> dict[str, object]:
    """Stratified acceptance plus per-regime speedup estimates and the audit verdict."""
    report = tau_by_regime(acceptance)
    estimates: dict[str, object] = {}
    for regime, stats in report["regimes"].items():
        tau = stats["mean_tau"]
        if tau is not None:
            estimates[regime] = {
                "estimated_speedup": round(estimated_speedup(tau, depth, draft_cost), 4),
            }
    report["speedup_estimates"] = estimates
    report["headline_audit"] = _headline_audit(report)
    return report


def _headline_audit(report: dict[str, object]) -> dict[str, object]:
    """Name the structured-vs-live gap when a headline tau is the structured one."""
    structured = report["regimes"]["structured"]["mean_tau"]
    live = report["regimes"]["live"]["mean_tau"]
    if structured is None or live is None or not live:
        return {"problem": None}
    ratio = structured / live
    if ratio > 2:
        return {
            "problem": (
                f"structured acceptance tau={structured:.2f} is {ratio:.2f}x the live mean "
                f"tau={live:.2f}: a headline quoting the structured number must say so "
                "(Neutrino-2 headlined 102.1 tok/s at tau=8.28 over a live tau=3.27)"
            )
        }
    return {"problem": None}


def load_json(path: Path) -> dict[str, object]:
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    gate_p = sub.add_parser("gate", help="per-benchmark retention floor verdict")
    gate_p.add_argument("--results", type=Path, required=True)
    gate_p.add_argument("--floors", type=Path, help='JSON like {"gpqa_diamond": 0.97, "*": 0.95}')

    tau_p = sub.add_parser("tau", help="tau-stratified acceptance report")
    tau_p.add_argument("--acceptance", type=Path, required=True)
    tau_p.add_argument("--depth", type=int, default=8)
    tau_p.add_argument("--draft-cost", type=float, default=0.05)

    args = parser.parse_args(argv)
    try:
        if args.cmd == "gate":
            floors = load_json(args.floors) if args.floors else None
            report = gate(load_json(args.results), floors)
        else:
            acceptance = load_json(args.acceptance).get("acceptance")
            if not isinstance(acceptance, list):
                raise ValueError("acceptance file needs an \"acceptance\" list")
            report = tau_report(acceptance, args.depth, args.draft_cost)
        output = json.dumps(report, indent=2, allow_nan=False)
    except ValueError as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        return REFUSE
    print(output)
    if args.cmd == "gate":
        return 0 if report["pass"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
