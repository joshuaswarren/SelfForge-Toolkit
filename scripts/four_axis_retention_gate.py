#!/usr/bin/env python3
"""Accept a merged model only if it kept what the post-trained model could do (WB #304).

Four axes, all measured on the same items before and after the merge:

* ``math``, ``coding``, ``tool_use``: the pass rate (``tool_use`` includes following instructions);
* ``think_close``: the share of answers whose reasoning block is closed properly.

``think_close`` is counted here, from the raw answers. A model that has begun to forget its
post-training often still solves the task and only stops writing ``</think>``, and then
every consumer that splits on the tag gets nothing.

How much a score may drop comes from the reference model itself: it runs at least three times
with different seeds, and the floor is ``k`` standard deviations of those runs. It is never
below one item, which is the smallest difference the test can show. An axis fails when the
mean of the candidate is below the mean of the reference by more than its floor.

A floor above ``--max-floor`` is refused. A reference that noisy would let real damage pass.

Each run is one JSON file::

    {"seed": 1, "axes": {"math": [{"id": "m1", "ok": true}], "coding": [...], "tool_use": [...],
                         "think_close": [{"id": "t1", "text": "...</think> 42"}]},
     "target": 0.61}

``target`` is optional: the score on the new knowledge. With it the gate names the best
candidate that passed, for example the best lambda of a sweep.

Usage::

    python3 scripts/four_axis_retention_gate.py --reference ref-*.json \
        --candidate lambda-0.25 a1.json a2.json a3.json --candidate lambda-0.5 b1.json b2.json b3.json

Exit 0 when a candidate passed, 1 when none did, 44 when the runs cannot be compared.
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
import winners_curse  # noqa: E402

SCHEMA = "selfforge-retention-gate/1"
REFUSE = 44
AXES = ("math", "coding", "tool_use", "think_close")
MIN_RUNS = 3
SIGMAS = 2.0
MAX_FLOOR = 0.05


class Refused(ValueError):
    """The runs cannot support a decision."""


def closes_think(text: str) -> bool:
    """One ``</think>``, after the opening tag if there is one. Many chat templates write the
    opening tag themselves, so the answer may start inside the block. A second closing tag is
    a loop or a leak and not a closed block."""
    return text.count("</think>") == 1 and text.count("<think>") <= 1 and "<think>" not in text.partition("</think>")[2]


def _outcomes(run: Mapping[str, Any], axis: str, where: str) -> dict[str, bool]:
    rows = (run.get("axes") or {}).get(axis)
    if not isinstance(rows, list) or not rows:
        raise Refused(f"{where}: no rows for {axis}")
    found: dict[str, bool] = {}
    for row in rows:
        item, value = row.get("id"), row.get("text" if axis == "think_close" else "ok")
        if not isinstance(item, str) or not isinstance(value, str if axis == "think_close" else bool):
            raise Refused(f"{where}: {axis} has a row without an id or a result: {row!r:.120}")
        if item in found:
            raise Refused(f"{where}: {axis} has {item} twice")
        found[item] = closes_think(value) if axis == "think_close" else value
    return found


def _rates(runs: Sequence[Mapping[str, Any]], items: dict[str, set[str]], name: str) -> dict[str, list[float]]:
    """The score of each run on each axis. ``items`` fixes the item set at the first run seen."""
    if len(runs) < MIN_RUNS:
        raise Refused(f"{name}: {len(runs)} runs, and the gate needs {MIN_RUNS}")
    seeds = [run.get("seed") for run in runs]
    if None in seeds or len(set(map(repr, seeds))) != len(seeds):
        raise Refused(f"{name}: every run needs a seed of its own, got {seeds}")
    rates: dict[str, list[float]] = {axis: [] for axis in AXES}
    for seed, run in zip(seeds, runs):
        for axis in AXES:
            outcomes = _outcomes(run, axis, f"{name} seed {seed}")
            if outcomes.keys() != items.setdefault(axis, set(outcomes)):
                raise Refused(f"{name} seed {seed}: {axis} was measured on different items")
            rates[axis].append(statistics.fmean(outcomes.values()))
    return rates


def gate(reference: Sequence[Mapping[str, Any]], candidates: Mapping[str, Sequence[Mapping[str, Any]]], *,
         sigmas: float = SIGMAS, max_floor: float = MAX_FLOOR) -> dict[str, Any]:
    if not candidates:
        raise Refused("no candidate to judge")
    if not (math.isfinite(sigmas) and sigmas > 0 and 0 < max_floor < 1):
        raise Refused(f"sigmas must be above 0 and max_floor between 0 and 1, got {sigmas} and {max_floor}")
    items: dict[str, set[str]] = {}
    base, axes = _rates(reference, items, "reference"), {}
    for axis in AXES:
        sigma = winners_curse.sigma_null(base[axis])
        floor = max(winners_curse.aa_noise_floor(sigma, sigmas), 1 / len(items[axis]))
        if floor > max_floor:
            raise Refused(f"{axis}: the reference cannot show a drop below {floor:.3f}, and the limit is {max_floor}. Add items or runs")
        axes[axis] = {"items": len(items[axis]), "reference": statistics.fmean(base[axis]), "sigma": sigma, "floor": floor}
    verdicts: dict[str, Any] = {}
    for name, runs in candidates.items():
        rates = _rates(runs, items, name)
        drops = {axis: axes[axis]["reference"] - statistics.fmean(rates[axis]) for axis in AXES}
        # The tolerance covers float noise in the means. One item is never that small.
        failed = [axis for axis in AXES if drops[axis] > axes[axis]["floor"] + 1e-9]
        targets = [run.get("target") for run in runs]
        measured = all(isinstance(t, (int, float)) and not isinstance(t, bool) and math.isfinite(t) for t in targets)
        if not measured and any(t is not None for t in targets):
            raise Refused(f"{name}: target must be a number in every run or in none, got {targets}")
        verdicts[name] = {"passed": not failed, "failed_axes": failed, "drops": drops, "target": statistics.fmean(targets) if measured else None}
    passed = [name for name, v in verdicts.items() if v["passed"]]
    scored = [name for name in passed if verdicts[name]["target"] is not None]
    if scored and len(scored) != len(passed):
        raise Refused("some passing candidates have a target score and some do not")
    # max() keeps the first of equals, so list a sweep from the smallest lambda up.
    best = max(scored, key=lambda name: verdicts[name]["target"]) if scored else None
    return {"schema": SCHEMA, "sigmas": sigmas, "max_floor": max_floor, "axes": axes, "candidates": verdicts, "passed": passed, "best": best}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Four-axis retention gate (WB #304)")
    ap.add_argument("--reference", type=Path, nargs="+", required=True, help="runs of the post-trained model before the merge")
    ap.add_argument("--candidate", nargs="+", action="append", required=True, metavar=("NAME", "RUN"), help="a name and its runs; repeat for a sweep")
    ap.add_argument("--sigmas", type=float, default=SIGMAS)
    ap.add_argument("--max-floor", type=float, default=MAX_FLOOR)
    args = ap.parse_args(argv)
    try:
        names = [name for name, *_ in args.candidate]
        if len(set(names)) != len(names):
            raise Refused(f"candidate names must differ, got {names}")
        result = gate([json.loads(p.read_text()) for p in args.reference],
                      {name: [json.loads(Path(p).read_text()) for p in runs] for name, *runs in args.candidate},
                      sigmas=args.sigmas, max_floor=args.max_floor)
    except (Refused, OSError, ValueError) as error:
        print(json.dumps({"refused": str(error)}))
        return REFUSE
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
