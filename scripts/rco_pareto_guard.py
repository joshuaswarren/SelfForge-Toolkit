#!/usr/bin/env python3
"""Unrotated-RCO Pareto guard (workbook #188).

GSQ (arXiv:2604.18556) learns each tensor's grid — including the rotation
the grid assumes. RCO (arXiv:2605.00649) then picks types on that rotated
weight space. Chiseled's RCO builds transplanted ISTA-DASLab's allocation
onto different weights with a new imatrix and, per the model card, "did
not recompute the GSQ rotation": a raw RCO table like that lands off the
published Pareto front.

This guard flags any allocation/plan that cannot show rotation
provenance. A plan passes when it declares a GSQ rotation applied to the
same model the allocation targets — or explicitly recomputed for it.

    rco_pareto_guard.py check --plan gen9-q3-plan.json
    rco_pareto_guard.py check --plan plan.json --strict

Exit status is 1 whenever a flag fires (--strict: any flag fails; the
default already fails on `unrotated-rco` and `donor-rco-unrotated`).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Flag codes (stable — tests and receipts grep on these).
UNROTATED = "unrotated-rco"
DONOR_UNROTATED = "donor-rco-unrotated"
MISSING_MODEL = "missing-target-model"


def flags(plan: dict) -> list[str]:
    """Every Pareto violation in an RCO plan/allocation.

    Provenance is read from `plan["provenance"]` first, falling back to
    top-level keys so plain rco_recipe plans can be checked too:
      gsq_rotation           truthy when a GSQ rotation was applied
      rotation_model         which model the rotation was computed for
      allocation_source      "self" or a donor repo/build name
      rotation_recomputed    true when a donor table was re-rotated
    A missing declaration is a flag, not a pass — the guard errs toward
    quarantine, exactly like the imatrix gate in rco_recipe.
    """
    if not isinstance(plan, dict):
        raise ValueError("plan must be a JSON object")
    prov = plan.get("provenance") or {}
    if type(prov) is not dict:
        raise ValueError("plan.provenance must be an object")
    def read(k, d=None):
        return prov.get(k, plan.get(k, d))
    out = []
    if not read("model") and not prov.get("target_model"):
        out.append(MISSING_MODEL)
    rotation = read("gsq_rotation")
    source = read("allocation_source") or read("donor")
    target = prov.get("target_model") or plan.get("model")
    if not rotation:
        out.append(UNROTATED)
    is_transplant = bool(source) and source not in ("self", target)
    if is_transplant and not (read("rotation_recomputed")
                            or (rotation and read("rotation_model") == target)):
        out.append(DONOR_UNROTATED)
    return out


def check(plan: dict, strict: bool = False) -> tuple[bool, list[str]]:
    found = flags(plan)
    blocking = set(found if strict else (set(found) & {UNROTATED, DONOR_UNROTATED, MISSING_MODEL}))
    return (not blocking, found)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check", help="flag an RCO plan lacking GSQ-rotation provenance")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--strict", action="store_true", help="any flag fails, not just blocking ones")
    args = ap.parse_args(argv)
    plan = json.loads(args.plan.read_text())
    ok, found = check(plan, strict=args.strict)
    for f in found:
        print(f"FLAG {f}", file=sys.stderr)
    print("pareto-guard: clean" if ok else f"pareto-guard: {len(found)} flag(s)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
