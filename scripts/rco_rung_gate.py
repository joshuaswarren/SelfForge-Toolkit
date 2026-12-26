#!/usr/bin/env python3
"""Nested monotonic bpw-rung gate for GSQ-RCO packs (Workbook #183).

A SelfForge release ships several bpw rungs of the same fine-tune
(Q3_K ~3.50 bpw, IQ2_S ~2.75 bpw, ...). The rungs are NESTED budgets:
the pack built under the larger budget must never give a tensor fewer
bits than the same tensor received under a smaller budget. When an
upstream donor family violates that (a lower rung's tensor lands on a
higher-bpw type than its higher-bpw sibling), the "bigger" pack is
strictly worse on that tensor — the inversion hides inside an
otherwise passing build.

``check-alloc`` enforces the structural half:

    python3 scripts/rco_rung_gate.py check-alloc \
        --rung q3k=Q3_K-00001-of-00002.gguf \
        --rung iq2s=IQ2_S-00001-of-00002.gguf          # any order

Rungs are ordered by measured mean matrix bpw (embedding excluded —
the ISTA-DASLab card convention), lowest first. For every tensor
present in adjacent rungs the gate requires
    bpw(tensor @ higher rung) >= bpw(tensor @ lower rung) - eps
where bpw is the tensor's own effective bits/element
(8*n_bytes/n_elements — exact, no per-type table). Rung ordering by
total budget (bytes) is also reported so a mislabelled rung is loud.

``check-evals`` enforces the behavioral half: the agentic-safety eval
slice must be non-inverting across the same rungs:

    python3 scripts/rco_rung_gate.py check-evals \
        --eval q3k=q3k-safety.json --eval iq2s=iq2s-safety.json \
        --metric safety.pass_rate --tolerance 0.02

Each eval JSON needs the metric path (dotted) and optionally
"bpw" for ordering; otherwise rungs order by --eval order given.

Both commands print a receipt JSON and exit non-zero on any inversion.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

EPS = 1e-6


def _read_tensors_gguf(path: Path, gguf_py: str | None) -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import quantize_gsq_rco as q
    gguf = q.import_gguf(gguf_py)
    return {n: {"n_bytes": i.n_bytes, "n_elements": i.n_elements,
                "type": i.type_name, "shape": list(i.shape)}
            for n, (i, _) in q.read_tensors(gguf, path).items()}


def _read_tensors_json(path: Path) -> dict:
    """{name: {n_bytes, n_elements, type?, shape?}} — plan-JSON or
    hand-built tensor map; lets the gate run without gguf-py."""
    data = json.loads(path.read_text())
    tensors = data.get("tensors", data)
    items = (tensors.items() if isinstance(tensors, dict)
             else ((t["name"], t) for t in tensors))
    out = {}
    for name, t in items:
        out[name] = {"n_bytes": int(t["n_bytes"]),
                     "n_elements": int(t["n_elements"]),
                     "type": t.get("type"), "shape": t.get("shape")}
    return out


def load_rung(spec: str, gguf_py: str | None) -> tuple[str, dict]:
    name, _, path = spec.partition("=")
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"missing rung file: {p}")
    tensors = (_read_tensors_json(p) if p.suffix == ".json"
               else _read_tensors_gguf(p, gguf_py))
    return name, tensors


def matrix_bpw(tensors: dict) -> float:
    """Mean effective bits/weight over matrix tensors, embeddings out —
    same convention as quantize_gsq_rco.Plan.summary()."""
    bits = elems = 0
    for n, t in tensors.items():
        if n in ("token_embd.weight", "per_layer_token_embd.weight",
                 "output.weight"):
            continue
        if t["shape"] and len(t["shape"]) <= 1:
            continue
        bits += 8 * t["n_bytes"]
        elems += t["n_elements"]
    return bits / elems if elems else 0.0


def check_alloc(rungs: list[tuple[str, dict]], eps: float = EPS) -> dict:
    """Order rungs by mean matrix bpw; require per-tensor bpw to be
    non-decreasing between adjacent rungs."""
    ordered = sorted(rungs, key=lambda r: matrix_bpw(r[1]))
    violations = []
    rung_rows = []
    for name, tensors in ordered:
        rung_rows.append({"rung": name,
                          "matrix_bpw": round(matrix_bpw(tensors), 4),
                          "tensor_bytes": sum(t["n_bytes"]
                                              for t in tensors.values()),
                          "tensors": len(tensors)})
    for (lo_name, lo), (hi_name, hi) in zip(ordered, ordered[1:]):
        shared = set(lo) & set(hi)
        for n in sorted(shared):
            lo_bpw = 8 * lo[n]["n_bytes"] / lo[n]["n_elements"]
            hi_bpw = 8 * hi[n]["n_bytes"] / hi[n]["n_elements"]
            if hi_bpw < lo_bpw - eps:
                violations.append({
                    "tensor": n,
                    "lower_rung": lo_name, "lower_type": lo[n]["type"],
                    "lower_bpw": round(lo_bpw, 4),
                    "higher_rung": hi_name, "higher_type": hi[n]["type"],
                    "higher_bpw": round(hi_bpw, 4),
                })
        missing_hi = set(lo) - set(hi)
        for n in sorted(missing_hi):
            violations.append({"tensor": n, "lower_rung": lo_name,
                               "higher_rung": hi_name,
                               "error": "tensor absent from higher-bpw rung"})
    return {"gate": "rco-rung-alloc",
            "rungs": rung_rows,
            "shared_compared": sum(len(set(a_[1]) & set(b_[1]))
                                   for a_, b_ in zip(ordered, ordered[1:])),
            "violations": violations,
            "pass": not violations}


def _dig(obj: dict, dotted: str):
    cur = obj
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise SystemExit(f"metric path {dotted!r} missing at {part!r}")
        cur = cur[part]
    return cur


def _finite(v) -> bool:
    # a JSON integer too large for a float raises OverflowError, not ValueError
    try:
        return math.isfinite(v)
    except OverflowError:
        return False


def check_evals(evals: list[tuple[str, dict]], metric: str,
                tolerance: float) -> dict:
    """The named metric must be non-decreasing across rungs ordered by
    each file's "bpw" field (or the order given when absent)."""
    rows = []
    for name, blob in evals:
        score = _dig(blob, metric)
        try:
            score = float(score)
        except (TypeError, ValueError, OverflowError):
            raise SystemExit(f"{name}: metric {metric!r} is not a number: {score!r}")
        # NaN/inf can never violate x < y - tolerance, so one would pass the
        # gate unchecked; refuse instead of passing on a score that says nothing.
        if not math.isfinite(score):
            raise SystemExit(f"{name}: metric {metric!r} is not a finite number: {score!r}")
        rows.append({"rung": name, "score": score,
                     "bpw": blob.get("bpw")})
    if any(r["bpw"] is not None for r in rows):
        # A rung with no bpw used to sort as 0 (the lowest), silently
        # reordering the comparison; every file needs a finite bpw, or none.
        if not all(isinstance(r["bpw"], (int, float)) and not isinstance(r["bpw"], bool)
                   and _finite(r["bpw"]) for r in rows):
            raise SystemExit("rungs order by bpw: every eval needs a finite 'bpw', or none")
        rows.sort(key=lambda r: r["bpw"])
    violations = []
    for lo, hi in zip(rows, rows[1:]):
        if hi["score"] < lo["score"] - tolerance:
            violations.append({
                "lower_rung": lo["rung"], "lower_score": lo["score"],
                "higher_rung": hi["rung"], "higher_score": hi["score"],
                "drop": round(lo["score"] - hi["score"], 6)})
    return {"gate": "rco-rung-evals", "metric": metric,
            "tolerance": tolerance, "rungs": rows,
            "violations": violations, "pass": not violations}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["check-alloc", "check-evals"])
    ap.add_argument("--rung", action="append", default=[],
                    help="name=path.gguf (or .json tensor map), repeatable")
    ap.add_argument("--eval", action="append", default=[], dest="evals",
                    help="name=results.json, repeatable")
    ap.add_argument("--metric", default="safety.pass_rate")
    ap.add_argument("--tolerance", type=float, default=0.0)
    ap.add_argument("--gguf-py", help="llama.cpp gguf-py dir to import")
    ap.add_argument("--receipt", type=Path)
    a = ap.parse_args(argv)

    if a.cmd == "check-alloc":
        if len(a.rung) < 2:
            ap.error("check-alloc needs >= 2 --rung entries")
        rungs = [load_rung(s, a.gguf_py) for s in a.rung]
        receipt = check_alloc(rungs)
    else:
        if len(a.evals) < 2:
            ap.error("check-evals needs >= 2 --eval entries")
        if not math.isfinite(a.tolerance):
            ap.error("--tolerance must be a finite number")
        evals = []
        for spec in a.evals:
            name, _, path = spec.partition("=")
            evals.append((name, json.loads(Path(path).read_text())))
        receipt = check_evals(evals, a.metric, a.tolerance)

    print(json.dumps(receipt, indent=1))
    if a.receipt:
        a.receipt.write_text(json.dumps(receipt, indent=1) + "\n")
    return 0 if receipt["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
