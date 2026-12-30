#!/usr/bin/env python3
"""Wide-BF16 order-sensitivity exactness generator for RSI-3 kernel candidates.

Generates deterministic reduction cases whose operands are bf16 values with
unbiased exponents inside a configurable band (default 2**-12 .. 2**12, the
"wide bf16" regime where naive accumulation order dominates the error). Each
case carries K terms, P permutations of their summation order, and an exact
rational reference sum. A candidate kernel's per-permutation outputs are then
checked for (a) exactness vs the reference and (b) order sensitivity — the
spread across permutations, which is the failure mode a fixed-order kernel
hides and a reordered one exposes.

The generator executes no kernel: ``gen`` writes cases, ``check`` scores a
results file the harness produced by feeding each permutation order to the
candidate. All arithmetic for the reference is exact (``fractions.Fraction``);
no measured run is fabricated.

bf16 bit layout: 1 sign | 8 exponent | 7 mantissa, IEEE round-to-nearest-even
on conversion. Operand generation works directly on bit patterns so every
emitted value is exactly representable.

Usage:
    python3 scripts/rsi3_widebf16.py gen --cases 64 --terms 24 --perms 8 \
        --seed 1 --out cases.jsonl
    python3 scripts/rsi3_widebf16.py check --cases cases.json \
        --results results.json --out verdict.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import struct
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

SCHEMA_CASES = "selfforge-rsi3-widebf16-cases/1"
SCHEMA_RESULTS = "selfforge-rsi3-widebf16-results/1"
SCHEMA_VERDICT = "selfforge-rsi3-widebf16-verdict/1"

# Default band: |v| in [2**-12, 2**12). Biased bf16 exponent field range.
DEFAULT_BAND = 12
_EXP_BIAS = 127


def bf16_bits_to_f64(bits: int) -> float:
    """Exact bf16 bit pattern -> float64 value."""
    return struct.unpack(">f", struct.pack(">I", bits << 16))[0]


def bf16_bits_to_fraction(bits: int) -> Fraction:
    """Exact rational value of a bf16 bit pattern (normals only)."""
    sign = -1 if bits >> 15 else 1
    exp = (bits >> 7) & 0xFF
    mant = bits & 0x7F
    if exp == 0:
        raise ValueError("subnormal bf16 operands are out of scope")
    # value = sign * (1 + mant/128) * 2**(exp - 127)
    #       = sign * (128 + mant) * 2**(exp - 134)
    shift = exp - 134
    num = sign * (128 + mant)
    if shift >= 0:
        return Fraction(num << shift, 1)
    return Fraction(num, 1 << (-shift))


def _operand_bits(rng: random.Random, band: int) -> int:
    """One bf16 pattern: random sign, exponent in band, 7-bit mantissa."""
    sign = rng.getrandbits(1) << 15
    # unbiased exponent in [-band, band): biased field in [127-band, 127+band)
    exp_field = _EXP_BIAS - band + rng.randrange(2 * band)
    mant = rng.getrandbits(7)
    return sign | (exp_field << 7) | mant


def _order_permutations(rng: random.Random, n: int, perms: int) -> list[list[int]]:
    orders = [list(range(n))]
    while len(orders) < perms:
        order = list(range(n))
        rng.shuffle(order)
        if order not in orders:
            orders.append(order)
    return orders


def gen_cases(
    n_cases: int,
    n_terms: int,
    n_perms: int,
    seed: int,
    band: int = DEFAULT_BAND,
) -> dict[str, Any]:
    """Deterministic case file: operands, order permutations, exact reference."""
    if n_cases < 1 or n_terms < 2 or n_perms < 1:
        raise ValueError("need n_cases>=1, n_terms>=2, n_perms>=1")
    if band < 1:
        raise ValueError("band must be >= 1")
    cases = []
    for i in range(n_cases):
        rng = random.Random(f"widebf16:{seed}:{i}")
        terms = [_operand_bits(rng, band) for _ in range(n_terms)]
        orders = _order_permutations(rng, n_terms, n_perms)
        exact = sum((bf16_bits_to_fraction(t) for t in terms), Fraction(0))
        ref_f64 = float(exact)  # correctly rounded fp64 of the exact sum
        cases.append(
            {
                "case_id": f"wb16-{seed}-{i:04d}",
                "seed": seed,
                "case_index": i,
                "band": band,
                "n_terms": n_terms,
                "terms": [f"{t:04x}" for t in terms],
                "orders": orders,
                "reference_exact": str(exact),
                "reference_f64": f"{struct.unpack('>Q', struct.pack('>d', ref_f64))[0]:016x}",
            }
        )
    return {"schema": SCHEMA_CASES, "generator": "rsi3_widebf16", "cases": cases}


def _f64_from_hex(text: str) -> float:
    return struct.unpack(">d", struct.pack(">Q", int(text, 16)))[0]


def _rel_err(candidate: float, reference: float) -> float | None:
    if reference == 0.0:
        return 0.0 if candidate == 0.0 else math.inf
    return abs(candidate - reference) / abs(reference)


def check_results(
    cases_doc: dict[str, Any],
    results_doc: dict[str, Any],
    max_rel_err: float,
    max_spread_rel: float,
) -> dict[str, Any]:
    """Score candidate outputs against the exact reference, per case."""
    rows = results_doc.get("results", [])
    by_case: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_case.setdefault(row.get("case_id", ""), []).append(row)

    case_verdicts = []
    totals = {
        "cases": 0,
        "results": 0,
        "missing": 0,
        "exactness_fail": 0,
        "order_fail": 0,
        "malformed": 0,
    }
    for case in cases_doc.get("cases", []):
        cid = case["case_id"]
        totals["cases"] += 1
        n_orders = len(case["orders"])
        ref = _f64_from_hex(case["reference_f64"])
        got = by_case.get(cid, [])
        seen_perms = set()
        values = []
        malformed = 0
        for row in got:
            totals["results"] += 1
            perm = row.get("perm")
            if (
                not isinstance(perm, int)
                or perm < 0
                or perm >= n_orders
                or perm in seen_perms
            ):
                malformed += 1
                continue
            seen_perms.add(perm)
            try:
                values.append(_f64_from_hex(str(row.get("value", ""))))
            except (ValueError, KeyError, struct.error):
                malformed += 1
        missing = n_orders - len(seen_perms) - malformed
        totals["missing"] += max(0, missing)
        totals["malformed"] += malformed

        errs = [_rel_err(v, ref) for v in values]
        max_err = max(errs) if errs else math.inf
        spread = 0.0
        for i in range(len(values)):
            for j in range(i + 1, len(values)):
                denom = max(abs(values[i]), abs(values[j]), abs(ref), 1e-300)
                spread = max(spread, abs(values[i] - values[j]) / denom)
        exact_ok = (
            bool(values)
            and all(e <= max_rel_err for e in errs)
            and missing == 0
            and malformed == 0
        )
        order_ok = spread <= max_spread_rel
        if values and not exact_ok:
            totals["exactness_fail"] += 1
        if values and not order_ok:
            totals["order_fail"] += 1
        case_verdicts.append(
            {
                "case_id": cid,
                "n_orders": n_orders,
                "n_results": len(values),
                "missing": max(0, missing),
                "malformed": malformed,
                "max_rel_err": max_err if math.isfinite(max_err) else "inf",
                "order_spread_rel": spread,
                "exactness_ok": exact_ok,
                "order_ok": order_ok,
                "pass": exact_ok and order_ok,
            }
        )

    passed = sum(1 for v in case_verdicts if v["pass"])
    return {
        "schema": SCHEMA_VERDICT,
        "max_rel_err": max_rel_err,
        "max_spread_rel": max_spread_rel,
        "cases_total": totals["cases"],
        "cases_passed": passed,
        "results_seen": totals["results"],
        "results_missing": totals["missing"],
        "results_malformed": totals["malformed"],
        "exactness_failures": totals["exactness_fail"],
        "order_failures": totals["order_fail"],
        "verdict": "pass"
        if passed == totals["cases"] and totals["cases"] > 0
        else "fail",
        "case_verdicts": case_verdicts,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Wide-BF16 order-sensitivity exactness generator/checker"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("gen", help="Emit deterministic wide-BF16 reduction cases")
    p_gen.add_argument("--cases", type=int, default=64)
    p_gen.add_argument("--terms", type=int, default=24)
    p_gen.add_argument("--perms", type=int, default=8)
    p_gen.add_argument("--seed", type=int, default=1)
    p_gen.add_argument(
        "--band",
        type=int,
        default=DEFAULT_BAND,
        help="operand magnitude band 2**-band .. 2**band",
    )
    p_gen.add_argument("--out", required=True)

    p_chk = sub.add_parser("check", help="Score candidate results vs exact reference")
    p_chk.add_argument("--cases", required=True)
    p_chk.add_argument("--results", required=True)
    p_chk.add_argument(
        "--max-rel-err",
        type=float,
        default=2**-7,
        help="per-result relative error bound vs exact reference",
    )
    p_chk.add_argument(
        "--max-spread-rel",
        type=float,
        default=2**-6,
        help="max pairwise relative spread across permutations",
    )
    p_chk.add_argument("--out", required=True)

    args = ap.parse_args(argv)

    if args.cmd == "gen":
        doc = gen_cases(args.cases, args.terms, args.perms, args.seed, args.band)
        Path(args.out).write_text(
            json.dumps(doc, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"gen: {len(doc['cases'])} cases -> {args.out}")
        return 0

    cases_doc = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    results_doc = json.loads(Path(args.results).read_text(encoding="utf-8"))
    verdict = check_results(
        cases_doc, results_doc, args.max_rel_err, args.max_spread_rel
    )
    Path(args.out).write_text(
        json.dumps(verdict, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"check: {verdict['verdict']} "
        f"({verdict['cases_passed']}/{verdict['cases_total']} cases) -> {args.out}"
    )
    return 0 if verdict["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
