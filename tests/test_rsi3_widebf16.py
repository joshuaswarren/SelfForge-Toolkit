"""Tests for scripts/rsi3_widebf16.py — wide-BF16 exactness generator/checker.

Run: python3 -m pytest tests/test_rsi3_widebf16.py
"""

from __future__ import annotations

import math
import struct
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import rsi3_widebf16 as wb


def _f64_hex(x: float) -> str:
    return f"{struct.unpack('>Q', struct.pack('>d', x))[0]:016x}"


def _bf16_value(bits: int) -> float:
    return wb.bf16_bits_to_f64(bits)


def test_bf16_roundtrip_exact():
    # 1.0 = sign 0, exp 127, mant 0 -> 0x3f80
    assert wb.bf16_bits_to_f64(0x3F80) == 1.0
    assert wb.bf16_bits_to_fraction(0x3F80) == Fraction(1)
    # -2.0 -> sign 1, exp 128, mant 0 -> 0xc000
    assert wb.bf16_bits_to_f64(0xC000) == -2.0
    # smallest normal in default band: exp field 115 -> 2**-12
    assert wb.bf16_bits_to_f64(115 << 7) == 2**-12


def test_gen_deterministic():
    a = wb.gen_cases(4, 8, 4, seed=7)
    b = wb.gen_cases(4, 8, 4, seed=7)
    assert a == b
    c = wb.gen_cases(4, 8, 4, seed=8)
    assert a != c


def test_gen_band_bounds():
    doc = wb.gen_cases(32, 16, 4, seed=3, band=12)
    for case in doc["cases"]:
        for t in case["terms"]:
            bits = int(t, 16)
            exp_field = (bits >> 7) & 0xFF
            # unbiased exponent in [-12, 11] -> values in [2**-12, 2**12)
            assert 127 - 12 <= exp_field < 127 + 12
            assert exp_field != 0 and exp_field != 0xFF


def test_gen_reference_is_exact():
    doc = wb.gen_cases(2, 6, 2, seed=5)
    case = doc["cases"][0]
    exact = Fraction(case["reference_exact"])
    manual = sum(
        (wb.bf16_bits_to_fraction(int(t, 16)) for t in case["terms"]), Fraction(0)
    )
    assert exact == manual
    assert case["reference_f64"] == _f64_hex(float(exact))


def test_gen_orders_cover_permutations():
    doc = wb.gen_cases(1, 6, 4, seed=9)
    orders = doc["cases"][0]["orders"]
    assert orders[0] == list(range(6))
    assert len(orders) == 4
    assert all(sorted(o) == list(range(6)) for o in orders)
    assert len({tuple(o) for o in orders}) == 4


def _results_for(case, fn):
    """Build a results doc by applying fn(order)->value to each permutation."""
    rows = []
    for perm, order in enumerate(case["orders"]):
        terms = [wb.bf16_bits_to_f64(int(t, 16)) for t in case["terms"]]
        rows.append(
            {
                "case_id": case["case_id"],
                "perm": perm,
                "value": _f64_hex(fn(terms, order)),
            }
        )
    return {"schema": wb.SCHEMA_RESULTS, "results": rows}


def test_check_passes_for_exact_kernel():
    doc = wb.gen_cases(4, 12, 4, seed=11)
    results = {"schema": wb.SCHEMA_RESULTS, "results": []}
    for case in doc["cases"]:
        results["results"].extend(
            _results_for(case, lambda terms, order: math.fsum(terms[i] for i in order))[
                "results"
            ]
        )
    verdict = wb.check_results(doc, results, max_rel_err=1e-12, max_spread_rel=1e-12)
    assert verdict["verdict"] == "pass"
    assert verdict["cases_passed"] == 4


def _bf16_round(x: float) -> float:
    """Round a float64 to bf16 precision via an f32 detour (RNE)."""
    f32 = struct.unpack(">I", struct.pack(">f", x))[0]
    lsb = (f32 >> 16) & 1
    rounded = (f32 + 0x7FFF + lsb) & 0xFFFFFFFF
    return struct.unpack(">f", struct.pack(">I", rounded & 0xFFFF0000))[0]


def test_check_flags_order_sensitive_kernel():
    """A bf16-accumulator kernel is genuinely order-sensitive: mixed-magnitude
    permutations diverge far beyond the exact bound."""
    doc = wb.gen_cases(8, 24, 8, seed=13, band=12)

    def bf16_kernel(terms, order):
        acc = 0.0
        for i in order:
            acc = _bf16_round(acc + terms[i])
        return acc

    results = {"schema": wb.SCHEMA_RESULTS, "results": []}
    for case in doc["cases"]:
        results["results"].extend(_results_for(case, bf16_kernel)["results"])
    verdict = wb.check_results(doc, results, max_rel_err=1e-3, max_spread_rel=1e-6)
    assert verdict["order_failures"] >= 1 or verdict["verdict"] == "fail"


def test_check_flags_missing_and_malformed():
    doc = wb.gen_cases(2, 8, 4, seed=17)
    results = {
        "schema": wb.SCHEMA_RESULTS,
        "results": [
            {"case_id": doc["cases"][0]["case_id"], "perm": 0, "value": "zz"},
            {"case_id": doc["cases"][0]["case_id"], "perm": 1, "value": _f64_hex(0.5)},
            {"case_id": doc["cases"][0]["case_id"], "perm": 99, "value": _f64_hex(0.5)},
        ],
    }
    verdict = wb.check_results(doc, results, max_rel_err=1.0, max_spread_rel=1.0)
    assert verdict["results_malformed"] == 2
    assert verdict["results_missing"] >= 1
    assert verdict["cases_passed"] == 0


def test_check_rejects_empty_results():
    doc = wb.gen_cases(2, 8, 4, seed=19)
    verdict = wb.check_results(doc, {"results": []}, 1.0, 1.0)
    assert verdict["verdict"] == "fail"
    assert verdict["cases_passed"] == 0


def test_gen_rejects_bad_params():
    import pytest

    with pytest.raises(ValueError):
        wb.gen_cases(0, 4, 2, 1)
    with pytest.raises(ValueError):
        wb.gen_cases(1, 1, 2, 1)
    with pytest.raises(ValueError):
        wb.gen_cases(1, 4, 0, 1)
