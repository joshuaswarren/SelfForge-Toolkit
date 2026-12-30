"""Non-finite speedup evidence must not grade: Infinity must not be a win,
NaN must not silently become a regression, and the rebase refuses a corrupt
factor (the #302/#338 class — a parser that fails open). Host-only."""

import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import rsi3_real_baseline_grader as grader


def test_first_number_refuses_nan_and_infinity():
    assert grader._first_number({"abba_speedup_vs_ref_impl": float("nan")}, grader._COMPILED_SPEEDUP_KEYS) == (None, None)
    assert grader._first_number({"abba_speedup_vs_ref_impl": float("inf")}, grader._COMPILED_SPEEDUP_KEYS) == (None, None)
    assert grader._first_number({"speedup_vs_eager": float("-inf")}, grader._EAGER_SPEEDUP_KEYS) == (None, None)


def test_first_number_still_accepts_finite_evidence():
    assert grader._first_number({"abba_speedup_vs_ref_impl": 4.5}, grader._COMPILED_SPEEDUP_KEYS) == (
        "abba_speedup_vs_ref_impl", 4.5)
    assert grader._first_number({"timing": {"speedup_vs_prod": 2}}, grader._COMPILED_SPEEDUP_KEYS) == (
        "timing.speedup_vs_prod", 2.0)
    # a bool is still not a measurement, and neither is a string number
    assert grader._first_number({"abba_speedup_vs_ref_impl": True}, grader._COMPILED_SPEEDUP_KEYS) == (None, None)
    assert grader._first_number({"abba_speedup_vs_ref_impl": "4.5"}, grader._COMPILED_SPEEDUP_KEYS) == (None, None)


def test_an_infinity_literal_in_a_receipt_is_evidence_free():
    # json.loads accepts the bare Infinity/NaN literals a poisoned or
    # hand-edited receipt can carry — the grader must see no evidence
    row = json.loads('{"abba_speedup_vs_ref_impl": Infinity, "timing": {"speedup_vs_prod": NaN}}')
    assert grader._first_number(row, grader._COMPILED_SPEEDUP_KEYS) == (None, None)


def test_infinity_never_grades_a_win():
    # the shape of the bug: _bucket(inf, min_speedup) returned "win"
    assert grader._bucket(float("inf"), 2.0, 0.05) == "ungradeable"
    with pytest.raises(ValueError):
        grader.rebase_speedup(float("inf"), 2.0)


def test_nan_never_slips_through_the_rebase():
    with pytest.raises(ValueError):
        grader.rebase_speedup(float("nan"), 2.0)
    with pytest.raises(ValueError):
        grader.rebase_speedup(5.0, float("nan"))
    with pytest.raises(ValueError):
        grader.rebase_speedup(float("nan"), float("inf"))


def test_the_rebase_still_refuses_a_nonpositive_factor_and_scores_finite_pairs():
    with pytest.raises(ValueError):
        grader.rebase_speedup(3.0, 0.0)
    with pytest.raises(ValueError):
        grader.rebase_speedup(3.0, -1.0)
    # the documented 4.74x-vs-4.70x tie
    assert grader.rebase_speedup(4.74, 4.70) == pytest.approx(1.0085, rel=1e-3)
    assert math.isfinite(grader.rebase_speedup(4.74, 4.70))


def test_a_json_int_too_large_for_a_float_is_not_a_crash():
    # math.isfinite raises OverflowError (not ValueError) on an int past the
    # float range - a receipt can carry one without it ever being a float.
    huge = 10 ** 400
    assert grader._first_number({"abba_speedup_vs_ref_impl": huge}, grader._COMPILED_SPEEDUP_KEYS) == (None, None)
    assert grader._first_number({"timing": {"speedup_vs_prod": huge}}, grader._COMPILED_SPEEDUP_KEYS) == (None, None)
    assert grader._bucket(huge, 2.0, 0.05) == "ungradeable"
    with pytest.raises(ValueError):
        grader.rebase_speedup(huge, 2.0)
    with pytest.raises(ValueError):
        grader.rebase_speedup(3.0, huge)


def test_a_huge_json_int_is_evidence_free_not_a_crash():
    # json parses a 400-digit number as int; float() and math.isfinite
    # both raise OverflowError on it, which must land in the same
    # evidence-free refusals instead of a traceback (wD CHANGES, #338 class)
    huge = 10 ** 400
    assert grader._first_number({"abba_speedup_vs_ref_impl": huge}, grader._COMPILED_SPEEDUP_KEYS) == (None, None)
    assert grader._first_number({"timing": {"speedup_vs_prod": huge}}, grader._COMPILED_SPEEDUP_KEYS) == (None, None)
    with pytest.raises(ValueError):
        grader.rebase_speedup(huge, 2.0)
    with pytest.raises(ValueError):
        grader.rebase_speedup(2.0, huge)
    # the compiled factor falls through every source and grades ungradeable
    assert grader._compiled_factor_for({"baseline_speedup_vs_eager": huge}, None) is None
    assert grader._compiled_factor_for({"timing": {"baseline_speedup_vs_eager": huge}}, None) is None
    assert grader._compiled_factor_for({"baseline_ms": huge, "eager_ms": 1.0}, None) is None
