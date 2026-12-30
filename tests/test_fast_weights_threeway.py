"""Tests for WB #273 (KAIST TTT): strict 3-way verdict + post-128K gate."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from selfforge.efficiency_lab.fast_weights import (  # noqa: E402
    HoldoutGuard,
    NightlyConsolidator,
    Post128KRetentionGate,
    three_way_verdict,
)


# ---------------------------------------------------------------------------
# Strict 3-way On/Off/Baseline
# ---------------------------------------------------------------------------


def test_threeway_passes_when_on_clears_both():
    v = three_way_verdict(on=0.9, off=0.8, baseline=0.7)
    assert v.passed and v.reason == "ok"


def test_threeway_fails_when_on_loses_to_off():
    v = three_way_verdict(on=0.7, off=0.85, baseline=0.6)
    assert not v.passed and "off" in v.reason


def test_threeway_fails_when_on_below_baseline():
    v = three_way_verdict(on=0.65, off=0.6, baseline=0.7)
    assert not v.passed and "baseline" in v.reason


def test_threeway_min_gain_required():
    assert not three_way_verdict(0.71, 0.6, 0.7, min_gain=0.05).passed
    assert three_way_verdict(0.76, 0.6, 0.7, min_gain=0.05).passed


def test_threeway_tolerance_allows_small_off_loss():
    assert three_way_verdict(0.79, 0.8, 0.6, tolerance=0.02).passed
    assert not three_way_verdict(0.77, 0.8, 0.6, tolerance=0.02).passed


def test_threeway_fails_closed_on_nonfinite():
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            three_way_verdict(bad, 0.5, 0.5)
    with pytest.raises(ValueError):
        three_way_verdict(0.5, 0.5, 0.5, tolerance=-0.1)


# ---------------------------------------------------------------------------
# Post-128K retention gate
# ---------------------------------------------------------------------------


def test_post128k_gate_is_holdout_guard_with_prefix():
    g = Post128KRetentionGate({"longctx": lambda s: 1.0}, prefix_tokens=128_000)
    assert g.prefix_tokens == 128_000
    assert g.ok({"longctx": 1.0}, {"longctx": 1.0})
    assert g.regressions({"longctx": 1.0}, {"longctx": 0.5}) == ["longctx"]
    with pytest.raises(ValueError):
        Post128KRetentionGate({"x": lambda s: 1.0}, prefix_tokens=0)


def test_post128k_needs_evaluators():
    with pytest.raises(ValueError):
        Post128KRetentionGate({})


# ---------------------------------------------------------------------------
# Wired into the nightly consolidation
# ---------------------------------------------------------------------------


class _Student:
    def __init__(self):
        self.val = 0.0
        self._snap = 0.0
        self.consolidated_flag = False

    def snapshot(self):
        return (self.val, self.consolidated_flag)

    def restore(self, snap):
        self.val, self.consolidated_flag = snap

    def consolidate(self, rank=None):
        self.consolidated_flag = True


def _night_train(student, delta):
    def _f(s):
        s.val += delta
    return _f


def test_night_with_retention_gate_consolidates_when_clean():
    s = _Student()
    guard = HoldoutGuard({"h": lambda m: 1.0})
    ret = Post128KRetentionGate({"r128": lambda m: 1.0})
    con = NightlyConsolidator(s, guard, surprise_gain=1e-6, retention=ret)
    rep = con.night(0, 10, _night_train(s, 1.0), lambda m: 1.0 - 0.5 * m.val)
    assert rep.consolidated and not rep.rolled_back
    assert rep.retention_before == {"r128": 1.0}
    assert rep.retention_after == {"r128": 1.0}
    assert rep.regressions == []


def test_night_rolls_back_on_post128k_regression():
    s = _Student()
    guard = HoldoutGuard({"h": lambda m: 1.0})
    # Retention evaluator reads the student's val: a night that pushes it
    # up *drops* long-context retention (simulated trade-off).
    ret = Post128KRetentionGate({"r128": lambda m: 1.0 - m.val})
    con = NightlyConsolidator(s, guard, surprise_gain=1e-6, retention=ret)
    rep = con.night(0, 10, _night_train(s, 0.5), lambda m: 1.0 - m.val)
    assert rep.rolled_back and not rep.consolidated
    assert rep.regressions == ["post128k:r128"]
    assert s.val == 0.0  # snapshot restored


def test_night_without_retention_gate_behaves_as_before():
    s = _Student()
    con = NightlyConsolidator(s, HoldoutGuard({"h": lambda m: 1.0}),
                              surprise_gain=1e-6)
    rep = con.night(0, 10, _night_train(s, 1.0), lambda m: 1.0 - 0.5 * m.val)
    assert rep.consolidated
    assert rep.retention_before == {} and rep.retention_after == {}


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_guard_treats_a_nonfinite_score_as_a_regression(bad):
    g = HoldoutGuard({"h": lambda m: 1.0})
    assert g.regressions({"h": 1.0}, {"h": bad}) == ["h"]
    assert g.regressions({"h": bad}, {"h": 1.0}) == ["h"]
    assert g.ok({"h": 1.0}, {"h": 1.0})


def test_night_rolls_back_on_a_nonfinite_retention_score():
    """A score that is not finite cannot show that nothing regressed."""
    s = _Student()
    ret = Post128KRetentionGate({"r128": lambda m: float("nan") if m.consolidated_flag else 1.0})
    con = NightlyConsolidator(s, HoldoutGuard({"h": lambda m: 1.0}), surprise_gain=1e-6, retention=ret)
    rep = con.night(0, 10, _night_train(s, 0.5), lambda m: 1.0 - m.val)
    assert rep.rolled_back and not rep.consolidated
    assert rep.regressions == ["post128k:r128"]
    assert s.val == 0.0 and not s.consolidated_flag


def test_night_rolls_back_on_a_nonfinite_holdout_score():
    s = _Student()
    hold = HoldoutGuard({"h": lambda m: float("inf") if m.val else 1.0})
    con = NightlyConsolidator(s, hold, surprise_gain=1e-6)
    rep = con.night(0, 10, _night_train(s, 1.0), lambda m: 1.0 - m.val)
    assert rep.rolled_back and not rep.consolidated
    assert rep.regressions == ["h"]
    assert s.val == 0.0
