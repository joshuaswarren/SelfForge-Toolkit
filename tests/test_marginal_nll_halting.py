"""Tests for scripts/marginal_nll_halting.py (WB #260, 0xMagnus + DeepSWE).

The dispatch gates: the halter fires on the *NLL gain* (0.02-nat CE
threshold), not hidden-state deltas; and the over-loop check halts only
when a state key actually starts cycling.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import marginal_nll_halting as mh


# ---------------------------------------------------------------------------
# MarginalNLLHalter — CE-gain semantics
# ---------------------------------------------------------------------------


def test_halter_no_halt_while_gain_pays():
    h = mh.MarginalNLLHalter(gain_threshold=0.02, patience=2)
    ces = [2.0, 1.0, 0.7, 0.5]  # gains 1.0, 0.3, 0.2 — all >> 0.02
    for ce in ces:
        assert not h.step(ce).halt


def test_halter_halts_when_gain_below_threshold_for_patience():
    h = mh.MarginalNLLHalter(gain_threshold=0.02, patience=2)
    decisions = [h.step(c) for c in [1.0, 1.0, 0.995]]
    # gains: 0.0 (below → 1), 0.005 (below → 2) → halt at 3rd step
    assert not decisions[1].halt
    assert decisions[2].halt and decisions[2].reason == "marginal_gain"
    assert decisions[2].gain == pytest.approx(0.005)


def test_halter_patience_resets_on_recovery():
    h = mh.MarginalNLLHalter(gain_threshold=0.02, patience=2)
    h.step(1.0)
    h.step(0.999)   # below → count 1
    assert not h.step(0.9).halt    # gain 0.099 ≥ threshold → reset
    assert not h.step(0.899).halt  # below → count 1 again
    assert h.step(0.8985).halt     # below → count 2 → halt


def test_halter_patience_one_halts_immediately():
    h = mh.MarginalNLLHalter(gain_threshold=0.02, patience=1)
    h.step(1.0)
    assert h.step(0.99).halt  # gain 0.01 < 0.02


def test_halter_max_steps_hard_cap():
    h = mh.MarginalNLLHalter(max_steps=3)
    h.step(2.0)
    h.step(1.0)
    d = h.step(0.5)
    assert d.halt and d.reason == "max_steps"


def test_halter_negative_gain_halts():
    h = mh.MarginalNLLHalter(patience=1)
    h.step(0.5)
    d = h.step(0.9)
    assert d.halt and d.reason == "marginal_gain" and d.gain < 0


def test_halter_validates_args_and_input():
    with pytest.raises(ValueError):
        mh.MarginalNLLHalter(gain_threshold=0.0)
    with pytest.raises(ValueError):
        mh.MarginalNLLHalter(gain_threshold=1.5)
    with pytest.raises(ValueError):
        mh.MarginalNLLHalter(patience=0)
    with pytest.raises(ValueError):
        mh.MarginalNLLHalter(max_steps=0)
    h = mh.MarginalNLLHalter()
    with pytest.raises(ValueError):
        h.step(float("nan"))
    with pytest.raises(ValueError):
        h.step(-0.1)


def test_default_threshold_is_002_nats():
    assert mh.DEFAULT_GAIN_THRESHOLD == 0.02


def test_halter_rejects_infinite_ce():
    h = mh.MarginalNLLHalter()
    assert not h.step(1.0).halt
    with pytest.raises(ValueError):
        h.step(float("inf"))


# ---------------------------------------------------------------------------
# OverLoopGuard — DeepSWE anti-over-looping
# ---------------------------------------------------------------------------


def test_overloop_no_halt_on_distinct_states():
    g = mh.OverLoopGuard(cycle_repeat=2)
    for i in range(20):
        assert not g.step(f"state-{i}").halt


def test_overloop_single_repeat_is_coincidence():
    g = mh.OverLoopGuard(cycle_repeat=2)
    g.step("a")
    g.step("b")
    d = g.step("a")  # seen twice = 2 ≤ repeat → still fine
    assert not d.halt


def test_overloop_halts_on_confirmed_orbit():
    g = mh.OverLoopGuard(cycle_repeat=2)
    for key in ["a", "b", "a", "b"]:
        assert not g.step(key).halt
    d = g.step("a")  # third sighting → orbit confirmed
    assert d.halt and d.reason == "over_loop"


def test_overloop_window_evicts_old_keys():
    g = mh.OverLoopGuard(cycle_repeat=1, window=4)
    g.step("x")
    for i in range(10):  # push x out of the window
        g.step(f"k{i}")
    # 'x' evicted → count restarts; first sighting of a 'new' key is fine
    assert not g.step("x").halt
    d = g.step("x")  # second sighting within window → > repeat → halt
    assert d.halt and d.reason == "over_loop"


def test_overloop_counts_the_key_after_the_window_evicts():
    g = mh.OverLoopGuard(cycle_repeat=2, window=3)
    for key in ["A", "A", "B", "A"]:  # the active window A B A holds two As, not three
        assert not g.step(key).halt
    g = mh.OverLoopGuard(cycle_repeat=2, window=3)
    assert [g.step(k).halt for k in ["A", "A", "A"]] == [False, False, True]


def test_overloop_max_steps_cap():
    g = mh.OverLoopGuard(max_steps=2)
    g.step("a")
    assert g.step("b").reason == "max_steps"


def test_overloop_validates():
    with pytest.raises(ValueError):
        mh.OverLoopGuard(cycle_repeat=0)
    with pytest.raises(ValueError):
        mh.OverLoopGuard(window=1)
    with pytest.raises(ValueError):
        mh.OverLoopGuard(max_steps=0)
    g = mh.OverLoopGuard()
    with pytest.raises(ValueError):
        g.step([1, 2])  # unhashable


# ---------------------------------------------------------------------------
# Honest-signal property: the head consumes CE, not hidden deltas
# ---------------------------------------------------------------------------


def test_halter_uses_ce_gain_not_step_count():
    # A loop whose hidden deltas would read "converged" (geometric shrink)
    # still runs while CE keeps paying — the trap this head avoids.
    h = mh.MarginalNLLHalter(gain_threshold=0.02, patience=2)
    ces = [2.0, 1.6, 1.3, 1.05, 0.85]  # gains .4/.3/.25/.2 → still paying
    for ce in ces:
        assert not h.step(ce).halt
