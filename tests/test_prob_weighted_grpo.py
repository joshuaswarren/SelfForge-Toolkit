"""T1-06 self-damping prob-weighted offline GRPO (HALO tier-1)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import prob_weighted_grpo as g  # noqa: E402


def _row(reward, n_tokens, mean_log_prob=-0.1):
    return {"reward": reward, "n_tokens": n_tokens,
            "mean_log_prob": mean_log_prob}


# ------------------------------------------------------------------ pieces

def test_group_accuracy_and_gate():
    assert g.group_accuracy([1, 0, 1, 1]) == 0.75
    assert g.compression_gate(0.0) == 0.0
    assert g.compression_gate(0.20) == 0.0          # at the floor: no pressure
    assert g.compression_gate(0.19) == 0.0          # below floor: none
    assert g.compression_gate(1.0) == 1.0
    assert g.compression_gate(0.6) == pytest.approx(0.5)


def test_confidence_weight_floored_by_min_log_prob():
    floor = math.exp(g.MIN_LOG_PROB)
    assert g.confidence_weight(-0.01) == pytest.approx(math.exp(-0.01))
    assert g.confidence_weight(-3.0) == pytest.approx(floor)   # clamped
    assert g.confidence_weight(float("-inf")) == pytest.approx(floor)
    with pytest.raises(ValueError):
        g.confidence_weight(-0.5, min_log_prob=0.5)


def test_grpo_advantages_zero_mean():
    adv = g.grpo_advantages([0, 0, 1, 1])
    assert sum(adv) == pytest.approx(0.0, abs=1e-6)
    assert adv[2] == adv[3] and adv[0] == adv[1] and adv[2] > adv[0]


# -------------------------------------------------------------- the module

def test_short_confident_correct_gets_boost():
    group = [_row(1, 100, -0.05), _row(1, 800, -0.05), _row(0, 50)]
    adv, rec = g.prob_weighted_advantages(group)
    assert rec["accuracy"] == pytest.approx(2 / 3)
    # longest correct rollout has rel_len 1.0 -> boost exactly 0 by design
    assert rec["gate"] > 0 and rec["n_boosted"] == 1
    assert adv[0] > adv[1]                # shorter correct beats longer correct
    # the wrong rollout earns NO length reward: short + wrong stays negative
    assert adv[2] < 0


def test_below_floor_is_exact_plain_grpo():
    group = [_row(0, 100), _row(0, 700), _row(0, 300),
             _row(0, 900), _row(1, 400), _row(0, 200)]  # acc = 1/6 < 0.20
    adv, rec = g.prob_weighted_advantages(group)
    assert rec["gate"] == 0.0
    assert adv == pytest.approx(g.grpo_advantages(
        [0, 0, 0, 0, 1, 0]))


def test_low_probability_correct_gets_minimal_boost():
    # same length, different confidence: the confident win must outscore the
    # lucky one — the damping weight is the policy's own probability
    group = [_row(1, 100, -0.01), _row(1, 100, -5.0),
             _row(1, 400, -0.05), _row(0, 50)]
    adv, _ = g.prob_weighted_advantages(group)
    assert adv[0] > adv[1]


def test_wrong_rollout_never_gets_length_boost():
    group = [_row(0, 1, -0.01), _row(1, 999, -0.01), _row(1, 500, -0.01)]
    adv, _ = g.prob_weighted_advantages(group)
    base = g.grpo_advantages([0, 1, 1])
    assert adv[0] == pytest.approx(base[0])   # untouched
    assert adv[1] < adv[2]                    # the shorter correct wins anyway


def test_receipt_schema_and_counts():
    group = [_row(1, 10), _row(1, 20), _row(0, 30), _row(1, 40)]
    _, rec = g.prob_weighted_advantages(group)
    assert rec["schema"] == "prob-weighted-grpo/1"
    assert rec["group_size"] == 4 and rec["accuracy"] == 0.75
    assert rec["min_log_prob"] == g.MIN_LOG_PROB
    assert rec["accuracy_floor"] == g.ACCURACY_FLOOR


def test_deterministic():
    group = [_row(1, 10, -0.3), _row(1, 400, -1.4), _row(0, 200, -0.2)]
    a, ra = g.prob_weighted_advantages(group)
    b, rb = g.prob_weighted_advantages(group)
    assert a == b and ra == rb


def test_validation():
    with pytest.raises(ValueError, match="empty"):
        g.prob_weighted_advantages([])
    with pytest.raises(ValueError, match="reward"):
        g.prob_weighted_advantages([{"n_tokens": 1}])
    with pytest.raises(ValueError, match="mean_log_prob"):
        g.prob_weighted_advantages([_row(1, 5, 0.5)])
    with pytest.raises(ValueError, match="accuracy_floor"):
        g.compression_gate(0.5, accuracy_floor=1.0)


@pytest.mark.parametrize("bad", [None, -0.5, 1.0, False, True, "5", -1])
def test_token_counts_must_be_explicit_nonnegative_integers(bad):
    with pytest.raises(ValueError, match="n_tokens"):
        g.prob_weighted_advantages([_row(1, bad), _row(1, 100)])


def test_missing_token_count_is_refused():
    with pytest.raises(ValueError, match="n_tokens"):
        g.prob_weighted_advantages([{"reward": 1, "mean_log_prob": 0.0},
                                    _row(1, 100)])


@pytest.mark.parametrize("name,bad", [
    ("eps", 0), ("eps", -1e-8), ("eps", math.nan), ("eps", math.inf),
    ("length_coef", -1), ("length_coef", math.inf), ("length_coef", math.nan),
    ("min_log_prob", math.nan), ("min_log_prob", -math.inf),
    ("min_log_prob", 0.0), ("accuracy_floor", math.nan)])
@pytest.mark.parametrize("reward", [0, 1])     # also with no correct rollout
def test_shaping_parameters_are_validated(name, bad, reward):
    with pytest.raises(ValueError, match=name):
        g.prob_weighted_advantages([_row(reward, 5), _row(reward, 9)],
                                   **{name: bad})


def test_selftest_passes():
    assert g.main(["--selftest"]) == 0
