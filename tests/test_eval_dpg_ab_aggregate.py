"""Unit tests for scripts/eval_dpg_ab.py aggregate/paired verdicts:
an empty seed list is refused by name, a seed whose metric blew up (snr
inf/nan from a dead gradient stream) is refused instead of silently
averaged into the A/B report, and a nan delta is refused instead of
silently counted as a LOSS (verifiers_infra's rule: a non-finite score
is refused, not scored). Pure functions; torch imports at module level
only, so the suite needs torch like test_eval_dpg_ab.py already does."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import eval_dpg_ab as ab


def _arm(snr=1.0, win=0.5):
    return {
        "opt": {"fixed_grad_norm_mean": 1.0, "fixed_grad_variance": 0.5,
                "fixed_grad_snr": snr, "grad_norm_mean": 1.0,
                "grad_variance": 0.5, "grad_snr": snr,
                "grad_cosine_alignment": 0.5},
        "eval": {"win_at_1": win, "selected_reward_mean": 0.4,
                 "softmax_expected_reward": 0.4, "pairwise_win_acc": win,
                 "logp_margin": 0.1, "winner_nll": 2.0,
                 "mean_abs_logp_drift": 0.01},
    }


def _seed(snr=1.0, win=0.5):
    return {"delight_pg": _arm(snr, win), "standard_pg": _arm(snr, win)}


def test_an_empty_seed_list_is_refused_by_name():
    with pytest.raises(ValueError, match="at least one seed"):
        ab.aggregate_seeds([], "delight_pg")


def test_an_inf_snr_seed_is_refused_not_averaged():
    per = [_seed(1.0), _seed(float("inf"))]
    with pytest.raises(ValueError, match=r"seed 1: delight_pg\.opt\.fixed_grad_snr is not finite"):
        ab.aggregate_seeds(per, "delight_pg")


def test_a_nan_metric_seed_is_refused_not_averaged():
    per = [_seed(1.0), _seed(float("nan"))]
    with pytest.raises(ValueError, match="is not finite"):
        ab.aggregate_seeds(per, "delight_pg")


def test_finite_seeds_still_aggregate_exactly():
    agg = ab.aggregate_seeds([_seed(1.0), _seed(3.0)], "delight_pg")
    assert agg["fixed_grad_snr"]["mean"] == 2.0
    assert agg["fixed_grad_snr"]["std"] == pytest.approx(1.0)


def test_an_inf_minus_inf_delta_is_refused_not_a_loss():
    per = [_seed(float("inf")), _seed(float("inf"))]
    with pytest.raises(ValueError, match="not finite.*not evidence"):
        ab.paired_record(per, "delight_pg", "standard_pg", "opt", "fixed_grad_snr")


def test_a_nan_metric_delta_is_refused_not_a_loss():
    per = [{"delight_pg": _arm(win=float("nan")), "standard_pg": _arm(win=0.5)}]
    with pytest.raises(ValueError, match="not finite"):
        ab.paired_record(per, "delight_pg", "standard_pg", "eval", "win_at_1")


def test_finite_paired_records_still_score():
    # a real A/B: the arms differ inside each seed (same-seed arms equal
    # would tie at delta 0, which is the point the guard refuses to fake)
    per = [{"delight_pg": _arm(1.0, 0.6), "standard_pg": _arm(1.0, 0.5)},
           {"delight_pg": _arm(2.0, 0.7), "standard_pg": _arm(2.0, 0.5)}]
    rec = ab.paired_record(per, "delight_pg", "standard_pg", "eval", "win_at_1", True)
    assert rec == {"wins": 2, "ties": 0, "losses": 0,
                   "mean_delta": pytest.approx(0.15)}
