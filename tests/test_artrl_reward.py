"""Tests for scripts/artrl_reward.py — ArtRL Appendix C shaping + DPPO mask (#219).

Run: python3 -m pytest tests/test_artrl_reward.py
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import artrl_reward as r


# --- Appendix C attempt-level shaping -----------------------------------------


def test_submitted_attempt_scored_by_verdict():
    assert r.shape_attempt_reward(passed=True, submitted=True) == 1.0
    assert r.shape_attempt_reward(passed=False, submitted=True) == 0.0


def test_unsubmitted_budget_out_scores_zero_even_when_passing():
    # THE +11.3pp rule: an attempt that never submits must score 0 even if a
    # replayed verifier would pass it — otherwise the policy learns to never
    # submit (26.5% avg@5 vs 37.8%).
    assert r.shape_attempt_reward(passed=True, submitted=False, budget_exhausted=True) == 0.0
    assert r.shape_attempt_reward(passed=True, submitted=False) == 0.0


def test_self_inflicted_sandbox_death_scores_zero_never_masked():
    # Masking self-destructs let them spread 3.5 -> 6.0 per 1000 rollouts.
    assert (
        r.shape_attempt_reward(
            passed=True, submitted=False, sandbox_died=True, self_inflicted=True
        )
        == 0.0
    )


def test_platform_and_pre_first_turn_deaths_are_dropped():
    assert (
        r.shape_attempt_reward(
            passed=False, submitted=False, sandbox_died=True, platform_failure=True
        )
        is None
    )
    assert (
        r.shape_attempt_reward(
            passed=False, submitted=False, sandbox_died=True, pre_first_turn=True
        )
        is None
    )


def test_unattributed_sandbox_death_is_dropped_not_penalized():
    assert r.shape_attempt_reward(passed=False, submitted=True, sandbox_died=True) is None


def test_self_inflicted_outranks_platform_flag():
    # A mislabeled platform failure cannot launder a self-destruct.
    assert (
        r.shape_attempt_reward(
            passed=False,
            submitted=False,
            sandbox_died=True,
            self_inflicted=True,
            platform_failure=True,
        )
        == 0.0
    )


def test_overlong_turn_never_terminates():
    assert r.OVERLONG_TURN_POLICY == "salvage"
    assert r.turn_terminal(overlong_turn=True) is False
    assert r.turn_terminal(submit_called=True) is True
    assert r.turn_terminal(budget_exhausted=True) is True
    assert r.turn_terminal() is False


# --- DPPO trust-region mask (pure-Python twin) --------------------------------


def test_mask_drops_diverged_token_moving_away():
    # p~1 vs q~0.007: TV ~0.99 >> delta, ratio>1, A>0 pushes ratio up AND away.
    mask = r.dppo_trust_region_mask_py([-0.001], [-5.0], [1.0])
    assert mask == [False]


def test_mask_keeps_diverged_token_moving_toward_one():
    # ratio<1, A>0 pushes ratio up TOWARD 1 — never masked.
    mask = r.dppo_trust_region_mask_py([-5.0], [-0.001], [1.0])
    assert mask == [True]
    # ratio>1, A<0 pushes ratio down toward 1 — never masked either.
    mask = r.dppo_trust_region_mask_py([-0.001], [-5.0], [-1.0])
    assert mask == [True]


def test_mask_keeps_undiverged_tokens_regardless():
    mask = r.dppo_trust_region_mask_py([0.01], [0.0], [1.0])
    assert mask == [True]
    mask = r.dppo_trust_region_mask_py([0.01], [0.0], [-1.0])
    assert mask == [True]


def test_mask_drops_zero_advantage():
    assert r.dppo_trust_region_mask_py([0.0], [0.0], [0.0]) == [False]


def test_kl_divergence_variant():
    # p=0.905 vs q=0.990: TV=0.085 < delta (kept) but Bernoulli KL ~0.14 >
    # delta, and A<0 with ratio<1 pushes the ratio further down (away).
    assert r.dppo_trust_region_mask_py([-0.1], [-0.01], [-1.0], divergence="tv") == [True]
    assert r.dppo_trust_region_mask_py([-0.1], [-0.01], [-1.0], divergence="kl") == [False]
    with pytest.raises(ValueError):
        r.dppo_trust_region_mask_py([-0.5], [0.0], [1.0], divergence="js")


def test_torch_and_py_masks_agree():
    torch = pytest.importorskip("torch")
    lp_new = torch.tensor([-0.001, -5.0, -0.01, 0.0, -0.001, -0.001])
    lp_old = torch.tensor([-5.0, -0.001, 0.0, 0.0, -0.001, -5.0])
    adv = torch.tensor([1.0, 1.0, -1.0, 0.0, -1.0, -1.0])
    t_mask = r.dppo_trust_region_mask(lp_new, lp_old, adv).tolist()
    p_mask = r.dppo_trust_region_mask_py(lp_new.tolist(), lp_old.tolist(), adv.tolist())
    assert t_mask == p_mask


# --- DPPO surrogate loss (torch) ----------------------------------------------

def test_surrogate_is_unclipped_negative_a_ratio():
    torch = pytest.importorskip("torch")
    lp = torch.zeros(3)
    adv = torch.ones(3)
    loss, m = r.dppo_surrogate_loss(lp, lp, adv)
    # ratio == 1 everywhere -> loss == -mean(A) == -1, nothing masked.
    assert loss.item() == pytest.approx(-1.0)
    assert m["kept"] == 3 and m["masked"] == 0


def test_surrogate_masks_and_counts():
    torch = pytest.importorskip("torch")
    lp_new = torch.tensor([-0.001, -5.0, 0.0])
    lp_old = torch.tensor([-5.0, -0.001, 0.0])
    adv = torch.ones(3)
    loss, m = r.dppo_surrogate_loss(lp_new, lp_old, adv)
    assert m["kept"] == 2 and m["masked"] == 1
    # kept tokens: ratio e^-4.999 (moving toward 1) and ratio 1.
    expected = -(float(torch.tensor(-4.999).exp()) + 1.0) / 2
    assert loss.item() == pytest.approx(expected, rel=1e-4)


def test_ratio_cap_does_not_affect_mask():
    torch = pytest.importorskip("torch")
    # ratio>1 with A<0: kept (moving toward 1) so the cap visibly binds.
    lp_new = torch.tensor([-0.001])
    lp_old = torch.tensor([-5.0])
    adv = torch.tensor([-1.0])
    capped, m1 = r.dppo_surrogate_loss(lp_new, lp_old, adv, ratio_cap=1.5)
    uncapped, m2 = r.dppo_surrogate_loss(lp_new, lp_old, adv)
    assert m1["kept"] == m2["kept"] == 1
    assert capped.item() == pytest.approx(1.5)  # -A*ratio with ratio=cap
    assert uncapped.item() == pytest.approx(float(torch.tensor(4.999).exp()), rel=1e-3)


def test_loss_mask_respected():
    torch = pytest.importorskip("torch")
    lp = torch.zeros(2)
    adv = torch.ones(2)
    loss, m = r.dppo_surrogate_loss(lp, lp, adv, loss_mask=torch.tensor([True, False]))
    assert m["kept"] == 1
