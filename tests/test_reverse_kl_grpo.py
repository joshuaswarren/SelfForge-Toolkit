"""Tests for scripts/reverse_kl_grpo.py: k3 estimator, clamping, GRPO guard.

Dispatch gates: the reverse-KL estimate is unbiased and non-negative, the
clamps actually clamp (no overflow, per-token cap enforced), the masked
loss composes correctly, and the two-tier guard dampens then kills.
"""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import reverse_kl_grpo as rkl


def _batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    pl = torch.randn(2, 8, generator=g)
    ol = pl + 0.05 * torch.randn(2, 8, generator=g)
    rl = pl + 0.3 * torch.randn(2, 8, generator=g)
    adv = torch.randn(2, 8, generator=g)
    mask = torch.ones(2, 8, dtype=torch.bool)
    return pl, ol, rl, adv, mask


# ---------------------------------------------------------------------------
# k3 estimator
# ---------------------------------------------------------------------------


def test_k3_zero_when_policy_equals_ref():
    pl = torch.randn(16)
    assert torch.equal(rkl.reverse_kl_k3(pl, pl), torch.zeros(16))


def test_k3_matches_manual_formula():
    pl = torch.tensor([0.5, -1.0])
    rl = torch.tensor([0.2, -0.3])
    lr = pl - rl
    expected = torch.expm1(-lr) + lr
    assert torch.allclose(rkl.reverse_kl_k3(pl, rl), expected)


def test_k3_nonnegative_on_random_pairs():
    g = torch.Generator().manual_seed(1)
    pl = torch.randn(1000, generator=g)
    rl = pl + 0.5 * torch.randn(1000, generator=g)
    k3 = rkl.reverse_kl_k3(pl, rl)
    assert (k3 >= -1e-6).all()


def test_k3_unbiased_estimate_of_reverse_kl():
    # pi = N(0.3, 1), ref = N(0, 1) → KL(pi||ref) = 0.045 exactly.
    # k3's expectation over pi should land near 0.045.
    g = torch.Generator().manual_seed(2)
    x = 0.3 + torch.randn(200_000, generator=g)
    pl = -0.5 * (x - 0.3) ** 2
    rl = -0.5 * x**2
    est = rkl.reverse_kl_k3(pl, rl).mean().item()
    assert est == pytest.approx(0.045, abs=0.01)


def test_extreme_logratio_does_not_overflow():
    pl = torch.tensor([0.0])
    rl = torch.tensor([-1e6])  # lr = +1e6: exp(-lr) would underflow→fine;
    assert torch.isfinite(rkl.reverse_kl_k3(pl, rl)).all()
    rl2 = torch.tensor([1e6])  # lr = -1e6: exp(+1e6) overflows → clamped
    out = rkl.reverse_kl_k3(pl, rl2)
    assert torch.isfinite(out).all()
    assert out.item() == pytest.approx(torch.expm1(torch.tensor(20.0)).item() - 20.0)


# ---------------------------------------------------------------------------
# Clamping
# ---------------------------------------------------------------------------


def test_clamped_kl_stays_inside_cap():
    pl = torch.tensor([0.0, 0.0])
    rl = torch.tensor([100.0, 0.01])  # huge lr and a small-negative-fp case
    out = rkl.clamped_reverse_kl(pl, rl, kl_cap=10.0)
    assert (out >= 0.0).all() and (out <= 10.0).all()
    assert out[0].item() == 10.0


def test_clamped_kl_lower_bound_kills_fp_negatives():
    # lr slightly negative → k3 can dip a hair below 0 in fp; clamp fixes it.
    pl = torch.tensor([-1e-7])
    rl = torch.tensor([0.0])
    assert rkl.clamped_reverse_kl(pl, rl).item() >= 0.0


def test_kl_cap_must_be_positive():
    with pytest.raises(ValueError):
        rkl.clamped_reverse_kl(torch.zeros(1), torch.zeros(1), kl_cap=0.0)


# ---------------------------------------------------------------------------
# GRPO loss
# ---------------------------------------------------------------------------


def test_loss_composes_and_returns_receipt():
    pl, ol, rl, adv, mask = _batch()
    loss, m = rkl.grpo_reverse_kl_loss(pl, ol, rl, adv, mask)
    assert torch.isfinite(loss)
    for key in ("mean_kl", "frac_kl_capped", "frac_ratio_clipped", "surrogate_mean", "kl_penalty"):
        assert key in m
    assert 0.0 <= m["frac_kl_capped"] <= 1.0
    assert 0.0 <= m["frac_ratio_clipped"] <= 1.0


def test_beta_zero_removes_kl_penalty():
    pl, ol, rl, adv, mask = _batch()
    _, m = rkl.grpo_reverse_kl_loss(pl, ol, rl, adv, mask, beta=0.0)
    assert m["kl_penalty"] == 0.0


def test_masked_tokens_do_not_contribute():
    pl, ol, rl, adv, mask = _batch()
    mask2 = mask.clone()
    mask2[0, :4] = False
    l_full, _ = rkl.grpo_reverse_kl_loss(pl, ol, rl, adv, mask)
    l_masked, _ = rkl.grpo_reverse_kl_loss(pl, ol, rl, adv, mask2)
    # Hand-mean over the same surviving tokens must equal the masked loss.
    pl32, ol32, rl32 = pl.float(), ol.float(), rl.float()
    ratio = torch.exp((pl32 - ol32).clamp(-20, 20))
    surr = torch.maximum(-adv * ratio, -adv * ratio.clamp(0.8, 1.2))
    kl = rkl.clamped_reverse_kl(pl32, rl32)
    manual = ((surr + 0.04 * kl) * mask2.float()).sum() / mask2.float().sum()
    assert l_masked.item() == pytest.approx(manual.item(), rel=1e-6)
    assert l_full.item() != l_masked.item()


def test_shape_and_mask_validation():
    pl, ol, rl, adv, mask = _batch()
    with pytest.raises(ValueError):
        rkl.grpo_reverse_kl_loss(pl, ol[:, :4], rl, adv, mask)
    with pytest.raises(ValueError):
        rkl.grpo_reverse_kl_loss(pl, ol, rl, adv, torch.zeros_like(mask))
    with pytest.raises(ValueError):
        rkl.grpo_reverse_kl_loss(pl, ol, rl, adv, mask, beta=-0.1)
    with pytest.raises(ValueError):
        rkl.grpo_reverse_kl_loss(pl, ol, rl, adv, mask, clip_eps=1.0)


def test_loss_deterministic():
    pl, ol, rl, adv, mask = _batch(42)
    a, _ = rkl.grpo_reverse_kl_loss(pl, ol, rl, adv, mask)
    b, _ = rkl.grpo_reverse_kl_loss(pl, ol, rl, adv, mask)
    assert a.item() == b.item()


# ---------------------------------------------------------------------------
# Two-tier guard
# ---------------------------------------------------------------------------


def test_guard_passes_within_budget():
    v = rkl.ReverseKLGuard().check(0.1)
    assert v.scale == 1.0 and not v.tripped and not v.killed


def test_guard_dampens_over_budget():
    v = rkl.ReverseKLGuard(kl_budget=0.5, kl_hard=5.0, dampen=0.1).check(1.0)
    assert v.tripped and not v.killed and v.scale == 0.1


def test_guard_kills_over_hard_limit():
    v = rkl.ReverseKLGuard().check(10.0)
    assert v.killed and v.scale == 0.0


def test_guard_boundary_at_budget_passes():
    v = rkl.ReverseKLGuard(kl_budget=0.5).check(0.5)
    assert not v.tripped  # strictly-greater trip: exactly at budget still passes


def test_guard_rejects_bad_config_and_input():
    with pytest.raises(ValueError):
        rkl.ReverseKLGuard(kl_budget=5.0, kl_hard=0.5)
    with pytest.raises(ValueError):
        rkl.ReverseKLGuard(dampen=1.0)
    with pytest.raises(ValueError):
        rkl.ReverseKLGuard().check(-0.1)
    with pytest.raises(ValueError):
        rkl.ReverseKLGuard().check(float("nan"))


# ---------------------------------------------------------------------------
# Padding, non-finite knobs and non-finite batches
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field", ["policy", "old", "ref", "adv", "pad-token"])
@pytest.mark.parametrize("junk", [float("nan"), float("-inf")])
def test_padding_values_cannot_move_or_poison_the_loss(field, junk):
    """Padding holds whatever the collator left: -inf log-probs of a pad token, NaN advantages."""
    pl, ol, rl, adv, mask = _batch()
    mask[:, -3:] = False
    want, want_m = rkl.grpo_reverse_kl_loss(pl, ol, rl, adv, mask)
    pl, ol, rl, adv = (t.clone() for t in (pl, ol, rl, adv))
    hit = {"policy": [pl], "old": [ol], "ref": [rl], "adv": [adv], "pad-token": [pl, ol, rl]}[field]
    for t in hit:
        t[:, -3:] = junk
    pl.requires_grad_()
    loss, m = rkl.grpo_reverse_kl_loss(pl, ol, rl, adv, mask)
    assert loss.item() == pytest.approx(want.item(), rel=1e-6)
    assert m == pytest.approx(want_m, rel=1e-6)
    loss.backward()
    assert pl.grad.isfinite().all()
    assert pl.grad[:, -3:].abs().sum() == 0 and pl.grad[:, :-3].abs().sum() > 0


@pytest.mark.parametrize("field, junk", [(1, float("nan")), (3, float("nan")), (3, float("inf"))])
def test_a_non_finite_supervised_token_is_refused(field, junk):
    """old_logp and advantages do not reach mean_kl, so the guard would pass the NaN update."""
    batch = list(_batch())
    batch[field] = batch[field].clone()
    batch[field][0, 0] = junk
    with pytest.raises(ValueError, match="not finite"):
        rkl.grpo_reverse_kl_loss(*batch)


@pytest.mark.parametrize("knob", ["beta", "kl_cap", "max_logratio"])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_a_non_finite_knob_is_refused(knob, value):
    """nan passed every `x < 0` check; inf switched the clamp it names off."""
    with pytest.raises(ValueError, match=knob):
        rkl.grpo_reverse_kl_loss(*_batch(), **{knob: value})


def test_a_guard_that_can_never_kill_is_refused():
    with pytest.raises(ValueError, match="kl_hard"):
        rkl.ReverseKLGuard(kl_hard=float("inf"))


def test_the_knob_bounds_are_open_at_zero_only_for_beta():
    batch = _batch()
    rkl.grpo_reverse_kl_loss(*batch, beta=0.0)
    for knob in ("kl_cap", "max_logratio"):
        with pytest.raises(ValueError, match=knob):
            rkl.grpo_reverse_kl_loss(*batch, **{knob: 0.0})
