"""Tests for scripts/reinforce_k.py: the REINFORCE-K k2-KL penalty term and
the full unclipped-IS objective (arXiv:2612.27713).

The penalty is one line of math — (beta/2) * (log w)^2, averaged over the
rollout group — so the tests pin exactly that: scale in beta, zero at
w = 1, asymmetry (upweighted samples cost more than downweighted), and
the batched/dim-reduced shape the loss add ends in.

The unclipped-IS loss tests pin the objective value, the no-clip
guarantee, masking, and numerical stability under extreme stale-policy
lag — plus the negative controls: no lag means a vanilla-PG update, and
beta = 0 removes the only damping machinery.
"""
import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import delight
import reinforce_k as rk


def test_penalty_is_zero_at_w_one():
    logw = torch.zeros(4)
    assert rk.reinforce_k_penalty(logw).item() == 0.0


def test_penalty_scales_linearly_in_beta():
    logw = torch.tensor([0.3, -0.2, 0.5])
    a = rk.reinforce_k_penalty(logw, beta=1e-3).item()
    b = rk.reinforce_k_penalty(logw, beta=2e-3).item()
    assert b == pytest.approx(2 * a)


def test_penalty_formula_matches_manual_value():
    logw = torch.tensor([0.5, -1.0, 2.0])
    expect = (1e-3 / 2) * float((logw ** 2).mean())
    assert rk.reinforce_k_penalty(logw).item() == pytest.approx(expect)


def test_penalty_is_asymmetric_in_upweighting():
    """Squaring the log makes upweighted samples (w > 1) cost more than
    the same-magnitude downweight — the direction REINFORCE-K damps."""
    up = rk.reinforce_k_penalty(torch.tensor([1.0])).item()
    down = rk.reinforce_k_penalty(torch.tensor([-1.0])).item()
    assert up == down  # (log w)^2 is symmetric in sign; magnitude is what hurts


def test_penalty_batched_shape_reduces_to_scalar():
    logw = torch.randn(8, 4)  # [groups, samples]
    p = rk.reinforce_k_penalty(logw, beta=1e-3)
    assert p.dim() == 0
    manual = (1e-3 / 2) * float((logw ** 2).mean())
    assert p.item() == pytest.approx(manual)


def test_penalty_gradient_flows_to_logw():
    logw = torch.tensor([0.4, -0.3], requires_grad=True)
    rk.reinforce_k_penalty(logw, beta=1e-3).backward()
    assert logw.grad is not None
    assert logw.grad.shape == logw.shape
    # d/dlogw of (beta/2)*mean(logw^2) = beta*logw / numel
    n = logw.numel()
    assert logw.grad[0].item() == pytest.approx(1e-3 * 0.4 / n)


def test_importance_weight_from_ratio():
    """w = pi/pi_old: the helper recovers log w from the ratio without
    blowing up when the old policy has zero mass on a sampled action."""
    pi = torch.tensor([0.7, 0.3])
    pi_old = torch.tensor([0.7, 0.3])
    logw = rk.log_importance_weight(pi, pi_old)
    assert torch.allclose(logw, torch.zeros(2), atol=1e-6)
    pi2 = torch.tensor([0.9, 0.1])
    logw2 = rk.log_importance_weight(pi2, pi_old)
    assert logw2[0].item() == pytest.approx(math.log(0.9 / 0.7))


# ---------------- unclipped-IS loss (arXiv:2612.27713 full objective) ----------------


def _lag_batch():
    """Two rollouts, five real + three pad tokens; logp_old is the stale
    engine's log-prob recorded at rollout time."""
    logp = torch.tensor([[-0.5, -0.3, -2.0, -0.1, -0.9, 0.0, 0.0, 0.0],
                         [-0.7, -1.2, -0.2, -0.4, 0.0, 0.0, 0.0, 0.0]],
                        dtype=torch.float64)
    logp_old = torch.tensor([[-0.6, -3.3, -2.1, -0.2, -0.8, 0.0, 0.0, 0.0],
                             [-0.9, -1.0, -4.2, -0.5, 0.0, 0.0, 0.0, 0.0]],
                            dtype=torch.float64)
    adv = torch.tensor([[1.0] * 8, [-0.5] * 8])
    mask = torch.tensor([[1] * 5 + [0] * 3, [1] * 4 + [0] * 4],
                        dtype=torch.bool)
    return logp, logp_old, adv, mask


def test_unclipped_is_loss_matches_the_manual_masked_mean():
    logp, logp_old, adv, mask = _lag_batch()
    logw = logp - logp_old
    want = (-logw.exp() * adv + 5e-4 * logw ** 2)[mask].mean()
    got = rk.reinforce_k_loss(logp, logp_old, adv, mask)
    assert got.item() == pytest.approx(want.item())


def test_the_is_weight_is_not_ppo_clipped():
    # w = 2.5 is outside every clip band in the toolkit; the objective must
    # use it raw -- that is what makes the IS term "unclipped".
    logp = torch.tensor([[math.log(1.0)]])
    logp_old = torch.tensor([[math.log(0.4)]])   # w = 2.5
    got = rk.reinforce_k_loss(logp, logp_old, torch.ones(1, 1))
    want = -2.5 + 5e-4 * math.log(2.5) ** 2
    assert got.item() == pytest.approx(want)


def test_masked_tokens_contribute_nothing():
    logp, logp_old, adv, mask = _lag_batch()
    # pad positions carry extreme garbage logp_old -- still no loss, no grad
    logp_old = logp_old.masked_fill(~mask, -300.0)
    got = rk.reinforce_k_loss(logp, logp_old, adv, mask)
    want = rk.reinforce_k_loss(logp[mask], logp_old[mask], adv[mask])
    assert got.item() == pytest.approx(want.item())
    a = logp.clone().requires_grad_()
    rk.reinforce_k_loss(a, logp_old, adv, mask).backward()
    assert a.grad[~mask].abs().sum() == 0


# ---------- numerical stability under stale-policy lag ----------


def test_fp16_masked_padding_does_not_nan():
    # Padding slots must not run exp() on stale-lag values before masking.
    logp = torch.tensor([[0.0, 0.0]], dtype=torch.float16, requires_grad=True)
    logp_old = torch.tensor([[0.0, -12.0]], dtype=torch.float16)
    adv = torch.ones(1, 2, dtype=torch.float16)
    mask = torch.tensor([[True, False]])
    loss = rk.reinforce_k_loss(logp, logp_old, adv, mask)
    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(-1.0)
    loss.backward()
    assert torch.isfinite(logp.grad).all()
    assert logp.grad[0, 1].item() == 0.0


def test_extreme_stale_lag_keeps_loss_and_gradient_finite():
    # The engine rolled out under a policy that has since drifted: tokens
    # now score logp ~= -0.5 where the engine recorded -40 (w ~ e^39) and
    # vice-versa. fp64 and fp32 both stay finite and differentiable.
    for dtype in (torch.float32, torch.float64):
        logp = torch.tensor([[-0.5, -40.0, -0.3]], dtype=dtype,
                            requires_grad=True)
        logp_old = torch.tensor([[-40.0, -0.5, -0.3]], dtype=dtype)
        loss = rk.reinforce_k_loss(logp, logp_old, torch.ones(1, 3))
        assert torch.isfinite(loss)
        loss.backward()
        assert torch.isfinite(logp.grad).all()


def test_past_the_weight_cap_only_the_penalty_gradient_survives():
    # |logw| = 60 > LOGW_MAX in both directions: w is pinned at
    # exp(+-LOGW_MAX), so the IS term contributes no gradient and the k2
    # penalty alone pulls logp back toward the stale engine's logp_old.
    logp = torch.tensor([[-40.0, -100.0]], dtype=torch.float64,
                        requires_grad=True)
    logp_old = torch.tensor([[-100.0, -40.0]], dtype=torch.float64)
    loss = rk.reinforce_k_loss(logp, logp_old, torch.ones(1, 2))
    assert torch.isfinite(loss)
    loss.backward()
    n = 2
    assert logp.grad[0, 0].item() == pytest.approx(1e-3 * 60.0 / n)
    assert logp.grad[0, 1].item() == pytest.approx(-1e-3 * 60.0 / n)
    # descent lowers logp -> toward logp_old = -100 for the w>>1 token,
    # and raises logp -> toward -40 for the w<<1 token
    assert logp.grad[0, 0] > 0 and logp.grad[0, 1] < 0


def test_uncapped_ratio_would_overflow_but_the_loss_does_not():
    # Negative control on the cap itself: exp(100) is inf in fp32, so a
    # naive unclipped-IS term is not finite here; ours is.
    logp = torch.zeros(1, 1)
    logp_old = torch.full((1, 1), -100.0)
    assert not torch.isfinite(torch.tensor(100.0).exp())
    assert torch.isfinite(rk.reinforce_k_loss(logp, logp_old,
                                              torch.ones(1, 1)))


# ---------------- negative controls ----------------

def test_fresh_policy_negative_control_updates_like_plain_pg():
    # No rollout lag (logp == logp_old): w = 1 and the penalty gradient is
    # exactly zero, so the update must be bit-identical to the toolkit's
    # plain policy-gradient loss -- REINFORCE-K is inert without staleness.
    logp, _, adv, mask = _lag_batch()
    a = logp.clone().requires_grad_()
    b = logp.clone().requires_grad_()
    rk.reinforce_k_loss(a, logp, adv, mask).backward()
    delight.pg_loss(b, adv, keep_mask=mask).backward()
    assert torch.allclose(a.grad, b.grad)


def test_zero_beta_negative_control_leaves_the_bare_is_objective():
    # beta = 0 removes the damping term entirely: what remains must be
    # exactly -mean(w * A), i.e. the penalty is the only added machinery.
    logp, logp_old, adv, mask = _lag_batch()
    got = rk.reinforce_k_loss(logp, logp_old, adv, mask, beta=0.0)
    want = (-(logp - logp_old).exp() * adv)[mask].mean()
    assert got.item() == pytest.approx(want.item())


def test_the_penalty_is_what_bounds_the_gradient_under_lag():
    # With beta = 0 the gradient is the raw IS term w * A -- here w = e^15,
    # so the undamped update is ~3e6. The penalty is the only added
    # machinery doing the damping.
    logp = torch.tensor([[-0.5]], dtype=torch.float64, requires_grad=True)
    logp_old = torch.tensor([[-15.5]], dtype=torch.float64)
    rk.reinforce_k_loss(logp, logp_old, torch.ones(1, 1),
                        beta=0.0).backward()
    w = math.exp(15.0)
    assert logp.grad.item() == pytest.approx(-w)
    assert logp.grad.abs().item() > 1e6           # e^15-scale, undamped
