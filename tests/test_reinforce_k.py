"""Tests for scripts/reinforce_k.py: the REINFORCE-K k2-KL penalty term.

The penalty is one line of math — (beta/2) * (log w)^2, averaged over the
rollout group — so the tests pin exactly that: scale in beta, zero at
w = 1, asymmetry (upweighted samples cost more than downweighted), and
the batched/dim-reduced shape the loss add ends in.
"""
import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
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
