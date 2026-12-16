"""Unit tests for scripts/delight.py (Osband, arXiv:2603.14608).

Run: python3 -m pytest tests/test_delight.py   (needs torch only)
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from delight import (DelightConfig, delight, delight_diagnostics, dg_gate,
                     dg_pg_loss, dg_weights, per_example_logp, pg_loss,
                     rollout_keep_mask, surprisal)

torch.manual_seed(0)

RARE_LOGP, COMMON_LOGP = -8.0, -0.2   # surprisal 8.0 vs 0.2


def lp(*vals):
    return torch.tensor(vals, requires_grad=True)


def adv(*vals):
    return torch.tensor(vals)


class TestDelightMath:
    def test_delight_is_advantage_times_surprisal(self):
        chi = delight(adv(1.0, -1.0), lp(-8.0, -8.0))
        assert torch.allclose(chi, torch.tensor([8.0, -8.0]))

    def test_gate_is_sigmoid_over_eta(self):
        chi = torch.tensor([0.0, 4.0, -4.0])
        w = dg_gate(chi, eta=1.0)
        assert torch.allclose(w, torch.sigmoid(chi))
        assert w[0].item() == pytest.approx(0.5)

    def test_gate_bounds(self):
        w = dg_gate(torch.tensor([-30.0, 0.0, 30.0]))
        assert 0.0 < w[0] < 1e-3
        assert w[2] > 1 - 1e-3
        # deep saturation underflows to exact 0/1 — the gate still bounds
        w = dg_gate(torch.tensor([-1e4, 1e4]))
        assert w[0].item() == 0.0 and w[1].item() == 1.0

    def test_logp_clip(self):
        chi = delight(adv(1.0), lp(-50.0), logp_clip=(-10.0, 10.0))
        assert chi.item() == pytest.approx(10.0)

    def test_whiten(self):
        chi = delight(adv(1.0, -1.0), lp(-8.0, -2.0), whiten=True)
        assert chi.mean().item() == pytest.approx(0.0, abs=1e-6)


class TestAsymmetry:
    """The paper's core claim: breakthroughs amplified, blunders cut."""

    def test_rare_success_amplified(self):
        """A rare positive-advantage action keeps ~all of its gradient
        while a common one keeps about half."""
        w, chi = dg_weights(lp(RARE_LOGP, COMMON_LOGP),
                            adv(1.0, 1.0), DelightConfig(eta=1.0))
        assert w[0].item() > 0.99          # breakthrough: gate open
        assert 0.4 < w[1].item() < 0.6     # common success: w ~ 0.5
        assert w[0].item() > w[1].item()
        # effective coefficient w*U: rare ≈ 1.0 vs common ≈ 0.55
        assert (w[0] * 1.0).item() / (w[1] * 1.0).item() > 1.5

    def test_rare_failure_suppressed(self):
        """A rare negative-advantage action loses ~all of its gradient —
        standard PG would still push it down with full |U|."""
        w, chi = dg_weights(lp(RARE_LOGP), adv(-1.0),
                            DelightConfig(eta=1.0))
        assert w[0].item() < 0.001         # blunder: gate closed
        assert abs(w[0].item() * -1.0) < 0.01  # effective push ~0

    def test_monotone_in_surprisal(self):
        """At fixed positive advantage, weight grows with surprisal."""
        w, _ = dg_weights(lp(-0.5, -2.0, -8.0), adv(1.0, 1.0, 1.0))
        assert w[0] < w[1] < w[2]

    def test_monotone_in_advantage(self):
        """At fixed surprisal, weight grows with advantage."""
        w, _ = dg_weights(lp(-4.0, -4.0), adv(0.5, 2.0))
        assert w[0] < w[1]


class TestLimits:
    def test_hedonic_limit_recovers_pg(self):
        """eta -> inf: w -> 1/2 for bounded chi (standard PG x const)."""
        w = dg_gate(torch.tensor([8.0, -8.0]), eta=1e6)
        assert torch.allclose(w, torch.full_like(w, 0.5), atol=1e-4)

    def test_enlightened_limit_hard_gate(self):
        """eta -> 0: w -> I{chi > 0}."""
        w = dg_gate(torch.tensor([0.01, -0.01]), eta=1e-6)
        assert w[0].item() > 0.999
        assert w[1].item() < 0.001

    def test_stationarity_at_optimal(self):
        """U = 0 on supported actions -> update term vanishes."""
        lp_t = lp(-8.0)
        loss = dg_pg_loss(lp_t, adv(0.0), DelightConfig())
        loss.backward()
        assert lp_t.grad.item() == pytest.approx(0.0)


class TestLossAndFilter:
    def test_gradient_flows_through_logp_only(self):
        lp_t = lp(-2.0, -8.0)
        a = adv(1.0, -1.0)
        a.requires_grad_(False)
        loss = dg_pg_loss(lp_t, a)
        loss.backward()
        assert lp_t.grad is not None and lp_t.grad.abs().sum() > 0
        assert not a.requires_grad

    def test_direction(self):
        """Positive advantage raises logp on grad-ascent; negative cuts
        a rare failure to ~zero, not full push-down."""
        lp_t = lp(-2.0, -8.0)
        loss = dg_pg_loss(lp_t, adv(1.0, -1.0))
        g = torch.autograd.grad(loss, lp_t)[0]
        assert g[0].item() < 0            # ascent on logp: d(loss)/d(logp) < 0
        assert abs(g[1].item()) < abs(g[0].item()) * 0.01

    def test_filter_drops_low_delight(self):
        chi = torch.tensor([9.0, 0.5, -9.0])
        keep = rollout_keep_mask(chi, threshold=1.0)
        assert keep.tolist() == [True, False, False]

    def test_filter_in_loss(self):
        cfg = DelightConfig(filter_threshold=1.0)
        lp_t = lp(-8.0, -0.2, -8.0)
        a = adv(1.0, 1.0, -1.0)
        loss = dg_pg_loss(lp_t, a, cfg)
        g = torch.autograd.grad(loss, lp_t)[0]
        assert g[1].item() == pytest.approx(0.0)   # chi=0.2 filtered out
        assert g[2].item() == pytest.approx(0.0)   # chi=-8 filtered out
        assert g[0].item() < 0                      # chi=8 survives

    def test_pg_loss_matches_hedonic_limit_times_two(self):
        lp_a = lp(-2.0, -6.0)
        lp_b = lp(-2.0, -6.0)
        a = adv(1.0, -1.0)
        g_pg = torch.autograd.grad(pg_loss(lp_a, a), lp_a)[0]
        g_dg = torch.autograd.grad(
            dg_pg_loss(lp_b, a, DelightConfig(eta=1e6)), lp_b)[0]
        assert torch.allclose(g_pg, 2.0 * g_dg, atol=1e-4)

    def test_delight_diagnostics_reports_asymmetry(self):
        d = delight_diagnostics(lp(-8.0, -8.0), adv(1.0, -1.0),
                                DelightConfig(eta=1.0))
        assert d["n"] == 2
        assert d["w_pos_mean"] > 0.99
        assert d["w_neg_mean"] < 0.01
        assert d["pos_grad_mass_share"] > 0.99
        assert d["neg_grad_mass_share"] < 0.01


class TestPerExampleLogp:
    def test_exact_token_logp(self):
        logits = torch.zeros(2, 5, 7)
        logits[0, :, 3] = 10.0    # example 0 strongly predicts token 3
        labels = torch.full((2, 5), -100)
        labels[0, 1:] = 3
        labels[1, 1:] = 0
        out = per_example_logp(logits, labels)
        assert out[0].item() > out[1].item()

    def test_grad(self):
        logits = torch.randn(1, 4, 6, requires_grad=True)
        labels = torch.tensor([[0, 2, 3, -100]])
        per_example_logp(logits, labels).backward()
        assert logits.grad.abs().sum() > 0
