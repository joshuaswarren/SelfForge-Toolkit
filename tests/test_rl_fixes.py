"""Unit tests for scripts/rl_fixes.py — the three pre-Gen-5 RL fixes.

  1. MaxRL advantage normalization      (arXiv:2602.02710)
  2. Score Centering loss               (arXiv:2609.20807)
  3. Barron fixed softmax / CE          (arXiv:2610.31642)

Run: python3 -m pytest tests/test_rl_fixes.py   (needs torch only)
"""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from rl_fixes import (fixed_cross_entropy, fixed_log_softmax,
                      fixed_soft_target_cross_entropy, fixed_softmax,
                      maxrl_advantages, score_centering_loss)

torch.manual_seed(0)


# ------------------------------------------------------------- MaxRL

class TestMaxRL:
    def test_advantages_match_paper_formula(self):
        # Alg. 1: adv_j = (r_j - r_hat) / r_hat, zero when r_hat <= 0
        r = torch.tensor([[0.0, 1.0, 0.0, 1.0]])  # mean 0.5
        adv, flat = maxrl_advantages(r)
        assert not flat.any()
        expected = (r - 0.5) / 0.5
        assert torch.allclose(adv, expected)

    def test_all_fail_group_is_flat_and_zero(self):
        r = torch.tensor([[0.0, 0.0, 0.0]])
        adv, flat = maxrl_advantages(r)
        assert flat.all()
        assert (adv == 0).all()

    def test_signed_rewards_can_drive_mean_negative(self):
        # mean < 0 but > -eps? mean=-0.5 <= eps -> flat per K=0 rule only
        # when mean <= eps; the paper drops the group when r_hat == 0.
        # Our contract: flat iff mean <= eps, so a negative-mean group is
        # also dropped (no successful-rollout signal).
        r = torch.tensor([[-1.0, 1.0]])  # mean 0 -> flat
        adv, flat = maxrl_advantages(r)
        assert flat.item()
        assert (adv == 0).all()

    def test_batched_groups(self):
        r = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
        adv, flat = maxrl_advantages(r)
        assert adv.shape == r.shape
        assert not flat[0].item() and flat[1].item()
        assert torch.allclose(adv[0], torch.tensor([1.0, -1.0]))

    def test_differs_from_grpo_std_norm(self):
        from delight import group_advantages
        r = torch.tensor([[0.2, 0.4, 0.9]])
        a_grpo, _ = group_advantages(r)
        a_maxrl, _ = maxrl_advantages(r)
        assert not torch.allclose(a_grpo, a_maxrl)


# ------------------------------------------------- Barron log_softmax

class TestFixedLogSoftmax:
    def test_matches_reference_on_ordinary_logits(self):
        z = torch.randn(4, 17)
        assert torch.allclose(fixed_log_softmax(z), F.log_softmax(z, -1),
                              atol=1e-6)
        assert torch.allclose(fixed_softmax(z), F.softmax(z, -1),
                              atol=1e-6)

    def test_softmax_collapse_fixed(self):
        # Paper example: z = [9, -9, -9], target 0. Standard impl rounds
        # the target gradient to 0 and the grads stop summing to zero.
        z = torch.tensor([[9.0, -9.0, -9.0]], requires_grad=True)
        loss = -fixed_log_softmax(z)[0, 0]
        loss.backward()
        g = z.grad[0]
        assert g[0].item() != 0.0            # no collapse
        assert abs(g.sum().item()) < 1e-5    # still sums to zero
        # compare with standard path
        z2 = torch.tensor([[9.0, -9.0, -9.0]], requires_grad=True)
        (-F.log_softmax(z2, -1)[0, 0]).backward()
        assert z2.grad[0, 0].item() == 0.0   # documents the bug we fix

    def test_deep_margin_still_exact(self):
        # margin ~30 in fp32: standard CE target grad is already 0
        z = torch.tensor([[30.0, 0.0, -5.0]], requires_grad=True)
        loss = fixed_cross_entropy(z, torch.tensor([0]))
        loss.backward()
        assert z.grad[0].sum().abs().item() < 1e-4
        assert z.grad[0, 0].item() < 0.0     # target grad negative, nonzero-ish

    def test_cross_entropy_matches_reference(self):
        z = torch.randn(8, 11)
        t = torch.randint(0, 11, (8,))
        assert torch.allclose(fixed_cross_entropy(z, t),
                              F.cross_entropy(z, t), atol=1e-5)

    def test_cross_entropy_ignore_index(self):
        z = torch.randn(6, 9)
        t = torch.randint(0, 9, (6,))
        t[2] = -100
        assert torch.allclose(
            fixed_cross_entropy(z, t, ignore_index=-100),
            F.cross_entropy(z, t, ignore_index=-100), atol=1e-5)

    def test_cross_entropy_all_ignored_is_zero(self):
        z = torch.randn(3, 5, requires_grad=True)
        t = torch.full((3,), -100)
        loss = fixed_cross_entropy(z, t)
        assert loss.item() == 0.0
        loss.backward()
        assert z.grad.abs().sum().item() == 0.0


# ------------------------------------- Barron soft-target CE

class TestSoftTargetCE:
    def _grads(self, z_s, z_t):
        zs = z_s.clone().requires_grad_(True)
        zt = z_t.clone().requires_grad_(True)
        loss = fixed_soft_target_cross_entropy(zs, zt).sum()
        loss.backward()
        return zs.grad, zt.grad, loss.item()

    def test_forward_matches_reference(self):
        z_s = torch.randn(2, 13)
        z_t = torch.randn(2, 13)
        ours = fixed_soft_target_cross_entropy(z_s, z_t)
        p = F.softmax(z_t, -1)
        ref = -(p * F.log_softmax(z_s, -1)).sum(-1)
        assert torch.allclose(ours, ref, atol=1e-5)

    def test_equal_logits_zero_gradient(self):
        # Softmax Cancellation: z_S == z_T must give zero STUDENT grad
        # (the substituted g). Teacher grad is the ordinary soft-target
        # CE gradient -sum(log q * dp/dz_T), which is legitimately
        # nonzero — the paper only replaces the student-side gradient.
        z = torch.randn(3, 17)
        gs, gt, _ = self._grads(z, z)
        assert gs.abs().max().item() < 1e-6
        assert gt is not None

    def test_near_equal_logits_small_gradient(self):
        z_t = torch.randn(1, 32)
        z_s = z_t + 1e-4 * torch.randn(1, 32)
        gs, _, _ = self._grads(z_s, z_t)
        # gradient should be small and sum to ~zero
        assert gs.abs().max().item() < 0.05
        assert abs(gs.sum().item()) < 1e-4

    def test_gradient_direction_matches_q_minus_p(self):
        # At moderate delta, d loss/d z_S ~ -(q - p) up to the
        # sum-to-zero projection; check cosine against naive estimate.
        torch.manual_seed(1)
        z_t = torch.randn(1, 24)
        z_s = z_t + 0.3 * torch.randn(1, 24)
        gs, _, _ = self._grads(z_s, z_t)
        # d loss/d z_S = q - p (the paper's substituted gradient g)
        naive = F.softmax(z_s, -1) - F.softmax(z_t, -1)
        cos = F.cosine_similarity(gs.flatten(), naive.flatten(), dim=0)
        assert cos.item() > 0.99


# ------------------------------------------------- Score Centering

class TestScoreCentering:
    def _inputs(self, V=11, K=5, B=4, seed=0):
        g = torch.Generator().manual_seed(seed)
        train_logp = F.log_softmax(torch.randn(B, V, generator=g), -1)
        topk = torch.randperm(V, generator=g)[:K].expand(B, K)
        samp_logp = F.log_softmax(torch.randn(B, K, generator=g), -1)
        sampled = torch.randint(0, V, (B,), generator=g)
        adv = torch.randn(B, generator=g)
        return train_logp, samp_logp, topk, sampled, adv

    def test_on_policy_correction_is_zero(self):
        # q == p: sampler head logprobs equal trainer head logprobs, so
        # head masses and tail masses match -> residual == 0 -> the
        # correction vanishes and the loss reduces to -A * logp_y.
        z = torch.randn(4, 11)
        train_logp = F.log_softmax(z, -1)
        topk = torch.randperm(11)[:5].expand(4, 5)
        samp_logp = train_logp.gather(-1, topk)  # q_head == p_head
        sampled = torch.tensor([0, 3, 5, 9])
        adv = torch.tensor([1.0, -1.0, 0.5, 2.0])
        loss = score_centering_loss(train_logp, samp_logp, topk,
                                    sampled, adv)
        logp_y = train_logp.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
        assert torch.allclose(loss, -adv * logp_y, atol=1e-5)

    def test_loss_value_and_detached_coefficients(self):
        train_logp, samp_logp, topk, sampled, adv = self._inputs()
        loss = score_centering_loss(train_logp, samp_logp, topk,
                                    sampled, adv)
        assert loss.shape == adv.shape
        # gradient must flow only through train_logp / sampled logit term
        tlp = train_logp.clone().requires_grad_(True)
        slp = samp_logp.clone().requires_grad_(True)
        l2 = score_centering_loss(tlp, slp, topk, sampled, adv)
        l2.sum().backward()
        assert tlp.grad is not None and tlp.grad.abs().sum() > 0
        assert slp.grad is None or slp.grad.abs().sum() == 0

    def test_zero_advantage_zero_loss(self):
        train_logp, samp_logp, topk, sampled, _ = self._inputs()
        adv = torch.zeros(4)
        loss = score_centering_loss(train_logp, samp_logp, topk,
                                    sampled, adv)
        assert (loss == 0).all()
