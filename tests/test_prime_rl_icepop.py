"""Unit tests for scripts/prime_rl_icepop.py — prime-rl (Apache-2.0) ports:

  1. TokenSupport + selective_log_softmax_with_support (truncated-support
     normalization)
  2. IcePop PG loss + exact score centering over the support
  3. Mixed-outcome-only multi-effort cost length penalty
  4. Per-task pass-rate curriculum filter (Olam Labs, Workbook #147)
  5. On-grid FP8 stochastic-rounding probe ``update_kept``

Run: python3 -m pytest tests/test_prime_rl_icepop.py   (needs torch only)
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from prime_rl_icepop import (TokenSupport, support_replay_mask,
                             selective_log_softmax,
                             selective_log_softmax_with_support,
                             icepop_loss, cost_length_penalty,
                             is_solved_all, is_solved_none,
                             fp8_stochastic_round, fp8_rtn_round,
                             pass_rate_curriculum_filter,
                             update_kept, _E4M3_GRID)

torch.manual_seed(0)


def _support(ids_per_row, replayed=None, logprobs=None):
    """Build a TokenSupport CSR for a list of per-row id lists."""
    offsets = [0]
    flat = []
    for ids in ids_per_row:
        flat += list(ids)
        offsets.append(len(flat))
    n = len(ids_per_row)
    return TokenSupport(
        ids=torch.tensor(flat, dtype=torch.int64),
        offsets=torch.tensor(offsets, dtype=torch.int64),
        replayed=(torch.ones(n, dtype=torch.bool) if replayed is None
                  else torch.tensor(replayed, dtype=torch.bool)),
        logprobs=None if logprobs is None else torch.tensor(logprobs),
    )


class TestSupportAndLogSoftmax:
    def test_row_index_csr(self):
        s = _support([[3, 4], [], [7]])
        assert torch.equal(s.row_index(), torch.tensor([0, 0, 2], dtype=torch.int32))
        assert s.num_rows == 3
        r = s.rows(1, 3)
        assert torch.equal(r.offsets, torch.tensor([0, 0, 1]))

    def test_replay_mask_requires_row_hit(self):
        # label 4 is inside row0's mask; label 9 is not inside row1's mask
        s = _support([[1, 4], [2, 3]], replayed=[True, True])
        labels = torch.tensor([4, 9])
        rows = s.row_index().long()
        m = support_replay_mask(s, labels, rows)
        assert m.tolist() == [True, False]

    def test_replay_mask_needs_replayed_flag(self):
        s = _support([[1, 4]], replayed=[False])
        labels = torch.tensor([4])
        rows = s.row_index().long()
        assert not support_replay_mask(s, labels, rows).any()

    def test_logprob_renormalized_over_support(self):
        torch.manual_seed(1)
        V = 8
        logits = torch.randn(1, 2, V, dtype=torch.float64)
        index = torch.tensor([[4, 5]])
        # row0 replayed mask {4,5}; row1 replayed mask {5,6} but label 5 ∈ mask
        s = _support([[4, 5], [5, 6]], replayed=[True, True])
        lp, lp_sup = selective_log_softmax_with_support(logits, index, s)
        z0 = torch.logsumexp(logits[0, 0, torch.tensor([4, 5])], dim=-1)
        assert torch.allclose(lp[0, 0], logits[0, 0, 4] - z0)
        z1 = torch.logsumexp(logits[0, 1, torch.tensor([5, 6])], dim=-1)
        assert torch.allclose(lp[0, 1], logits[0, 1, 5] - z1)
        # support logprobs normalized under their own row masks
        assert torch.allclose(lp_sup[0], logits[0, 0, 4] - z0)
        assert torch.allclose(lp_sup[3], logits[0, 1, 6] - z1)

    def test_full_vocab_fallback_when_label_outside_mask(self):
        logits = torch.randn(1, 1, 6, dtype=torch.float64)
        index = torch.tensor([[0]])
        s = _support([[1, 2]], replayed=[True])
        lp, _ = selective_log_softmax_with_support(logits, index, s)
        full = selective_log_softmax(logits, index)
        assert torch.allclose(lp, full)

    def test_nonreplayed_rows_use_full_vocab(self):
        logits = torch.randn(1, 1, 6, dtype=torch.float64)
        index = torch.tensor([[1]])
        s = _support([[1, 2]], replayed=[False])
        lp, _ = selective_log_softmax_with_support(logits, index, s)
        assert torch.allclose(lp, selective_log_softmax(logits, index))


class TestIcePopLoss:
    def _inputs(self):
        # 4 tokens; ratios e^{0}, e^{1}, e^{3}, e^{-2} -> [1.0, 2.72, 20, 0.135]
        # band is [0.2, 5.0] -> accepted: log 0 and log 1 only
        trainer = torch.tensor([0.0, 1.0, 3.0, -2.0])
        infer = torch.zeros(4)
        adv = torch.ones(4)
        mask = torch.ones(4, dtype=torch.bool)
        return trainer, infer, adv, mask

    def test_band_masks_outside_tokens(self):
        tr, inf, adv, mask = self._inputs()
        loss, m = icepop_loss(tr, inf, adv, mask)
        expected = -(torch.exp(torch.tensor(0.0)) + torch.exp(torch.tensor(1.0)))
        assert torch.allclose(loss, expected)
        assert torch.allclose(m["is_masked"], torch.tensor(0.5))

    def test_weights_scale_pg_term(self):
        tr, inf, adv, mask = self._inputs()
        w = torch.tensor([1.0, 2.0, 1.0, 1.0])
        loss, _ = icepop_loss(tr, inf, adv, mask, loss_weights=w)
        expected = -(1.0 * 1.0 + 2.0 * torch.exp(torch.tensor(1.0)))
        assert torch.allclose(loss, expected)

    def test_score_centering_requires_support(self):
        tr, inf, adv, mask = self._inputs()
        try:
            icepop_loss(tr, inf, adv, mask, score_centering=True)
            assert False, "should raise"
        except ValueError:
            pass

    def test_score_centering_exact_for_replayed_rows(self):
        # One masked token; replayed support = full mask {y}: correction is exact
        tr = torch.tensor([0.0])
        inf = torch.tensor([0.0])
        adv = torch.ones(1)
        mask = torch.ones(1, dtype=torch.bool)
        # support: single entry = sampled token; replayed -> alpha=0
        head_lp = torch.tensor([-0.2])
        samp_lp = torch.tensor([-0.3])
        loss, m = icepop_loss(
            tr, inf, adv, mask, score_centering=True,
            trainer_support_logprobs=head_lp,
            sampler_support_logprobs=samp_lp,
            support_rows=torch.zeros(1, dtype=torch.long),
            support_replayed=torch.ones(1, dtype=torch.bool))
        # correction = adv_tau * adv * sum(mass * head_logp); mass = p (accepted)
        p = head_lp.exp()
        expected_correction = (p * head_lp).sum()
        expected = -torch.exp(torch.tensor(0.0)) + expected_correction
        assert torch.allclose(loss, expected)
        assert torch.allclose(m["score_centering/replayed"], torch.tensor([1.0]))

    def test_score_centering_tail_mis(self):
        # Non-replayed support: tail folded into single MIS ratio
        tr = torch.tensor([0.0])
        inf = torch.tensor([0.0])
        adv = torch.ones(1)
        mask = torch.ones(1, dtype=torch.bool)
        head_lp = torch.log(torch.tensor([0.5, 0.3]))
        samp_lp = torch.log(torch.tensor([0.4, 0.3]))
        loss, m = icepop_loss(
            tr, inf, adv, mask, score_centering=True,
            trainer_support_logprobs=head_lp,
            sampler_support_logprobs=samp_lp,
            support_rows=torch.zeros(2, dtype=torch.long),
            support_replayed=torch.zeros(1, dtype=torch.bool))
        # p_head=0.8 q_head=0.7 -> rho = 0.3/0.2 = 1.5 -> tail ratio -ln(1.5)
        # tail_log_ratio in [ln0.2, ln5] -> alpha=1 -> mass = p*(acc) - alpha*p
        # both entries: ratio head-sampler = ln(0.5/0.4),ln(1) -> accepted
        # mass = p - p = 0 for each? no: mass = p*acc - alpha[rows]*p
        p = head_lp.exp()
        alpha = torch.tensor([1.0])
        mass = p - alpha[0] * p
        expected_correction = (mass * head_lp).sum()
        expected = -torch.exp(torch.tensor(0.0)) + expected_correction
        assert torch.allclose(loss, expected, atol=1e-6)


class TestCostLengthPenalty:
    def test_formula_and_clip(self):
        r = torch.tensor([1.0, 0.5, 0.2])
        out = torch.tensor([1000.0, 2000.0, 500.0])
        inp = torch.tensor([200.0, 100.0, 0.0])
        lam = 2e-4
        shaped = cost_length_penalty(r, out, inp, weight=lam,
                                     input_token_weight=0.5)
        cost = out.double() + 0.5 * inp.double()
        expect = (r.double() - (lam * cost).clamp(0, 1)).float()
        assert torch.allclose(shaped, expect)

    def test_clip_caps_at_one(self):
        r = torch.tensor([1.0])
        shaped = cost_length_penalty(r, torch.tensor([1e9]), torch.tensor([0.0]),
                                     weight=1e-3)
        assert torch.allclose(shaped, torch.tensor([0.0]))

    def test_exempt_mask_zeroes_penalty(self):
        r = torch.tensor([1.0, 1.0])
        out = torch.tensor([1e6, 1e6])
        ex = torch.tensor([True, False])
        shaped = cost_length_penalty(r, out, torch.zeros(2), weight=1e-5,
                                     exempt_mask=ex)
        assert shaped[0].item() == 1.0 and shaped[1].item() == 0.0

    def test_mixed_outcome_gates(self):
        assert is_solved_all(torch.tensor([1.0, 1.0]))
        assert is_solved_none(torch.tensor([0.0, -0.5]))
        assert not is_solved_all(torch.tensor([1.0, 0.0]))
        assert not is_solved_none(torch.tensor([1.0, 0.0]))
        # mixed-outcome: the only case the penalty may be charged
        assert not is_solved_all(torch.tensor([0.5, 0.0])) \
            and not is_solved_none(torch.tensor([0.5, 0.0]))


class TestUpdateKept:
    def test_identical_is_one(self):
        d = torch.randn(100)
        assert abs(update_kept(d, d).item() - 1.0) < 1e-6

    def test_zero_update_is_zero(self):
        d = torch.randn(100)
        assert abs(update_kept(torch.zeros_like(d), d).item()) < 1e-6

    def test_on_grid_rtn_loses_most_of_update(self):
        # Weights already on the FP8 grid; small SFT deltas get rounded back
        # to the same grid point by RTN -> update_kept << 1.
        torch.manual_seed(0)
        w = _E4M3_GRID[torch.randint(60, 80, (4096,))].double()
        delta = torch.randn(4096).double() * 1e-3  # sub-grid updates
        d_rtn = fp8_rtn_round(w + delta) - w
        kept_rtn = update_kept(d_rtn, delta)
        assert kept_rtn < 0.6, f"RTN on-grid kept {kept_rtn}"

    def test_shared_seed_sr_keeps_update_unbiased(self):
        torch.manual_seed(0)
        w = _E4M3_GRID[torch.randint(60, 80, (4096,))].double()
        delta = torch.randn(4096).double() * 1e-3
        g = torch.Generator().manual_seed(42)
        d_sr = fp8_stochastic_round(w + delta, g) - w
        kept_sr = update_kept(d_sr, delta)
        assert kept_sr > 0.7, f"SR on-grid kept {kept_sr}"

    def test_shared_seed_is_deterministic(self):
        x = torch.linspace(-2, 2, 100)
        a = fp8_stochastic_round(x, torch.Generator().manual_seed(7))
        b = fp8_stochastic_round(x, torch.Generator().manual_seed(7))
        assert torch.equal(a, b)

    def test_sr_unbiased_mean(self):
        x = torch.full((20000,), 0.37)  # between grid points
        g = torch.Generator().manual_seed(0)
        r = fp8_stochastic_round(x, g)
        assert abs(r.mean().item() - 0.37) < 0.01

    def test_grid_membership(self):
        x = torch.linspace(-10, 10, 500)
        r = fp8_stochastic_round(x, torch.Generator().manual_seed(1))
        assert set(r.unique().tolist()) <= set(_E4M3_GRID.tolist())


class TestPassRateCurriculumFilter:
    def test_band_membership(self):
        rates = torch.tensor([0.0, 0.10, 0.25, 0.40, 0.55, 0.80, 1.0])
        keep = pass_rate_curriculum_filter(rates)
        assert keep.tolist() == [False, False, True, True, True, False, False]

    def test_boundaries_inclusive(self):
        rates = torch.tensor([0.25, 0.55])
        assert pass_rate_curriculum_filter(rates).all()

    def test_custom_band(self):
        rates = torch.tensor([0.2, 0.3, 0.4])
        keep = pass_rate_curriculum_filter(rates, low=0.2, high=0.4)
        assert keep.all()

    def test_invalid_band_raises(self):
        with pytest.raises(ValueError):
            pass_rate_curriculum_filter(torch.tensor([0.5]), low=0.6, high=0.5)
        with pytest.raises(ValueError):
            pass_rate_curriculum_filter(torch.tensor([0.5]), low=-0.1)
