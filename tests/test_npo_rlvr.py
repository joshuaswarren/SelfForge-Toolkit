"""Tests for scripts/npo_rlvr.py (LoRA-NPO, WB #392, arXiv:2612.41057).

Covers:
  1. LoRA-only Nesterov moving anchor update dynamics, parameter filtering,
     160 MiB rank-16 FP32 / rank-32 BF16 footprint, swap/restore safety,
     and checkpointing.
  2. Exact FP64/FP32 variance and covariance math, PMD identity
     ``-Cov_mu(A, r) + 0.5*Var_mu(r) == 0.5*Var_mu(r - A) - 0.5*Var_mu(A)``,
     exact stationary optimality, and shift invariance.
  3. Top-128 + 1 tail probability bucket conservation, exact tail log-ratio,
     zero-tail boundary without NaN gradients, and TokenSupport interop.
  4. Explicit ``alpha >= 0.99`` cliff guard and hyperparameter validation.
  5. Zero-dropout enforcement across modules and model configs.
  6. Stale quantized-rollout stability vs unanchored importance-sampling GRPO.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import npo_rlvr as npo
import prime_rl_icepop as icepop


class _DualBlockLoRAModel(nn.Module):
    def __init__(self, hidden: int = 12, vocab: int = 64, rank: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        torch.manual_seed(11)
        self.base_proj = nn.Linear(hidden, vocab, bias=False)
        self.base_proj.weight.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.randn(rank, hidden) * 0.1)
        self.lora_B = nn.Parameter(torch.randn(vocab, rank) * 0.1)
        self.drop = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(x)
        return self.base_proj(h) + F.linear(F.linear(h, self.lora_A), self.lora_B)


# ---------------------------------------------------------------------------
# 1. Alpha >= 0.99 cliff guard & hyperparameter validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_alpha", [0.99, 0.9901, 0.995, 1.0, 1.5, -0.01, float("nan"), float("inf")])
def test_alpha_cliff_guard_rejects_unsafe_values(bad_alpha: float) -> None:
    with pytest.raises(ValueError):
        npo.NPOConfig(alpha=bad_alpha)
    with pytest.raises(ValueError):
        npo.validate_npo_hyperparams(alpha=bad_alpha)
    model = _DualBlockLoRAModel()
    with pytest.raises(ValueError):
        npo.LoRANesterovAnchor(model, alpha=bad_alpha)


def test_alpha_cliff_message_mentions_cliff() -> None:
    with pytest.raises(ValueError, match="cliff"):
        npo.NPOConfig(alpha=0.99)


def test_default_hyperparams_match_paper() -> None:
    cfg = npo.NPOConfig()
    assert cfg.beta == pytest.approx(0.99)
    assert cfg.alpha == pytest.approx(0.90)
    assert cfg.top_k == 128
    assert cfg.lora_only is True
    assert cfg.enforce_zero_dropout is True
    assert npo.NPOConfig(alpha=0.989).alpha == pytest.approx(0.989)


@pytest.mark.parametrize("bad_beta", [-0.1, 1.0, 1.05, float("nan")])
def test_beta_bounds_enforced(bad_beta: float) -> None:
    with pytest.raises(ValueError):
        npo.NPOConfig(beta=bad_beta)


# ---------------------------------------------------------------------------
# 2. Zero-dropout enforcement
# ---------------------------------------------------------------------------


def test_zero_dropout_passes_on_clean_model() -> None:
    model = _DualBlockLoRAModel(dropout=0.0)
    npo.validate_npo_anchor_model(model)


def test_zero_dropout_rejects_nonzero_module_dropout() -> None:
    model = _DualBlockLoRAModel(dropout=0.1)
    with pytest.raises(ValueError, match="zero dropout"):
        npo.validate_npo_anchor_model(model)
    with pytest.raises(ValueError, match="zero dropout"):
        npo.LoRANesterovAnchor(model)


def test_zero_dropout_rejects_mha_and_config_dropout() -> None:
    mha = nn.MultiheadAttention(embed_dim=8, num_heads=2, dropout=0.05)
    with pytest.raises(ValueError, match="MultiheadAttention"):
        npo.validate_npo_anchor_model(mha)

    model = _DualBlockLoRAModel(dropout=0.0)
    model.config = SimpleNamespace(attention_dropout=0.05, hidden_dropout=0.0)
    with pytest.raises(ValueError, match="attention_dropout"):
        npo.validate_npo_anchor_model(model)


def test_zero_dropout_rejects_mutated_dropout_during_apply_anchor() -> None:
    model = _DualBlockLoRAModel(dropout=0.0)
    anchor = npo.LoRANesterovAnchor(model)
    model.drop.p = 0.2
    with pytest.raises(ValueError, match="zero dropout"):
        with anchor.apply_anchor(model):
            pass


# ---------------------------------------------------------------------------
# 3. LoRA-only Nesterov moving anchor dynamics & rank/dtype-scoped footprint
# ---------------------------------------------------------------------------


def test_anchor_tracks_lora_only_and_rejects_non_lora_model() -> None:
    model = _DualBlockLoRAModel()
    anchor = npo.LoRANesterovAnchor(model, lora_only=True)
    assert set(anchor.param_names) == {"lora_A", "lora_B"}
    assert "base_proj.weight" not in anchor.param_names
    expected_bytes = 2 * (model.lora_A.numel() + model.lora_B.numel()) * 4
    assert anchor.footprint_bytes() == expected_bytes

    plain = nn.Linear(8, 8)
    with pytest.raises(ValueError, match="no LoRA parameters"):
        npo.LoRANesterovAnchor(plain, lora_only=True)


def test_anchor_35b_lora_footprint_under_200_mib() -> None:
    # Qwen3.6-35B-A3B class: 40 layers, hidden=4096, 4 attention projections.
    # Rank-16 FP32 and rank-32 BF16 both stay strictly under 200 MiB (160 MiB).
    fp32_r16_mib = npo.estimate_lora_anchor_footprint_mb(
        num_layers=40,
        hidden_size=4096,
        rank=16,
        num_target_projections=4,
        state_dtype=torch.float32,
    )
    bf16_r32_mib = npo.estimate_lora_anchor_footprint_mb(
        num_layers=40,
        hidden_size=4096,
        rank=32,
        num_target_projections=4,
        state_dtype=torch.bfloat16,
    )
    assert fp32_r16_mib < 200.0
    assert bf16_r32_mib < 200.0
    assert fp32_r16_mib == pytest.approx(2 * 40 * 4 * 2 * 16 * 4096 * 4 / (1024 * 1024))
    assert bf16_r32_mib == pytest.approx(2 * 40 * 4 * 2 * 32 * 4096 * 2 / (1024 * 1024))


def test_anchor_exact_nesterov_recurrence_dynamics() -> None:
    beta, alpha = 0.99, 0.90
    theta0 = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
    params = {"layer0.lora_A": theta0.clone()}
    anchor = npo.LoRANesterovAnchor(params, beta=beta, alpha=alpha, state_dtype=torch.float64)

    # Initial condition: m_0 = phi_0 = theta_0
    assert torch.equal(anchor.ema["layer0.lora_A"], theta0)
    assert torch.equal(anchor.anchor["layer0.lora_A"], theta0)

    expected_m = theta0.clone()
    updates = [
        torch.tensor([1.5, -1.0, 0.25], dtype=torch.float64),
        torch.tensor([2.0, 0.0, -0.5], dtype=torch.float64),
        torch.tensor([2.5, 0.5, 1.0], dtype=torch.float64),
    ]
    for step_idx, theta_k in enumerate(updates, start=1):
        params["layer0.lora_A"] = theta_k.clone()
        telemetry = anchor.step(params)
        expected_m = beta * expected_m + (1.0 - beta) * theta_k
        expected_phi = alpha * theta_k + (1.0 - alpha) * expected_m

        assert anchor.step_count == step_idx
        assert telemetry["step"] == float(step_idx)
        assert torch.allclose(anchor.ema["layer0.lora_A"], expected_m, atol=1e-14, rtol=1e-14)
        assert torch.allclose(anchor.anchor["layer0.lora_A"], expected_phi, atol=1e-14, rtol=1e-14)


def test_apply_anchor_swaps_and_restores_even_on_exception() -> None:
    model = _DualBlockLoRAModel()
    anchor = npo.LoRANesterovAnchor(model, beta=0.9, alpha=0.8, state_dtype=torch.float32)

    x = torch.randn(3, 12)
    initial_out = model(x).detach()

    # Move learner weights away from initial anchor.
    with torch.no_grad():
        model.lora_A.add_(1.0)
        model.lora_B.add_(-0.5)
    moved_a = model.lora_A.detach().clone()
    moved_b = model.lora_B.detach().clone()

    # Anchor logits must still match initial weights before step().
    ref_out = anchor.capture_reference_logits(model, x)
    assert torch.allclose(ref_out, initial_out, atol=1e-5)
    assert torch.equal(model.lora_A, moved_a)
    assert torch.equal(model.lora_B, moved_b)

    # Restore must survive an exception inside the context block.
    with pytest.raises(RuntimeError, match="boom"):
        with anchor.apply_anchor(model):
            assert not torch.equal(model.lora_A, moved_a)
            raise RuntimeError("boom")
    assert torch.equal(model.lora_A, moved_a)
    assert torch.equal(model.lora_B, moved_b)

    # Anchor capture after policy forward must not trip autograd version checks.
    pol_after = model(x)
    ref_after = anchor.capture_reference_logits(model, x)
    assert torch.allclose(ref_after, initial_out, atol=1e-5)
    (pol_after - ref_after).pow(2).mean().backward()
    assert model.lora_A.grad is not None and torch.isfinite(model.lora_A.grad).all()
    assert model.lora_B.grad is not None and torch.isfinite(model.lora_B.grad).all()

    # Checkpoint round-trip.
    anchor.step(model)
    sd = anchor.state_dict()
    anchor2 = npo.LoRANesterovAnchor(model, beta=0.5, alpha=0.5)
    anchor2.load_state_dict(sd)
    assert anchor2.step_count == 1
    assert anchor2.beta == pytest.approx(0.9)
    assert anchor2.alpha == pytest.approx(0.8)
    assert torch.equal(anchor2.anchor["lora_A"], anchor.anchor["lora_A"])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_apply_anchor_preserves_policy_storage_and_does_not_alias_state(dtype):
    model = _DualBlockLoRAModel().to(dtype)
    anchor = npo.LoRANesterovAnchor(model, state_dtype=torch.float32)
    stored = anchor.anchor["lora_A"].clone()
    policy = model.lora_A.detach()
    with anchor.apply_anchor(model):
        assert torch.equal(model.lora_A, stored.to(dtype))
        assert model.lora_A.data_ptr() != policy.data_ptr()
        model.lora_A.fill_(42)

    assert model.lora_A.data_ptr() == policy.data_ptr()
    assert torch.equal(anchor.anchor["lora_A"], stored)


# ---------------------------------------------------------------------------
# 4. Exact FP64/FP32 variance, covariance & tail-bucket conservation math
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_sampler_distribution_ignores_masked_values_and_keeps_empty_head(dtype: torch.dtype) -> None:
    logp = torch.tensor([[0.25, 0.5], [-math.log(2), 1.0]], dtype=dtype)
    valid = torch.tensor([[False, False], [True, False]])
    top, tail, has_tail = npo.build_sampler_distribution(
        logp, top_valid_mask=valid, compute_dtype=dtype
    )
    torch.testing.assert_close(top, torch.tensor([[0.0, 0.0], [0.5, 0.0]], dtype=dtype))
    torch.testing.assert_close(tail, torch.tensor([1.0, 0.5], dtype=dtype))
    assert has_tail.tolist() == [True, True]
    inferred = npo.build_sampler_distribution(
        logp.masked_fill(~valid, -math.inf), compute_dtype=dtype
    )
    for actual, expected in zip(inferred, (top, tail, has_tail)):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    ("logp", "valid", "message"),
    [
        (-math.inf, True, "non-finite values on valid"),
        (math.nan, False, "contains NaN or"),
        (math.inf, False, "contains NaN or"),
        (0.001, True, "positive log-probability"),
    ],
)
def test_sampler_distribution_keeps_validation(logp: float, valid: bool, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        npo.build_sampler_distribution(
            torch.tensor([[logp]]), top_valid_mask=torch.tensor([[valid]])
        )


def test_tail_bucket_probability_conservation_and_exact_tail_log_ratio() -> None:
    # Full vocab of size 200; sampler returns top-128 tokens.
    gen = torch.Generator().manual_seed(3)
    vocab = 200
    k = 128
    pol_logits = torch.randn(2, 5, vocab, generator=gen, dtype=torch.float64)
    anc_logits = torch.randn(2, 5, vocab, generator=gen, dtype=torch.float64)
    sam_logits = torch.randn(2, 5, vocab, generator=gen, dtype=torch.float64)

    pol_all = F.log_softmax(pol_logits, dim=-1)
    anc_all = F.log_softmax(anc_logits, dim=-1)
    sam_all = F.log_softmax(sam_logits, dim=-1)

    top_sam, top_ids = torch.topk(sam_all, k=k, dim=-1)
    top_pol = pol_all.gather(-1, top_ids)
    top_anc = anc_all.gather(-1, top_ids)

    moments = npo.npo_bucket_moments(top_pol, top_anc, top_sam, compute_dtype=torch.float64)
    total_mass = moments["top_probs"].sum(dim=-1) + moments["tail_prob"]
    assert torch.allclose(total_mass, torch.ones_like(total_mass), atol=1e-14, rtol=1e-14)
    assert (moments["tail_prob"] > 0.0).all()

    # Exact tail probability under full vocab must match the top-128 residual tail.
    mask_top = torch.zeros_like(sam_all, dtype=torch.bool).scatter(-1, top_ids, True)
    true_tail_sam = sam_all.exp().masked_fill(mask_top, 0.0).sum(dim=-1)
    true_tail_pol = pol_all.exp().masked_fill(mask_top, 0.0).sum(dim=-1)
    true_tail_anc = anc_all.exp().masked_fill(mask_top, 0.0).sum(dim=-1)
    true_tail_r = torch.log(true_tail_pol) - torch.log(true_tail_anc)

    assert torch.allclose(moments["tail_prob"], true_tail_sam, atol=1e-13, rtol=1e-13)
    assert torch.allclose(moments["tail_log_ratio"], true_tail_r, atol=1e-12, rtol=1e-12)


def test_exact_fp64_covariance_variance_and_pmd_identity() -> None:
    # Verify: -Cov_mu(A, r) + 0.5 * Var_mu(r) == 0.5 * Var_mu(r - A) - 0.5 * Var_mu(A)
    gen = torch.Generator().manual_seed(17)
    vocab = 160
    k = 128
    pol_all = F.log_softmax(torch.randn(3, 4, vocab, generator=gen, dtype=torch.float64), dim=-1)
    anc_all = F.log_softmax(torch.randn(3, 4, vocab, generator=gen, dtype=torch.float64), dim=-1)
    sam_all = F.log_softmax(torch.randn(3, 4, vocab, generator=gen, dtype=torch.float64), dim=-1)

    top_sam, top_ids = torch.topk(sam_all, k=k, dim=-1)
    top_pol = pol_all.gather(-1, top_ids)
    top_anc = anc_all.gather(-1, top_ids)
    top_adv = torch.randn(3, 4, k, generator=gen, dtype=torch.float64)
    tail_adv = torch.randn(3, 4, generator=gen, dtype=torch.float64)

    loss_fp64, metrics = npo.npo_exact_distribution_loss(
        top_pol, top_anc, top_sam, top_adv, tail_adv, compute_dtype=torch.float64
    )

    # Independent reference via 0.5 * Var_mu(r - A) - 0.5 * Var_mu(A).
    m = npo.npo_bucket_moments(top_pol, top_anc, top_sam, compute_dtype=torch.float64)
    p_all = torch.cat([m["top_probs"], m["tail_prob"].unsqueeze(-1)], dim=-1)
    r_all = torch.cat([m["top_log_ratios"], m["tail_log_ratio"].unsqueeze(-1)], dim=-1)
    a_all = torch.cat([top_adv, tail_adv.unsqueeze(-1)], dim=-1)

    diff = r_all - a_all
    mean_diff = (p_all * diff).sum(dim=-1, keepdim=True)
    var_diff = (p_all * (diff - mean_diff).pow(2)).sum(dim=-1)
    mean_a = (p_all * a_all).sum(dim=-1, keepdim=True)
    var_a = (p_all * (a_all - mean_a).pow(2)).sum(dim=-1)
    expected = (0.5 * var_diff - 0.5 * var_a).mean()

    assert loss_fp64.item() == pytest.approx(expected.item(), abs=1e-13, rel=1e-13)
    assert metrics["var_mean"] >= 0.0

    # Also verify FP32 mode agrees closely.
    loss_fp32, _ = npo.npo_exact_distribution_loss(
        top_pol, top_anc, top_sam, top_adv, tail_adv, compute_dtype=torch.float32
    )
    assert loss_fp32.item() == pytest.approx(loss_fp64.item(), abs=1e-5, rel=1e-5)


def test_pmd_stationary_point_has_zero_gradient_and_is_shift_invariant() -> None:
    # At exact PMD optimum log(pi_theta / pi_phi) = A - log Z, gradient w.r.t. logits is 0.
    gen = torch.Generator().manual_seed(23)
    vocab = 32
    anc_logits = torch.randn(2, 3, vocab, generator=gen, dtype=torch.float64)
    sam_logits = torch.randn(2, 3, vocab, generator=gen, dtype=torch.float64)
    adv_all = torch.randn(2, 3, vocab, generator=gen, dtype=torch.float64)

    opt_logits = (anc_logits + adv_all).detach().clone().requires_grad_(True)
    pol_logp = F.log_softmax(opt_logits, dim=-1)
    anc_logp = F.log_softmax(anc_logits, dim=-1)
    sam_logp = F.log_softmax(sam_logits, dim=-1)
    zero_tail_adv = torch.zeros(2, 3, dtype=torch.float64)

    loss, _ = npo.npo_exact_distribution_loss(
        pol_logp, anc_logp, sam_logp, adv_all, zero_tail_adv, compute_dtype=torch.float64
    )
    loss.backward()
    assert opt_logits.grad is not None
    assert float(opt_logits.grad.abs().max().item()) < 1e-12

    # Shift invariance: adding arbitrary per-token constant to policy log-ratios leaves loss unchanged.
    shift = torch.tensor([[3.5, -2.0, 0.7], [-1.2, 4.1, 0.0]], dtype=torch.float64).unsqueeze(-1)
    l_base, _ = npo.npo_token_loss(
        pol_logp[..., 0],
        anc_logp[..., 0],
        pol_logp,
        anc_logp,
        sam_logp,
        adv_all[..., 0],
        torch.ones(2, 3, dtype=torch.bool),
        compute_dtype=torch.float64,
    )
    l_shifted, _ = npo.npo_token_loss(
        pol_logp[..., 0] + shift.squeeze(-1),
        anc_logp[..., 0],
        pol_logp + shift,
        anc_logp,
        sam_logp,
        adv_all[..., 0],
        torch.ones(2, 3, dtype=torch.bool),
        compute_dtype=torch.float64,
    )
    assert l_shifted.item() == pytest.approx(l_base.item(), abs=1e-12)


def test_token_loss_expectation_over_mu_equals_exact_distribution_loss() -> None:
    # Single-action estimator E_{a~mu}[-A(a)*(r(a)-E_mu[r]) + 0.5*Var_mu(r)]
    # must equal exact -Cov_mu(A, r) + 0.5*Var_mu(r) to machine precision.
    gen = torch.Generator().manual_seed(31)
    vocab = 16
    pol = F.log_softmax(torch.randn(vocab, generator=gen, dtype=torch.float64), dim=-1)
    anc = F.log_softmax(torch.randn(vocab, generator=gen, dtype=torch.float64), dim=-1)
    sam = F.log_softmax(torch.randn(vocab, generator=gen, dtype=torch.float64), dim=-1)
    adv = torch.randn(vocab, generator=gen, dtype=torch.float64) + 1.7  # deliberately non-zero mean

    exact, _ = npo.npo_exact_distribution_loss(
        pol.unsqueeze(0),
        anc.unsqueeze(0),
        sam.unsqueeze(0),
        adv.unsqueeze(0),
        torch.zeros(1, dtype=torch.float64),
        compute_dtype=torch.float64,
    )

    probs = sam.exp()
    weighted_sum = 0.0
    for a_idx in range(vocab):
        tok_loss, _ = npo.npo_token_loss(
            pol[a_idx : a_idx + 1],
            anc[a_idx : a_idx + 1],
            pol.unsqueeze(0),
            anc.unsqueeze(0),
            sam.unsqueeze(0),
            adv[a_idx : a_idx + 1],
            torch.ones(1, dtype=torch.bool),
            compute_dtype=torch.float64,
        )
        weighted_sum += float(probs[a_idx].item()) * float(tok_loss.item())
    assert weighted_sum == pytest.approx(exact.item(), abs=1e-13, rel=1e-13)


def test_zero_tail_and_overshoot_renormalization_have_finite_gradients() -> None:
    # Case A: top-K covers 100% of vocab -> tail_prob == 0, gradients stay finite.
    gen = torch.Generator().manual_seed(42)
    pol_logits = torch.randn(2, 3, 8, generator=gen, dtype=torch.float64).requires_grad_(True)
    anc_logits = torch.randn(2, 3, 8, generator=gen, dtype=torch.float64)
    sam_logp = F.log_softmax(torch.randn(2, 3, 8, generator=gen, dtype=torch.float64), dim=-1)
    # Add tiny FP16-like overshoot (+2e-5 in log space -> ~1.00002 total prob) to verify renormalization.
    sam_logp_over = sam_logp + 2e-5
    top_ids = torch.arange(8).view(1, 1, 8).expand(2, 3, 8)
    labels = torch.zeros(2, 3, dtype=torch.long)
    adv = torch.randn(2, 3, generator=gen, dtype=torch.float64)
    mask = torch.ones(2, 3, dtype=torch.bool)

    loss, metrics = npo.npo_loss_from_logits(
        pol_logits, anc_logits, labels, top_ids, sam_logp_over, adv, mask, compute_dtype=torch.float64
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert metrics["tail_mass_mean"] == 0.0
    assert pol_logits.grad is not None and torch.isfinite(pol_logits.grad).all()


def test_token_support_interop_and_ignore_index_masking() -> None:
    # Build CSR TokenSupport (from prime_rl_icepop) with variable row widths.
    ids = torch.tensor([1, 3, 5, 2, 4], dtype=torch.long)
    offsets = torch.tensor([0, 3, 5], dtype=torch.long)
    replayed = torch.tensor([False, False], dtype=torch.bool)
    logprobs = torch.tensor([-0.7, -1.2, -2.5, -0.5, -1.8], dtype=torch.float64)
    support = icepop.TokenSupport(ids=ids, offsets=offsets, replayed=replayed, logprobs=logprobs)

    top_ids, top_lp, top_valid = npo.support_to_top_k_tensors(support, max_k=4)
    assert top_ids.shape == (2, 3)
    assert top_valid[0].tolist() == [True, True, True]
    assert top_valid[1].tolist() == [True, True, False]

    model = _DualBlockLoRAModel(hidden=8, vocab=10, rank=2)
    x = torch.randn(2, 8)
    pol_logits = model(x)
    anc_logits = pol_logits.detach().clone() + 0.05
    labels = torch.tensor([1, npo.IGNORE_INDEX], dtype=torch.long)
    adv = torch.tensor([1.0, -5.0])
    mask = torch.tensor([True, True])

    loss, metrics = npo.npo_loss_from_logits(
        pol_logits,
        anc_logits,
        labels,
        top_ids,
        top_lp,
        adv,
        mask,
        top_valid_mask=top_valid,
        compute_dtype=torch.float64,
    )
    loss.backward()
    assert metrics["valid_tokens"] == 1.0
    assert model.base_proj.weight.grad is None
    assert model.lora_A.grad is not None and torch.isfinite(model.lora_A.grad).all()
    assert model.lora_B.grad is not None and torch.isfinite(model.lora_B.grad).all()


# ---------------------------------------------------------------------------
# 5. Stale quantized-rollout stability vs unanchored GRPO + CLI smoke
# ---------------------------------------------------------------------------


def test_stale_quantized_rollout_stability_beats_unanchored_grpo() -> None:
    result = npo.compare_npo_vs_unanchored_grpo(
        steps=60,
        vocab_size=64,
        top_k=32,
        staleness_lag=8,
        quant_noise_std=0.8,
        lr=0.4,
        seed=7,
    )
    npo_res = result["npo"]
    grpo_res = result["unanchored_grpo"]

    # NPO is strictly ratio-free (importance ratio identically 1.0), keeps
    # tightly bounded gradients, improves expected reward over the base policy,
    # and prevents the base-policy KL explosion seen under stale unanchored GRPO.
    assert npo_res["max_importance_ratio"] == 1.0
    assert grpo_res["max_importance_ratio"] > 2.0
    assert npo_res["reward_gain"] > 0.0
    assert math.isfinite(npo_res["kl_from_base"])
    assert npo_res["max_grad_norm"] < grpo_res["max_grad_norm"]
    assert npo_res["kl_from_base"] < grpo_res["kl_from_base"]


def test_cli_demo_and_footprint(capsys: pytest.CaptureFixture[str]) -> None:
    assert npo.main(["--demo"]) == 0
    demo = json.loads(capsys.readouterr().out)
    assert demo["schema"] == npo.SCHEMA
    assert math.isfinite(demo["loss"])
    assert demo["anchor_step"]["step"] == 1.0

    assert npo.main(["--estimate-footprint", "--num-layers", "40", "--hidden-size", "4096", "--rank", "16"]) == 0
    fp = json.loads(capsys.readouterr().out)
    assert fp["anchor_footprint_fp32_mib"] < 200.0
    assert fp["anchor_footprint_bf16_mib"] < 100.0
