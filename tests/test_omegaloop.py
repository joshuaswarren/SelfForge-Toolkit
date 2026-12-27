"""Unit and parity tests for Wave C Baidu OmegaLoop (scripts/omegaloop_components.py).

Verifies the paper's equations and contracts (arXiv:2612.35519):
  - CLR unrolled recurrence, per-pass KV independence, and deep-resume parity
  - Uniform first-pass KV context and causal next-token draft alignment
  - <= 0.70% attention-only MTP drafter parameter budget and exact zero stop-grad
    leakage into the backbone during joint pretraining
  - FLOPs-aligned stratified stochastic loop training (Eq. 5-6)
  - Token-for-token lossless Aggressive Speculative Decoding (Eq. 8)
"""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import dflash2_speculator_recipe as d2
import omegaloop_components as ol


def _moe_cfg(**overrides) -> ol.OmegaLoopConfig:
    defaults = dict(
        vocab_size=48,
        hidden_size=64,
        num_heads=2,
        num_kv_heads=1,
        head_dim=8,
        ffn_hidden_size=128,
        prelude_layers=1,
        core_layers=2,
        coda_layers=1,
        max_loops=4,
        num_experts=24,
        experts_per_tok=2,
    )
    defaults.update(overrides)
    return ol.OmegaLoopConfig(**defaults)


def _tiny_dense_cfg(**overrides) -> ol.OmegaLoopConfig:
    defaults = dict(
        vocab_size=32,
        hidden_size=32,
        num_heads=4,
        num_kv_heads=2,
        head_dim=8,
        ffn_hidden_size=64,
        prelude_layers=1,
        core_layers=2,
        coda_layers=1,
        max_loops=4,
        num_experts=1,
        experts_per_tok=1,
    )
    defaults.update(overrides)
    return ol.OmegaLoopConfig(**defaults)


def _scaled_options(batch_size: int = 16, block_size: int = 4) -> ol.OmegaLoopOptions:
    # Exact 1/4 scaling of (28, 16, 12, 8) for B=64, k_fix=2 -> (7, 4, 3, 2) for B=16, k_fix=2.
    scale = batch_size // 16
    counts = tuple(c * scale for c in (7, 4, 3, 2))
    return ol.OmegaLoopOptions(
        mtp_block_size=block_size,
        loop_batch_size=batch_size,
        loop_k_fix=2,
        loop_depth_counts=counts,
    )


# --- CLR backbone, per-pass KV caches, and deep-resume parity ----------------


def test_effective_depth_matches_paper_eq2():
    cfg = _tiny_dense_cfg(prelude_layers=1, core_layers=8, coda_layers=2)
    bb = ol.OmegaLoopBackbone(cfg)
    assert [bb.effective_depth(k) for k in (0, 1, 2, 3, 4)] == [3, 11, 19, 27, 35]


@pytest.mark.parametrize(("shallow_depth", "target_depth"), [(1, 2), (1, 4), (2, 4), (3, 4)])
def test_clr_resume_from_shallow_state_matches_full_forward(shallow_depth, target_depth):
    torch.manual_seed(11)
    bb = ol.OmegaLoopBackbone(_tiny_dense_cfg())
    tokens = torch.randint(0, 32, (2, 12))

    full = bb.forward_with_cache(tokens, n_loops=target_depth)

    # Split at prefix 5, then run shallow pass on tokens[:, 5:] and resume deep passes.
    prefill = bb.forward_with_cache(
        tokens[:, :5],
        n_loops=target_depth,
        capture_first_pass_kv=True,
        shallow_depth=shallow_depth,
    )
    s_d, _ = bb.forward_shallow(
        tokens[:, 5:], cache=prefill.cache, shallow_depth=shallow_depth, pos_offset=5
    )
    resumed_logits = bb.forward_resume_deep(
        s_d,
        cache=prefill.cache,
        from_depth=shallow_depth,
        target_depth=target_depth,
        pos_offset=5,
    )
    assert torch.allclose(resumed_logits, full.logits[:, 5:], atol=1e-5)


@pytest.mark.parametrize("n_loops", [1, 2, 4])
def test_kv_cache_incremental_and_chunked_parity(n_loops):
    torch.manual_seed(19)
    bb = ol.OmegaLoopBackbone(_tiny_dense_cfg())
    tokens = torch.randint(0, 32, (1, 13))
    full = bb.forward(tokens, n_loops=n_loops)

    # Prefill 4, step 1 token, step 3 tokens, step remaining 5 tokens.
    out = bb.forward_with_cache(tokens[:, :4], n_loops=n_loops)
    pieces = [out.logits]
    cache = out.cache
    pos = 4
    for end in (5, 8, 13):
        out = bb.forward_with_cache(
            tokens[:, pos:end], n_loops=n_loops, cache=cache, pos_offset=pos
        )
        cache = out.cache
        pieces.append(out.logits)
        pos = end
    stitched = torch.cat(pieces, dim=1)
    assert torch.allclose(stitched, full, atol=1e-5)


def test_per_pass_kv_caches_stay_independent_and_first_pass_view_enforces_pass1():
    torch.manual_seed(23)
    bb = ol.OmegaLoopBackbone(_tiny_dense_cfg())
    tokens = torch.randint(0, 32, (1, 8))
    out = bb.forward_with_cache(tokens, n_loops=4, capture_first_pass_kv=True)

    assert sorted(out.cache.core.keys()) == [0, 1, 2, 3]
    # Pass 1 KV differs from deeper passes (independent per-loop caches, §2.2).
    k_pass1 = out.cache.core[0][0][0]
    k_pass4 = out.cache.core[3][0][0]
    assert not torch.allclose(k_pass1, k_pass4)

    fp = out.cache.first_pass_view(1)
    assert fp.kv_pass_index == 1
    assert torch.equal(fp.core[0][0], k_pass1.detach())
    assert not fp.core[0][0].requires_grad

    for bad in (0, 2, 4):
        with pytest.raises(ValueError, match="first-pass"):
            out.cache.first_pass_view(bad)
        with pytest.raises(ValueError, match="first-pass"):
            ol.FirstPassKVCache(fp.prelude, fp.core, fp.coda, kv_pass_index=bad)


# --- Uniform Pass-1 KV & asymmetric next-token draft alignment ---------------


def test_asymmetric_draft_mask_blocks_masks_from_anchor_only():
    mask = ol.omegaloop_draft_attention_mask(prefix_len=5, block_size=4)
    assert mask.shape == (4, 9)
    # Row 0 (anchor): attends to prefix 0..4 and itself (5), blocks masks 6..8.
    assert (mask[0, :6] == 0.0).all()
    assert torch.isneginf(mask[0, 6:]).all()
    # Rows 1..3 (masks): attend to prefix, anchor, and all mask positions.
    assert (mask[1:, :] == 0.0).all()


@pytest.mark.parametrize("anchor_pos", [0, 1, 6])
@pytest.mark.parametrize("use_moe", [False, True])
def test_drafter_anchor_slot_matches_backbone_depth1_and_ignores_masks(anchor_pos, use_moe):
    torch.manual_seed(31)
    cfg = _moe_cfg() if use_moe else _tiny_dense_cfg()
    bb = ol.OmegaLoopBackbone(cfg)
    opts = _scaled_options(block_size=4)
    drafter = ol.OmegaLoopMTPDrafter(bb, opts, enforce_param_budget=use_moe, init_from_backbone=True)

    tokens = torch.randint(0, cfg.vocab_size, (2, 12))
    out = bb.forward_with_cache(tokens, n_loops=3, capture_first_pass_kv=True)
    ref_depth1 = bb.forward(tokens[:, : anchor_pos + 1], n_loops=1)[:, anchor_pos, :]

    prefix_kv = out.cache.first_pass_view(1).slice_prefix(anchor_pos)
    draft_logits = drafter.forward_block(tokens[:, anchor_pos], prefix_kv, anchor_pos=anchor_pos)
    assert draft_logits.shape == (2, 4, cfg.vocab_size)
    # Next-token draft alignment: slot 0 on uniform Pass-1 KV equals depth-1 backbone exactly.
    assert torch.allclose(draft_logits[:, 0, :], ref_depth1, atol=1e-5)

    # Perturbing mask embeddings must not leak into the anchor prediction at slot 0
    # (allow 1e-6 for BLAS GEMV-vs-GEMM ULP rounding when MoE expert batch sizes shift).
    with torch.no_grad():
        drafter.mask_embeddings.add_(50.0)
    perturbed = drafter.forward_block(tokens[:, anchor_pos], prefix_kv, anchor_pos=anchor_pos)
    assert torch.allclose(perturbed[:, 0, :], draft_logits[:, 0, :], atol=1e-6)
    assert not torch.allclose(perturbed[:, 1:, :], draft_logits[:, 1:, :], atol=1e-2)


# --- 0.70% attention-only budget & exact stop-gradient isolation -------------


def test_drafter_budget_under_0_7_pct_and_parameters_disjoint_from_backbone():
    torch.manual_seed(37)
    bb = ol.OmegaLoopBackbone(_moe_cfg())
    opts = _scaled_options(block_size=8)
    drafter = ol.OmegaLoopMTPDrafter(bb, opts, enforce_param_budget=True)

    assert 0.0 < drafter.param_fraction() <= ol.DEFAULT_DRAFTER_PARAM_FRACTION
    assert set(drafter.parameters()).isdisjoint(set(bb.parameters()))

    # On a tiny dense backbone, full attention projections exceed the 0.70% ceiling.
    dense_bb = ol.OmegaLoopBackbone(_tiny_dense_cfg())
    with pytest.raises(ValueError, match="budget"):
        ol.OmegaLoopMTPDrafter(dense_bb, opts, enforce_param_budget=True)

    # Tensor inventory matches OmegaLoop 1+8+2 stack (11 * 4 attention + 1 mask table).
    names = d2.omegaloop_drafter_tensor_names(1, 8, 2)
    assert len(names) == 45 and len(set(names)) == 45
    assert names[-1] == "omegaloop_drafter.mask_embeddings"


def test_stop_gradient_blocks_all_mtp_grads_and_preserves_joint_backbone_parity():
    torch.manual_seed(41)
    bb_solo = ol.OmegaLoopBackbone(_moe_cfg())
    bb_joint = copy.deepcopy(bb_solo)
    opts = _scaled_options(batch_size=16, block_size=4)
    drafter = ol.OmegaLoopMTPDrafter(bb_joint, opts, enforce_param_budget=True)

    tokens = torch.randint(0, bb_solo.cfg.vocab_size, (16, 16))

    # 1. Standalone MTP backward: zero backbone gradients, non-zero drafter gradients.
    out = bb_joint.forward_with_cache(tokens[:, :-1], n_loops=2, capture_first_pass_kv=True)
    draft_logits = drafter.forward_block(
        tokens[:, 4], out.cache.first_pass_view(1).slice_prefix(4), anchor_pos=4
    )
    teacher = torch.softmax(out.logits.detach()[:, 4:8, :], dim=-1)
    loss_mtp, _ = ol.omegaloop_mtp_loss(draft_logits, tokens[:, 5:9], teacher)
    loss_mtp.backward()
    assert all(p.grad is None for p in bb_joint.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in drafter.parameters())
    assert any(p.grad.abs().sum().item() > 0 for p in drafter.parameters())

    # 2. Joint stratified step: backbone gradients are bit-for-bit identical with vs without drafter.
    drafter.zero_grad(set_to_none=True)
    bb_solo.zero_grad(set_to_none=True)
    bb_joint.zero_grad(set_to_none=True)

    res_solo = ol.stratified_loop_step(bb_solo, tokens, opts, drafter=None, step_seed=7, backward=True)
    res_joint = ol.stratified_loop_step(
        bb_joint, tokens, opts, drafter=drafter, step_seed=7, anchors_per_seq=2, backward=True
    )
    assert res_solo.backbone_loss == pytest.approx(res_joint.backbone_loss, rel=0, abs=1e-7)
    assert res_joint.mtp_loss is not None and math.isfinite(res_joint.mtp_loss)
    for (n1, p1), (n2, p2) in zip(bb_solo.named_parameters(), bb_joint.named_parameters()):
        assert n1 == n2
        if p1.grad is None:
            assert p2.grad is None
        else:
            assert p2.grad is not None
            assert torch.equal(p1.grad, p2.grad), f"MTP leaked into backbone grad {n1}"


# --- FLOPs-aligned stratified stochastic loop training -----------------------


def test_stratified_loop_step_core_pass_budget_eq5_and_convergence():
    torch.manual_seed(53)
    cfg = _moe_cfg(vocab_size=24)
    bb = ol.OmegaLoopBackbone(cfg)
    opts = _scaled_options(batch_size=16, block_size=4)
    drafter = ol.OmegaLoopMTPDrafter(bb, opts, enforce_param_budget=True)

    # Periodic structured tokens that both backbone and drafter can quickly learn.
    base = torch.arange(20) % 8
    tokens = torch.stack([(base + i) % 8 for i in range(16)], dim=0)

    b_opt = torch.optim.AdamW(bb.parameters(), lr=3e-3)
    d_opt = torch.optim.AdamW(drafter.parameters(), lr=5e-3)

    first = ol.stratified_loop_step(
        bb, tokens, opts, drafter=drafter, backbone_optimizer=b_opt, drafter_optimizer=d_opt,
        step_seed=0, anchors_per_seq=2,
    )
    assert first.total_core_passes == first.expected_core_passes == 32
    assert set(first.per_depth_loss.keys()) == {1, 2, 3, 4}
    # Eq. (5): weighted average across per-depth losses matches backbone_loss.
    expected_loss = sum(
        (n / opts.loop_batch_size) * first.per_depth_loss[k]
        for k, n in enumerate(opts.loop_depth_counts, start=1)
    )
    assert first.backbone_loss == pytest.approx(expected_loss, abs=1e-5)

    # Phase 1: backbone stratified warmup (paper §3.3 attaches drafter late in pretraining
    # once teacher distributions have sharpened beyond uniform).
    for step in range(1, 15):
        warm = ol.stratified_loop_step(
            bb, tokens, opts, drafter=None, backbone_optimizer=b_opt, step_seed=step
        )
    assert warm.backbone_loss < first.backbone_loss * 0.5

    # Phase 2: attach 0.70% drafter with stop-grad and train jointly.
    mtp_start = ol.stratified_loop_step(
        bb, tokens, opts, drafter=drafter, backbone_optimizer=b_opt, drafter_optimizer=d_opt,
        step_seed=100, anchors_per_seq=3,
    )
    mtp_end = mtp_start
    for step in range(101, 125):
        mtp_end = ol.stratified_loop_step(
            bb, tokens, opts, drafter=drafter, backbone_optimizer=b_opt, drafter_optimizer=d_opt,
            step_seed=step, anchors_per_seq=3,
        )
    assert mtp_start.mtp_loss is not None and mtp_end.mtp_loss is not None
    assert mtp_end.mtp_loss < mtp_start.mtp_loss * 0.5
    assert mtp_end.drafter_ce_mean is not None and mtp_start.drafter_ce_mean is not None
    assert mtp_end.drafter_ce_mean < mtp_start.drafter_ce_mean * 0.5


# --- Lossless Aggressive Speculative Decoding (Eq. 8) ------------------------


@pytest.mark.parametrize(
    ("target_depth", "shallow_depth", "accept_threshold", "max_draft_blocks", "prompt_len"),
    [
        (2, 1, 0, 4, 6),  # forced chaining at k*=2
        (3, 1, 0, 4, 6),  # forced chaining at k*=3
        (4, 1, 0, 4, 6),  # forced chaining at k*=4
        (4, 2, 0, 3, 6),  # shallow_depth > 1 with separate coda_shallow + pass-1 KV
        (4, 1, 4, 4, 1),  # single-token prompt
        (3, 1, 2, 2, 9),
    ],
)
def test_asd_is_token_exact_lossless_and_obeys_eq8(
    target_depth, shallow_depth, accept_threshold, max_draft_blocks, prompt_len
):
    torch.manual_seed(61)
    cfg = _tiny_dense_cfg()
    bb = ol.OmegaLoopBackbone(cfg)
    opts = _scaled_options(block_size=4)
    drafter = ol.OmegaLoopMTPDrafter(bb, opts, enforce_param_budget=False)
    prompt = torch.randint(0, cfg.vocab_size, (1, prompt_len))

    ar = ol.autoregressive_decode(bb, prompt, max_new_tokens=14, target_depth=target_depth)
    asd = ol.aggressive_speculative_decode(
        bb,
        drafter,
        prompt,
        max_new_tokens=14,
        target_depth=target_depth,
        shallow_depth=shallow_depth,
        accept_threshold=accept_threshold,
        max_draft_blocks=max_draft_blocks,
    )
    assert torch.equal(asd.generated, ar.generated)
    assert torch.equal(asd.tokens, ar.tokens)
    # Paper Eq. (8): total target core passes = blocks*d + rounds*(k* - d),
    # plus the initial full-depth prompt pass counted since 2a4ef01.
    assert asd.target_core_passes == (
        target_depth
        + asd.total_blocks_drafted * shallow_depth
        + asd.rounds * (target_depth - shallow_depth)
    )
    if accept_threshold == 0 and max_draft_blocks > 1:
        assert asd.total_blocks_drafted > asd.rounds
        assert asd.target_core_passes < asd.naive_verify_passes


def test_asd_trained_drafter_accepts_blocks_and_reduces_core_passes():
    torch.manual_seed(73)
    cfg = _moe_cfg(vocab_size=16)
    bb = ol.OmegaLoopBackbone(cfg)
    opts = _scaled_options(batch_size=16, block_size=6)
    drafter = ol.OmegaLoopMTPDrafter(bb, opts, enforce_param_budget=True)

    # Deterministic periodic sequence: easy to learn in <25 CPU steps.
    pattern = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7] * 4, dtype=torch.long)
    tokens = torch.stack([torch.roll(pattern, shifts=i) for i in range(16)], dim=0)

    b_opt = torch.optim.AdamW(bb.parameters(), lr=4e-3)
    d_opt = torch.optim.AdamW(drafter.parameters(), lr=6e-3)
    for step in range(24):
        ol.stratified_loop_step(
            bb, tokens, opts, drafter=drafter, backbone_optimizer=b_opt, drafter_optimizer=d_opt,
            step_seed=step, anchors_per_seq=3,
        )

    prompt = pattern[:8].unsqueeze(0)
    ar = ol.autoregressive_decode(bb, prompt, max_new_tokens=20, target_depth=4)
    asd = ol.aggressive_speculative_decode(
        bb, drafter, prompt, max_new_tokens=20, target_depth=4, shallow_depth=1, accept_threshold=3
    )
    assert torch.equal(asd.generated, ar.generated)
    assert asd.mean_accepted_per_round > 2.5
    assert asd.target_core_passes < ar.target_core_passes
