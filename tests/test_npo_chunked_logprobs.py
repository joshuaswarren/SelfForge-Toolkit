"""Bit-exact parity, chunk boundary, and zero-FP64-vocab retention tests for chunked LoRA-NPO."""
from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import npo_rlvr  # noqa: E402


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(
        a.detach().reshape(-1).view(torch.uint8),
        b.detach().reshape(-1).view(torch.uint8),
    )


def _dense_reference(
    policy: torch.Tensor,
    anchor: torch.Tensor,
    labels: torch.Tensor,
    ids: torch.Tensor,
    sampler: torch.Tensor,
    advantage: torch.Tensor,
    mask: torch.Tensor,
    valid: torch.Tensor | None,
    dtype: torch.dtype,
    var_coef: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    eff = mask.bool() & (labels != npo_rlvr.IGNORE_INDEX)
    if valid is None:
        valid = (ids >= 0) & (ids < policy.shape[-1]) & torch.isfinite(sampler)
    safe_labels = torch.where(eff, labels.long(), 0)
    safe_ids = torch.where(valid, ids.long(), 0)
    p = torch.log_softmax(policy.to(dtype), dim=-1)
    q = torch.log_softmax(anchor.detach().to(dtype), dim=-1)
    sp = p.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    sq = q.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    tp = p.gather(-1, safe_ids)
    tq = q.gather(-1, safe_ids)
    safe_sampler = torch.where(
        eff.unsqueeze(-1),
        sampler,
        sampler.new_full((), -math.log(max(sampler.shape[-1], 1))),
    )
    safe_valid = torch.where(eff.unsqueeze(-1), valid.bool(), torch.ones_like(valid, dtype=torch.bool))
    moments = npo_rlvr.npo_bucket_moments(tp, tq, safe_sampler, top_valid_mask=safe_valid, compute_dtype=dtype)
    pol_s = sp.to(dtype).masked_fill(~eff, 0.0)
    anc_s = sq.detach().to(dtype).masked_fill(~eff, 0.0)
    adv = advantage.detach().to(dtype).masked_fill(~eff, 0.0)
    cov_est = adv * ((pol_s - anc_s) - moments["mean_r"])
    per_tok = -cov_est + 0.5 * var_coef * moments["var_r"]
    w = eff.to(dtype)
    denom = w.sum()
    loss = (per_tok.masked_fill(~eff, 0.0) * w).sum() / denom
    metrics = {
        "loss": float(loss.detach().item()),
        "cov_mean": float((cov_est.detach().masked_fill(~eff, 0.0) * w).sum().item() / denom.item()),
        "var_mean": float((moments["var_r"].detach().masked_fill(~eff, 0.0) * w).sum().item() / denom.item()),
        "mean_log_ratio": float((moments["mean_r"].detach().masked_fill(~eff, 0.0) * w).sum().item() / denom.item()),
        "tail_mass_mean": float((moments["tail_prob"].detach().masked_fill(~eff, 0.0) * w).sum().item() / denom.item()),
        "valid_tokens": float(denom.item()),
    }
    return loss, metrics


def _saved_fp64_vocab_bytes(fn, vocab: int) -> int:
    storages: dict[int, int] = {}

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim >= 2 and tensor.shape[-1] == vocab and tensor.dtype == torch.float64:
            storage = tensor.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
        return tensor.detach()

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        fn()
    return sum(storages.values())


@pytest.mark.parametrize("compute_dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("logit_dtype", [torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("chunk_rows", [1, 2, 3, 5])
@pytest.mark.parametrize("pattern", ["all", "contiguous_tail", "scattered", "noncontiguous_3d"])
def test_chunked_npo_loss_matches_dense_bit_exact(
    compute_dtype: torch.dtype,
    logit_dtype: torch.dtype,
    chunk_rows: int,
    pattern: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(npo_rlvr, "_log_softmax_chunk_rows", lambda n, v, d, dev: min(n, chunk_rows))
    gen = torch.Generator().manual_seed(2026)
    vocab, k = 43, 6
    if pattern == "noncontiguous_3d":
        p_raw = torch.randn((2, 4, 3, vocab), generator=gen, dtype=logit_dtype)
        q_raw = torch.randn((2, 4, 3, vocab), generator=gen, dtype=logit_dtype)
        policy = p_raw.transpose(1, 2).detach().requires_grad_(True)
        anchor = q_raw.transpose(1, 2).detach().requires_grad_(True)
        lead = (2, 3, 4)
    else:
        policy = torch.randn((3, 5, vocab), generator=gen, dtype=logit_dtype).requires_grad_(True)
        anchor = torch.randn((3, 5, vocab), generator=gen, dtype=logit_dtype).requires_grad_(True)
        lead = (3, 5)

    labels = torch.randint(0, vocab, lead, generator=gen)
    ids = torch.randint(0, vocab, (*lead, k), generator=gen)
    ids[..., 0] = labels  # overlap between sampled and head
    ids[..., 2] = ids[..., 1]  # duplicate inside head
    ids[..., -1] = -1  # invalid sentinel slot
    sampler = torch.full((*lead, k), math.log(0.85 / (k - 1)), dtype=compute_dtype)
    sampler[..., -1] = -torch.inf
    valid = ids >= 0
    advantage = torch.randn(lead, generator=gen, dtype=compute_dtype)

    if pattern == "all":
        mask = torch.ones(lead, dtype=torch.bool)
    elif pattern == "contiguous_tail":
        mask = torch.zeros(lead, dtype=torch.bool)
        mask[..., -2:] = True
    else:
        mask = torch.zeros(lead, dtype=torch.bool)
        flat_m = mask.reshape(-1)
        flat_m[[0, 2, 3, 7, 9, 10, 14]] = True
        labels_flat = labels.reshape(-1)
        labels_flat[3] = npo_rlvr.IGNORE_INDEX

    # Inject non-finite sampler noise on masked positions to verify active-only filtering.
    sampler_noisy = sampler.clone()
    sampler_noisy[~(mask & (labels != npo_rlvr.IGNORE_INDEX))] = float("nan")

    ref_loss, ref_metrics = _dense_reference(
        policy, anchor, labels, ids, sampler_noisy, advantage, mask, valid, compute_dtype
    )
    ref_grad, = torch.autograd.grad(ref_loss, policy)

    act_loss, act_metrics = npo_rlvr.npo_loss_from_logits(
        policy, anchor, labels, ids, sampler_noisy, advantage, mask,
        top_valid_mask=valid, compute_dtype=compute_dtype,
    )
    act_grad, anc_grad = torch.autograd.grad(act_loss, (policy, anchor), allow_unused=True)

    assert anc_grad is None
    _same_bits(act_loss, ref_loss)
    _same_bits(act_grad, ref_grad)
    assert act_metrics.keys() == ref_metrics.keys()
    assert all(struct.pack("<d", act_metrics[key]) == struct.pack("<d", ref_metrics[key]) for key in ref_metrics)


@pytest.mark.parametrize("all_active", [False, True])
def test_zero_saved_fp64_vocab_buffers_for_bf16_and_fp32_logits(all_active: bool) -> None:
    gen = torch.Generator().manual_seed(99)
    batch, seq, vocab, k = 2, 32, 257, 8
    for logit_dtype in (torch.bfloat16, torch.float32):
        policy = torch.randn((batch, seq, vocab), generator=gen, dtype=logit_dtype).requires_grad_(True)
        anchor = torch.randn((batch, seq, vocab), generator=gen, dtype=logit_dtype)
        labels = torch.randint(0, vocab, (batch, seq), generator=gen)
        ids = torch.randint(0, vocab, (batch, seq, k), generator=gen)
        sampler = torch.full((batch, seq, k), math.log(0.9 / k), dtype=torch.float32)
        adv = torch.randn((batch, seq), generator=gen, dtype=torch.float32)
        mask = torch.ones((batch, seq), dtype=torch.bool) if all_active else torch.zeros((batch, seq), dtype=torch.bool)
        if not all_active:
            mask[:, -8:] = True

        saved = _saved_fp64_vocab_bytes(
            lambda: npo_rlvr.npo_loss_from_logits(
                policy, anchor, labels, ids, sampler, adv, mask, compute_dtype=torch.float64
            )[0],
            vocab,
        )
        assert saved == 0


def test_edge_cases_vocab_one_single_active_no_grad_and_nonfinite_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. vocab == 1, N_active == 1, and no-grad inference path
    pol = torch.tensor([[0.7], [-0.3]], dtype=torch.bfloat16, requires_grad=True)
    anc = torch.tensor([[0.2], [0.5]], dtype=torch.bfloat16)
    labels = torch.tensor([0, 0])
    ids = torch.tensor([[0], [0]])
    sampler = torch.tensor([[0.0], [0.0]], dtype=torch.float64)
    adv = torch.tensor([1.5, -0.5], dtype=torch.float64)
    mask = torch.tensor([True, False])

    ref_loss, ref_metrics = _dense_reference(pol, anc, labels, ids, sampler, adv, mask, None, torch.float64)
    act_loss, act_metrics = npo_rlvr.npo_loss_from_logits(pol, anc, labels, ids, sampler, adv, mask)
    _same_bits(act_loss, ref_loss)
    assert act_metrics == ref_metrics
    ref_g, = torch.autograd.grad(ref_loss, pol)
    act_g, = torch.autograd.grad(act_loss, pol)
    _same_bits(act_g, ref_g)

    with torch.no_grad():
        ng_loss, ng_metrics = npo_rlvr.npo_loss_from_logits(pol.detach(), anc, labels, ids, sampler, adv, mask)
    _same_bits(ng_loss, ref_loss)
    assert ng_metrics == ref_metrics

    # 2. Direct _ChunkedGatheredLogSoftmax fallback on a row with non-finite entries (+inf / -inf)
    monkeypatch.setattr(npo_rlvr, "_log_softmax_chunk_rows", lambda n, v, d, dev: 1)
    logits = torch.tensor(
        [[1.0, -float("inf"), 2.0, 0.5], [-float("inf"), -float("inf"), -float("inf"), -float("inf")]],
        dtype=torch.float64,
        requires_grad=True,
    )
    s_ids = torch.tensor([0, 0])
    h_ids = torch.tensor([[0, 2], [0, 1]])
    gs = torch.tensor([0.3, 0.0], dtype=torch.float64)
    gh = torch.tensor([[0.4, -0.2], [0.0, 0.0]], dtype=torch.float64)

    lp_ref = torch.log_softmax(logits, dim=-1)
    sp_ref = lp_ref.gather(-1, s_ids.unsqueeze(-1)).squeeze(-1)
    hp_ref = lp_ref.gather(-1, h_ids)
    g_ref, = torch.autograd.grad((sp_ref, hp_ref), logits, (gs, gh))

    sp_act, hp_act = npo_rlvr._ChunkedGatheredLogSoftmax.apply(logits, None, s_ids, h_ids, torch.float64, 1)
    g_act, = torch.autograd.grad((sp_act, hp_act), logits, (gs, gh))
    _same_bits(sp_act[:1], sp_ref[:1])
    _same_bits(hp_act[:1], hp_ref[:1])
    _same_bits(g_act[:1], g_ref[:1])
    assert torch.isnan(sp_act[1]) and torch.isnan(sp_ref[1])


def test_npo_token_loss_compacted_parity_and_validation() -> None:
    gen = torch.Generator().manual_seed(77)
    batch, seq, head = 3, 12, 8
    sp = (-torch.rand((batch, seq), generator=gen, dtype=torch.float64) - 0.5).requires_grad_(True)
    sq = -torch.rand((batch, seq), generator=gen, dtype=torch.float64) - 0.5
    tp = (-torch.rand((batch, seq, head), generator=gen, dtype=torch.float64) - 2.0).requires_grad_(True)
    tq = -torch.rand((batch, seq, head), generator=gen, dtype=torch.float64) - 2.0
    sampler = torch.full((batch, seq, head), math.log(0.8 / head), dtype=torch.float64)
    adv = torch.randn((batch, seq), generator=gen, dtype=torch.float64)
    mask = torch.zeros((batch, seq), dtype=torch.bool)
    mask[:, -3:] = True
    sampler[~mask] = float("inf")

    loss, metrics = npo_rlvr.npo_token_loss(sp, sq, tp, tq, sampler, adv, mask, compute_dtype=torch.float64)
    g_sp, g_tp = torch.autograd.grad(loss, (sp, tp))
    assert metrics["valid_tokens"] == 9.0
    assert g_sp[~mask].count_nonzero() == 0
    assert g_tp[~mask].count_nonzero() == 0
    assert torch.isfinite(g_sp[mask]).all() and torch.isfinite(g_tp[mask]).all()

    with pytest.raises(ValueError, match="advantages"):
        npo_rlvr.npo_loss_from_logits(
            torch.zeros((2, 3, 5)),
            torch.zeros((2, 3, 5)),
            torch.zeros((2, 3), dtype=torch.long),
            torch.zeros((2, 3, 2), dtype=torch.long),
            torch.full((2, 3, 2), -2.0),
            torch.zeros((2, 2)),
            torch.ones((2, 3), dtype=torch.bool),
        )
    with pytest.raises(ValueError, match="loss_mask"):
        npo_rlvr.npo_loss_from_logits(
            torch.zeros((2, 3, 5)),
            torch.zeros((2, 3, 5)),
            torch.zeros((2, 3), dtype=torch.long),
            torch.zeros((2, 3, 2), dtype=torch.long),
            torch.full((2, 3, 2), -2.0),
            torch.zeros((2, 3)),
            torch.ones((2, 2), dtype=torch.bool),
        )


@pytest.mark.parametrize("logit_dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64])
def test_large_padded_grad_is_bit_exact_and_writable(logit_dtype: torch.dtype) -> None:
    gen = torch.Generator().manual_seed(314)
    batch, seq, vocab, k = 1, 64, 2048, 8
    policy = torch.randn((batch, seq, vocab), generator=gen, dtype=logit_dtype).requires_grad_(True)
    anchor = torch.randn((batch, seq, vocab), generator=gen, dtype=logit_dtype)
    labels = torch.randint(0, vocab, (batch, seq), generator=gen)
    ids = torch.randint(0, vocab, (batch, seq, k), generator=gen)
    ids[..., 0] = labels
    sampler = torch.full((batch, seq, k), math.log(0.9 / k), dtype=torch.float32)
    adv = torch.randn((batch, seq), generator=gen, dtype=torch.float32)
    mask = torch.zeros((batch, seq), dtype=torch.bool)
    mask[:, -4:] = True

    ref_loss, _ = _dense_reference(policy, anchor, labels, ids, sampler, adv, mask, None, torch.float64)
    ref_grad, = torch.autograd.grad(ref_loss, policy)
    act_loss, _ = npo_rlvr.npo_loss_from_logits(policy, anchor, labels, ids, sampler, adv, mask)
    act_grad, = torch.autograd.grad(act_loss, policy)

    _same_bits(act_loss, ref_loss)
    _same_bits(act_grad, ref_grad)
    assert act_grad[~mask].count_nonzero() == 0
    # Verify returned gradient owns independent writable storage.
    act_grad[0, 0, 0] = 1.0
    assert float(act_grad[0, 0, 0]) == 1.0

