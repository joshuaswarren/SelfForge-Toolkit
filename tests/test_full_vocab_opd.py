"""Unit, numerical-gradient, transport, and peak-memory tests for scripts/full_vocab_opd.py.

Covers Brandon Amos's "Full-vocab OPD for free!" (Dec 16, 2026):
  1. Exact mathematical equivalence (< 1e-5 max abs diff on loss AND gradients)
     against materialized [N, V] KL for reverse_kl, forward_kl, and generalized JSD
     (both O(C*V) Algorithm 1 mode and O(C*B) tile_projection mode), including
     Qwen4's full vocabulary size V = 248,320.
  2. Strict finite-difference `torch.autograd.gradcheck` in float64 across all
     divergences, softcapping, temperatures, biases, and `blockwise_per_example_logp`.
  3. Hidden-state transport: LMHeadRef SHA-256 verification, dense & mask-compacted
     packing/unpacking, pickle-free SHA-256 binary framing, chunked streaming
     reassembly, and Qwen4 V=248,320 payload compression ratios (60-121x).
  4. Quantitative peak live tensor memory proof: O(C*V) / O(C*B) flat scaling as N
     grows 4x at V = 248,320 and multi-x memory reduction vs materialized [N, V].
  5. Gen-5 pipeline integration: zero-logit-materialization DPG + Full-Vocab OPD
     fusion (`opd_delight_combined_loss`), `OPDPacketDataset`, `OPDPadCollator`,
     and CLI argument parsing.

Run: python3 -m pytest tests/test_full_vocab_opd.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from delight import DelightConfig, dg_pg_loss, per_example_logp
from full_vocab_opd import (
    LMHeadRef,
    OPDConfig,
    OPDPacketDataset,
    OPDPadCollator,
    _measure_cpu_live_peak_bytes,
    add_opd_args,
    blockwise_opd_loss,
    blockwise_opd_per_token_loss,
    blockwise_per_example_logp,
    blockwise_target_logp,
    chunk_hidden_packet,
    deserialize_hidden_packet,
    extract_lm_head,
    forward_last_hidden_state,
    load_frozen_teacher_head,
    naive_full_vocab_opd_per_token_loss,
    opd_config_from_args,
    opd_delight_combined_loss,
    pack_teacher_hidden,
    reassemble_hidden_packets,
    serialize_hidden_packet,
    transport_stats,
    unpack_teacher_hidden,
)


def _make_problem(
    n: int = 19,
    v: int = 113,
    d_s: int = 16,
    d_t: int = 24,
    *,
    dtype: torch.dtype = torch.float32,
    with_bias: bool = True,
    seed: int = 42,
):
    g = torch.Generator().manual_seed(seed)
    h_s = torch.randn((n, d_s), generator=g, dtype=dtype) * 0.4
    h_t = torch.randn((n, d_t), generator=g, dtype=dtype) * 0.4
    w_s = torch.randn((v, d_s), generator=g, dtype=dtype) * 0.3
    w_t = torch.randn((v, d_t), generator=g, dtype=dtype) * 0.3
    b_s = torch.randn((v,), generator=g, dtype=dtype) * 0.1 if with_bias else None
    b_t = torch.randn((v,), generator=g, dtype=dtype) * 0.1 if with_bias else None
    return h_s, h_t, w_s, b_s, w_t, b_t


# ---------------------------------------------------------------------------
# 1. Exact Mathematical Equivalence (Forward + Backward vs Naive [N, V])
# ---------------------------------------------------------------------------


class TestExactParity:
    @pytest.mark.parametrize("divergence", ["reverse_kl", "forward_kl", "jsd"])
    @pytest.mark.parametrize("tile_projection", [False, True])
    @pytest.mark.parametrize("with_bias", [False, True])
    def test_exact_loss_and_grads_non_divisible_shapes(
        self, divergence: str, tile_projection: bool, with_bias: bool
    ):
        """Non-divisible N=19 (C=5), V=113 (B=32), asymmetric d_S=16 != d_T=24."""
        h_s0, h_t0, w_s0, b_s0, w_t0, b_t0 = _make_problem(
            n=19, v=113, d_s=16, d_t=24, with_bias=with_bias, seed=101
        )
        cfg = OPDConfig(
            divergence=divergence,
            jsd_beta=0.35,
            token_chunk_size=5,
            vocab_tile_size=32,
            tile_projection=tile_projection,
            student_temperature=1.25,
            teacher_temperature=0.85,
            student_softcap=12.0,
            teacher_softcap=15.0,
        )

        # Reference materialized [N, V]
        h_s_ref = h_s0.clone().requires_grad_(True)
        w_s_ref = w_s0.clone().requires_grad_(True)
        b_s_ref = b_s0.clone().requires_grad_(True) if b_s0 is not None else None
        per_tok_ref = naive_full_vocab_opd_per_token_loss(
            h_s_ref, h_t0, w_s_ref, w_t0,
            student_bias=b_s_ref, teacher_bias=b_t0, config=cfg,
        )
        # Non-uniform upstream token weights verify per-token grad_K propagation.
        tok_w = torch.linspace(0.5, 1.5, h_s0.shape[0])
        loss_ref = (per_tok_ref * tok_w).mean()
        loss_ref.backward()

        # Blockwise exact
        h_s_blk = h_s0.clone().requires_grad_(True)
        w_s_blk = w_s0.clone().requires_grad_(True)
        b_s_blk = b_s0.clone().requires_grad_(True) if b_s0 is not None else None
        per_tok_blk = blockwise_opd_per_token_loss(
            h_s_blk, h_t0, w_s_blk, w_t0,
            student_bias=b_s_blk, teacher_bias=b_t0, config=cfg,
        )
        loss_blk = (per_tok_blk * tok_w).mean()
        loss_blk.backward()

        assert (per_tok_blk - per_tok_ref).abs().max().item() < 1e-5
        assert abs(loss_blk.item() - loss_ref.item()) < 1e-5
        assert (h_s_blk.grad - h_s_ref.grad).abs().max().item() < 1e-5
        assert (w_s_blk.grad - w_s_ref.grad).abs().max().item() < 1e-5
        if with_bias:
            assert (b_s_blk.grad - b_s_ref.grad).abs().max().item() < 1e-5

    def test_frozen_student_lm_head_lora_mode(self):
        """In LoRA/QLoRA mode W_S is frozen (requires_grad=False); only dH_S flows."""
        h_s0, h_t0, w_s0, _, w_t0, _ = _make_problem(n=14, v=97, d_s=12, d_t=12, with_bias=False)
        cfg = OPDConfig(divergence="reverse_kl", token_chunk_size=4, vocab_tile_size=25)

        h_ref = h_s0.clone().requires_grad_(True)
        loss_ref = naive_full_vocab_opd_per_token_loss(h_ref, h_t0, w_s0, w_t0, config=cfg).mean()
        loss_ref.backward()

        h_blk = h_s0.clone().requires_grad_(True)
        loss_blk = blockwise_opd_loss(h_blk, h_t0, w_s0, w_t0, config=cfg)
        loss_blk.backward()

        assert w_s0.grad is None
        assert abs(loss_blk.item() - loss_ref.item()) < 1e-5
        assert (h_blk.grad - h_ref.grad).abs().max().item() < 1e-5

    def test_3d_masked_skip_matches_naive_zeroed(self):
        """Prompt/padding tokens (mask=False) contribute exact zero loss and zero grad."""
        g = torch.Generator().manual_seed(7)
        bsz, seq, d_s, d_t, v = 3, 7, 10, 14, 65
        h_s0 = torch.randn((bsz, seq, d_s), generator=g) * 0.3
        h_t0 = torch.randn((bsz, seq, d_t), generator=g) * 0.3
        w_s = torch.randn((v, d_s), generator=g) * 0.2
        w_t = torch.randn((v, d_t), generator=g) * 0.2
        mask = torch.tensor(
            [
                [0, 0, 1, 1, 1, 1, 0],
                [0, 1, 1, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 1, 1],
            ],
            dtype=torch.bool,
        )
        cfg = OPDConfig(divergence="jsd", jsd_beta=0.5, token_chunk_size=3, vocab_tile_size=20)

        h_ref = h_s0.clone().requires_grad_(True)
        k_ref = naive_full_vocab_opd_per_token_loss(h_ref, h_t0, w_s, w_t, config=cfg, mask=mask)
        (k_ref.sum() / mask.float().sum()).backward()

        h_blk = h_s0.clone().requires_grad_(True)
        loss_blk = blockwise_opd_loss(h_blk, h_t0, w_s, w_t, config=cfg, mask=mask, reduction="mean")
        loss_blk.backward()

        assert abs(loss_blk.item() - (k_ref.sum() / mask.float().sum()).item()) < 1e-5
        assert (h_blk.grad - h_ref.grad).abs().max().item() < 1e-5
        # Masked-out positions must have exact zero gradients.
        assert h_blk.grad[~mask].abs().max().item() == 0.0

    def test_extreme_logits_numerical_stability(self):
        """Large +/-100 logits remain finite with < 1e-5 parity vs naive reference."""
        g = torch.Generator().manual_seed(99)
        h_s0 = torch.randn((11, 8), generator=g) * 25.0
        h_t0 = torch.randn((11, 8), generator=g) * 25.0
        w_s = torch.randn((73, 8), generator=g) * 2.0
        w_t = torch.randn((73, 8), generator=g) * 2.0

        for div in ("reverse_kl", "forward_kl", "jsd"):
            cfg = OPDConfig(divergence=div, token_chunk_size=4, vocab_tile_size=19)
            h_ref = h_s0.clone().requires_grad_(True)
            l_ref = naive_full_vocab_opd_per_token_loss(h_ref, h_t0, w_s, w_t, config=cfg).mean()
            l_ref.backward()

            h_blk = h_s0.clone().requires_grad_(True)
            l_blk = blockwise_opd_loss(h_blk, h_t0, w_s, w_t, config=cfg)
            l_blk.backward()

            assert torch.isfinite(l_blk)
            assert torch.isfinite(h_blk.grad).all()
            assert abs(l_blk.item() - l_ref.item()) < 1e-4
            assert (h_blk.grad - h_ref.grad).abs().max().item() < 1e-4

    def test_identical_student_teacher_gives_zero_divergence(self):
        h_s0, _, w_s0, b_s0, _, _ = _make_problem(n=12, v=81, d_s=16, d_t=16, with_bias=True)
        for div in ("reverse_kl", "forward_kl", "jsd"):
            cfg = OPDConfig(divergence=div, token_chunk_size=5, vocab_tile_size=23)
            h_s = h_s0.clone().requires_grad_(True)
            loss = blockwise_opd_loss(
                h_s, h_s0.detach(), w_s0, w_s0.detach(),
                student_bias=b_s0, teacher_bias=b_s0.detach(), config=cfg,
            )
            loss.backward()
            assert abs(loss.item()) < 1e-6
            assert h_s.grad.abs().max().item() < 1e-6

    def test_bfloat16_mixed_precision_parity_and_dtypes(self):
        h_s0, h_t0, w_s0, b_s0, w_t0, b_t0 = _make_problem(
            n=12, v=96, d_s=16, d_t=16, dtype=torch.bfloat16, with_bias=True
        )
        cfg = OPDConfig(divergence="reverse_kl", token_chunk_size=4, vocab_tile_size=32)

        h_ref = h_s0.clone().requires_grad_(True)
        w_ref = w_s0.clone().requires_grad_(True)
        b_ref = b_s0.clone().requires_grad_(True)
        l_ref = naive_full_vocab_opd_per_token_loss(
            h_ref, h_t0, w_ref, w_t0, student_bias=b_ref, teacher_bias=b_t0, config=cfg
        ).mean()
        l_ref.backward()

        h_blk = h_s0.clone().requires_grad_(True)
        w_blk = w_s0.clone().requires_grad_(True)
        b_blk = b_s0.clone().requires_grad_(True)
        l_blk = blockwise_opd_loss(
            h_blk, h_t0, w_blk, w_t0, student_bias=b_blk, teacher_bias=b_t0, config=cfg
        )
        l_blk.backward()

        assert h_blk.grad.dtype == torch.bfloat16
        assert w_blk.grad.dtype == torch.bfloat16
        assert b_blk.grad.dtype == torch.bfloat16
        assert abs(l_blk.item() - l_ref.item()) < 1e-4
        assert (h_blk.grad.float() - h_ref.grad.float()).abs().max().item() < 1e-2

    def test_empty_and_all_masked_batches(self):
        w_s = torch.randn(32, 8, requires_grad=True)
        w_t = torch.randn(32, 8)
        h_empty = torch.empty((0, 8), requires_grad=True)
        t_empty = torch.empty((0, 8))
        out = blockwise_opd_per_token_loss(h_empty, t_empty, w_s, w_t)
        assert out.shape == (0,)

        h_s = torch.randn((2, 4, 8), requires_grad=True)
        h_t = torch.randn((2, 4, 8))
        mask = torch.zeros((2, 4), dtype=torch.bool)
        loss = blockwise_opd_loss(h_s, h_t, w_s, w_t, mask=mask)
        loss.backward()
        assert loss.item() == 0.0
        assert h_s.grad.abs().max().item() == 0.0

    @pytest.mark.parametrize("divergence", ["reverse_kl", "forward_kl", "jsd"])
    def test_qwen4_full_vocab_248320_exact_parity(self, divergence: str):
        """Exact parity (< 1e-5) on Qwen4-35B-A3B's actual V = 248,320 vocabulary."""
        torch.set_num_threads(4)
        n, v, d = 16, 248320, 16
        h_s0, h_t0, w_s, _, w_t, _ = _make_problem(
            n=n, v=v, d_s=d, d_t=d, with_bias=False, seed=248320
        )
        cfg = OPDConfig(
            divergence=divergence,
            token_chunk_size=8,
            vocab_tile_size=32768,
            tile_projection=True,
        )

        h_ref = h_s0.clone().requires_grad_(True)
        l_ref = naive_full_vocab_opd_per_token_loss(
            h_ref, h_t0, w_s, w_t, config=cfg
        ).mean()
        l_ref.backward()

        h_blk = h_s0.clone().requires_grad_(True)
        l_blk = blockwise_opd_loss(h_blk, h_t0, w_s, w_t, config=cfg)
        l_blk.backward()

        assert abs(l_blk.item() - l_ref.item()) < 1e-5
        assert (h_blk.grad - h_ref.grad).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# 2. Strict Numerical Gradient Verification (float64 gradcheck)
# ---------------------------------------------------------------------------


class TestNumericalGradients:
    @pytest.mark.parametrize("divergence", ["reverse_kl", "forward_kl", "jsd"])
    @pytest.mark.parametrize("tile_projection", [False, True])
    def test_autograd_gradcheck_opd(self, divergence: str, tile_projection: bool):
        h_s, h_t, w_s, b_s, w_t, b_t = _make_problem(
            n=5, v=17, d_s=4, d_t=6, dtype=torch.float64, with_bias=True, seed=77
        )
        h_s.requires_grad_(True)
        w_s.requires_grad_(True)
        b_s.requires_grad_(True)

        cfg = OPDConfig(
            divergence=divergence,
            jsd_beta=0.4,
            token_chunk_size=2,
            vocab_tile_size=6,
            tile_projection=tile_projection,
            student_temperature=1.3,
            teacher_temperature=0.9,
            student_softcap=10.0,
            teacher_softcap=10.0,
        )

        def fn(hs, ws, bs):
            return blockwise_opd_per_token_loss(
                hs, h_t, ws, w_t, student_bias=bs, teacher_bias=b_t, config=cfg
            )

        assert torch.autograd.gradcheck(fn, (h_s, w_s, b_s), eps=1e-6, atol=1e-4, rtol=1e-3)

    @pytest.mark.parametrize("tile_projection", [False, True])
    def test_autograd_gradcheck_blockwise_per_example_logp(self, tile_projection: bool):
        g = torch.Generator().manual_seed(55)
        h_s = (torch.randn((2, 5, 4), generator=g, dtype=torch.float64) * 0.3).requires_grad_(True)
        w_s = (torch.randn((13, 4), generator=g, dtype=torch.float64) * 0.3).requires_grad_(True)
        b_s = (torch.randn((13,), generator=g, dtype=torch.float64) * 0.1).requires_grad_(True)
        labels = torch.tensor([[-100, 2, 7, 11, -100], [-100, -100, 0, 12, 4]])
        cfg = OPDConfig(
            token_chunk_size=2,
            vocab_tile_size=5,
            tile_projection=tile_projection,
            student_temperature=1.2,
            student_softcap=8.0,
        )

        def fn(hs, ws, bs):
            return blockwise_per_example_logp(hs, labels, ws, bs, config=cfg)

        assert torch.autograd.gradcheck(fn, (h_s, w_s, b_s), eps=1e-6, atol=1e-4, rtol=1e-3)


# ---------------------------------------------------------------------------
# 3. Hidden-State Transport (Packing, Framing, Chunking, SHA-256, Compression)
# ---------------------------------------------------------------------------


class TestHiddenStateTransport:
    def test_qwen4_transport_compression_ratio(self):
        """Qwen4 V=248,320 cuts wire payload by 121.25x (d=2048) / 60.625x (d=4096)."""
        s2048 = transport_stats(n_tokens=8192, hidden_size=2048, vocab_size=248320)
        assert s2048["dense_compression_ratio"] == pytest.approx(248320 / 2048)
        assert s2048["naive_logit_mib"] > 3800.0
        assert s2048["hidden_state_mib"] == pytest.approx(32.0)

        s4096 = transport_stats(n_tokens=8192, hidden_size=4096, vocab_size=248320)
        assert s4096["dense_compression_ratio"] == pytest.approx(248320 / 4096)

        # Mask compaction (e.g. 25% trainable completion tokens) multiplies savings ~4x.
        s_comp = transport_stats(
            n_tokens=8192, hidden_size=2048, vocab_size=248320, active_tokens=2048
        )
        assert s_comp["effective_compression_ratio"] > 480.0

    def test_pack_serialize_chunk_reassemble_dense_and_compacted(self):
        g = torch.Generator().manual_seed(123)
        w_t = torch.randn((128, 32), generator=g)
        b_t = torch.randn((128,), generator=g)
        ref = LMHeadRef.from_weights(w_t, b_t, head_id="qwen4-teacher", softcap=30.0, temperature=1.0)

        h_t = torch.randn((2, 9, 32), generator=g, dtype=torch.bfloat16)
        mask = torch.tensor(
            [
                [0, 0, 0, 1, 1, 1, 1, 0, 0],
                [0, 0, 1, 1, 1, 0, 0, 0, 0],
            ],
            dtype=torch.bool,
        )

        # Dense round-trip
        pkt_dense = pack_teacher_hidden(h_t, ref, dtype=torch.bfloat16, seq_ids=("r0", "r1"))
        raw = serialize_hidden_packet(pkt_dense)
        pkt_back = deserialize_hidden_packet(raw)
        h_back, idx_back = unpack_teacher_hidden(pkt_back, expected_head_ref=ref)
        assert idx_back is None
        assert torch.equal(h_back, h_t)
        assert pkt_back.seq_ids == ("r0", "r1")

        # Mask-compacted + chunked out-of-order streaming reassembly
        pkt_comp = pack_teacher_hidden(h_t, ref, trainable_mask=mask, dtype=torch.bfloat16)
        assert pkt_comp.n_sent_tokens == int(mask.sum().item())
        assert pkt_comp.payload_bytes < pkt_dense.payload_bytes

        frames = chunk_hidden_packet(pkt_comp, max_chunk_bytes=128)
        assert len(frames) > 2
        pkt_reasm = reassemble_hidden_packets(list(reversed(frames)))
        h_scattered, active_idx = unpack_teacher_hidden(
            pkt_reasm, expected_head_ref=ref, scatter_dense=True
        )
        assert active_idx.numel() == int(mask.sum().item())
        assert torch.equal(h_scattered[mask], h_t[mask])
        assert h_scattered[~mask].abs().max().item() == 0.0

        # OPD loss computed with transported compacted hidden states matches uncompacted exactly.
        h_s = torch.randn((2, 9, 32), generator=g, dtype=torch.bfloat16)
        w_s = torch.randn((128, 32), generator=g, dtype=torch.bfloat16)
        loss_direct = blockwise_opd_loss(h_s, h_t, w_s, w_t.bfloat16(), mask=mask)
        loss_transported = blockwise_opd_loss(h_s, h_scattered, w_s, w_t.bfloat16(), mask=mask)
        assert abs(loss_direct.item() - loss_transported.item()) == 0.0

    def test_fail_closed_integrity_and_head_mismatch(self):
        w_t = torch.randn((64, 16))
        ref1 = LMHeadRef.from_weights(w_t, head_id="v1")
        w_t2 = w_t.clone()
        w_t2[0, 0] += 1e-3
        ref2 = LMHeadRef.from_weights(w_t2, head_id="v1")

        pkt = pack_teacher_hidden(torch.randn((4, 16)), ref1, dtype=torch.float32)
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            unpack_teacher_hidden(pkt, expected_head_ref=ref2)

        raw = bytearray(serialize_hidden_packet(pkt))
        raw[-1] ^= 0xFF
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            deserialize_hidden_packet(bytes(raw))

        frames = chunk_hidden_packet(pkt, max_chunk_bytes=100)
        with pytest.raises(ValueError, match="Expected"):
            reassemble_hidden_packets(frames[:-1])

        bad_frames = [dict(f) for f in frames]
        bad_data = bytearray(bad_frames[0]["data"])
        bad_data[0] ^= 0x01
        bad_frames[0]["data"] = bytes(bad_data)
        with pytest.raises(ValueError, match="Corrupted chunk"):
            reassemble_hidden_packets(bad_frames)

    def test_load_frozen_teacher_head_pt(self, tmp_path: Path):
        w = torch.randn((64, 16))
        b = torch.randn((64,))
        p = tmp_path / "teacher_head.pt"
        torch.save({"lm_head.weight": w, "lm_head.bias": b}, p)
        w2, b2, ref = load_frozen_teacher_head(p)
        assert torch.equal(w2, w)
        assert torch.equal(b2, b)
        assert ref.vocab_size == 64 and ref.hidden_size == 16 and ref.has_bias


# ---------------------------------------------------------------------------
# 4. Measured Peak Memory Reduction & O(C*V) / O(C*B) Flat Scaling at V=248,320
# ---------------------------------------------------------------------------


class TestPeakMemoryScaling:
    def test_qwen4_vocab_peak_memory_reduction_and_flat_n_scaling(self):
        """Proves O(C*V) & O(C*B) flat memory vs O(N*V) materialization at V = 248,320."""
        torch.set_num_threads(4)
        v, d = 248320, 16
        c, b = 8, 16384
        g = torch.Generator().manual_seed(2026)
        w_s = torch.randn((v, d), generator=g) * 0.1
        w_t = torch.randn((v, d), generator=g) * 0.1

        def measure_peak(n: int, mode: str) -> int:
            h_s = (torch.randn((n, d), generator=g) * 0.2).requires_grad_(True)
            h_t = torch.randn((n, d), generator=g) * 0.2
            if mode == "naive":
                def step():
                    loss = naive_full_vocab_opd_per_token_loss(h_s, h_t, w_s, w_t).mean()
                    loss.backward()
            else:
                cfg = OPDConfig(
                    token_chunk_size=c,
                    vocab_tile_size=b,
                    tile_projection=(mode == "ocb"),
                )
                def step():
                    loss = blockwise_opd_loss(h_s, h_t, w_s, w_t, config=cfg)
                    loss.backward()
            _, peak, _ = _measure_cpu_live_peak_bytes(
                step, exclude_tensors=(h_s, h_t, w_s, w_t)
            )
            return peak

        # Compare at N = 64, V = 248,320: naive materializes multiple [64, 248320] fp32 tensors.
        peak_naive_64 = measure_peak(64, "naive")
        peak_ocv_32 = measure_peak(32, "ocv")
        peak_ocv_128 = measure_peak(128, "ocv")
        peak_ocb_64 = measure_peak(64, "ocb")
        peak_ocb_256 = measure_peak(256, "ocb")

        # Naive at N=64 allocates >300 MiB of [64, 248320] buffers; O(C*V) uses ~25 MiB; O(C*B) < 10 MiB.
        assert peak_naive_64 / peak_ocv_128 > 5.0
        assert peak_naive_64 / peak_ocb_64 > 25.0

        # Scaling N by 4x (32 -> 128 for O(C*V), 64 -> 256 for O(C*B)) keeps peak memory FLAT!
        assert peak_ocv_128 / peak_ocv_32 < 1.15
        assert peak_ocb_256 / peak_ocb_64 < 1.15


# ---------------------------------------------------------------------------
# 5. Gen-5 Pipeline Integration: DPG + Full-Vocab OPD Fusion (Zero [B,T,V] Logits)
# ---------------------------------------------------------------------------


class _TinyBackbone(nn.Module):
    def __init__(self, vocab: int, d_model: int):
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        return torch.tanh(self.proj(self.emb(input_ids)))


class _GuardedCausalLM(nn.Module):
    """Test model whose full-sequence lm_head forward raises if ever materialized!"""

    def __init__(self, vocab: int, d_model: int):
        super().__init__()
        self.model = _TinyBackbone(vocab, d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, *args, **kwargs):
        raise AssertionError("Full [B, T, V] model.forward() must never be materialized in OPD!")


class TestGen5DPGFusion:
    @pytest.mark.parametrize("case", ["product-rounding", "bias-rounding"])
    @pytest.mark.parametrize("softcap", [None, 2.0])
    def test_bfloat16_target_logp_uses_its_normalizer_tile(self, case, softcap, monkeypatch):
        import full_vocab_opd as opd

        if case == "product-rounding":
            # The linear projection computes 129*129 - 16640 = 1. A BF16
            # elementwise product rounds 16641 to 16640 before the sum.
            h = [129, 1]
            row = [129, -16640]
            bias = None
        else:
            # The biased projection rounds 1 + 2^-8 to 1 in BF16. Adding
            # the target bias after casting to FP32 would skip that rounding.
            h = [1, 1]
            row = [1, 0]
            bias = torch.tensor([2**-8, 0, 2**-8, 0, 2**-8], dtype=torch.bfloat16)
        hidden = torch.tensor([[h] * 5], dtype=torch.bfloat16)
        weight = torch.tensor([row, [0, 0], row, [0, 0], row], dtype=torch.bfloat16)
        labels = torch.tensor([[-100, 0, -100, 2, 4]])
        config = OPDConfig(token_chunk_size=2, vocab_tile_size=2, tile_projection=True,
                           student_temperature=1.3, student_softcap=softcap)

        raw = nn.functional.linear(hidden[:, :-1], weight, bias).float()
        if softcap is not None:
            raw = softcap * torch.tanh(raw / softcap)
        dense = torch.log_softmax(raw / config.student_temperature, dim=-1)
        want = dense.gather(-1, labels[:, 1:].clamp_min(0).unsqueeze(-1)).squeeze(-1)
        want = want.masked_fill(labels[:, 1:] == -100, 0.0)

        projected_widths = []
        project = opd._project_chunk

        def track_projection(h_chunk, w_chunk, b_chunk):
            projected_widths.append(w_chunk.shape[0])
            return project(h_chunk, w_chunk, b_chunk)

        monkeypatch.setattr(opd, "_project_chunk", track_projection)
        got = blockwise_target_logp(hidden, labels, weight, bias, config=config)
        torch.testing.assert_close(got, want, atol=1e-6, rtol=1e-6)
        assert projected_widths == [2, 2, 1] * 2  # one sweep per active chunk, no full-vocabulary tensor

    @pytest.mark.parametrize("label", [-1, 5])
    def test_tiled_target_logp_refuses_out_of_vocab_labels(self, label):
        config = OPDConfig(vocab_tile_size=2, tile_projection=True)
        with pytest.raises(ValueError, match="active labels.*student vocabulary"):
            blockwise_target_logp(
                torch.ones((1, 2, 2)), torch.tensor([[-100, label]]),
                torch.ones((5, 2)), config=config,
            )

    def test_blockwise_per_example_logp_matches_delight_exact(self):
        g = torch.Generator().manual_seed(314)
        bsz, seq, d, v = 3, 8, 12, 71
        h_s0 = torch.randn((bsz, seq, d), generator=g) * 0.4
        w_s0 = torch.randn((v, d), generator=g) * 0.3
        b_s0 = torch.randn((v,), generator=g) * 0.1
        labels = torch.randint(0, v, (bsz, seq), generator=g)
        labels[:, :2] = -100
        labels[1, -2:] = -100

        # Reference delight.per_example_logp(logits, labels)
        h_ref = h_s0.clone().requires_grad_(True)
        w_ref = w_s0.clone().requires_grad_(True)
        b_ref = b_s0.clone().requires_grad_(True)
        logits = nn.functional.linear(h_ref, w_ref, b_ref)
        lp_ref = per_example_logp(logits, labels)
        lp_ref.sum().backward()

        # Blockwise zero-[B,T,V] version
        cfg = OPDConfig(token_chunk_size=5, vocab_tile_size=19, tile_projection=True)
        h_blk = h_s0.clone().requires_grad_(True)
        w_blk = w_s0.clone().requires_grad_(True)
        b_blk = b_s0.clone().requires_grad_(True)
        lp_blk = blockwise_per_example_logp(h_blk, labels, w_blk, b_blk, config=cfg)
        lp_blk.sum().backward()

        assert (lp_blk - lp_ref).abs().max().item() < 1e-5
        assert (h_blk.grad - h_ref.grad).abs().max().item() < 1e-5
        assert (w_blk.grad - w_ref.grad).abs().max().item() < 1e-5
        assert (b_blk.grad - b_ref.grad).abs().max().item() < 1e-5

    def test_opd_delight_combined_loss_matches_naive_and_trains_guarded_model(
        self, tmp_path: Path
    ):
        torch.manual_seed(2026)
        vocab, d_s, d_t = 67, 16, 20
        student = _GuardedCausalLM(vocab, d_s)
        teacher_w = torch.randn(vocab, d_t) * 0.2
        teacher_ref = LMHeadRef.from_weights(teacher_w, head_id="frozen-teacher")

        # Build two variable-length contrastive rows + serialized .sfopd teacher packets
        rows = [
            {
                "input_ids": [1, 5, 12, 23, 34, 45],
                "attention_mask": [1, 1, 1, 1, 1, 1],
                "labels": [-100, -100, 12, 23, 34, 45],
                "adv": 1.0,
            },
            {
                "input_ids": [1, 7, 18, 29],
                "attention_mask": [1, 1, 1, 1],
                "labels": [-100, -100, 18, 29],
                "adv": -1.0,
            },
        ]
        pkt_paths: list[Path] = []
        for idx, row in enumerate(rows):
            h_t_row = torch.randn(len(row["input_ids"]), d_t) * 0.3
            pkt = pack_teacher_hidden(h_t_row, teacher_ref, dtype=torch.float32)
            p = tmp_path / f"row_{idx}.sfopd"
            p.write_bytes(serialize_hidden_packet(pkt))
            pkt_paths.append(p)

        ds = OPDPacketDataset(rows, pkt_paths, expected_head_ref=teacher_ref)
        collator = OPDPadCollator(pad_id=0)
        batch = collator([ds[0], ds[1]])

        opd_cfg = OPDConfig(
            divergence="reverse_kl",
            token_chunk_size=3,
            vocab_tile_size=17,
            opd_weight=0.5,
        )
        dg_cfg = DelightConfig(eta=1.0)

        # Verify exact match vs naive materialized DPG + Full-Vocab OPD on step 0
        h_s = forward_last_hidden_state(
            student,
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            use_cache=False,
        )
        w_s, b_s = extract_lm_head(student)
        loss_blk, metrics = opd_delight_combined_loss(
            h_s,
            batch["teacher_hidden"],
            w_s,
            teacher_w,
            labels=batch["labels"],
            advantages=batch["adv"],
            student_bias=b_s,
            opd_config=opd_cfg,
            delight_config=dg_cfg,
            dpg_weight=1.0,
        )
        g_blk = torch.autograd.grad(loss_blk, h_s, retain_graph=True)[0]

        h_s_det = h_s.detach().clone().requires_grad_(True)
        logits_naive = h_s_det @ w_s.detach().T
        dpg_naive = dg_pg_loss(per_example_logp(logits_naive, batch["labels"]), batch["adv"], dg_cfg)
        mask_shift = batch["labels"][:, 1:] != -100
        opd_naive = (
            naive_full_vocab_opd_per_token_loss(
                h_s_det[:, :-1, :],
                batch["teacher_hidden"][:, :-1, :],
                w_s.detach(),
                teacher_w,
                config=opd_cfg,
                mask=mask_shift,
            ).sum()
            / mask_shift.float().sum()
        )
        loss_naive = dpg_naive + opd_cfg.opd_weight * opd_naive
        g_naive = torch.autograd.grad(loss_naive, h_s_det)[0]

        assert abs(loss_blk.item() - loss_naive.item()) < 1e-5
        assert (g_blk - g_naive).abs().max().item() < 1e-5
        assert metrics["active_tokens"] == int(mask_shift.sum().item())
        assert "delight" in metrics and metrics["delight"]["n"] == 2

        # Run 3 optimizer steps on the guarded model (proving full [B,T,V] forward is never called!)
        opt = torch.optim.AdamW(student.parameters(), lr=5e-2)
        losses = []
        for _ in range(4):
            opt.zero_grad()
            h_step = forward_last_hidden_state(
                student,
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                use_cache=False,
            )
            w_step, b_step = extract_lm_head(student)
            loss_step, _ = opd_delight_combined_loss(
                h_step,
                batch["teacher_hidden"],
                w_step,
                teacher_w,
                labels=batch["labels"],
                advantages=batch["adv"],
                student_bias=b_step,
                opd_config=opd_cfg,
                delight_config=dg_cfg,
                dpg_weight=1.0,
            )
            loss_step.backward()
            opt.step()
            losses.append(float(loss_step.item()))

        assert losses[-1] < losses[0]

    def test_cli_args_roundtrip(self):
        ap = argparse.ArgumentParser()
        add_opd_args(ap)
        args = ap.parse_args(
            [
                "--opd",
                "--opd-divergence", "jsd",
                "--opd-jsd-beta", "0.25",
                "--opd-weight", "0.75",
                "--opd-token-chunk", "64",
                "--opd-vocab-tile", "16384",
                "--opd-tile-projection",
                "--opd-temperature", "1.5",
                "--opd-softcap", "30.0",
            ]
        )
        cfg = opd_config_from_args(args)
        assert cfg.divergence == "jsd"
        assert cfg.jsd_beta == 0.25
        assert cfg.opd_weight == 0.75
        assert cfg.token_chunk_size == 64
        assert cfg.vocab_tile_size == 16384
        assert cfg.tile_projection is True
        assert cfg.student_temperature == 1.5 and cfg.teacher_temperature == 1.5
        assert cfg.student_softcap == 30.0 and cfg.teacher_softcap == 30.0


def test_config_refuses_nonfinite_temperatures():
    with pytest.raises(ValueError, match="student_temperature"):
        OPDConfig(student_temperature=float("nan")).validate()
    with pytest.raises(ValueError, match="student_temperature"):
        OPDConfig(student_temperature=float("inf")).validate()
    with pytest.raises(ValueError, match="teacher_temperature"):
        OPDConfig(teacher_temperature=float("nan")).validate()


def test_config_refuses_nonfinite_softcaps():
    with pytest.raises(ValueError, match="student_softcap"):
        OPDConfig(student_softcap=float("nan")).validate()
    with pytest.raises(ValueError, match="teacher_softcap"):
        OPDConfig(teacher_softcap=float("inf")).validate()
    assert OPDConfig(student_softcap=None).validate() is None


def test_head_ref_from_dict_refuses_bad_scaling():
    good = {"vocab_size": 8, "hidden_size": 4, "has_bias": False,
            "head_sha256": "ab" * 32}
    with pytest.raises(ValueError, match="temperature"):
        LMHeadRef.from_dict({**good, "temperature": 0.0})
    with pytest.raises(ValueError, match="temperature"):
        LMHeadRef.from_dict({**good, "temperature": float("nan")})
    with pytest.raises(ValueError, match="softcap"):
        LMHeadRef.from_dict({**good, "softcap": -2.0})
    ref = LMHeadRef.from_dict({**good, "temperature": 0.7, "softcap": 2.0})
    assert ref.temperature == 0.7 and ref.softcap == 2.0
    assert LMHeadRef.from_dict(good).softcap is None


@pytest.mark.parametrize("divergence", ["reverse_kl", "forward_kl", "jsd"])
@pytest.mark.parametrize("tile_projection", [False, True])
@pytest.mark.parametrize("with_bias", [False, True])
def test_shared_lm_head_fused_projection_exact_parity(
    divergence: str, tile_projection: bool, with_bias: bool
):
    """Shared frozen LM head (student_weight is teacher_weight) matches naive exactly."""
    h_s0, h_t0, w0, b0, _, _ = _make_problem(
        n=17, v=127, d_s=16, d_t=16, with_bias=with_bias, seed=31415
    )
    cfg = OPDConfig(
        divergence=divergence,
        jsd_beta=0.3,
        token_chunk_size=5,
        vocab_tile_size=29,
        tile_projection=tile_projection,
        student_temperature=1.15,
        teacher_temperature=0.9,
        student_softcap=18.0,
        teacher_softcap=20.0,
    )
    tok_w = torch.linspace(0.4, 1.6, h_s0.shape[0])

    h_ref = h_s0.clone().requires_grad_(True)
    w_ref = w0.clone().requires_grad_(True)
    b_ref = b0.clone().requires_grad_(True) if b0 is not None else None
    per_ref = naive_full_vocab_opd_per_token_loss(
        h_ref, h_t0, w_ref, w_ref.detach(),
        student_bias=b_ref, teacher_bias=b_ref.detach() if b_ref is not None else None,
        config=cfg,
    )
    (per_ref * tok_w).mean().backward()

    h_blk = h_s0.clone().requires_grad_(True)
    w_blk = w0.clone().requires_grad_(True)
    b_blk = b0.clone().requires_grad_(True) if b0 is not None else None
    per_blk = blockwise_opd_per_token_loss(
        h_blk, h_t0, w_blk, w_blk.detach(),
        student_bias=b_blk, teacher_bias=b_blk.detach() if b_blk is not None else None,
        config=cfg,
    )
    (per_blk * tok_w).mean().backward()

    assert (per_blk - per_ref).abs().max().item() < 1e-5
    assert (h_blk.grad - h_ref.grad).abs().max().item() < 1e-5
    assert (w_blk.grad - w_ref.grad).abs().max().item() < 1e-5
    if with_bias:
        assert (b_blk.grad - b_ref.grad).abs().max().item() < 1e-5


@pytest.mark.parametrize("divergence", ["reverse_kl", "forward_kl"])
@pytest.mark.parametrize("tile_projection", [False, True])
def test_single_pass_online_kl_shift_invariance_across_opposing_tile_maxima(
    divergence: str, tile_projection: bool
):
    """Opposing +/-200 maxima across tiles remain finite and match naive float64 exactly."""
    w_s = torch.eye(16, dtype=torch.float64)
    w_t = torch.eye(16, dtype=torch.float64)
    h_s0 = torch.zeros((4, 16), dtype=torch.float64)
    h_t0 = torch.zeros((4, 16), dtype=torch.float64)
    # Row 0: student peaks in tile 0 (+200), teacher peaks in tile 3 (+200)
    h_s0[0, 1] = 200.0
    h_s0[0, 14] = -200.0
    h_t0[0, 1] = -200.0
    h_t0[0, 14] = 200.0
    # Row 1: reverse ordering across tiles
    h_s0[1, 1] = -200.0
    h_s0[1, 14] = 200.0
    h_t0[1, 1] = 200.0
    h_t0[1, 14] = -200.0
    # Row 2: large uniform offset (+1e5 on student, -1e5 on teacher)
    h_s0[2] = 1e5 + torch.linspace(-2.0, 2.0, 16, dtype=torch.float64)
    h_t0[2] = -1e5 + torch.linspace(2.0, -2.0, 16, dtype=torch.float64)
    # Row 3: identical distributions
    h_s0[3] = torch.linspace(-3.0, 3.0, 16, dtype=torch.float64)
    h_t0[3] = h_s0[3].clone()

    cfg = OPDConfig(
        divergence=divergence,
        token_chunk_size=2,
        vocab_tile_size=4,
        tile_projection=tile_projection,
    )
    h_ref = h_s0.clone().requires_grad_(True)
    k_ref = naive_full_vocab_opd_per_token_loss(h_ref, h_t0, w_s, w_t, config=cfg)
    k_ref.mean().backward()

    h_blk = h_s0.clone().requires_grad_(True)
    k_blk = blockwise_opd_per_token_loss(h_blk, h_t0, w_s, w_t, config=cfg)
    k_blk.mean().backward()

    assert torch.isfinite(k_blk).all()
    assert torch.isfinite(h_blk.grad).all()
    assert (k_blk - k_ref).abs().max().item() < 1e-10
    assert (h_blk.grad - h_ref.grad).abs().max().item() < 1e-10
    assert abs(k_blk[3].item()) < 1e-12

