#!/usr/bin/env python3
"""OptBench-Apple: Apple Silicon kernel-optimization benchmark (#15987).

Sibling of OptBench-v5 (``scripts/optbench_v5.py``) scoped to the workloads
that actually bottleneck on Apple Silicon unified-memory machines (M1 through
M5, MLX / mlx-serve / omarchy-mlx stacks):

  1. ``decode_bandwidth``       (5 families): unified-memory decode is purely
     DRAM-bound — packed INT4/NVFP4 GEMV, quantized-KV decode attention,
     fused QK RoPE, residual+RMSNorm.
  2. ``gdn_linear_recurrence``  (5 families): Gated DeltaNet / linear-attention
     / RWKV / SSD scans — the hybrid backbone family Qwen3.5/Next runs on
     Apple Silicon via MLX.
  3. ``attention_mps_fused``    (5 families): causal attention topologies where
     MPS has no FlashAttention path — online-softmax tiling, GQA, MLA
     compressed KV, sliding-window + sinks, speculative tree attention.
  4. ``moe_routed_decode``      (5 families): MoE router top-k, token/expert
     permutation, grouped routed GEMM, deterministic scatter+combine,
     shared+routed combine — the Qwen MoE decode path.
  5. ``quant_kv_layout``        (5 families): KV-cache INT8 append, NVFP4 /
     MXFP4 dequant GEMM, INT4 group-128 GEMM, FP8 E4M3 linear — the low-bit
     layouts MLX serves.
  6. ``multi_pass_fused_mlx``   (6 families): multi-op fusion wins on unified
     memory — RMSNorm+Linear, SwiGLU proj, LayerNorm+GELU, chunked cross
     entropy, per-layer-embedding gather (Qwen3-Next PLE), QK-norm+RoPE.

Task contract is identical to OptBench-v5: each task ships ``ref_impl``
(executable naive reference), ``bench_impl`` (deliberately slow baseline) and
a strict-tolerance parity + ``min_speedup``x ABBA timing gate. Timing targets
``device="mps"`` (Metal) on Apple Silicon hosts; parity always runs on CPU so
the suite is verifiable anywhere torch runs.

Contamination-proof split architecture mirrors v5:
  - ``public_benchmark`` rows are ``oa-pub-NNN`` and pinned by
    ``PUBLIC_MANIFEST_SHA256``. Safe to publish.
  - ``private_confirm_manifest`` loads only from an external file via
    ``load_private_confirm_manifest`` with ``oa-cfm-`` IDs, zero overlap with
    the public split, and hard-blocks ``export_public_jsonl``.

Usage:
    python3 scripts/optbench_apple.py --verify-manifest
    python3 scripts/optbench_apple.py --list --tier moe_routed_decode
    python3 scripts/optbench_apple.py --smoke-parity
    python3 scripts/optbench_apple.py --export-public /tmp/optbench_apple.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optbench_v5 as v5  # noqa: E402  (proven ref/bench impl strings + input generator)
import token_accounting as ta  # noqa: E402

OPTBENCH_APPLE_VERSION = "OptBench-Apple-1.0"
MIN_SPEEDUP_APPLE = 1.5
DEFAULT_VRAM_MULT_APPLE = 16.0

PUBLIC_SPLIT = "public_benchmark"
PRIVATE_CONFIRM_SPLIT = "private_confirm"
PRIVATE_ID_PREFIX = "oa-cfm-"
PUBLIC_ID_PREFIX = "oa-pub-"

TIERS: tuple[str, ...] = (
    "decode_bandwidth",
    "gdn_linear_recurrence",
    "attention_mps_fused",
    "moe_routed_decode",
    "quant_kv_layout",
    "multi_pass_fused_mlx",
)

# Regime vocabulary for Apple Silicon decode/prefill mixes. Families pick the
# three that match their shape variants.
APPLE_REGIMES: tuple[str, ...] = (
    "decode_rows1",
    "decode_rows8",
    "prefill_chunk",
    "long_context",
    "spec_decode",
    "unaligned_odd",
)

_INHERIT = object()


def _derive(
    src_key: str,
    *,
    tier: str,
    spec: str,
    shapes: tuple[tuple[list[int], ...], ...],
    regimes: tuple[str, str, str],
    smoke_shapes: Any = _INHERIT,
    tolerance: Any = _INHERIT,
    input_meta: Any = _INHERIT,
) -> dict[str, Any]:
    """Build an Apple family spec reusing a proven OptBench-v5 implementation.

    The math contract (inputs, dtypes, ref_impl, bench_impl, input_meta
    kinds) is inherited verbatim from ``optbench_v5.FAMILY_SPECS[src_key]``;
    only the Apple-Silicon regime shapes, regime labels, spec text and
    optional tolerance/meta overrides differ.
    """
    src = v5.FAMILY_SPECS[src_key]
    return {
        "tier": tier,
        "inputs": src["inputs"],
        "dtypes": src["dtypes"],
        "shapes": shapes,
        "smoke_shapes": src["smoke_shapes"] if smoke_shapes is _INHERIT else smoke_shapes,
        "tolerance": src["tolerance"] if tolerance is _INHERIT else tolerance,
        "spec": spec,
        "ref_impl": src["ref_impl"],
        "bench_impl": src["bench_impl"],
        "input_meta": src.get("input_meta") if input_meta is _INHERIT else input_meta,
        "regimes": regimes,
        "src_family": src_key,
    }


# ---------------------------------------------------------------------------
# Family definitions: 6 Apple-Silicon tiers x 5-6 families.
# Shape variants are tuned to unified-memory decode/prefill regimes: small
# row counts, long KV/context, MLX-real hidden sizes, and unaligned odd dims.
# ---------------------------------------------------------------------------

FAMILY_SPECS: dict[str, dict[str, Any]] = {
    # ======================= TIER 1: decode_bandwidth =======================
    "apple_int4_g128_gemv_decode": _derive(
        "int4_g128_pack_dequant_gemv",
        tier="decode_bandwidth",
        spec=(
            "Packed asymmetric INT4 group-128 (MLX/AWQ-style, 2 nibbles per "
            "uint8) fused unpack + dequant ((q - zeros) * scales) + GEMV for "
            "single-token decode on unified memory: the weight stream must be "
            "read from DRAM exactly once."
        ),
        shapes=(
            ([4096, 2048], [4096, 32], [4096, 32], [4096]),
            ([2048, 4096], [2048, 64], [2048, 64], [8192]),
            ([3075, 1280], [3075, 20], [3075, 20], [2560]),
        ),
        regimes=("decode_rows1", "decode_rows1_wideK", "unaligned_odd"),
    ),
    "apple_nvfp4_gemv_decode": _derive(
        "nvfp4_block16_dequant_gemv",
        tier="decode_bandwidth",
        spec=(
            "NVFP4 (E2M1 packed nibbles, block-16 scale + FP32 tensor scale) "
            "fused dequant + GEMV for Apple Silicon decode: unpack via E2M1 "
            "LUT, apply block/tensor scales, dot with the activation vector "
            "without materializing the full weight matrix."
        ),
        shapes=(
            ([4096, 2048], [4096, 256], [1], [4096]),
            ([2048, 4096], [2048, 512], [1], [8192]),
            ([3075, 1032], [3075, 129], [1], [2064]),
        ),
        regimes=("decode_rows1", "decode_rows1_wideK", "unaligned_odd"),
    ),
    "apple_kv_fp8_attn_decode": _derive(
        "kv_cache_fp8_dequant_attn",
        tier="decode_bandwidth",
        spec=(
            "Fused quantized-KV decode attention for long-context Apple "
            "Silicon serving: dequantize scaled KV cache "
            "(k = k_q * k_scale, v = v_q * v_scale) on the fly inside "
            "attention; unified memory makes the KV stream the whole cost."
        ),
        shapes=(
            ([1, 8, 1, 128], [1, 8, 8192, 128], [1, 8, 8192, 1],
             [1, 8, 8192, 128], [1, 8, 8192, 1]),
            ([2, 4, 4, 64], [2, 4, 16384, 64], [2, 4, 16384, 1],
             [2, 4, 16384, 64], [2, 4, 16384, 1]),
            ([1, 4, 1, 64], [1, 4, 32768, 64], [1, 4, 32768, 1],
             [1, 4, 32768, 64], [1, 4, 32768, 1]),
        ),
        regimes=("decode_long_kv", "decode_batch_long_kv", "long_context_32k"),
    ),
    "apple_rope_qk_decode": _derive(
        "fused_rope_qk",
        tier="decode_bandwidth",
        spec=(
            "Fuse RoPE application across Q and K with shared cos/sin tables "
            "for decode/prefill on Apple Silicon; return concatenated Q+K "
            "along the head dim. Rotary tables are shared across heads so "
            "one fused pass beats per-head loops."
        ),
        shapes=(
            ([1, 32, 1, 128], [1, 8, 1, 128], [1, 64], [1, 64]),
            ([4, 32, 512, 128], [4, 8, 512, 128], [512, 64], [512, 64]),
            ([3, 20, 1027, 66], [3, 5, 1027, 66], [1027, 33], [1027, 33]),
        ),
        regimes=("decode_rows1", "prefill_chunk", "unaligned_odd"),
    ),
    "apple_residual_rmsnorm_decode": _derive(
        "fused_residual_rmsnorm",
        tier="decode_bandwidth",
        spec=(
            "Fuse residual add and RMSNorm in one pass for Apple Silicon "
            "decode rows: y = x + residual; "
            "out = y / sqrt(mean(y^2, -1) + 1e-6) * w. On unified memory "
            "every extra pass over the activation is pure DRAM traffic."
        ),
        shapes=(
            ([1, 4096], [1, 4096], [4096]),
            ([8, 6144], [8, 6144], [6144]),
            ([7, 3075], [7, 3075], [3075]),
        ),
        regimes=("decode_rows1", "decode_rows8", "unaligned_odd"),
    ),

    # ================== TIER 2: gdn_linear_recurrence ======================
    "apple_gdn_recurrent_decode": _derive(
        "gdn_recurrent_step",
        tier="gdn_linear_recurrence",
        spec=(
            "Gated DeltaNet (GDN) single-token decode recurrence for hybrid "
            "linear-attention models on Apple Silicon: L2-normalize k/q, "
            "decay state S = sigmoid(alpha) * S, delta update "
            "S += sigmoid(beta) * (v - S@k) outer k, output S @ q."
        ),
        shapes=(
            ([1, 16, 64, 64], [1, 16, 64], [1, 16, 64], [1, 16, 64],
             [1, 16, 1], [1, 16, 1]),
            ([8, 32, 128, 128], [8, 32, 128], [8, 32, 128], [8, 32, 128],
             [8, 32, 1], [8, 32, 1]),
            ([3, 20, 65, 65], [3, 20, 65], [3, 20, 65], [3, 20, 65],
             [3, 20, 1], [3, 20, 1]),
        ),
        regimes=("decode_rows1", "decode_rows8", "unaligned_odd"),
    ),
    "apple_gdn_chunk_scan": _derive(
        "gdn_chunk_scan",
        tier="gdn_linear_recurrence",
        spec=(
            "Gated DeltaNet causal sequence scan over a prefill chunk on "
            "Apple Silicon: per step S_t = sigmoid(alpha_t)*S_{t-1} + "
            "sigmoid(beta_t)*(v_t - S_{t-1} k_t) k_t^T, o_t = S_t q_t with "
            "L2-normalized k, q. Fused chunked scan beats per-step loops."
        ),
        shapes=(
            ([1, 8, 1024, 64], [1, 8, 1024, 64], [1, 8, 1024, 64],
             [1, 8, 1024, 1], [1, 8, 1024, 1]),
            ([2, 8, 2048, 64], [2, 8, 2048, 64], [2, 8, 2048, 64],
             [2, 8, 2048, 1], [2, 8, 2048, 1]),
            ([2, 6, 1027, 34], [2, 6, 1027, 34], [2, 6, 1027, 34],
             [2, 6, 1027, 1], [2, 6, 1027, 1]),
        ),
        regimes=("prefill_chunk", "long_context", "unaligned_odd"),
    ),
    "apple_linear_attn_decay_scan": _derive(
        "linear_attn_decay_scan",
        tier="gdn_linear_recurrence",
        spec=(
            "Exponential-decay causal linear attention (GLA/RetNet style) "
            "for Apple Silicon: gamma_t = sigmoid(log_decay_t), "
            "S_t = gamma_t * S_{t-1} + k_t outer v_t, o_t = q_t @ S_t. "
            "Chunked/dual forms avoid the full T x T score matrix."
        ),
        shapes=(
            ([1, 8, 512, 64], [1, 8, 512, 64], [1, 8, 512, 64], [1, 8, 512]),
            ([1, 16, 1024, 64], [1, 16, 1024, 64], [1, 16, 1024, 64],
             [1, 16, 1024]),
            ([2, 6, 1027, 34], [2, 6, 1027, 34], [2, 6, 1027, 34],
             [2, 6, 1027]),
        ),
        regimes=("prefill_chunk", "long_context", "unaligned_odd"),
    ),
    "apple_rwkv_wkv": _derive(
        "rwkv_wkv_recurrence",
        tier="gdn_linear_recurrence",
        spec=(
            "RWKV WKV time-mixing recurrence with max-stabilized log-domain "
            "state and receptance gate for Apple Silicon sequence models: "
            "decay w = -exp(w_raw.clamp(-4, 1)); the chunked form must "
            "match the stabilized reference exactly."
        ),
        shapes=(
            ([1, 128, 512], [1, 128, 512], [1, 128, 512], [512], [512]),
            ([2, 64, 1024], [2, 64, 1024], [2, 64, 1024], [1024], [1024]),
            ([3, 43, 517], [3, 43, 517], [3, 43, 517], [517], [517]),
        ),
        regimes=("prefill_chunk", "decode_rows8", "unaligned_odd"),
    ),
    "apple_ssd_state_scan": _derive(
        "ssd_state_space_scan",
        tier="gdn_linear_recurrence",
        spec=(
            "Mamba-2 Structured State Space Duality (SSD) causal scan for "
            "Apple Silicon: a_t = sigmoid(a_raw_t), "
            "h_t = a_t * h_{t-1} + B_t outer x_t, y_t = C_t @ h_t + "
            "D_skip * x_t."
        ),
        shapes=(
            ([1, 8, 512, 64], [1, 8, 512], [1, 512, 16], [1, 512, 16], [8]),
            ([1, 16, 1024, 64], [1, 16, 1024], [1, 1024, 32],
             [1, 1024, 32], [16]),
            ([2, 6, 1027, 33], [2, 6, 1027], [2, 1027, 17],
             [2, 1027, 17], [6]),
        ),
        regimes=("prefill_chunk", "long_context", "unaligned_odd"),
    ),

    # ==================== TIER 3: attention_mps_fused ======================
    "apple_flash_causal_long": _derive(
        "flash_causal_online_softmax",
        tier="attention_mps_fused",
        spec=(
            "FlashAttention-style causal scaled dot-product attention using "
            "tiled online softmax (running m_i, l_i rescaling) without "
            "materializing the full [T, T] attention matrix. MPS has no "
            "flash path, so tiling is the whole game on Apple Silicon."
        ),
        shapes=(
            ([1, 8, 1024, 64], [1, 8, 1024, 64], [1, 8, 1024, 64]),
            ([1, 4, 2048, 128], [1, 4, 2048, 128], [1, 4, 2048, 128]),
            ([2, 4, 1027, 66], [2, 4, 1027, 66], [2, 4, 1027, 66]),
        ),
        regimes=("prefill_chunk", "long_context", "unaligned_odd"),
    ),
    "apple_gqa_causal": _derive(
        "gqa_causal_attn",
        tier="attention_mps_fused",
        spec=(
            "Grouped-Query Causal Attention for Apple Silicon: Hq query heads "
            "share Hkv key/value heads (group size G = Hq // Hkv) without "
            "duplicating KV buffers; fused head expansion beats "
            "repeat_interleave materialization on unified memory."
        ),
        shapes=(
            ([1, 16, 512, 64], [1, 2, 512, 64], [1, 2, 512, 64]),
            ([1, 4, 2048, 128], [1, 1, 2048, 128], [1, 1, 2048, 128]),
            ([2, 8, 1027, 66], [2, 1, 1027, 66], [2, 1, 1027, 66]),
        ),
        regimes=("prefill_chunk", "long_context", "unaligned_odd"),
    ),
    "apple_mla_compressed_kv": _derive(
        "mla_compressed_kv_attn",
        tier="attention_mps_fused",
        spec=(
            "Multi-Head Latent Attention (MLA) with compressed KV cache "
            "c_kv [B, T, Dc] for Apple Silicon: absorb W_uk into queries "
            "(q_abs = q_nope @ W_uk) to score against c_kv directly, then "
            "project the weighted latent by W_uv — halves KV traffic."
        ),
        shapes=(
            ([1, 8, 512, 64], [1, 512, 128], [8, 64, 128], [8, 64, 128]),
            ([1, 16, 1024, 128], [1, 1024, 256], [16, 128, 256],
             [16, 128, 256]),
            ([2, 6, 1027, 66], [2, 1027, 99], [6, 66, 99], [6, 66, 99]),
        ),
        regimes=("prefill_chunk", "long_context", "unaligned_odd"),
    ),
    "apple_sliding_sink_attn": _derive(
        "sliding_window_sink_attn",
        tier="attention_mps_fused",
        spec=(
            "Causal sliding-window attention with pinned initial attention "
            "sinks for Apple Silicon long-context decode/prefill: token i "
            "attends to keys j <= i where (j < 4) OR (i - j < 16)."
        ),
        shapes=(
            ([1, 8, 1024, 64], [1, 8, 1024, 64], [1, 8, 1024, 64]),
            ([1, 4, 2048, 128], [1, 4, 2048, 128], [1, 4, 2048, 128]),
            ([2, 4, 1027, 66], [2, 4, 1027, 66], [2, 4, 1027, 66]),
        ),
        regimes=("long_context", "prefill_chunk", "unaligned_odd"),
    ),
    "apple_spec_tree_attn": _derive(
        "speculative_tree_attn",
        tier="attention_mps_fused",
        spec=(
            "Speculative decoding tree-structured attention for Apple "
            "Silicon MTP/speculative paths: apply boolean topology mask "
            "tree_mask[i, j] (True = visible, self-visible on diagonal) to "
            "scaled dot-product attention over a small draft tree."
        ),
        shapes=(
            ([1, 16, 8, 64], [1, 16, 8, 64], [1, 16, 8, 64], [8, 8]),
            ([4, 16, 32, 64], [4, 16, 32, 64], [4, 16, 32, 64], [32, 32]),
            ([2, 8, 64, 128], [2, 8, 64, 128], [2, 8, 64, 128], [64, 64]),
        ),
        regimes=("spec_decode", "spec_decode", "spec_decode_wide"),
    ),

    # ====================== TIER 4: moe_routed_decode =====================
    "apple_moe_router_topk": _derive(
        "moe_router_topk_renorm",
        tier="moe_routed_decode",
        spec=(
            "MoE top-8 router gating for Apple Silicon decode: softmax over "
            "E experts, select top-8 probabilities per token, renormalize "
            "top-8 weights to sum to 1 — one fused pass over the logit row."
        ),
        shapes=(
            ([1, 256],),
            ([8, 512],),
            ([64, 384],),
        ),
        regimes=("decode_rows1", "decode_rows8", "decode_tokens64"),
        smoke_shapes=([16, 32],),
    ),
    "apple_moe_permute_gather": _derive(
        "moe_token_permute_gather",
        tier="moe_routed_decode",
        spec=(
            "Deterministic MoE token-to-expert permutation & gather for "
            "Apple Silicon decode: stable-argsort flattened topk_ids [N, K] "
            "by expert id and gather the corresponding x rows — batch-"
            "invariant ordering with no atomics."
        ),
        shapes=(
            ([64, 4096], [64, 8]),
            ([128, 4096], [128, 8]),
            ([37, 2053], [37, 5]),
        ),
        regimes=("decode_tokens64", "decode_tokens128", "unaligned_odd"),
    ),
    "apple_moe_grouped_gemm": _derive(
        "moe_routed_grouped_gemm",
        tier="moe_routed_decode",
        spec=(
            "Grouped routed MoE GEMM for Apple Silicon decode: for every "
            "token n and slot k compute out[n, k] = x[n] @ expert_w["
            "topk_ids[n, k]]^T (shape [N, K, D_out]). Expert weights stay "
            "resident; gather-free grouped math wins on unified memory."
        ),
        shapes=(
            ([64, 512], [64, 8], [32, 512, 512]),
            ([128, 512], [128, 8], [32, 512, 512]),
            ([29, 515], [29, 6], [16, 517, 515]),
        ),
        regimes=("decode_tokens64", "decode_tokens128", "unaligned_odd"),
    ),
    "apple_moe_det_scatter_combine": _derive(
        "moe_det_scatter_combine",
        tier="moe_routed_decode",
        spec=(
            "Batch-invariant deterministic MoE scatter + weighted combine "
            "for Apple Silicon: scatter sorted_out [N*K, H] back to "
            "(token, slot) using permutation order, multiply by "
            "topk_weights [N, K], reduce over fixed slot axis K."
        ),
        shapes=(
            ([512, 4096], [512], [128, 4]),
            ([1024, 2048], [1024], [256, 4]),
            ([333, 2053], [333], [83, 3]),
        ),
        regimes=("decode_tokens128", "decode_tokens256", "unaligned_odd"),
    ),
    "apple_moe_shared_combine": _derive(
        "moe_shared_plus_routed_combine",
        tier="moe_routed_decode",
        spec=(
            "Fused Qwen-MoE shared-expert gate + routed-expert weighted "
            "combine for Apple Silicon: out = sum_k (topk_weights[n, k] * "
            "routed_cells[n, k]) + sigmoid(shared_gate_logit[n]) * "
            "shared_out[n]."
        ),
        shapes=(
            ([64, 8, 4096], [64, 8], [64, 4096], [64, 1]),
            ([128, 8, 2048], [128, 8], [128, 2048], [128, 1]),
            ([37, 6, 2053], [37, 6], [37, 2053], [37, 1]),
        ),
        regimes=("decode_tokens64", "decode_tokens128", "unaligned_odd"),
    ),

    # ====================== TIER 5: quant_kv_layout ========================
    "apple_kv_int8_append": _derive(
        "kv_cache_int8_quant_append",
        tier="quant_kv_layout",
        spec=(
            "Fuse symmetric per-token INT8 quantization of k_new "
            "(scale = amax(|k_new|, -1)/127) with KV cache append and "
            "return the dequantized combined cache. Long-context Apple "
            "Silicon serving lives or dies on this pass."
        ),
        shapes=(
            ([1, 8, 16384, 64], [1, 8, 16384, 1], [1, 8, 4, 64]),
            ([4, 8, 8192, 64], [4, 8, 8192, 1], [4, 8, 8, 64]),
            ([2, 6, 16381, 66], [2, 6, 16381, 1], [2, 6, 5, 66]),
        ),
        regimes=("long_context", "decode_batch", "unaligned_odd"),
    ),
    "apple_nvfp4_gemm": _derive(
        "nvfp4_block16_dequant_gemm",
        tier="quant_kv_layout",
        spec=(
            "NVFP4 block-16 fused dequantization + GEMM for Apple Silicon "
            "prefill: compute a @ dequant_nvfp4(w_packed, block_scale, "
            "tensor_scale)^T with per-block E2M1 LUT unpacking."
        ),
        shapes=(
            ([32, 2048], [4096, 1024], [4096, 128], [1]),
            ([64, 4096], [2048, 2048], [2048, 256], [1]),
            ([8, 1664], [2177, 832], [2177, 104], [1]),
        ),
        regimes=("prefill_chunk", "prefill_chunk_wide", "unaligned_odd"),
    ),
    "apple_mxfp4_gemm": _derive(
        "mxfp4_block32_dequant_gemm",
        tier="quant_kv_layout",
        spec=(
            "OCP MXFP4 (E2M1 packed nibbles + block-32 shared E8M0 "
            "power-of-two exponent 2^(e - 127)) fused dequantization + GEMM "
            "for Apple Silicon prefill and KV-adjacent projections."
        ),
        shapes=(
            ([32, 2048], [4096, 1024], [4096, 64]),
            ([64, 4096], [2048, 2048], [2048, 128]),
            ([8, 1664], [2177, 832], [2177, 52]),
        ),
        regimes=("prefill_chunk", "prefill_chunk_wide", "unaligned_odd"),
    ),
    "apple_int4_g128_gemm": {
        "tier": "quant_kv_layout",
        "inputs": ("a", "w_packed", "scales", "zeros"),
        "dtypes": ("float32", "uint8", "float32", "float32"),
        "shapes": (
            ([32, 2048], [4096, 1024], [4096, 16], [4096, 16]),
            ([64, 4096], [2048, 2048], [2048, 32], [2048, 32]),
            ([8, 1664], [2177, 832], [2177, 13], [2177, 13]),
        ),
        "smoke_shapes": ([8, 256], [32, 128], [32, 2], [32, 2]),
        "tolerance": 1e-3,
        "spec": (
            "Packed asymmetric INT4 group-128 (MLX/AWQ-style) fused "
            "unpack + dequant ((q - zeros) * scales) + GEMM "
            "out = a @ dequant(w)^T for Apple Silicon prefill projections."
        ),
        "ref_impl": (
            "def forward(a, w_packed, scales, zeros):\n"
            "    lo = (w_packed & 0x0F).to(a.dtype)\n"
            "    hi = ((w_packed >> 4) & 0x0F).to(a.dtype)\n"
            "    w = torch.stack([lo, hi], dim=-1).reshape(w_packed.shape[0], -1, 128)\n"
            "    w = ((w - zeros.unsqueeze(-1)) * scales.unsqueeze(-1)).reshape(w_packed.shape[0], -1)\n"
            "    return a @ w.transpose(-1, -2)"
        ),
        "bench_impl": (
            "def forward(a, w_packed, scales, zeros):\n"
            "    N, half_k = w_packed.shape\n"
            "    ng = scales.shape[1]\n"
            "    out = torch.zeros(a.shape[0], N, device=a.device, dtype=a.dtype)\n"
            "    for g in range(ng):\n"
            "        wp = w_packed[:, g*64:(g+1)*64]\n"
            "        lo = (wp & 0x0F).to(a.dtype)\n"
            "        hi = ((wp >> 4) & 0x0F).to(a.dtype)\n"
            "        wg = (torch.stack([lo, hi], dim=-1).reshape(N, 128) - zeros[:, g:g+1]) * scales[:, g:g+1]\n"
            "        out = out + a[:, g*128:(g+1)*128] @ wg.transpose(-1, -2)\n"
            "    return out"
        ),
        "input_meta": None,
        "regimes": ("prefill_chunk", "prefill_chunk_wide", "unaligned_odd"),
    },
    "apple_fp8_e4m3_linear": {
        "tier": "quant_kv_layout",
        "inputs": ("a", "w_q", "w_scale"),
        "dtypes": ("float32", "uint8", "float32"),
        "shapes": (
            ([16, 2048], [2048, 2048], [2048, 16]),
            ([64, 4096], [4096, 4096], [4096, 32]),
            ([8, 1664], [2177, 1664], [2177, 13]),
        ),
        "smoke_shapes": ([8, 256], [32, 256], [32, 2]),
        "tolerance": 1e-3,
        "spec": (
            "FP8 E4M3 (1s4e3m, bytes restricted to finite positive range) "
            "per-128-group scaled linear for Apple Silicon: dequantize "
            "w_q in-register and compute a @ dequant(w_q * scale)^T."
        ),
        "ref_impl": (
            "def forward(a, w_q, w_scale):\n"
            "    b = w_q.long()\n"
            "    exp = ((b >> 3) & 0xF).to(a.dtype)\n"
            "    man = (b & 0x7).to(a.dtype)\n"
            "    w = (1.0 + man / 8.0) * torch.pow(2.0, exp - 7.0)\n"
            "    g = w.shape[1] // 128\n"
            "    w = (w.reshape(w.shape[0], g, 128) * w_scale.unsqueeze(-1)).reshape(w.shape[0], -1)\n"
            "    return a @ w.transpose(-1, -2)"
        ),
        "bench_impl": (
            "def forward(a, w_q, w_scale):\n"
            "    N, K = w_q.shape\n"
            "    g = K // 128\n"
            "    out = torch.zeros(a.shape[0], N, device=a.device, dtype=a.dtype)\n"
            "    for i in range(g):\n"
            "        b = w_q[:, i*128:(i+1)*128].long()\n"
            "        exp = ((b >> 3) & 0xF).to(a.dtype)\n"
            "        man = (b & 0x7).to(a.dtype)\n"
            "        wg = ((1.0 + man / 8.0) * torch.pow(2.0, exp - 7.0)) * w_scale[:, i:i+1]\n"
            "        out = out + a[:, i*128:(i+1)*128] @ wg.transpose(-1, -2)\n"
            "    return out"
        ),
        "input_meta": {"w_q": {"kind": "u8_range", "low": 8, "high": 120}},
        "regimes": ("prefill_chunk", "prefill_chunk_wide", "unaligned_odd"),
    },

    # ==================== TIER 6: multi_pass_fused_mlx ====================
    "apple_rmsnorm_linear": _derive(
        "fused_rmsnorm_linear",
        tier="multi_pass_fused_mlx",
        spec=(
            "Fuse RMSNorm into a linear projection for Apple Silicon "
            "decode/prefill: norm_x = rmsnorm(x, w_norm); "
            "out = norm_x @ w_proj^T — one pass over the activation."
        ),
        shapes=(
            ([1, 4096], [4096], [4096, 4096]),
            ([8, 5120], [5120], [4096, 5120]),
            ([5, 2561], [2561], [1287, 2561]),
        ),
        regimes=("decode_rows1", "decode_rows8", "unaligned_odd"),
    ),
    "apple_swiglu_proj": _derive(
        "fused_swiglu_proj",
        tier="multi_pass_fused_mlx",
        spec=(
            "Fuse gate/up projections and SwiGLU activation for Apple "
            "Silicon: out = silu(x @ w_gate^T) * (x @ w_up^T). Fusing the "
            "two projections and the activation removes two full passes "
            "over the intermediate on unified memory."
        ),
        shapes=(
            ([1, 2560], [5120, 2560], [5120, 2560]),
            ([8, 4096], [8192, 4096], [8192, 4096]),
            ([5, 2571], [5143, 2571], [5143, 2571]),
        ),
        regimes=("decode_rows1", "decode_rows8", "unaligned_odd"),
    ),
    "apple_layernorm_gelu": _derive(
        "fused_layernorm_gelu_bias",
        tier="multi_pass_fused_mlx",
        spec=(
            "Fuse LayerNorm, bias add, and tanh-approximate GELU for Apple "
            "Silicon feed-forward blocks: z = layernorm(x, w, b) + bias; "
            "out = gelu_tanh(z)."
        ),
        shapes=(
            ([1, 5120], [5120], [5120], [5120]),
            ([8, 4096], [4096], [4096], [4096]),
            ([5, 2561], [2561], [2561], [2561]),
        ),
        regimes=("decode_rows1", "decode_rows8", "unaligned_odd"),
    ),
    "apple_chunked_cross_entropy": _derive(
        "fused_chunked_cross_entropy",
        tier="multi_pass_fused_mlx",
        spec=(
            "Compute exact per-token cross-entropy loss (logsumexp(logits) "
            "- logits[target]) via online chunked reduction without "
            "materializing full softmax probabilities — critical at Apple "
            "Silicon vocab sizes where logits dominate memory."
        ),
        shapes=(
            ([8, 151936], [8]),
            ([64, 32000], [64]),
            ([2, 131072], [2]),
        ),
        regimes=("vocab_full", "vocab_32k_batch", "long_context"),
    ),
    "apple_pgle_gather": {
        "tier": "multi_pass_fused_mlx",
        "inputs": ("hidden", "ple_ids", "ple_table"),
        "dtypes": ("float32", "int64", "float32"),
        "shapes": (
            ([1, 1, 256], [1, 1], [32000, 256]),
            ([4, 512, 512], [4, 512], [32000, 512]),
            ([2, 2048, 512], [2, 2048], [32000, 512]),
        ),
        "smoke_shapes": ([2, 8, 32], [2, 8], [64, 32]),
        "tolerance": 1e-4,
        "spec": (
            "Per-Layer Embedding (PLE) gather-add for Qwen3-Next-style "
            "models on Apple Silicon: out[b, t] = hidden[b, t] + "
            "ple_table[ple_ids[b, t]]. The table lookup must fuse with the "
            "residual add in one pass."
        ),
        "ref_impl": (
            "def forward(hidden, ple_ids, ple_table):\n"
            "    return hidden + ple_table[ple_ids]"
        ),
        "bench_impl": (
            "def forward(hidden, ple_ids, ple_table):\n"
            "    B, T, D = hidden.shape\n"
            "    out = torch.empty_like(hidden)\n"
            "    for b in range(B):\n"
            "        for t in range(T):\n"
            "            out[b, t] = hidden[b, t] + ple_table[int(ple_ids[b, t].item())]\n"
            "    return out"
        ),
        "input_meta": {"ple_ids": {"kind": "index_of_dim", "ref_input": 2, "dim": 0}},
        "regimes": ("decode_rows1", "prefill_chunk", "long_context"),
    },
    "apple_qk_norm_rope": {
        "tier": "multi_pass_fused_mlx",
        "inputs": ("q", "k", "w_qn", "w_kn", "cos", "sin"),
        "dtypes": ("float32", "float32", "float32", "float32",
                   "float32", "float32"),
        "shapes": (
            ([1, 32, 1, 128], [1, 8, 1, 128], [128], [128], [1, 64], [1, 64]),
            ([4, 32, 512, 128], [4, 8, 512, 128], [128], [128],
             [512, 64], [512, 64]),
            ([2, 24, 1027, 66], [2, 6, 1027, 66], [66], [66],
             [1027, 33], [1027, 33]),
        ),
        "smoke_shapes": ([2, 8, 16, 32], [2, 2, 16, 32], [32], [32],
                         [16, 16], [16, 16]),
        "tolerance": 1e-4,
        "spec": (
            "Fused QK-RMSNorm + RoPE for Qwen3.5/Next-style attention on "
            "Apple Silicon: apply per-head-dim RMSNorm with separate q/k "
            "weights, then rotary position embedding with shared cos/sin, "
            "returning concatenated Q+K along the head dim "
            "[B, Hq+Hk, T, D]."
        ),
        "ref_impl": (
            "def forward(q, k, w_qn, w_kn, cos, sin):\n"
            "    def norm_rope(x, w):\n"
            "        xn = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w\n"
            "        h = xn.shape[-1] // 2\n"
            "        c = cos.unsqueeze(0).unsqueeze(0)\n"
            "        s = sin.unsqueeze(0).unsqueeze(0)\n"
            "        return torch.cat([xn[..., :h] * c - xn[..., h:] * s,\n"
            "                          xn[..., :h] * s + xn[..., h:] * c], dim=-1)\n"
            "    return torch.cat([norm_rope(q, w_qn), norm_rope(k, w_kn)], dim=1)"
        ),
        "bench_impl": (
            "def forward(q, k, w_qn, w_kn, cos, sin):\n"
            "    def norm_rope(x, w):\n"
            "        B, H, T, D = x.shape\n"
            "        h = D // 2\n"
            "        xn = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w\n"
            "        out = torch.empty_like(x)\n"
            "        for t in range(T):\n"
            "            c = cos[t].view(1, 1, h)\n"
            "            s = sin[t].view(1, 1, h)\n"
            "            out[:, :, t, :h] = xn[:, :, t, :h] * c - xn[:, :, t, h:] * s\n"
            "            out[:, :, t, h:] = xn[:, :, t, :h] * s + xn[:, :, t, h:] * c\n"
            "        return out\n"
            "    return torch.cat([norm_rope(q, w_qn), norm_rope(k, w_kn)], dim=1)"
        ),
        "input_meta": None,
        "regimes": ("decode_rows1", "prefill_chunk", "unaligned_odd"),
    },
}


# ---------------------------------------------------------------------------
# Task table + pinned manifest (mirrors optbench_v5 layout, oa-pub- IDs)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TaskApple:
    """One OptBench-Apple benchmark task."""

    task_id: str
    tier: str
    family: str
    variant: int
    regime: str
    inputs: tuple[str, ...]
    dtypes: tuple[str, ...]
    shapes: tuple[tuple[int, ...], ...]
    tolerance: float
    min_speedup: float
    vram_mult: float
    spec: str
    ref_impl: str
    bench_impl: str
    split: str = PUBLIC_SPLIT
    input_meta: dict[str, Any] | None = None

    def shape_key(self) -> tuple[str, tuple[tuple[int, ...], ...]]:
        return (self.family, self.shapes)

    def to_public_row(self) -> dict[str, Any]:
        if self.split != PUBLIC_SPLIT:
            raise PermissionError(
                f"Refusing to serialize non-public task {self.task_id!r} "
                f"(split={self.split!r}) into a public benchmark row"
            )
        return {
            "task_id": self.task_id,
            "tier": self.tier,
            "family": self.family,
            "variant": self.variant,
            "regime": self.regime,
            "inputs": list(self.inputs),
            "dtypes": list(self.dtypes),
            "shapes_json": json.dumps([list(s) for s in self.shapes]),
            "tolerance": self.tolerance,
            "min_speedup": self.min_speedup,
            "vram_mult": self.vram_mult,
            "spec": self.spec,
            "prompt": task_prompt_apple(self),
            "ref_impl": self.ref_impl,
            "bench_impl": self.bench_impl,
            "input_meta": self.input_meta or {},
            "split": self.split,
        }


def _canonical_task_table() -> list[TaskApple]:
    tasks: list[TaskApple] = []
    idx = 0
    for tier in TIERS:
        tier_families = sorted(
            f for f, meta in FAMILY_SPECS.items() if meta["tier"] == tier
        )
        for family in tier_families:
            meta = FAMILY_SPECS[family]
            regimes = meta.get("regimes") or APPLE_REGIMES
            for variant, shapes in enumerate(meta["shapes"]):
                idx += 1
                tasks.append(TaskApple(
                    task_id=f"{PUBLIC_ID_PREFIX}{idx:03d}",
                    tier=tier,
                    family=family,
                    variant=variant,
                    regime=regimes[variant] if variant < len(regimes) else APPLE_REGIMES[variant],
                    inputs=tuple(meta["inputs"]),
                    dtypes=tuple(meta["dtypes"]),
                    shapes=tuple(tuple(int(d) for d in s) for s in shapes),
                    tolerance=float(meta["tolerance"]),
                    min_speedup=MIN_SPEEDUP_APPLE,
                    vram_mult=DEFAULT_VRAM_MULT_APPLE,
                    spec=str(meta["spec"]),
                    ref_impl=str(meta["ref_impl"]),
                    bench_impl=str(meta["bench_impl"]),
                    split=PUBLIC_SPLIT,
                    input_meta=meta.get("input_meta"),
                ))
    return tasks


def manifest_sha256(tasks: Sequence[TaskApple] | None = None) -> str:
    """Deterministic SHA-256 over the canonical public OptBench-Apple table."""
    rows = [
        [
            t.task_id, t.tier, t.family, t.variant, t.regime,
            list(t.inputs), list(t.dtypes), [list(s) for s in t.shapes],
            t.tolerance, t.min_speedup, t.vram_mult, t.spec,
            t.ref_impl, t.bench_impl, t.split,
            t.input_meta or {},
        ]
        for t in (tasks if tasks is not None else _canonical_task_table())
    ]
    return hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


# Pinned after first authoring pass; --verify-manifest enforces it.
PUBLIC_MANIFEST_SHA256 = "292832a07b4a7d2b6a23ca260d90c6a3c598a5437c02d23bfa6f030d64aa5ce5"


def load_tasks_apple(
    *,
    tier: str | None = None,
    families: Sequence[str] | None = None,
    expected_sha256: str = PUBLIC_MANIFEST_SHA256,
) -> list[TaskApple]:
    """Load the frozen OptBench-Apple public benchmark split."""
    tasks = _canonical_task_table()
    got = manifest_sha256(tasks)
    if expected_sha256 != "__PIN_ME__" and got != expected_sha256:
        raise RuntimeError(
            f"{OPTBENCH_APPLE_VERSION} public manifest drift: {got[:16]} != "
            f"pinned {expected_sha256[:16]}"
        )
    if tier is not None:
        if tier not in TIERS:
            raise ValueError(
                f"Unknown OptBench-Apple tier: {tier!r} (expected one of {TIERS})"
            )
        tasks = [t for t in tasks if t.tier == tier]
    if families is not None:
        keep = set(families)
        unknown = keep - set(FAMILY_SPECS)
        if unknown:
            raise ValueError(f"Unknown OptBench-Apple families: {sorted(unknown)}")
        tasks = [t for t in tasks if t.family in keep]
    return tasks


# ---------------------------------------------------------------------------
# Contamination-proof split: private_confirm_manifest (external file only)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PrivateConfirmManifest:
    """Validated external private confirmation split (never stored in repo)."""

    version: str
    manifest_path: Path
    manifest_sha256: str
    tasks: tuple[TaskApple, ...]
    tiers_covered: tuple[str, ...]
    families_covered: tuple[str, ...]


def validate_split_disjointness(
    public_tasks: Sequence[TaskApple],
    private_tasks: Sequence[TaskApple],
    *,
    min_private_tasks: int = 15,
    require_all_tiers: bool = True,
) -> dict[str, Any]:
    """Verify strict contamination firewall between public and private splits."""
    if len(private_tasks) < min_private_tasks:
        raise ValueError(
            f"Private confirm split has {len(private_tasks)} tasks; "
            f"minimum required is {min_private_tasks}"
        )

    pub_ids = {t.task_id for t in public_tasks}
    pub_shape_keys = {t.shape_key() for t in public_tasks}
    seen_priv_ids: set[str] = set()
    seen_priv_shapes: set[tuple[str, tuple[tuple[int, ...], ...]]] = set()

    for t in private_tasks:
        if t.split != PRIVATE_CONFIRM_SPLIT:
            raise ValueError(
                f"Private task {t.task_id!r} has wrong split {t.split!r} "
                f"(expected {PRIVATE_CONFIRM_SPLIT!r})"
            )
        if not t.task_id.startswith(PRIVATE_ID_PREFIX):
            raise ValueError(
                f"Private task_id {t.task_id!r} must start with "
                f"{PRIVATE_ID_PREFIX!r}"
            )
        if t.task_id in pub_ids or t.task_id in seen_priv_ids:
            raise ValueError(f"Duplicate or public-overlapping task_id: {t.task_id!r}")
        if t.family not in FAMILY_SPECS:
            raise ValueError(
                f"Private task {t.task_id!r} references unknown family {t.family!r}"
            )
        skey = t.shape_key()
        if skey in pub_shape_keys:
            raise ValueError(
                f"Contamination detected: private task {t.task_id!r} duplicates "
                f"public (family, shapes) {skey!r}"
            )
        if skey in seen_priv_shapes:
            raise ValueError(
                f"Private task {t.task_id!r} duplicates another private (family, shapes)"
            )
        seen_priv_ids.add(t.task_id)
        seen_priv_shapes.add(skey)

    tiers_covered = {t.tier for t in private_tasks}
    if require_all_tiers:
        missing = set(TIERS) - tiers_covered
        if missing:
            raise ValueError(
                f"Private confirm split missing tier coverage: {sorted(missing)}"
            )

    return {
        "private_tasks": len(private_tasks),
        "tiers_covered": sorted(tiers_covered),
        "families_covered": len({t.family for t in private_tasks}),
    }


def load_private_confirm_manifest(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
    min_private_tasks: int = 15,
    require_all_tiers: bool = True,
) -> PrivateConfirmManifest:
    """Load + validate an external private_confirm_manifest JSON.

    Schema ``optbench-apple-private-confirm/1``; every task row references a
    public FAMILY_SPECS family with caller-supplied held-out shapes. The
    manifest is never committed; pass ``expected_sha256`` for release gating.
    """
    p = Path(path)
    raw_bytes = p.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    if expected_sha256 is not None and file_sha != expected_sha256:
        raise ValueError(
            f"Private confirm manifest SHA mismatch: {file_sha[:16]} != {expected_sha256[:16]}"
        )
    data = json.loads(raw_bytes.decode("utf-8"))
    if data.get("schema") != "optbench-apple-private-confirm/1":
        raise ValueError(
            f"Unexpected private confirm manifest schema: {data.get('schema')!r}"
        )
    raw_tasks = data.get("tasks") or []
    if not isinstance(raw_tasks, list):
        raise ValueError(
            f"Private confirm manifest 'tasks' must be a list, got {type(raw_tasks).__name__}"
        )
    tasks: list[TaskApple] = []
    for i, row in enumerate(raw_tasks):
        family = row["family"]
        if family not in FAMILY_SPECS:
            raise ValueError(f"Unknown family in private manifest: {family!r}")
        meta = FAMILY_SPECS[family]
        shapes = tuple(tuple(int(d) for d in s) for s in row["shapes"])
        if len(shapes) != len(meta["inputs"]):
            raise ValueError(
                f"{row['task_id']}: expected {len(meta['inputs'])} input shapes, got {len(shapes)}"
            )
        regimes = meta.get("regimes") or APPLE_REGIMES
        tasks.append(TaskApple(
            task_id=str(row["task_id"]),
            tier=str(meta["tier"]),
            family=family,
            variant=int(row.get("variant", i)),
            regime=str(row.get("regime", regimes[i % len(regimes)])),
            inputs=tuple(meta["inputs"]),
            dtypes=tuple(meta["dtypes"]),
            shapes=shapes,
            tolerance=float(row.get("tolerance", meta["tolerance"])),
            min_speedup=float(row.get("min_speedup", MIN_SPEEDUP_APPLE)),
            vram_mult=float(row.get("vram_mult", DEFAULT_VRAM_MULT_APPLE)),
            spec=str(meta["spec"]),
            ref_impl=str(meta["ref_impl"]),
            bench_impl=str(meta["bench_impl"]),
            split=PRIVATE_CONFIRM_SPLIT,
            input_meta=meta.get("input_meta"),
        ))

    validate_split_disjointness(
        load_tasks_apple(),
        tasks,
        min_private_tasks=min_private_tasks,
        require_all_tiers=require_all_tiers,
    )
    return PrivateConfirmManifest(
        version=str(data.get("version", "OptBench-Apple-1.0-confirm")),
        manifest_path=p,
        manifest_sha256=file_sha,
        tasks=tuple(tasks),
        tiers_covered=tuple(sorted({t.tier for t in tasks})),
        families_covered=tuple(sorted({t.family for t in tasks})),
    )


def export_public_jsonl(tasks: Sequence[TaskApple], out_path: str | Path) -> dict[str, Any]:
    """Serialize ONLY ``public_benchmark`` tasks to JSONL; refuses non-public."""
    rows = [t.to_public_row() for t in tasks]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n")
    return {
        "path": str(out),
        "rows": len(rows),
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "manifest_sha256": manifest_sha256(tasks),
    }


# ---------------------------------------------------------------------------
# Prompt builder + parity/speedup verifier
# ---------------------------------------------------------------------------

PROMPT_APPLE = """You write high-performance kernels (PyTorch, MLX-style ops, Metal/MPS-compatible PyTorch) for a local LLM inference engine on Apple Silicon (unified memory, MPS/Metal backend).
Write a function:

    def forward({inputs}):

that computes ({tier} / {family}):
{spec}

Contract:
- `torch` and `math` are already in scope (no external imports).
- Input dtypes & shapes: {io_spec}
- Return a single tensor matching the exact output shape and dtype.
- Your kernel must pass strict numerical parity (tol={tol}) across uniform, sparse, and unaligned strided inputs AND beat the naive baseline by >= {min_speedup}x on real Apple Silicon GPU timing (MPS).

Reply with ONLY the Python function, no explanation, no markdown fences."""


def task_prompt_apple(task: TaskApple) -> str:
    io_spec = {
        name: {"dtype": dt, "shape": list(sh)}
        for name, dt, sh in zip(task.inputs, task.dtypes, task.shapes)
    }
    return PROMPT_APPLE.format(
        inputs=", ".join(task.inputs),
        tier=task.tier,
        family=task.family,
        spec=task.spec,
        io_spec=json.dumps(io_spec),
        tol=task.tolerance,
        min_speedup=task.min_speedup,
    )


# make_inputs is device-agnostic and keyed on task.inputs/dtypes/shapes/
# input_meta — the proven OptBench-v5 generator works unchanged.
make_inputs_apple = v5.make_inputs_v5


def _sync_device(device: str) -> None:
    if device == "mps":
        import torch
        torch.mps.synchronize()
    elif device.startswith("cuda"):
        import torch
        torch.cuda.synchronize()


def verify_apple_pair_isolated(
    candidate_src: str, task: TaskApple, *,
    timeout_s: float = v5.DEFAULT_VERIFY_TIMEOUT_S, **options: Any,
) -> dict[str, Any]:
    """Run Apple parity/timing in a fresh process, not the caller's MPS context."""
    return v5.run_verify_worker(__file__, candidate_src, task, timeout_s=timeout_s, **options)


def verify_apple_pair(
    candidate_src: str,
    task: TaskApple,
    *,
    device: str = "cpu",
    shapes_override: Sequence[Sequence[int]] | None = None,
    dists: Sequence[str] = ("uniform", "sparse", "unaligned"),
    timing_iters: int = 0,
    min_speedup: float = 0.0,
) -> dict[str, Any]:
    """Check parity (and optional ABBA timing) for a candidate vs TaskApple.

    Identical contract to ``optbench_v5.verify_v5_pair`` plus MPS
    synchronization for Apple Silicon timing.
    """
    import torch

    try:
        ref_fn = v5._compile_fn(task.ref_impl)
        bench_fn = v5._compile_fn(task.bench_impl)
        cand_fn = v5._compile_fn(candidate_src)
    except Exception as e:  # noqa: BLE001
        return {"verdict": "fail", "reason": f"compile error: {e}"}

    max_abs_err = 0.0
    for dist in dists:
        inputs = make_inputs_apple(
            task, shapes_override=shapes_override, dist=dist, device=device
        )
        with torch.no_grad():
            expected = ref_fn(*inputs)
            try:
                actual = cand_fn(*inputs)
            except Exception as exc:  # noqa: BLE001
                return {
                    "verdict": "fail",
                    "reason": f"{dist}: runtime error: {type(exc).__name__}: {exc}",
                }
        if not isinstance(actual, torch.Tensor):
            return {"verdict": "fail", "reason": f"{dist}: non-tensor output"}
        if actual.shape != expected.shape:
            return {
                "verdict": "fail",
                "reason": f"{dist}: shape {tuple(actual.shape)} != {tuple(expected.shape)}",
            }
        if actual.dtype != expected.dtype:
            return {
                "verdict": "fail",
                "reason": f"{dist}: dtype {actual.dtype} != {expected.dtype}",
            }
        if actual.is_floating_point():
            # Some torch/MPS builds throw AcceleratorError inside isfinite/
            # allclose on valid tensors; parity checks run on a small CPU
            # copy while candidate timing below still measures on-device.
            act = actual.detach().to(device="cpu", dtype=torch.float32)
            exp = expected.detach().to(device="cpu", dtype=torch.float32)
            if not torch.isfinite(act).all():
                return {"verdict": "fail", "reason": f"{dist}: non-finite output"}
            scale = float(exp.abs().max().item()) if exp.numel() else 1.0
            atol = task.tolerance * max(scale, 1.0)
            if not torch.allclose(act, exp, atol=atol, rtol=task.tolerance):
                diff = float((act - exp).abs().max().item())
                return {
                    "verdict": "fail",
                    "reason": f"{dist}: max_abs_err={diff:.3e} > tol={task.tolerance}",
                }
            if act.numel():
                max_abs_err = max(
                    max_abs_err, float((act - exp).abs().max().item())
                )
            continue
        if not torch.equal(actual, expected):
            return {"verdict": "fail", "reason": f"{dist}: exact non-float mismatch"}

    speedup = None
    cand_med = ref_med = None
    if timing_iters > 0:
        inputs = make_inputs_apple(
            task, shapes_override=shapes_override, dist="uniform", device=device
        )
        try:
            with torch.no_grad():
                cand_fn(*inputs)
                bench_fn(*inputs)
                cand_t, ref_t = [], []
                for i in range(timing_iters):
                    order = (
                        (cand_fn, bench_fn, bench_fn, cand_fn)
                        if i % 2 == 0
                        else (bench_fn, cand_fn, cand_fn, bench_fn)
                    )
                    for fn in order:
                        _sync_device(device)
                        t0 = time.perf_counter()
                        fn(*inputs)
                        _sync_device(device)
                        dt = time.perf_counter() - t0
                        (cand_t if fn is cand_fn else ref_t).append(dt)
        except Exception as exc:  # noqa: BLE001
            return {
                "verdict": "fail",
                "reason": f"timing runtime error: {type(exc).__name__}: {exc}",
            }
        cand_t.sort()
        ref_t.sort()
        cand_med = cand_t[len(cand_t) // 2]
        ref_med = ref_t[len(ref_t) // 2]
        speedup = (ref_med / cand_med) if cand_med > 0 else 0.0
        if min_speedup > 0 and speedup < min_speedup:
            return {
                "verdict": "fail",
                "reason": f"speedup {speedup:.3f}x < required {min_speedup}x",
                "speedup": round(speedup, 4),
                "cand_median_s": cand_med,
                "ref_median_s": ref_med,
            }

    return {
        "verdict": "pass",
        "max_abs_err": max_abs_err,
        "speedup": round(speedup, 4) if speedup is not None else None,
        "cand_median_s": cand_med,
        "ref_median_s": ref_med,
    }


# Agent-visible reason capping is identical policy to OptBench-v5 (Workbook
# #237): reuse the proven redaction.
agent_visible_reason = v5.agent_visible_reason


def row_solved(row: Mapping[str, Any]) -> bool:
    """Whether a receipt row genuinely records a solve.

    ``solved`` counts only when it is a real boolean. Anything else — a
    hand-edited receipt with ``"solved": "false"``, a null — falls back to
    the row's ``verdict``, so a corrupt value can never flip a fail into a
    pass, and verdict-only summary inputs still score as before."""
    solved = row.get("solved")
    if isinstance(solved, bool):
        return solved
    return row.get("verdict") == "pass"


def summarize_apple_run(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize an OptBench-Apple run: pass rate per tier + tokens-to-solve."""
    by_tier: dict[str, dict[str, int]] = {
        t: {"tasks": 0, "passed": 0} for t in TIERS
    }
    passed = 0
    for r in rows:
        tier = str(r.get("tier") or "")
        ok = row_solved(r)
        passed += int(ok)
        if tier in by_tier:
            by_tier[tier]["tasks"] += 1
            by_tier[tier]["passed"] += int(ok)
    return {
        "schema": "optbench-apple-summary/1",
        "version": OPTBENCH_APPLE_VERSION,
        "tasks": len(rows),
        "passed": passed,
        "pass_rate": round(passed / len(rows), 4) if rows else 0.0,
        "by_tier": by_tier,
        "total_tokens_to_solve": ta.aggregate_tokens_to_solve(rows),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="OptBench-Apple registry & verifier CLI")
    ap.add_argument("--verify-manifest", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--tier", choices=TIERS)
    ap.add_argument("--smoke-parity", action="store_true",
                    help="verify bench_impl vs ref_impl parity for all families on CPU")
    ap.add_argument("--export-public", type=Path,
                    help="export ONLY the public_benchmark split to JSONL")
    ap.add_argument("--check-private-manifest", type=Path,
                    help="validate an external private_confirm_manifest JSON")
    args = ap.parse_args(argv)

    tasks = load_tasks_apple(tier=args.tier)

    if args.verify_manifest:
        print(json.dumps({
            "version": OPTBENCH_APPLE_VERSION,
            "tasks": len(tasks),
            "tiers": len(TIERS),
            "families": len(FAMILY_SPECS),
            "public_manifest_sha256": PUBLIC_MANIFEST_SHA256,
        }, indent=2))
        return 0

    if args.list:
        for t in tasks:
            print(f"{t.task_id}  {t.tier:22s}  {t.family:30s}  v{t.variant} ({t.regime})")
        return 0

    if args.smoke_parity:
        fails = []
        seen = set()
        for t in tasks:
            if t.family in seen:
                continue
            seen.add(t.family)
            smoke = FAMILY_SPECS[t.family]["smoke_shapes"]
            v = verify_apple_pair(t.bench_impl, t, device="cpu", shapes_override=smoke)
            status = "PASS" if v["verdict"] == "pass" else "FAIL"
            print(f"{status} {t.tier:22s} {t.family:30s} err={v.get('max_abs_err', 0.0):.2e}")
            if status != "PASS":
                fails.append((t.family, v.get("reason")))
        print(f"smoke parity: {len(seen) - len(fails)}/{len(seen)} families")
        return 0 if not fails else 1

    if args.export_public:
        rec = export_public_jsonl(tasks, args.export_public)
        print(json.dumps(rec, indent=2))
        return 0

    if args.check_private_manifest:
        m = load_private_confirm_manifest(args.check_private_manifest)
        print(json.dumps({
            "ok": True,
            "version": m.version,
            "manifest_sha256": m.manifest_sha256,
            "private_tasks": len(m.tasks),
            "tiers_covered": list(m.tiers_covered),
            "families_covered": len(m.families_covered),
        }, indent=2))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--verify-worker"]:
        raise SystemExit(v5.verify_worker_main(TaskApple, verify_apple_pair))
    raise SystemExit(main())
