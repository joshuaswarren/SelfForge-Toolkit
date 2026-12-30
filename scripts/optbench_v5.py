#!/usr/bin/env python3
"""OptBench-v5: 180-task production GPU kernel benchmark + split architecture (#15594).

Expands OptBench-v4 (60 single-op tasks across 15 families) to **180 harder
production inference tasks** across **5 architectural tiers** and **30 operator
families** (6 shape variants each, including unaligned/odd shapes in variant 5):

  1. ``multi_pass_fused``      (6 families, 36 tasks): fused residual+RMSNorm,
     RMSNorm+Linear, SwiGLU dual-proj, LayerNorm+GELU+bias, joint RoPE QK,
     chunked vocab Cross-Entropy.
  2. ``attention_gqa_mla``     (6 families, 36 tasks): FlashAttention online
     softmax, Grouped-Query Attention (GQA), Multi-Head Latent Attention (MLA)
     compressed KV, MLA decoupled RoPE, sliding-window + sink attention,
     speculative decoding tree attention.
  3. ``gdn_linear_recurrence`` (6 families, 36 tasks): Gated DeltaNet (GDN)
     single-step & chunk scan, exponential-decay linear attention, RWKV WKV
     recurrence, Mamba-2 / SSD state-space scan, depthwise Conv1D+SiLU.
  4. ``moe_routed_combine``    (6 families, 36 tasks): Top-K router softmax &
     renorm, stable token-to-expert permutation/gather, grouped routed GEMM,
     batch-invariant deterministic scatter+combine, fused SwiGLU routed expert,
     shared + routed expert gated combine.
  5. ``quant_kv_nvfp4_mxfp4``  (6 families, 36 tasks): INT8 KV cache quantize +
     append, quantized KV dequant+attention, NVFP4 E2M1 block-16 dequant+GEMV &
     GEMM, OCP MXFP4 E2M1 block-32 E8M0 dequant+GEMM, packed INT4 group-128
     unpack+dequant+GEMV.

Contamination-proof split architecture:
  - ``public_benchmark``: the 180 frozen tasks (`v5-pub-001`..`v5-pub-180`)
    pinned by ``PUBLIC_MANIFEST_SHA256``. Safe to publish publicly.
  - ``private_confirm_manifest``: loaded strictly from an external, off-repo
    file via ``load_private_confirm_manifest(path, expected_sha256=...)``.
    Enforces zero task-ID overlap (`v5-cfm-*` prefix), zero `(family, shapes)`
    overlap with the public split, minimum tier/family coverage, and hard-blocks
    ``export_public_jsonl()`` from ever serializing non-public rows.

Usage:
    python3 scripts/optbench_v5.py --verify-manifest
    python3 scripts/optbench_v5.py --list --tier moe_routed_combine
    python3 scripts/optbench_v5.py --smoke-parity
    python3 scripts/optbench_v5.py --export-public /tmp/optbench_v5_public.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import token_accounting as ta  # noqa: E402

OPTBENCH_V5_VERSION = "OptBench-v5.0"
MIN_SPEEDUP_V5 = 1.5
DEFAULT_VRAM_MULT_V5 = 16.0
DEFAULT_VERIFY_TIMEOUT_S = 180.0

PUBLIC_SPLIT = "public_benchmark"
PRIVATE_CONFIRM_SPLIT = "private_confirm"

TIERS: tuple[str, ...] = (
    "multi_pass_fused",
    "attention_gqa_mla",
    "gdn_linear_recurrence",
    "moe_routed_combine",
    "quant_kv_nvfp4_mxfp4",
)

REGIMES: tuple[str, ...] = (
    "decode",
    "prefill",
    "long_context",
    "batch",
    "wide_hidden",
    "unaligned_odd",
)


# ---------------------------------------------------------------------------
# Family definitions: 5 tiers x 6 families = 30 production operator families.
# Every family defines:
#   tier, inputs, dtypes, input_meta, shapes (6 variants), smoke_shapes (fast
#   CPU parity check), tolerance, spec, ref_impl (executable def forward),
#   bench_impl (deliberately-naive unfused/looped GPU timing baseline).
# ---------------------------------------------------------------------------

FAMILY_SPECS: dict[str, dict[str, Any]] = {
    # ======================== TIER 1: multi_pass_fused ======================
    "fused_residual_rmsnorm": {
        "tier": "multi_pass_fused",
        "inputs": ("x", "residual", "w"),
        "dtypes": ("float32", "float32", "float32"),
        "shapes": (
            ([1, 4096], [1, 4096], [4096]),
            ([16, 4096], [16, 4096], [4096]),
            ([64, 2048], [64, 2048], [2048]),
            ([8, 6144], [8, 6144], [6144]),
            ([4, 8192], [4, 8192], [8192]),
            ([7, 3075], [7, 3075], [3075]),
        ),
        "smoke_shapes": ([4, 128], [4, 128], [128]),
        "tolerance": 1e-4,
        "spec": "Fuse residual add and RMSNorm in one pass: y = x + residual; out = y / sqrt(mean(y^2, -1) + 1e-6) * w.",
        "ref_impl": (
            "def forward(x, residual, w):\n"
            "    y = x + residual\n"
            "    return y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6) * w"
        ),
        "bench_impl": (
            "def forward(x, residual, w):\n"
            "    y = torch.empty_like(x)\n"
            "    for i in range(0, x.shape[-1], 64):\n"
            "        y[..., i:i+64] = x[..., i:i+64] + residual[..., i:i+64]\n"
            "    rms = torch.sqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6)\n"
            "    out = torch.empty_like(y)\n"
            "    for i in range(0, y.shape[-1], 64):\n"
            "        out[..., i:i+64] = (y[..., i:i+64] / rms) * w[i:i+64]\n"
            "    return out"
        ),
    },
    "fused_rmsnorm_linear": {
        "tier": "multi_pass_fused",
        "inputs": ("x", "w_norm", "w_proj"),
        "dtypes": ("float32", "float32", "float32"),
        "shapes": (
            ([1, 2048], [2048], [2048, 2048]),
            ([16, 2048], [2048], [1024, 2048]),
            ([64, 1024], [1024], [1024, 1024]),
            ([32, 2048], [2048], [2048, 2048]),
            ([8, 4096], [4096], [2048, 4096]),
            ([5, 1027], [1027], [515, 1027]),
        ),
        "smoke_shapes": ([4, 64], [64], [32, 64]),
        "tolerance": 1e-3,
        "spec": "Fuse RMSNorm into a linear projection: norm_x = rmsnorm(x, w_norm); out = norm_x @ w_proj^T.",
        "ref_impl": (
            "def forward(x, w_norm, w_proj):\n"
            "    xn = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w_norm\n"
            "    return xn @ w_proj.transpose(-1, -2)"
        ),
        "bench_impl": (
            "def forward(x, w_norm, w_proj):\n"
            "    rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)\n"
            "    xn = (x / rms) * w_norm\n"
            "    out = torch.empty(x.shape[0], w_proj.shape[0], device=x.device, dtype=x.dtype)\n"
            "    for i in range(w_proj.shape[0]):\n"
            "        out[:, i] = (xn * w_proj[i]).sum(-1)\n"
            "    return out"
        ),
    },
    "fused_swiglu_proj": {
        "tier": "multi_pass_fused",
        "inputs": ("x", "w_gate", "w_up"),
        "dtypes": ("float32", "float32", "float32"),
        "shapes": (
            ([1, 2048], [4096, 2048], [4096, 2048]),
            ([16, 2048], [2048, 2048], [2048, 2048]),
            ([64, 1024], [2048, 1024], [2048, 1024]),
            ([32, 1536], [3072, 1536], [3072, 1536]),
            ([8, 4096], [4096, 4096], [4096, 4096]),
            ([5, 513], [1029, 513], [1029, 513]),
        ),
        "smoke_shapes": ([4, 64], [96, 64], [96, 64]),
        "tolerance": 1e-3,
        "spec": "Fuse gate/up projections and SwiGLU activation: out = silu(x @ w_gate^T) * (x @ w_up^T).",
        "ref_impl": (
            "def forward(x, w_gate, w_up):\n"
            "    g = x @ w_gate.transpose(-1, -2)\n"
            "    u = x @ w_up.transpose(-1, -2)\n"
            "    return (g * torch.sigmoid(g)) * u"
        ),
        "bench_impl": (
            "def forward(x, w_gate, w_up):\n"
            "    out = torch.empty(x.shape[0], w_gate.shape[0], device=x.device, dtype=x.dtype)\n"
            "    for i in range(w_gate.shape[0]):\n"
            "        gi = (x * w_gate[i]).sum(-1)\n"
            "        ui = (x * w_up[i]).sum(-1)\n"
            "        out[:, i] = gi * torch.sigmoid(gi) * ui\n"
            "    return out"
        ),
    },
    "fused_layernorm_gelu_bias": {
        "tier": "multi_pass_fused",
        "inputs": ("x", "w", "b", "bias"),
        "dtypes": ("float32", "float32", "float32", "float32"),
        "shapes": (
            ([1, 4096], [4096], [4096], [4096]),
            ([16, 4096], [4096], [4096], [4096]),
            ([64, 2048], [2048], [2048], [2048]),
            ([32, 4096], [4096], [4096], [4096]),
            ([8, 8192], [8192], [8192], [8192]),
            ([7, 2053], [2053], [2053], [2053]),
        ),
        "smoke_shapes": ([4, 128], [128], [128], [128]),
        "tolerance": 1e-4,
        "spec": "Fuse LayerNorm, bias add, and tanh-approximate GELU: z = layernorm(x, w, b) + bias; out = gelu_tanh(z).",
        "ref_impl": (
            "def forward(x, w, b, bias):\n"
            "    mu = x.mean(-1, keepdim=True)\n"
            "    var = x.var(-1, unbiased=False, keepdim=True)\n"
            "    z = (x - mu) / torch.sqrt(var + 1e-5) * w + b + bias\n"
            "    c = (2.0 / 3.141592653589793) ** 0.5\n"
            "    return 0.5 * z * (1.0 + torch.tanh(c * (z + 0.044715 * z.pow(3))))"
        ),
        "bench_impl": (
            "def forward(x, w, b, bias):\n"
            "    mu = x.mean(-1, keepdim=True)\n"
            "    sd = torch.sqrt(x.var(-1, unbiased=False, keepdim=True) + 1e-5)\n"
            "    c = (2.0 / 3.141592653589793) ** 0.5\n"
            "    out = torch.empty_like(x)\n"
            "    for i in range(0, x.shape[-1], 64):\n"
            "        z = (x[..., i:i+64] - mu) / sd * w[i:i+64] + b[i:i+64] + bias[i:i+64]\n"
            "        out[..., i:i+64] = 0.5 * z * (1.0 + torch.tanh(c * (z + 0.044715 * z.pow(3))))\n"
            "    return out"
        ),
    },
    "fused_rope_qk": {
        "tier": "multi_pass_fused",
        "inputs": ("q", "k", "cos", "sin"),
        "dtypes": ("float32", "float32", "float32", "float32"),
        "shapes": (
            ([1, 16, 1, 128], [1, 4, 1, 128], [1, 64], [1, 64]),
            ([2, 16, 128, 128], [2, 4, 128, 128], [128, 64], [128, 64]),
            ([1, 32, 512, 128], [1, 8, 512, 128], [512, 64], [512, 64]),
            ([8, 16, 64, 64], [8, 4, 64, 64], [64, 32], [64, 32]),
            ([2, 32, 64, 256], [2, 8, 64, 256], [64, 128], [64, 128]),
            ([3, 12, 37, 66], [3, 4, 37, 66], [37, 33], [37, 33]),
        ),
        "smoke_shapes": ([2, 4, 16, 32], [2, 2, 16, 32], [16, 16], [16, 16]),
        "tolerance": 1e-4,
        "spec": "Fuse RoPE application across Q and K with shared cos/sin tables; return concatenated Q+K along head dim (shape [B, Hq+Hk, T, D]).",
        "ref_impl": (
            "def forward(q, k, cos, sin):\n"
            "    h = q.shape[-1] // 2\n"
            "    c = cos.unsqueeze(0).unsqueeze(0)\n"
            "    s = sin.unsqueeze(0).unsqueeze(0)\n"
            "    qr = torch.cat([q[..., :h] * c - q[..., h:] * s, q[..., :h] * s + q[..., h:] * c], dim=-1)\n"
            "    kr = torch.cat([k[..., :h] * c - k[..., h:] * s, k[..., :h] * s + k[..., h:] * c], dim=-1)\n"
            "    return torch.cat([qr, kr], dim=1)"
        ),
        "bench_impl": (
            "def forward(q, k, cos, sin):\n"
            "    h = q.shape[-1] // 2\n"
            "    qr = torch.empty_like(q)\n"
            "    kr = torch.empty_like(k)\n"
            "    for t in range(q.shape[-2]):\n"
            "        ct = cos[t:t+1]\n"
            "        st = sin[t:t+1]\n"
            "        qr[:, :, t:t+1, :h] = q[:, :, t:t+1, :h] * ct - q[:, :, t:t+1, h:] * st\n"
            "        qr[:, :, t:t+1, h:] = q[:, :, t:t+1, :h] * st + q[:, :, t:t+1, h:] * ct\n"
            "        kr[:, :, t:t+1, :h] = k[:, :, t:t+1, :h] * ct - k[:, :, t:t+1, h:] * st\n"
            "        kr[:, :, t:t+1, h:] = k[:, :, t:t+1, :h] * st + k[:, :, t:t+1, h:] * ct\n"
            "    return torch.cat([qr, kr], dim=1)"
        ),
    },
    "fused_chunked_cross_entropy": {
        "tier": "multi_pass_fused",
        "inputs": ("logits", "targets"),
        "dtypes": ("float32", "int64"),
        "input_meta": {"targets": {"kind": "index_of_dim", "ref_input": 0, "dim": -1}},
        "shapes": (
            ([1, 32768], [1]),
            ([16, 32768], [16]),
            ([64, 65536], [64]),
            ([128, 16384], [128]),
            ([8, 131072], [8]),
            ([13, 32003], [13]),
        ),
        "smoke_shapes": ([8, 512], [8]),
        "tolerance": 1e-4,
        "spec": "Compute exact per-token cross-entropy loss (logsumexp(logits) - logits[target]) via online chunked reduction without materializing full softmax probabilities.",
        "ref_impl": (
            "def forward(logits, targets):\n"
            "    lse = torch.logsumexp(logits, dim=-1)\n"
            "    picked = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)\n"
            "    return lse - picked"
        ),
        "bench_impl": (
            "def forward(logits, targets):\n"
            "    N, V = logits.shape\n"
            "    out = torch.empty(N, device=logits.device, dtype=logits.dtype)\n"
            "    for i in range(N):\n"
            "        row = logits[i]\n"
            "        m = row.max()\n"
            "        acc = torch.zeros((), device=logits.device, dtype=logits.dtype)\n"
            "        for j in range(0, V, 128):\n"
            "            acc = acc + torch.exp(row[j:j+128] - m).sum()\n"
            "        out[i] = m + torch.log(acc) - row[targets[i]]\n"
            "    return out"
        ),
    },

    # ======================== TIER 2: attention_gqa_mla =====================
    "flash_causal_online_softmax": {
        "tier": "attention_gqa_mla",
        "inputs": ("q", "k", "v"),
        "dtypes": ("float32", "float32", "float32"),
        "shapes": (
            ([1, 8, 64, 64], [1, 8, 64, 64], [1, 8, 64, 64]),
            ([2, 8, 256, 64], [2, 8, 256, 64], [2, 8, 256, 64]),
            ([1, 8, 1024, 64], [1, 8, 1024, 64], [1, 8, 1024, 64]),
            ([4, 16, 128, 64], [4, 16, 128, 64], [4, 16, 128, 64]),
            ([1, 8, 256, 128], [1, 8, 256, 128], [1, 8, 256, 128]),
            ([2, 6, 97, 68], [2, 6, 97, 68], [2, 6, 97, 68]),
        ),
        "smoke_shapes": ([2, 4, 24, 32], [2, 4, 24, 32], [2, 4, 24, 32]),
        "tolerance": 1e-4,
        "spec": "FlashAttention-style causal scaled dot-product attention using tiled online softmax (running m_i, l_i rescaling) without materializing the full [T, T] attention matrix.",
        "ref_impl": (
            "def forward(q, k, v):\n"
            "    T = q.shape[-2]\n"
            "    sc = (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)\n"
            "    mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=q.device), 1)\n"
            "    sc = sc.masked_fill(mask, float('-inf'))\n"
            "    return torch.softmax(sc, dim=-1) @ v"
        ),
        "bench_impl": (
            "def forward(q, k, v):\n"
            "    B, H, T, D = q.shape\n"
            "    scale = D ** -0.5\n"
            "    out = torch.zeros_like(v)\n"
            "    for i in range(T):\n"
            "        qi = q[:, :, i:i+1, :]\n"
            "        ki = k[:, :, :i+1, :]\n"
            "        vi = v[:, :, :i+1, :]\n"
            "        sc = (qi * ki).sum(-1) * scale\n"
            "        m = sc.amax(-1, keepdim=True)\n"
            "        w = torch.exp(sc - m)\n"
            "        w = w / w.sum(-1, keepdim=True)\n"
            "        out[:, :, i, :] = (w.unsqueeze(-1) * vi).sum(-2)\n"
            "    return out"
        ),
    },
    "gqa_causal_attn": {
        "tier": "attention_gqa_mla",
        "inputs": ("q", "k", "v"),
        "dtypes": ("float32", "float32", "float32"),
        "shapes": (
            ([1, 32, 32, 64], [1, 4, 32, 64], [1, 4, 32, 64]),
            ([2, 32, 128, 64], [2, 8, 128, 64], [2, 8, 128, 64]),
            ([1, 16, 512, 64], [1, 2, 512, 64], [1, 2, 512, 64]),
            ([4, 24, 128, 64], [4, 6, 128, 64], [4, 6, 128, 64]),
            ([1, 32, 128, 128], [1, 4, 128, 128], [1, 4, 128, 128]),
            ([2, 18, 65, 66], [2, 3, 65, 66], [2, 3, 65, 66]),
        ),
        "smoke_shapes": ([2, 8, 16, 32], [2, 2, 16, 32], [2, 2, 16, 32]),
        "tolerance": 1e-4,
        "spec": "Grouped-Query Causal Attention: Hq query heads share Hkv key/value heads (group size G = Hq // Hkv) without duplicating KV buffers in HBM.",
        "ref_impl": (
            "def forward(q, k, v):\n"
            "    B, Hq, T, D = q.shape\n"
            "    Hkv = k.shape[1]\n"
            "    g = Hq // Hkv\n"
            "    ke = k.repeat_interleave(g, dim=1)\n"
            "    ve = v.repeat_interleave(g, dim=1)\n"
            "    sc = (q @ ke.transpose(-1, -2)) * (D ** -0.5)\n"
            "    mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=q.device), 1)\n"
            "    sc = sc.masked_fill(mask, float('-inf'))\n"
            "    return torch.softmax(sc, dim=-1) @ ve"
        ),
        "bench_impl": (
            "def forward(q, k, v):\n"
            "    B, Hq, T, D = q.shape\n"
            "    Hkv = k.shape[1]\n"
            "    g = Hq // Hkv\n"
            "    scale = D ** -0.5\n"
            "    out = torch.empty_like(q)\n"
            "    for h in range(Hq):\n"
            "        kh = k[:, h // g]\n"
            "        vh = v[:, h // g]\n"
            "        for i in range(T):\n"
            "            sc = (q[:, h, i:i+1, :] * kh[:, :i+1, :]).sum(-1) * scale\n"
            "            w = torch.softmax(sc, dim=-1)\n"
            "            out[:, h, i, :] = (w.unsqueeze(-1) * vh[:, :i+1, :]).sum(-2)\n"
            "    return out"
        ),
    },
    "mla_compressed_kv_attn": {
        "tier": "attention_gqa_mla",
        "inputs": ("q_nope", "c_kv", "w_uk", "w_uv"),
        "dtypes": ("float32", "float32", "float32", "float32"),
        "shapes": (
            ([1, 8, 32, 64], [1, 32, 128], [8, 64, 128], [8, 64, 128]),
            ([2, 8, 128, 64], [2, 128, 128], [8, 64, 128], [8, 64, 128]),
            ([1, 8, 512, 64], [1, 512, 128], [8, 64, 128], [8, 64, 128]),
            ([4, 16, 64, 64], [4, 64, 128], [16, 64, 128], [16, 64, 128]),
            ([1, 16, 128, 128], [1, 128, 256], [16, 128, 256], [16, 128, 256]),
            ([2, 6, 49, 48], [2, 49, 97], [6, 48, 97], [6, 48, 97]),
        ),
        "smoke_shapes": ([2, 4, 16, 16], [2, 16, 32], [4, 16, 32], [4, 16, 32]),
        "tolerance": 1e-3,
        "spec": "Multi-Head Latent Attention (MLA) with compressed KV cache c_kv [B, T, Dc]: absorb W_uk into queries (q_abs = q_nope @ W_uk) to score directly against c_kv, then project weighted latent by W_uv.",
        "ref_impl": (
            "def forward(q_nope, c_kv, w_uk, w_uv):\n"
            "    B, H, T, D = q_nope.shape\n"
            "    k = torch.einsum('btc,hdc->bhtd', c_kv, w_uk)\n"
            "    v = torch.einsum('btc,hdc->bhtd', c_kv, w_uv)\n"
            "    sc = (q_nope @ k.transpose(-1, -2)) * (D ** -0.5)\n"
            "    mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=q_nope.device), 1)\n"
            "    sc = sc.masked_fill(mask, float('-inf'))\n"
            "    return torch.softmax(sc, dim=-1) @ v"
        ),
        "bench_impl": (
            "def forward(q_nope, c_kv, w_uk, w_uv):\n"
            "    B, H, T, D = q_nope.shape\n"
            "    scale = D ** -0.5\n"
            "    out = torch.empty_like(q_nope)\n"
            "    for h in range(H):\n"
            "        kh = c_kv @ w_uk[h].transpose(-1, -2)\n"
            "        vh = c_kv @ w_uv[h].transpose(-1, -2)\n"
            "        for i in range(T):\n"
            "            sc = (q_nope[:, h, i:i+1, :] * kh[:, :i+1, :]).sum(-1) * scale\n"
            "            w = torch.softmax(sc, dim=-1)\n"
            "            out[:, h, i, :] = (w.unsqueeze(-1) * vh[:, :i+1, :]).sum(-2)\n"
            "    return out"
        ),
    },
    "mla_decoupled_rope_attn": {
        "tier": "attention_gqa_mla",
        "inputs": ("q_nope", "k_nope", "q_pe", "k_pe", "v"),
        "dtypes": ("float32", "float32", "float32", "float32", "float32"),
        "shapes": (
            ([1, 8, 32, 64], [1, 8, 32, 64], [1, 8, 32, 32], [1, 1, 32, 32], [1, 8, 32, 64]),
            ([2, 8, 128, 64], [2, 8, 128, 64], [2, 8, 128, 32], [2, 1, 128, 32], [2, 8, 128, 64]),
            ([1, 8, 512, 64], [1, 8, 512, 64], [1, 8, 512, 32], [1, 1, 512, 32], [1, 8, 512, 64]),
            ([4, 16, 64, 64], [4, 16, 64, 64], [4, 16, 64, 32], [4, 1, 64, 32], [4, 16, 64, 64]),
            ([1, 16, 128, 128], [1, 16, 128, 128], [1, 16, 128, 64], [1, 1, 128, 64], [1, 16, 128, 128]),
            ([2, 6, 45, 50], [2, 6, 45, 50], [2, 6, 45, 22], [2, 1, 45, 22], [2, 6, 45, 50]),
        ),
        "smoke_shapes": ([2, 4, 16, 16], [2, 4, 16, 16], [2, 4, 16, 8], [2, 1, 16, 8], [2, 4, 16, 16]),
        "tolerance": 1e-4,
        "spec": "MLA decoupled RoPE causal attention: fuse content score (q_nope @ k_nope^T) and shared positional score (q_pe @ k_pe^T, k_pe broadcast over heads), scaled by 1/sqrt(d_nope + d_pe).",
        "ref_impl": (
            "def forward(q_nope, k_nope, q_pe, k_pe, v):\n"
            "    T = q_nope.shape[-2]\n"
            "    scale = (q_nope.shape[-1] + q_pe.shape[-1]) ** -0.5\n"
            "    sc = ((q_nope @ k_nope.transpose(-1, -2)) + (q_pe @ k_pe.transpose(-1, -2))) * scale\n"
            "    mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=q_nope.device), 1)\n"
            "    sc = sc.masked_fill(mask, float('-inf'))\n"
            "    return torch.softmax(sc, dim=-1) @ v"
        ),
        "bench_impl": (
            "def forward(q_nope, k_nope, q_pe, k_pe, v):\n"
            "    B, H, T, _ = q_nope.shape\n"
            "    scale = (q_nope.shape[-1] + q_pe.shape[-1]) ** -0.5\n"
            "    out = torch.empty_like(v)\n"
            "    for i in range(T):\n"
            "        s1 = (q_nope[:, :, i:i+1, :] * k_nope[:, :, :i+1, :]).sum(-1)\n"
            "        s2 = (q_pe[:, :, i:i+1, :] * k_pe[:, :, :i+1, :]).sum(-1)\n"
            "        w = torch.softmax((s1 + s2) * scale, dim=-1)\n"
            "        out[:, :, i, :] = (w.unsqueeze(-1) * v[:, :, :i+1, :]).sum(-2)\n"
            "    return out"
        ),
    },
    "sliding_window_sink_attn": {
        "tier": "attention_gqa_mla",
        "inputs": ("q", "k", "v"),
        "dtypes": ("float32", "float32", "float32"),
        "shapes": (
            ([1, 8, 64, 64], [1, 8, 64, 64], [1, 8, 64, 64]),
            ([2, 8, 256, 64], [2, 8, 256, 64], [2, 8, 256, 64]),
            ([1, 8, 1024, 64], [1, 8, 1024, 64], [1, 8, 1024, 64]),
            ([4, 16, 128, 64], [4, 16, 128, 64], [4, 16, 128, 64]),
            ([1, 8, 256, 128], [1, 8, 256, 128], [1, 8, 256, 128]),
            ([2, 6, 73, 66], [2, 6, 73, 66], [2, 6, 73, 66]),
        ),
        "smoke_shapes": ([2, 4, 24, 32], [2, 4, 24, 32], [2, 4, 24, 32]),
        "tolerance": 1e-4,
        "spec": "Causal sliding-window attention with pinned initial attention sinks: token i attends to keys j <= i where (j < 4) OR (i - j < 16).",
        "ref_impl": (
            "def forward(q, k, v):\n"
            "    T = q.shape[-2]\n"
            "    idx = torch.arange(T, device=q.device)\n"
            "    qi = idx.unsqueeze(1)\n"
            "    kj = idx.unsqueeze(0)\n"
            "    allow = (kj <= qi) & ((kj < 4) | ((qi - kj) < 16))\n"
            "    sc = (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)\n"
            "    sc = sc.masked_fill(~allow, float('-inf'))\n"
            "    return torch.softmax(sc, dim=-1) @ v"
        ),
        "bench_impl": (
            "def forward(q, k, v):\n"
            "    B, H, T, D = q.shape\n"
            "    scale = D ** -0.5\n"
            "    out = torch.empty_like(v)\n"
            "    for i in range(T):\n"
            "        idxs = [j for j in range(i + 1) if (j < 4 or i - j < 16)]\n"
            "        idx_t = torch.tensor(idxs, device=q.device, dtype=torch.long)\n"
            "        ki = k.index_select(-2, idx_t)\n"
            "        vi = v.index_select(-2, idx_t)\n"
            "        sc = (q[:, :, i:i+1, :] * ki).sum(-1) * scale\n"
            "        w = torch.softmax(sc, dim=-1)\n"
            "        out[:, :, i, :] = (w.unsqueeze(-1) * vi).sum(-2)\n"
            "    return out"
        ),
    },
    "speculative_tree_attn": {
        "tier": "attention_gqa_mla",
        "inputs": ("q", "k", "v", "tree_mask"),
        "dtypes": ("float32", "float32", "float32", "bool"),
        "input_meta": {"tree_mask": {"kind": "lower_tri_tree"}},
        "shapes": (
            ([1, 8, 32, 64], [1, 8, 32, 64], [1, 8, 32, 64], [32, 32]),
            ([2, 8, 64, 64], [2, 8, 64, 64], [2, 8, 64, 64], [64, 64]),
            ([1, 16, 128, 64], [1, 16, 128, 64], [1, 16, 128, 64], [128, 128]),
            ([4, 16, 64, 64], [4, 16, 64, 64], [4, 16, 64, 64], [64, 64]),
            ([1, 16, 64, 128], [1, 16, 64, 128], [1, 16, 64, 128], [64, 64]),
            ([2, 6, 37, 66], [2, 6, 37, 66], [2, 6, 37, 66], [37, 37]),
        ),
        "smoke_shapes": ([2, 4, 16, 32], [2, 4, 16, 32], [2, 4, 16, 32], [16, 16]),
        "tolerance": 1e-4,
        "spec": "Speculative decoding tree-structured attention: apply boolean topology mask tree_mask[i, j] (True = visible, guaranteed self-visible on diagonal) to scaled dot-product attention.",
        "ref_impl": (
            "def forward(q, k, v, tree_mask):\n"
            "    sc = (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)\n"
            "    sc = sc.masked_fill(~tree_mask, float('-inf'))\n"
            "    return torch.softmax(sc, dim=-1) @ v"
        ),
        "bench_impl": (
            "def forward(q, k, v, tree_mask):\n"
            "    B, H, T, D = q.shape\n"
            "    scale = D ** -0.5\n"
            "    out = torch.empty_like(v)\n"
            "    for i in range(T):\n"
            "        sc = (q[:, :, i:i+1, :] * k).sum(-1) * scale\n"
            "        sc = sc.masked_fill(~tree_mask[i], float('-inf'))\n"
            "        w = torch.softmax(sc, dim=-1)\n"
            "        out[:, :, i, :] = (w.unsqueeze(-1) * v).sum(-2)\n"
            "    return out"
        ),
    },

    # ==================== TIER 3: gdn_linear_recurrence =====================
    "gdn_recurrent_step": {
        "tier": "gdn_linear_recurrence",
        "inputs": ("state", "q", "k", "v", "alpha_raw", "beta_raw"),
        "dtypes": ("float32", "float32", "float32", "float32", "float32", "float32"),
        "shapes": (
            ([1, 16, 64, 64], [1, 16, 64], [1, 16, 64], [1, 16, 64], [1, 16, 1], [1, 16, 1]),
            ([4, 16, 64, 64], [4, 16, 64], [4, 16, 64], [4, 16, 64], [4, 16, 1], [4, 16, 1]),
            ([1, 32, 128, 128], [1, 32, 128], [1, 32, 128], [1, 32, 128], [1, 32, 1], [1, 32, 1]),
            ([16, 16, 64, 64], [16, 16, 64], [16, 16, 64], [16, 16, 64], [16, 16, 1], [16, 16, 1]),
            ([2, 32, 128, 128], [2, 32, 128], [2, 32, 128], [2, 32, 128], [2, 32, 1], [2, 32, 1]),
            ([3, 12, 65, 65], [3, 12, 65], [3, 12, 65], [3, 12, 65], [3, 12, 1], [3, 12, 1]),
        ),
        "smoke_shapes": ([2, 4, 16, 16], [2, 4, 16], [2, 4, 16], [2, 4, 16], [2, 4, 1], [2, 4, 1]),
        "tolerance": 1e-4,
        "spec": "Gated DeltaNet (GDN) single-token decode recurrence: normalize k/q (L2), decay state S = sigmoid(alpha_raw) * state, delta update S_new = S + sigmoid(beta_raw) * (v - S@k) outer k, return output S_new @ q.",
        "ref_impl": (
            "def forward(state, q, k, v, alpha_raw, beta_raw):\n"
            "    qn = q / (q.norm(dim=-1, keepdim=True) + 1e-6)\n"
            "    kn = k / (k.norm(dim=-1, keepdim=True) + 1e-6)\n"
            "    a = torch.sigmoid(alpha_raw).unsqueeze(-1)\n"
            "    b = torch.sigmoid(beta_raw).unsqueeze(-1)\n"
            "    s_dec = state * a\n"
            "    pred = torch.einsum('bhvk,bhk->bhv', s_dec, kn)\n"
            "    delta = (v - pred).unsqueeze(-1) * kn.unsqueeze(-2)\n"
            "    s_new = s_dec + b * delta\n"
            "    return torch.einsum('bhvk,bhk->bhv', s_new, qn)"
        ),
        "bench_impl": (
            "def forward(state, q, k, v, alpha_raw, beta_raw):\n"
            "    B, H, Dv, Dk = state.shape\n"
            "    out = torch.empty(B, H, Dv, device=state.device, dtype=state.dtype)\n"
            "    for b_idx in range(B):\n"
            "        for h in range(H):\n"
            "            qn = q[b_idx, h] / (q[b_idx, h].norm() + 1e-6)\n"
            "            kn = k[b_idx, h] / (k[b_idx, h].norm() + 1e-6)\n"
            "            a = torch.sigmoid(alpha_raw[b_idx, h, 0])\n"
            "            bt = torch.sigmoid(beta_raw[b_idx, h, 0])\n"
            "            sd = state[b_idx, h] * a\n"
            "            pred = (sd * kn.unsqueeze(0)).sum(-1)\n"
            "            s_new = sd + bt * (v[b_idx, h] - pred).unsqueeze(-1) * kn.unsqueeze(0)\n"
            "            out[b_idx, h] = (s_new * qn.unsqueeze(0)).sum(-1)\n"
            "    return out"
        ),
    },
    "gdn_chunk_scan": {
        "tier": "gdn_linear_recurrence",
        "inputs": ("q", "k", "v", "alpha_raw", "beta_raw"),
        "dtypes": ("float32", "float32", "float32", "float32", "float32"),
        "shapes": (
            ([1, 8, 32, 32], [1, 8, 32, 32], [1, 8, 32, 32], [1, 8, 32, 1], [1, 8, 32, 1]),
            ([2, 8, 64, 32], [2, 8, 64, 32], [2, 8, 64, 32], [2, 8, 64, 1], [2, 8, 64, 1]),
            ([1, 8, 256, 32], [1, 8, 256, 32], [1, 8, 256, 32], [1, 8, 256, 1], [1, 8, 256, 1]),
            ([4, 16, 64, 32], [4, 16, 64, 32], [4, 16, 64, 32], [4, 16, 64, 1], [4, 16, 64, 1]),
            ([1, 8, 64, 64], [1, 8, 64, 64], [1, 8, 64, 64], [1, 8, 64, 1], [1, 8, 64, 1]),
            ([2, 6, 37, 34], [2, 6, 37, 34], [2, 6, 37, 34], [2, 6, 37, 1], [2, 6, 37, 1]),
        ),
        "smoke_shapes": ([2, 4, 12, 16], [2, 4, 12, 16], [2, 4, 12, 16], [2, 4, 12, 1], [2, 4, 12, 1]),
        "tolerance": 1e-4,
        "spec": "Gated DeltaNet (GDN) causal sequence scan over T steps starting from zero state: per step t, S_t = sigmoid(alpha_t)*S_{t-1} + sigmoid(beta_t)*(v_t - S_{t-1} k_t) k_t^T, o_t = S_t q_t (L2-normalized k, q).",
        "ref_impl": (
            "def forward(q, k, v, alpha_raw, beta_raw):\n"
            "    B, H, T, D = q.shape\n"
            "    qn = q / (q.norm(dim=-1, keepdim=True) + 1e-6)\n"
            "    kn = k / (k.norm(dim=-1, keepdim=True) + 1e-6)\n"
            "    a = torch.sigmoid(alpha_raw).unsqueeze(-1)\n"
            "    b = torch.sigmoid(beta_raw).unsqueeze(-1)\n"
            "    S = torch.zeros(B, H, D, D, device=q.device, dtype=q.dtype)\n"
            "    outs = []\n"
            "    for t in range(T):\n"
            "        S = S * a[:, :, t]\n"
            "        kt = kn[:, :, t]\n"
            "        vt = v[:, :, t]\n"
            "        pred = torch.einsum('bhvk,bhk->bhv', S, kt)\n"
            "        S = S + b[:, :, t] * (vt - pred).unsqueeze(-1) * kt.unsqueeze(-2)\n"
            "        outs.append(torch.einsum('bhvk,bhk->bhv', S, qn[:, :, t]))\n"
            "    return torch.stack(outs, dim=2)"
        ),
        "bench_impl": (
            "def forward(q, k, v, alpha_raw, beta_raw):\n"
            "    B, H, T, D = q.shape\n"
            "    out = torch.empty_like(v)\n"
            "    for bi in range(B):\n"
            "        for hi in range(H):\n"
            "            S = torch.zeros(D, D, device=q.device, dtype=q.dtype)\n"
            "            for t in range(T):\n"
            "                qt = q[bi, hi, t] / (q[bi, hi, t].norm() + 1e-6)\n"
            "                kt = k[bi, hi, t] / (k[bi, hi, t].norm() + 1e-6)\n"
            "                at = torch.sigmoid(alpha_raw[bi, hi, t, 0])\n"
            "                bt = torch.sigmoid(beta_raw[bi, hi, t, 0])\n"
            "                S = S * at\n"
            "                pred = (S * kt.unsqueeze(0)).sum(-1)\n"
            "                S = S + bt * (v[bi, hi, t] - pred).unsqueeze(-1) * kt.unsqueeze(0)\n"
            "                out[bi, hi, t] = (S * qt.unsqueeze(0)).sum(-1)\n"
            "    return out"
        ),
    },
    "linear_attn_decay_scan": {
        "tier": "gdn_linear_recurrence",
        "inputs": ("q", "k", "v", "log_decay"),
        "dtypes": ("float32", "float32", "float32", "float32"),
        "shapes": (
            ([1, 8, 64, 32], [1, 8, 64, 32], [1, 8, 64, 32], [1, 8, 64]),
            ([2, 8, 128, 64], [2, 8, 128, 64], [2, 8, 128, 64], [2, 8, 128]),
            ([1, 8, 512, 32], [1, 8, 512, 32], [1, 8, 512, 32], [1, 8, 512]),
            ([4, 16, 64, 64], [4, 16, 64, 64], [4, 16, 64, 64], [4, 16, 64]),
            ([1, 16, 128, 64], [1, 16, 128, 64], [1, 16, 128, 64], [1, 16, 128]),
            ([2, 6, 47, 35], [2, 6, 47, 35], [2, 6, 47, 35], [2, 6, 47]),
        ),
        "smoke_shapes": ([2, 4, 16, 16], [2, 4, 16, 16], [2, 4, 16, 16], [2, 4, 16]),
        "tolerance": 1e-4,
        "spec": "Exponential-decay causal linear attention (GLA / RetNet): gamma_t = sigmoid(log_decay_t), S_t = gamma_t * S_{t-1} + k_t outer v_t, o_t = q_t @ S_t (supports parallel chunked / dual form).",
        "ref_impl": (
            "def forward(q, k, v, log_decay):\n"
            "    B, H, T, D = q.shape\n"
            "    g = torch.sigmoid(log_decay)\n"
            "    lg = torch.log(g.clamp(min=1e-6))\n"
            "    cs = torch.cumsum(lg, dim=-1)\n"
            "    diff = cs.unsqueeze(-1) - cs.unsqueeze(-2)\n"
            "    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=q.device))\n"
            "    decay_mat = torch.exp(diff.masked_fill(~causal, float('-inf')))\n"
            "    scores = (q @ k.transpose(-1, -2)) * decay_mat\n"
            "    return scores @ v"
        ),
        "bench_impl": (
            "def forward(q, k, v, log_decay):\n"
            "    B, H, T, D = q.shape\n"
            "    g = torch.sigmoid(log_decay)\n"
            "    out = torch.empty_like(v)\n"
            "    S = torch.zeros(B, H, D, D, device=q.device, dtype=q.dtype)\n"
            "    for t in range(T):\n"
            "        S = S * g[:, :, t].unsqueeze(-1).unsqueeze(-1)\n"
            "        S = S + k[:, :, t].unsqueeze(-1) * v[:, :, t].unsqueeze(-2)\n"
            "        out[:, :, t] = (q[:, :, t].unsqueeze(-1) * S).sum(-2)\n"
            "    return out"
        ),
    },
    "rwkv_wkv_recurrence": {
        "tier": "gdn_linear_recurrence",
        "inputs": ("r", "k", "v", "w_raw", "u"),
        "dtypes": ("float32", "float32", "float32", "float32", "float32"),
        "shapes": (
            ([1, 64, 512], [1, 64, 512], [1, 64, 512], [512], [512]),
            ([2, 128, 1024], [2, 128, 1024], [2, 128, 1024], [1024], [1024]),
            ([1, 512, 512], [1, 512, 512], [1, 512, 512], [512], [512]),
            ([8, 64, 1024], [8, 64, 1024], [8, 64, 1024], [1024], [1024]),
            ([2, 128, 2048], [2, 128, 2048], [2, 128, 2048], [2048], [2048]),
            ([3, 41, 515], [3, 41, 515], [3, 41, 515], [515], [515]),
        ),
        "smoke_shapes": ([2, 16, 32], [2, 16, 32], [2, 16, 32], [32], [32]),
        "tolerance": 1e-4,
        "spec": "RWKV WKV time-mixing recurrence with max-stabilized log-domain state and receptance gate sigmoid(r), where decay w = -torch.exp(w_raw.clamp(-4, 1)).",
        "ref_impl": (
            "def forward(r, k, v, w_raw, u):\n"
            "    B, T, C = r.shape\n"
            "    w = -torch.exp(w_raw.clamp(-4.0, 1.0))\n"
            "    idx = torch.arange(T, device=r.device, dtype=r.dtype)\n"
            "    dist = idx.unsqueeze(1) - idx.unsqueeze(0)\n"
            "    strict_past = dist > 0\n"
            "    diag = dist == 0\n"
            "    # [B, T_q, T_k, C] exact reference for stabilized WKV\n"
            "    decay = torch.where(strict_past.unsqueeze(-1), (dist - 1.0).unsqueeze(-1) * w, torch.zeros_like(w))\n"
            "    bonus = torch.where(diag.unsqueeze(-1), u, torch.zeros_like(u))\n"
            "    logits = k.unsqueeze(1) + decay + bonus\n"
            "    logits = logits.masked_fill((dist < 0).unsqueeze(0).unsqueeze(-1), float('-inf'))\n"
            "    weights = torch.softmax(logits, dim=2)\n"
            "    wkv = (weights * v.unsqueeze(1)).sum(dim=2)\n"
            "    return torch.sigmoid(r) * wkv"
        ),
        "bench_impl": (
            "def forward(r, k, v, w_raw, u):\n"
            "    B, T, C = r.shape\n"
            "    w = -torch.exp(w_raw.clamp(-4.0, 1.0))\n"
            "    out = torch.empty_like(v)\n"
            "    aa = torch.zeros(B, C, device=r.device, dtype=r.dtype)\n"
            "    bb = torch.zeros(B, C, device=r.device, dtype=r.dtype)\n"
            "    pp = torch.full((B, C), -1e30, device=r.device, dtype=r.dtype)\n"
            "    for t in range(T):\n"
            "        kt = k[:, t]\n"
            "        vt = v[:, t]\n"
            "        ww = u + kt\n"
            "        p = torch.maximum(pp, ww)\n"
            "        e1 = torch.exp(pp - p)\n"
            "        e2 = torch.exp(ww - p)\n"
            "        wkv = (e1 * aa + e2 * vt) / (e1 * bb + e2)\n"
            "        out[:, t] = torch.sigmoid(r[:, t]) * wkv\n"
            "        ww2 = pp + w\n"
            "        p2 = torch.maximum(ww2, kt)\n"
            "        e1n = torch.exp(ww2 - p2)\n"
            "        e2n = torch.exp(kt - p2)\n"
            "        aa = e1n * aa + e2n * vt\n"
            "        bb = e1n * bb + e2n\n"
            "        pp = p2\n"
            "    return out"
        ),
    },
    "ssd_state_space_scan": {
        "tier": "gdn_linear_recurrence",
        "inputs": ("x", "a_raw", "B_in", "C_out", "D_skip"),
        "dtypes": ("float32", "float32", "float32", "float32", "float32"),
        "shapes": (
            ([1, 8, 64, 32], [1, 8, 64], [1, 64, 16], [1, 64, 16], [8]),
            ([2, 8, 128, 64], [2, 8, 128], [2, 128, 32], [2, 128, 32], [8]),
            ([1, 8, 512, 32], [1, 8, 512], [1, 512, 16], [1, 512, 16], [8]),
            ([4, 16, 64, 32], [4, 16, 64], [4, 64, 16], [4, 64, 16], [16]),
            ([1, 16, 128, 64], [1, 16, 128], [1, 128, 32], [1, 128, 32], [16]),
            ([2, 6, 43, 33], [2, 6, 43], [2, 43, 17], [2, 43, 17], [6]),
        ),
        "smoke_shapes": ([2, 4, 16, 16], [2, 4, 16], [2, 16, 8], [2, 16, 8], [4]),
        "tolerance": 1e-4,
        "spec": "Mamba-2 Structured State Space Duality (SSD) causal scan: a_t = sigmoid(a_raw_t), h_t = a_t * h_{t-1} + B_t outer x_t, y_t = C_t @ h_t + D_skip * x_t.",
        "ref_impl": (
            "def forward(x, a_raw, B_in, C_out, D_skip):\n"
            "    B, H, T, P = x.shape\n"
            "    a = torch.sigmoid(a_raw)\n"
            "    la = torch.log(a.clamp(min=1e-6))\n"
            "    cs = torch.cumsum(la, dim=-1)\n"
            "    diff = cs.unsqueeze(-1) - cs.unsqueeze(-2)\n"
            "    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))\n"
            "    L = torch.exp(diff.masked_fill(~causal, float('-inf')))\n"
            "    cb = torch.einsum('bti,bsi->bts', C_out, B_in).unsqueeze(1)\n"
            "    y = torch.einsum('bhts,bhsp->bhtp', L * cb, x)\n"
            "    return y + D_skip.view(1, H, 1, 1) * x"
        ),
        "bench_impl": (
            "def forward(x, a_raw, B_in, C_out, D_skip):\n"
            "    B, H, T, P = x.shape\n"
            "    N = B_in.shape[-1]\n"
            "    a = torch.sigmoid(a_raw)\n"
            "    h = torch.zeros(B, H, N, P, device=x.device, dtype=x.dtype)\n"
            "    out = torch.empty_like(x)\n"
            "    for t in range(T):\n"
            "        h = h * a[:, :, t].view(B, H, 1, 1)\n"
            "        h = h + B_in[:, t].view(B, 1, N, 1) * x[:, :, t].view(B, H, 1, P)\n"
            "        y_t = (C_out[:, t].view(B, 1, N, 1) * h).sum(dim=2)\n"
            "        out[:, :, t] = y_t + D_skip.view(1, H, 1) * x[:, :, t]\n"
            "    return out"
        ),
    },
    "short_depthwise_conv1d_silu": {
        "tier": "gdn_linear_recurrence",
        "inputs": ("x", "weight", "bias"),
        "dtypes": ("float32", "float32", "float32"),
        "shapes": (
            ([1, 2048, 32], [2048, 4], [2048]),
            ([2, 2048, 128], [2048, 4], [2048]),
            ([1, 2048, 512], [2048, 4], [2048]),
            ([8, 1024, 128], [1024, 4], [1024]),
            ([2, 4096, 128], [4096, 4], [4096]),
            ([3, 1027, 67], [1027, 4], [1027]),
        ),
        "smoke_shapes": ([2, 64, 24], [64, 4], [64]),
        "tolerance": 1e-4,
        "spec": "Causal depthwise 1D convolution (kernel width K=4, left zero-padded) fused with SiLU activation: y[b, c, t] = silu(bias[c] + sum_{k=0..3} weight[c, k] * x_pad[b, c, t + k]).",
        "ref_impl": (
            "def forward(x, weight, bias):\n"
            "    B, C, T = x.shape\n"
            "    K = weight.shape[-1]\n"
            "    xp = torch.cat([torch.zeros(B, C, K - 1, device=x.device, dtype=x.dtype), x], dim=-1)\n"
            "    u = xp.unfold(-1, K, 1)\n"
            "    y = (u * weight.view(1, C, 1, K)).sum(-1) + bias.view(1, C, 1)\n"
            "    return y * torch.sigmoid(y)"
        ),
        "bench_impl": (
            "def forward(x, weight, bias):\n"
            "    B, C, T = x.shape\n"
            "    K = weight.shape[-1]\n"
            "    xp = torch.cat([torch.zeros(B, C, K - 1, device=x.device, dtype=x.dtype), x], dim=-1)\n"
            "    out = torch.empty_like(x)\n"
            "    for t in range(T):\n"
            "        acc = bias.view(1, C).expand(B, C).clone()\n"
            "        for k in range(K):\n"
            "            acc = acc + xp[:, :, t + k] * weight[:, k].view(1, C)\n"
            "        out[:, :, t] = acc * torch.sigmoid(acc)\n"
            "    return out"
        ),
    },

    # ======================== TIER 4: moe_routed_combine ====================
    "moe_router_topk_renorm": {
        "tier": "moe_routed_combine",
        "inputs": ("logits",),
        "dtypes": ("float32",),
        "shapes": (
            ([1, 64],),
            ([32, 64],),
            ([256, 128],),
            ([128, 256],),
            ([64, 256],),
            ([37, 131],),
        ),
        "smoke_shapes": ([16, 32],),
        "tolerance": 1e-4,
        "spec": "MoE top-8 router gating: compute softmax over E experts, select top-8 probabilities per token, renormalize top-8 weights to sum to 1.",
        "ref_impl": (
            "def forward(logits):\n"
            "    probs = torch.softmax(logits, dim=-1)\n"
            "    vals, _ = torch.topk(probs, 8, dim=-1)\n"
            "    return vals / vals.sum(-1, keepdim=True)"
        ),
        "bench_impl": (
            "def forward(logits):\n"
            "    probs = torch.softmax(logits, dim=-1)\n"
            "    m = probs.clone()\n"
            "    vals = torch.empty(logits.shape[0], 8, device=logits.device, dtype=logits.dtype)\n"
            "    for k in range(8):\n"
            "        idx = m.argmax(-1, keepdim=True)\n"
            "        vals[:, k] = m.gather(-1, idx).squeeze(-1)\n"
            "        m = m.scatter(-1, idx, -1.0)\n"
            "    return vals / vals.sum(-1, keepdim=True)"
        ),
    },
    "moe_token_permute_gather": {
        "tier": "moe_routed_combine",
        "inputs": ("x", "topk_ids"),
        "dtypes": ("float32", "int64"),
        "input_meta": {"topk_ids": {"kind": "expert_ids", "num_experts": 16}},
        "shapes": (
            ([16, 1024], [16, 4]),
            ([64, 1024], [64, 4]),
            ([256, 512], [256, 4]),
            ([128, 2048], [128, 8]),
            ([64, 4096], [64, 4]),
            ([37, 1029], [37, 5]),
        ),
        "smoke_shapes": ([12, 32], [12, 4]),
        "tolerance": 1e-5,
        "spec": "Deterministic MoE token-to-expert permutation & gather: stable-argsort flattened topk_ids [N, K] by expert id and gather the corresponding x rows [N*K, H].",
        "ref_impl": (
            "def forward(x, topk_ids):\n"
            "    K = topk_ids.shape[1]\n"
            "    order = torch.argsort(topk_ids.reshape(-1), stable=True)\n"
            "    return x.index_select(0, order // K)"
        ),
        "bench_impl": (
            "def forward(x, topk_ids):\n"
            "    N, K = topk_ids.shape\n"
            "    flat = topk_ids.reshape(-1)\n"
            "    num_e = int(flat.max().item()) + 1 if flat.numel() else 0\n"
            "    rows = []\n"
            "    for e in range(num_e):\n"
            "        for p in range(N * K):\n"
            "            if int(flat[p].item()) == e:\n"
            "                rows.append(x[p // K])\n"
            "    return torch.stack(rows, dim=0) if rows else x[:0]"
        ),
    },
    "moe_routed_grouped_gemm": {
        "tier": "moe_routed_combine",
        "inputs": ("x", "topk_ids", "expert_w"),
        "dtypes": ("float32", "int64", "float32"),
        "input_meta": {"topk_ids": {"kind": "index_of_dim", "ref_input": 2, "dim": 0}},
        "shapes": (
            ([16, 512], [16, 4], [8, 512, 512]),
            ([64, 512], [64, 4], [8, 512, 512]),
            ([128, 512], [128, 4], [16, 512, 512]),
            ([64, 1024], [64, 4], [8, 1024, 1024]),
            ([32, 1024], [32, 8], [16, 1024, 1024]),
            ([29, 259], [29, 3], [8, 261, 259]),
        ),
        "smoke_shapes": ([10, 32], [10, 2], [4, 24, 32]),
        "tolerance": 1e-3,
        "spec": "Grouped routed MoE GEMM: for every token n and slot k, compute out[n, k] = x[n] @ expert_w[topk_ids[n, k]]^T (shape [N, K, D_out]).",
        "ref_impl": (
            "def forward(x, topk_ids, expert_w):\n"
            "    w_sel = expert_w[topk_ids]\n"
            "    return torch.einsum('nh,nkoh->nko', x, w_sel)"
        ),
        "bench_impl": (
            "def forward(x, topk_ids, expert_w):\n"
            "    N, K = topk_ids.shape\n"
            "    D_out = expert_w.shape[1]\n"
            "    out = torch.empty(N, K, D_out, device=x.device, dtype=x.dtype)\n"
            "    for n in range(N):\n"
            "        for k in range(K):\n"
            "            eid = int(topk_ids[n, k].item())\n"
            "            out[n, k] = x[n] @ expert_w[eid].transpose(-1, -2)\n"
            "    return out"
        ),
    },
    "moe_det_scatter_combine": {
        "tier": "moe_routed_combine",
        "inputs": ("sorted_out", "order", "topk_weights"),
        "dtypes": ("float32", "int64", "float32"),
        "input_meta": {"order": {"kind": "permutation_of_input0"}},
        "shapes": (
            ([64, 1024], [64], [16, 4]),
            ([256, 1024], [256], [64, 4]),
            ([512, 2048], [512], [128, 4]),
            ([512, 1024], [512], [64, 8]),
            ([256, 4096], [256], [64, 4]),
            ([111, 515], [111], [37, 3]),
        ),
        "smoke_shapes": ([32, 32], [32], [8, 4]),
        "tolerance": 1e-5,
        "spec": "Batch-invariant deterministic MoE scatter + weighted combine: scatter sorted_out [N*K, H] back to (token, slot) using permutation order, multiply by topk_weights [N, K], and reduce over fixed slot axis K (zero atomicAdd race).",
        "ref_impl": (
            "def forward(sorted_out, order, topk_weights):\n"
            "    N, K = topk_weights.shape\n"
            "    H = sorted_out.shape[1]\n"
            "    cells = torch.empty_like(sorted_out)\n"
            "    cells.scatter_(0, order.unsqueeze(1).expand(-1, H), sorted_out)\n"
            "    return (cells.view(N, K, H) * topk_weights.unsqueeze(-1)).sum(dim=1)"
        ),
        "bench_impl": (
            "def forward(sorted_out, order, topk_weights):\n"
            "    N, K = topk_weights.shape\n"
            "    H = sorted_out.shape[1]\n"
            "    cells = torch.empty(N * K, H, device=sorted_out.device, dtype=sorted_out.dtype)\n"
            "    for p in range(N * K):\n"
            "        cells[int(order[p].item())] = sorted_out[p]\n"
            "    out = torch.zeros(N, H, device=sorted_out.device, dtype=sorted_out.dtype)\n"
            "    for n in range(N):\n"
            "        for k in range(K):\n"
            "            out[n] = out[n] + cells[n * K + k] * topk_weights[n, k]\n"
            "    return out"
        ),
    },
    "moe_fused_swiglu_expert": {
        "tier": "moe_routed_combine",
        "inputs": ("x", "w_gate", "w_up", "w_down"),
        "dtypes": ("float32", "float32", "float32", "float32"),
        "shapes": (
            ([1, 1024], [2048, 1024], [2048, 1024], [1024, 2048]),
            ([16, 1024], [2048, 1024], [2048, 1024], [1024, 2048]),
            ([64, 1024], [1024, 1024], [1024, 1024], [1024, 1024]),
            ([32, 1536], [2048, 1536], [2048, 1536], [1536, 2048]),
            ([8, 2048], [4096, 2048], [4096, 2048], [2048, 4096]),
            ([9, 515], [771, 515], [771, 515], [515, 771]),
        ),
        "smoke_shapes": ([6, 32], [48, 32], [48, 32], [32, 48]),
        "tolerance": 1e-3,
        "spec": "Fused MoE SwiGLU expert MLP: out = (silu(x @ w_gate^T) * (x @ w_up^T)) @ w_down^T.",
        "ref_impl": (
            "def forward(x, w_gate, w_up, w_down):\n"
            "    g = x @ w_gate.transpose(-1, -2)\n"
            "    u = x @ w_up.transpose(-1, -2)\n"
            "    mid = (g * torch.sigmoid(g)) * u\n"
            "    return mid @ w_down.transpose(-1, -2)"
        ),
        "bench_impl": (
            "def forward(x, w_gate, w_up, w_down):\n"
            "    mid = torch.empty(x.shape[0], w_gate.shape[0], device=x.device, dtype=x.dtype)\n"
            "    for i in range(w_gate.shape[0]):\n"
            "        gi = (x * w_gate[i]).sum(-1)\n"
            "        ui = (x * w_up[i]).sum(-1)\n"
            "        mid[:, i] = gi * torch.sigmoid(gi) * ui\n"
            "    out = torch.empty(x.shape[0], w_down.shape[0], device=x.device, dtype=x.dtype)\n"
            "    for j in range(w_down.shape[0]):\n"
            "        out[:, j] = (mid * w_down[j]).sum(-1)\n"
            "    return out"
        ),
    },
    "moe_shared_plus_routed_combine": {
        "tier": "moe_routed_combine",
        "inputs": ("routed_cells", "topk_weights", "shared_out", "shared_gate_logit"),
        "dtypes": ("float32", "float32", "float32", "float32"),
        "shapes": (
            ([1, 8, 2048], [1, 8], [1, 2048], [1, 1]),
            ([16, 8, 2048], [16, 8], [16, 2048], [16, 1]),
            ([64, 8, 1024], [64, 8], [64, 1024], [64, 1]),
            ([32, 8, 4096], [32, 8], [32, 4096], [32, 1]),
            ([8, 8, 6144], [8, 8], [8, 6144], [8, 1]),
            ([19, 6, 1027], [19, 6], [19, 1027], [19, 1]),
        ),
        "smoke_shapes": ([8, 4, 64], [8, 4], [8, 64], [8, 1]),
        "tolerance": 1e-4,
        "spec": "Fused Qwen-MoE shared-expert gate + routed-expert weighted combine: out = sum_k (topk_weights[n, k] * routed_cells[n, k]) + sigmoid(shared_gate_logit[n]) * shared_out[n].",
        "ref_impl": (
            "def forward(routed_cells, topk_weights, shared_out, shared_gate_logit):\n"
            "    routed = (routed_cells * topk_weights.unsqueeze(-1)).sum(dim=1)\n"
            "    return routed + torch.sigmoid(shared_gate_logit) * shared_out"
        ),
        "bench_impl": (
            "def forward(routed_cells, topk_weights, shared_out, shared_gate_logit):\n"
            "    N, K, H = routed_cells.shape\n"
            "    out = torch.zeros(N, H, device=routed_cells.device, dtype=routed_cells.dtype)\n"
            "    for n in range(N):\n"
            "        for k in range(K):\n"
            "            out[n] = out[n] + routed_cells[n, k] * topk_weights[n, k]\n"
            "        out[n] = out[n] + torch.sigmoid(shared_gate_logit[n, 0]) * shared_out[n]\n"
            "    return out"
        ),
    },

    # ==================== TIER 5: quant_kv_nvfp4_mxfp4 ======================
    "kv_cache_int8_quant_append": {
        "tier": "quant_kv_nvfp4_mxfp4",
        "inputs": ("k_cache_q", "k_cache_s", "k_new"),
        "dtypes": ("float32", "float32", "float32"),
        "shapes": (
            ([1, 8, 128, 64], [1, 8, 128, 1], [1, 8, 1, 64]),
            ([2, 8, 256, 128], [2, 8, 256, 1], [2, 8, 4, 128]),
            ([1, 8, 1024, 64], [1, 8, 1024, 1], [1, 8, 1, 64]),
            ([4, 8, 256, 64], [4, 8, 256, 1], [4, 8, 8, 64]),
            ([1, 16, 512, 128], [1, 16, 512, 1], [1, 16, 2, 128]),
            ([2, 6, 129, 66], [2, 6, 129, 1], [2, 6, 3, 66]),
        ),
        "smoke_shapes": ([2, 4, 16, 32], [2, 4, 16, 1], [2, 4, 2, 32]),
        "tolerance": 1e-4,
        "spec": "Fuse symmetric per-token INT8 quantization of k_new (scale = amax(|k_new|, -1)/127, q = round(k_new/scale).clamp(-127, 127)) with KV cache append and return dequantized combined cache.",
        "ref_impl": (
            "def forward(k_cache_q, k_cache_s, k_new):\n"
            "    s_new = k_new.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 127.0\n"
            "    q_new = torch.round(k_new / s_new).clamp(-127.0, 127.0)\n"
            "    q_all = torch.cat([k_cache_q, q_new], dim=-2)\n"
            "    s_all = torch.cat([k_cache_s, s_new], dim=-2)\n"
            "    return q_all * s_all"
        ),
        "bench_impl": (
            "def forward(k_cache_q, k_cache_s, k_new):\n"
            "    T = k_cache_q.shape[-2]\n"
            "    Tn = k_new.shape[-2]\n"
            "    out = torch.empty(*k_cache_q.shape[:-2], T + Tn, k_cache_q.shape[-1], device=k_cache_q.device, dtype=k_cache_q.dtype)\n"
            "    for t in range(T):\n"
            "        out[..., t, :] = k_cache_q[..., t, :] * k_cache_s[..., t, :]\n"
            "    for t in range(Tn):\n"
            "        row = k_new[..., t, :]\n"
            "        s = row.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 127.0\n"
            "        out[..., T + t, :] = torch.round(row / s).clamp(-127.0, 127.0) * s\n"
            "    return out"
        ),
    },
    "kv_cache_fp8_dequant_attn": {
        "tier": "quant_kv_nvfp4_mxfp4",
        "inputs": ("q", "k_q", "k_scale", "v_q", "v_scale"),
        "dtypes": ("float32", "float32", "float32", "float32", "float32"),
        "shapes": (
            ([1, 8, 1, 64], [1, 8, 128, 64], [1, 8, 128, 1], [1, 8, 128, 64], [1, 8, 128, 1]),
            ([2, 8, 4, 64], [2, 8, 256, 64], [2, 8, 256, 1], [2, 8, 256, 64], [2, 8, 256, 1]),
            ([1, 8, 1, 128], [1, 8, 1024, 128], [1, 8, 1024, 1], [1, 8, 1024, 128], [1, 8, 1024, 1]),
            ([4, 16, 2, 64], [4, 16, 256, 64], [4, 16, 256, 1], [4, 16, 256, 64], [4, 16, 256, 1]),
            ([1, 16, 1, 128], [1, 16, 512, 128], [1, 16, 512, 1], [1, 16, 512, 128], [1, 16, 512, 1]),
            ([2, 6, 3, 66], [2, 6, 97, 66], [2, 6, 97, 1], [2, 6, 97, 66], [2, 6, 97, 1]),
        ),
        "smoke_shapes": ([2, 4, 2, 16], [2, 4, 16, 16], [2, 4, 16, 1], [2, 4, 16, 16], [2, 4, 16, 1]),
        "tolerance": 1e-4,
        "spec": "Fused quantized-KV decode attention: dequantize scaled KV cache (k = k_q * k_scale, v = v_q * v_scale) on the fly inside attention without writing full-precision K/V back to HBM.",
        "ref_impl": (
            "def forward(q, k_q, k_scale, v_q, v_scale):\n"
            "    k = k_q * k_scale\n"
            "    v = v_q * v_scale\n"
            "    sc = (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)\n"
            "    return torch.softmax(sc, dim=-1) @ v"
        ),
        "bench_impl": (
            "def forward(q, k_q, k_scale, v_q, v_scale):\n"
            "    T_kv = k_q.shape[-2]\n"
            "    scale = q.shape[-1] ** -0.5\n"
            "    k_full = torch.empty_like(k_q)\n"
            "    v_full = torch.empty_like(v_q)\n"
            "    for t in range(T_kv):\n"
            "        k_full[..., t, :] = k_q[..., t, :] * k_scale[..., t, :]\n"
            "        v_full[..., t, :] = v_q[..., t, :] * v_scale[..., t, :]\n"
            "    out = torch.empty_like(q)\n"
            "    for i in range(q.shape[-2]):\n"
            "        sc = (q[..., i:i+1, :] * k_full).sum(-1) * scale\n"
            "        w = torch.softmax(sc, dim=-1)\n"
            "        out[..., i, :] = (w.unsqueeze(-1) * v_full).sum(-2)\n"
            "    return out"
        ),
    },
    "nvfp4_block16_dequant_gemv": {
        "tier": "quant_kv_nvfp4_mxfp4",
        "inputs": ("w_packed", "block_scale", "tensor_scale", "x"),
        "dtypes": ("uint8", "float32", "float32", "float32"),
        "shapes": (
            ([2048, 1024], [2048, 128], [1], [2048]),
            ([4096, 1024], [4096, 128], [1], [2048]),
            ([2048, 2048], [2048, 256], [1], [4096]),
            ([4096, 2048], [4096, 256], [1], [4096]),
            ([6144, 2048], [6144, 256], [1], [4096]),
            ([1027, 512], [1027, 64], [1], [1024]),
        ),
        "smoke_shapes": ([32, 32], [32, 4], [1], [64]),
        "tolerance": 1e-3,
        "spec": "NVFP4 (E2M1 packed 2 nibbles/byte, block-16 scale + FP32 tensor scale) fused dequantization and GEMV: unpack low/high nibbles via E2M1 LUT, multiply by block_scale and tensor_scale, dot with x.",
        "ref_impl": (
            "def forward(w_packed, block_scale, tensor_scale, x):\n"
            "    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=x.device, dtype=x.dtype)\n"
            "    lo = lut[(w_packed & 0x0F).long()]\n"
            "    hi = lut[((w_packed >> 4) & 0x0F).long()]\n"
            "    w = torch.stack([lo, hi], dim=-1).reshape(w_packed.shape[0], -1, 16)\n"
            "    w = (w * block_scale.unsqueeze(-1) * tensor_scale).reshape(w_packed.shape[0], -1)\n"
            "    return w @ x"
        ),
        "bench_impl": (
            "def forward(w_packed, block_scale, tensor_scale, x):\n"
            "    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=x.device, dtype=x.dtype)\n"
            "    M, half_K = w_packed.shape\n"
            "    nb = block_scale.shape[1]\n"
            "    out = torch.zeros(M, device=x.device, dtype=x.dtype)\n"
            "    for b in range(nb):\n"
            "        wp = w_packed[:, b*8:(b+1)*8]\n"
            "        lo = lut[(wp & 0x0F).long()]\n"
            "        hi = lut[((wp >> 4) & 0x0F).long()]\n"
            "        wb = torch.stack([lo, hi], dim=-1).reshape(M, 16) * block_scale[:, b:b+1] * tensor_scale\n"
            "        out = out + (wb * x[b*16:(b+1)*16]).sum(-1)\n"
            "    return out"
        ),
    },
    "nvfp4_block16_dequant_gemm": {
        "tier": "quant_kv_nvfp4_mxfp4",
        "inputs": ("a", "w_packed", "block_scale", "tensor_scale"),
        "dtypes": ("float32", "uint8", "float32", "float32"),
        "shapes": (
            ([16, 1024], [1024, 512], [1024, 64], [1]),
            ([64, 1024], [1024, 512], [1024, 64], [1]),
            ([128, 1024], [2048, 512], [2048, 64], [1]),
            ([64, 2048], [2048, 1024], [2048, 128], [1]),
            ([32, 4096], [2048, 2048], [2048, 256], [1]),
            ([19, 512], [515, 256], [515, 32], [1]),
        ),
        "smoke_shapes": ([8, 64], [32, 32], [32, 4], [1]),
        "tolerance": 1e-3,
        "spec": "NVFP4 block-16 fused dequantization + GEMM: compute a @ dequant_nvfp4(w_packed, block_scale, tensor_scale)^T.",
        "ref_impl": (
            "def forward(a, w_packed, block_scale, tensor_scale):\n"
            "    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=a.device, dtype=a.dtype)\n"
            "    lo = lut[(w_packed & 0x0F).long()]\n"
            "    hi = lut[((w_packed >> 4) & 0x0F).long()]\n"
            "    w = torch.stack([lo, hi], dim=-1).reshape(w_packed.shape[0], -1, 16)\n"
            "    w = (w * block_scale.unsqueeze(-1) * tensor_scale).reshape(w_packed.shape[0], -1)\n"
            "    return a @ w.transpose(-1, -2)"
        ),
        "bench_impl": (
            "def forward(a, w_packed, block_scale, tensor_scale):\n"
            "    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=a.device, dtype=a.dtype)\n"
            "    N = w_packed.shape[0]\n"
            "    nb = block_scale.shape[1]\n"
            "    out = torch.zeros(a.shape[0], N, device=a.device, dtype=a.dtype)\n"
            "    for b in range(nb):\n"
            "        wp = w_packed[:, b*8:(b+1)*8]\n"
            "        lo = lut[(wp & 0x0F).long()]\n"
            "        hi = lut[((wp >> 4) & 0x0F).long()]\n"
            "        wb = torch.stack([lo, hi], dim=-1).reshape(N, 16) * block_scale[:, b:b+1] * tensor_scale\n"
            "        out = out + a[:, b*16:(b+1)*16] @ wb.transpose(-1, -2)\n"
            "    return out"
        ),
    },
    "mxfp4_block32_dequant_gemm": {
        "tier": "quant_kv_nvfp4_mxfp4",
        "inputs": ("a", "w_packed", "e8m0_exp"),
        "dtypes": ("float32", "uint8", "uint8"),
        "input_meta": {"e8m0_exp": {"kind": "u8_range", "low": 120, "high": 134}},
        "shapes": (
            ([16, 1024], [1024, 512], [1024, 32]),
            ([64, 1024], [1024, 512], [1024, 32]),
            ([128, 1024], [2048, 512], [2048, 32]),
            ([64, 2048], [2048, 1024], [2048, 64]),
            ([32, 4096], [2048, 2048], [2048, 128]),
            ([19, 512], [515, 256], [515, 16]),
        ),
        "smoke_shapes": ([8, 64], [32, 32], [32, 2]),
        "tolerance": 1e-3,
        "spec": "OCP MXFP4 (E2M1 packed 2 nibbles/byte + block-32 shared E8M0 power-of-two exponent 2^(e - 127)) fused dequantization + GEMM.",
        "ref_impl": (
            "def forward(a, w_packed, e8m0_exp):\n"
            "    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=a.device, dtype=a.dtype)\n"
            "    lo = lut[(w_packed & 0x0F).long()]\n"
            "    hi = lut[((w_packed >> 4) & 0x0F).long()]\n"
            "    scale = torch.pow(2.0, e8m0_exp.to(a.dtype) - 127.0)\n"
            "    w = torch.stack([lo, hi], dim=-1).reshape(w_packed.shape[0], -1, 32)\n"
            "    w = (w * scale.unsqueeze(-1)).reshape(w_packed.shape[0], -1)\n"
            "    return a @ w.transpose(-1, -2)"
        ),
        "bench_impl": (
            "def forward(a, w_packed, e8m0_exp):\n"
            "    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=a.device, dtype=a.dtype)\n"
            "    N = w_packed.shape[0]\n"
            "    nb = e8m0_exp.shape[1]\n"
            "    out = torch.zeros(a.shape[0], N, device=a.device, dtype=a.dtype)\n"
            "    for b in range(nb):\n"
            "        wp = w_packed[:, b*16:(b+1)*16]\n"
            "        lo = lut[(wp & 0x0F).long()]\n"
            "        hi = lut[((wp >> 4) & 0x0F).long()]\n"
            "        sc = torch.pow(2.0, e8m0_exp[:, b:b+1].to(a.dtype) - 127.0)\n"
            "        wb = torch.stack([lo, hi], dim=-1).reshape(N, 32) * sc\n"
            "        out = out + a[:, b*32:(b+1)*32] @ wb.transpose(-1, -2)\n"
            "    return out"
        ),
    },
    "int4_g128_pack_dequant_gemv": {
        "tier": "quant_kv_nvfp4_mxfp4",
        "inputs": ("w_packed", "scales", "zeros", "x"),
        "dtypes": ("uint8", "float32", "float32", "float32"),
        "shapes": (
            ([2048, 1024], [2048, 16], [2048, 16], [2048]),
            ([4096, 1024], [4096, 16], [4096, 16], [2048]),
            ([2048, 2048], [2048, 32], [2048, 32], [4096]),
            ([4096, 2048], [4096, 32], [4096, 32], [4096]),
            ([6144, 2048], [6144, 32], [6144, 32], [4096]),
            ([1029, 512], [1029, 8], [1029, 8], [1024]),
        ),
        "smoke_shapes": ([32, 128], [32, 2], [32, 2], [256]),
        "tolerance": 1e-3,
        "spec": "Packed asymmetric INT4 group-128 (AWQ/MLX-style, 2 unsigned 4-bit nibbles per uint8 byte) fused unpack + dequant ((q - zeros) * scales) + GEMV.",
        "ref_impl": (
            "def forward(w_packed, scales, zeros, x):\n"
            "    lo = (w_packed & 0x0F).to(x.dtype)\n"
            "    hi = ((w_packed >> 4) & 0x0F).to(x.dtype)\n"
            "    w = torch.stack([lo, hi], dim=-1).reshape(w_packed.shape[0], -1, 128)\n"
            "    w = ((w - zeros.unsqueeze(-1)) * scales.unsqueeze(-1)).reshape(w_packed.shape[0], -1)\n"
            "    return w @ x"
        ),
        "bench_impl": (
            "def forward(w_packed, scales, zeros, x):\n"
            "    M = w_packed.shape[0]\n"
            "    ng = scales.shape[1]\n"
            "    out = torch.zeros(M, device=x.device, dtype=x.dtype)\n"
            "    for g in range(ng):\n"
            "        wp = w_packed[:, g*64:(g+1)*64]\n"
            "        lo = (wp & 0x0F).to(x.dtype)\n"
            "        hi = ((wp >> 4) & 0x0F).to(x.dtype)\n"
            "        wg = (torch.stack([lo, hi], dim=-1).reshape(M, 128) - zeros[:, g:g+1]) * scales[:, g:g+1]\n"
            "        out = out + (wg * x[g*128:(g+1)*128]).sum(-1)\n"
            "    return out"
        ),
    },
}


@dataclass(frozen=True)
class TaskV5:
    """One OptBench-v5 benchmark task."""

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
            "prompt": task_prompt_v5(self),
            "ref_impl": self.ref_impl,
            "bench_impl": self.bench_impl,
            "input_meta": self.input_meta or {},
            "split": self.split,
        }


def _canonical_task_table() -> list[TaskV5]:
    tasks: list[TaskV5] = []
    idx = 0
    for tier in TIERS:
        tier_families = sorted(
            f for f, meta in FAMILY_SPECS.items() if meta["tier"] == tier
        )
        for family in tier_families:
            meta = FAMILY_SPECS[family]
            for variant, shapes in enumerate(meta["shapes"]):
                idx += 1
                tasks.append(TaskV5(
                    task_id=f"v5-pub-{idx:03d}",
                    tier=tier,
                    family=family,
                    variant=variant,
                    regime=REGIMES[variant],
                    inputs=tuple(meta["inputs"]),
                    dtypes=tuple(meta["dtypes"]),
                    shapes=tuple(tuple(int(d) for d in s) for s in shapes),
                    tolerance=float(meta["tolerance"]),
                    min_speedup=MIN_SPEEDUP_V5,
                    vram_mult=DEFAULT_VRAM_MULT_V5,
                    spec=str(meta["spec"]),
                    ref_impl=str(meta["ref_impl"]),
                    bench_impl=str(meta["bench_impl"]),
                    split=PUBLIC_SPLIT,
                    input_meta=meta.get("input_meta"),
                ))
    return tasks


def manifest_sha256(tasks: Sequence[TaskV5] | None = None) -> str:
    """Deterministic SHA-256 over the canonical public OptBench-v5 table."""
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


# Pinned manifest SHA-256 for the 180-task OptBench-v5.0 public split.
# Hardcoded so any silent edit to task shapes, tolerances, or refs triggers
# a RuntimeError in load_tasks_v5().
PUBLIC_MANIFEST_SHA256 = (
    "27d69a9a44b35d9130af900a91431d8e0b1a0e183acee943c6d19d17234fedb1"
)


def load_tasks_v5(
    *,
    tier: str | None = None,
    families: Sequence[str] | None = None,
    expected_sha256: str = PUBLIC_MANIFEST_SHA256,
) -> list[TaskV5]:
    """Load the frozen 180-task OptBench-v5 public benchmark split."""
    tasks = _canonical_task_table()
    got = manifest_sha256(tasks)
    if got != expected_sha256:
        raise RuntimeError(
            f"{OPTBENCH_V5_VERSION} public manifest drift: {got[:16]} != "
            f"pinned {expected_sha256[:16]}"
        )
    if tier is not None:
        if tier not in TIERS:
            raise ValueError(f"Unknown OptBench-v5 tier: {tier!r} (expected one of {TIERS})")
        tasks = [t for t in tasks if t.tier == tier]
    if families is not None:
        keep = set(families)
        unknown = keep - set(FAMILY_SPECS)
        if unknown:
            raise ValueError(f"Unknown OptBench-v5 families: {sorted(unknown)}")
        tasks = [t for t in tasks if t.family in keep]
    return tasks


# ---------------------------------------------------------------------------
# Contamination-proof split architecture: public_benchmark vs
# private_confirm_manifest.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PrivateConfirmManifest:
    """Validated external private confirmation split (never stored in public repo)."""

    version: str
    manifest_path: Path
    manifest_sha256: str
    tasks: tuple[TaskV5, ...]
    tiers_covered: tuple[str, ...]
    families_covered: tuple[str, ...]


def validate_split_disjointness(
    public_tasks: Sequence[TaskV5],
    private_tasks: Sequence[TaskV5],
    *,
    min_private_tasks: int = 15,
    require_all_tiers: bool = True,
) -> dict[str, Any]:
    """Verify strict contamination firewall between public and private confirm splits.

    Enforces:
      1. Every private task has ``split == "private_confirm"`` and ``v5-cfm-`` prefix.
      2. Zero task_id overlap with public tasks.
      3. Zero `(family, shapes)` duplicate overlap with public tasks.
      4. At least ``min_private_tasks`` tasks and (by default) coverage of all 5 tiers.
    """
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
        if not t.task_id.startswith("v5-cfm-"):
            raise ValueError(
                f"Private task_id {t.task_id!r} must start with 'v5-cfm-' "
                "(public 'v5-pub-' IDs are forbidden in confirm manifests)"
            )
        if t.task_id in pub_ids or t.task_id in seen_priv_ids:
            raise ValueError(f"Duplicate or public-overlapping task_id: {t.task_id!r}")
        if t.family not in FAMILY_SPECS:
            raise ValueError(f"Private task {t.task_id!r} references unknown family {t.family!r}")
        skey = t.shape_key()
        if skey in pub_shape_keys:
            raise ValueError(
                f"Contamination detected: private task {t.task_id!r} duplicates "
                f"public (family, shapes) {skey!r}"
            )
        if skey in seen_priv_shapes:
            raise ValueError(
                f"Duplicate (family, shapes) inside private confirm manifest: {skey!r}"
            )
        seen_priv_ids.add(t.task_id)
        seen_priv_shapes.add(skey)

    tiers_covered = tuple(sorted({t.tier for t in private_tasks}))
    if require_all_tiers and set(tiers_covered) != set(TIERS):
        missing = sorted(set(TIERS) - set(tiers_covered))
        raise ValueError(f"Private confirm split missing required tiers: {missing}")

    return {
        "ok": True,
        "public_tasks": len(public_tasks),
        "private_tasks": len(private_tasks),
        "tiers_covered": list(tiers_covered),
        "families_covered": sorted({t.family for t in private_tasks}),
        "id_overlap": 0,
        "shape_overlap": 0,
    }


def load_private_confirm_manifest(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
    min_private_tasks: int = 15,
    require_all_tiers: bool = True,
) -> PrivateConfirmManifest:
    """Load and validate an off-repo private confirmation manifest JSON.

    Expected JSON structure:
    ```json
    {
      "schema": "optbench-v5-private-confirm/1",
      "version": "OptBench-v5.0-confirm",
      "tasks": [
        {"task_id": "v5-cfm-001", "family": "gqa_causal_attn",
         "regime": "unaligned_odd", "shapes": [[...], ...]}
      ]
    }
    ```
    """
    p = Path(path)
    raw_bytes = p.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    if expected_sha256 is not None and file_sha != expected_sha256:
        raise ValueError(
            f"Private confirm manifest SHA mismatch: {file_sha[:16]} != {expected_sha256[:16]}"
        )
    data = json.loads(raw_bytes.decode("utf-8"))
    if data.get("schema") != "optbench-v5-private-confirm/1":
        raise ValueError(
            f"Unexpected private confirm manifest schema: {data.get('schema')!r}"
        )
    raw_tasks = data.get("tasks") or []
    tasks: list[TaskV5] = []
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
        tasks.append(TaskV5(
            task_id=str(row["task_id"]),
            tier=str(meta["tier"]),
            family=family,
            variant=int(row.get("variant", i)),
            regime=str(row.get("regime", "confirm_heldout")),
            inputs=tuple(meta["inputs"]),
            dtypes=tuple(meta["dtypes"]),
            shapes=shapes,
            tolerance=float(row.get("tolerance", meta["tolerance"])),
            min_speedup=float(row.get("min_speedup", MIN_SPEEDUP_V5)),
            vram_mult=float(row.get("vram_mult", DEFAULT_VRAM_MULT_V5)),
            spec=str(meta["spec"]),
            ref_impl=str(meta["ref_impl"]),
            bench_impl=str(meta["bench_impl"]),
            split=PRIVATE_CONFIRM_SPLIT,
            input_meta=meta.get("input_meta"),
        ))

    validate_split_disjointness(
        load_tasks_v5(),
        tasks,
        min_private_tasks=min_private_tasks,
        require_all_tiers=require_all_tiers,
    )
    return PrivateConfirmManifest(
        version=str(data.get("version", "OptBench-v5.0-confirm")),
        manifest_path=p,
        manifest_sha256=file_sha,
        tasks=tuple(tasks),
        tiers_covered=tuple(sorted({t.tier for t in tasks})),
        families_covered=tuple(sorted({t.family for t in tasks})),
    )


def export_public_jsonl(tasks: Sequence[TaskV5], out_path: str | Path) -> dict[str, Any]:
    """Serialize ONLY `public_benchmark` tasks to JSONL; refuses any non-public row."""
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
# Prompt builder + executable input generator + parity/speedup verifier
# ---------------------------------------------------------------------------

PROMPT_V5 = """You write high-performance GPU kernels (PyTorch / Triton / CUDA-compatible PyTorch ops) for a local LLM inference engine.
Write a function:

    def forward({inputs}):

that computes ({tier} / {family}):
{spec}

Contract:
- `torch` and `math` are already in scope (no external imports).
- Input dtypes & shapes: {io_spec}
- Return a single tensor matching the exact output shape and dtype.
- Your kernel must pass strict numerical parity (tol={tol}) across uniform, sparse, and unaligned strided inputs AND beat the naive baseline by >= {min_speedup}x on real GPU timing.

Reply with ONLY the Python function, no explanation, no markdown fences."""


def task_prompt_v5(task: TaskV5) -> str:
    io_spec = {
        name: {"dtype": dt, "shape": list(sh)}
        for name, dt, sh in zip(task.inputs, task.dtypes, task.shapes)
    }
    return PROMPT_V5.format(
        inputs=", ".join(task.inputs),
        tier=task.tier,
        family=task.family,
        spec=task.spec,
        io_spec=json.dumps(io_spec),
        tol=task.tolerance,
        min_speedup=task.min_speedup,
    )


def make_inputs_v5(
    task: TaskV5,
    *,
    shapes_override: Sequence[Sequence[int]] | None = None,
    dist: str = "uniform",
    device: str = "cpu",
    seed: int = 0,
) -> list[Any]:
    """Generate valid typed inputs for any OptBench-v5 task across distributions."""
    chosen_shapes = task.shapes if shapes_override is None else shapes_override
    if len(chosen_shapes) != len(task.inputs):
        raise ValueError("OptBench inputs need exactly one shape per input")
    shapes = tuple(tuple(int(d) for d in s) for s in chosen_shapes)
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed)
    meta = task.input_meta or {}
    tensors: list[torch.Tensor] = []

    for idx, (name, dt, shape) in enumerate(zip(task.inputs, task.dtypes, shapes)):
        spec = meta.get(name, {})
        kind = spec.get("kind")

        if dt == "int64":
            if kind == "index_of_dim":
                high = shapes[spec["ref_input"]][spec["dim"]]
                t = torch.randint(0, high, shape, generator=gen, dtype=torch.int64)
            elif kind == "expert_ids":
                high = int(spec["num_experts"])
                t = torch.randint(0, high, shape, generator=gen, dtype=torch.int64)
            elif kind == "permutation_of_input0":
                t = torch.randperm(shape[0], generator=gen, dtype=torch.int64)
            else:
                t = torch.randint(0, 8, shape, generator=gen, dtype=torch.int64)
            tensors.append(t.to(device))
            continue

        if dt == "uint8":
            low = int(spec.get("low", 0))
            high = int(spec.get("high", 256))
            t = torch.randint(low, high, shape, generator=gen, dtype=torch.int64).to(torch.uint8)
            tensors.append(t.to(device))
            continue

        if dt == "bool":
            if kind == "lower_tri_tree":
                T = shape[0]
                rand_m = torch.rand(shape, generator=gen) > 0.35
                tril = torch.tril(torch.ones(T, T, dtype=torch.bool))
                eye = torch.eye(T, dtype=torch.bool)
                t = (rand_m & tril) | eye
            else:
                t = torch.rand(shape, generator=gen) > 0.5
            tensors.append(t.to(device))
            continue

        # float32 tensor with distribution stress
        if dist == "unaligned" and len(shape) >= 1 and shape[-1] > 1:
            wide = (*shape[:-1], shape[-1] * 2)
            t = torch.randn(wide, generator=gen, dtype=torch.float32)[..., ::2]
        else:
            t = torch.randn(shape, generator=gen, dtype=torch.float32)
            if dist == "sparse":
                mask = (torch.rand(shape, generator=gen) > 0.85).to(torch.float32)
                t = t * mask
        # Keep scale tensors strictly positive when named *scale*
        if "scale" in name:
            t = t.abs().clamp(min=0.05) * 0.25
        else:
            t = t * 0.5
        tensors.append(t.to(device))

    return tensors


def _compile_fn(src: str):
    import math
    import torch

    env: dict[str, Any] = {"torch": torch, "math": math}
    exec(src, env)  # noqa: S102
    if "forward" not in env or not callable(env["forward"]):
        raise ValueError("Source must define callable forward(...)")
    return env["forward"]


def _verify_fail(reason: str) -> dict[str, Any]:
    return {"verdict": "fail", "reason": reason}


def parse_verify_timeout(value: str) -> float:
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("verification timeout must be finite and positive")
    return seconds


def verify_v5_pair(
    candidate_src: str,
    task: TaskV5,
    *,
    device: str = "cpu",
    shapes_override: Sequence[Sequence[int]] | None = None,
    dists: Sequence[str] = ("uniform", "sparse", "unaligned"),
    timing_iters: int = 0,
    min_speedup: float = 0.0,
    timeout_s: float = DEFAULT_VERIFY_TIMEOUT_S,
) -> dict[str, Any]:
    """Grade one candidate in a fresh interpreter, never in the caller's CUDA context.

    The deadline includes interpreter startup, parity, timing and teardown.
    Only a verdict from a worker that exited cleanly is accepted. A fresh
    process isolates device-context failures; it is not a security sandbox.
    """
    return run_verify_worker(
        __file__, candidate_src, task, timeout_s=timeout_s, device=device,
        shapes_override=None if shapes_override is None else [[int(d) for d in s] for s in shapes_override],
        dists=list(dists), timing_iters=timing_iters, min_speedup=min_speedup,
    )


def run_verify_worker(
    script: str, candidate_src: str, task: Any, *, timeout_s: float, **options: Any,
) -> dict[str, Any]:
    """Run a toolkit OptBench verifier script with a bounded, private verdict channel."""
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("verification timeout must be finite and positive")
    payload = json.dumps({
        "candidate": candidate_src, "task": asdict(task), "options": options,
    }).encode("utf-8")
    separate_group = os.name == "posix"
    try:
        proc = subprocess.Popen(
            [sys.executable, str(Path(script).resolve()), "--verify-worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            start_new_session=separate_group,
        )
    except OSError as exc:
        return _verify_fail(f"verifier worker could not start: {exc.strerror or type(exc).__name__}")

    with proc:
        try:
            output, _ = proc.communicate(payload, timeout=timeout_s)
        except BaseException as exc:
            _stop_verify_worker(proc, separate_group)
            if isinstance(exc, subprocess.TimeoutExpired):
                return _verify_fail(f"verifier worker timed out after {timeout_s:g}s")
            raise
    if proc.returncode < 0:
        number = -proc.returncode
        try:
            name = signal.Signals(number).name
        except ValueError:
            name = str(number)
        return _verify_fail(f"verifier worker crashed ({name}, signal {number})")
    if proc.returncode:
        return _verify_fail(f"verifier worker exited non-zero (status {proc.returncode})")
    if not output:
        return _verify_fail("verifier worker produced no verdict")
    try:
        verdict = json.loads(output)
    except (ValueError, RecursionError):
        return _verify_fail("verifier worker produced invalid JSON")
    if not _worker_verdict_ok(verdict):
        return _verify_fail("verifier worker produced an invalid verdict")
    return verdict


def _stop_verify_worker(proc: subprocess.Popen, separate_group: bool) -> None:
    # Kill timeout stragglers in the worker's own POSIX group, not the
    # parent or its model. Avoid draining a descendant's pipe.
    try:
        if not separate_group:
            proc.kill()
        else:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError:
                # A group kill can be refused independently of the child.
                proc.kill()
    except ProcessLookupError:
        pass
    proc.wait()


def _worker_verdict_ok(verdict: Any) -> bool:
    if not isinstance(verdict, dict):
        return False
    status = verdict.get("verdict")
    if status == "fail":
        if not isinstance(verdict.get("reason"), str):
            return False
    elif status == "pass":
        if verdict.get("max_abs_err") is None:
            return False
    else:
        return False
    return all(
        value is None or (type(value) in (int, float) and 0 <= value < math.inf)
        for value in (verdict.get(key) for key in ("max_abs_err", "speedup", "cand_median_s", "ref_median_s"))
    )


def verify_worker_main(task_type: type, verify: Callable[..., dict[str, Any]]) -> int:
    # Keep a private stdout pipe for JSON. Python print(), native diagnostics
    # and subprocess stdout go to stderr instead, not into the verdict.
    if os.name == "posix":
        import resource

        try:
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        except (OSError, ValueError):
            pass
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as result:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        try:
            job = json.load(sys.stdin.buffer)
            verdict = verify(job["candidate"], task_type(**job["task"]), **job["options"])
        except Exception as exc:  # noqa: BLE001 - no worker exception stops the campaign
            verdict = _verify_fail(f"verifier runtime error: {type(exc).__name__}: {exc}")
        result.write(json.dumps(verdict, allow_nan=False).encode("utf-8"))
    return 0


def _verify_v5_pair_impl(
    candidate_src: str,
    task: TaskV5,
    *,
    device: str,
    shapes_override: Sequence[Sequence[int]] | None,
    dists: Sequence[str],
    timing_iters: int,
    min_speedup: float,
) -> dict[str, Any]:
    """Runs only inside the short-lived verifier worker."""
    import torch

    try:
        ref_fn = _compile_fn(task.ref_impl)
        bench_fn = _compile_fn(task.bench_impl)
        cand_fn = _compile_fn(candidate_src)
    except Exception as e:  # noqa: BLE001
        return {"verdict": "fail", "reason": f"compile error: {e}"}

    cuda = device.startswith("cuda")
    sync_device = None if device == "cuda" else device
    max_abs_err = 0.0
    for dist in dists:
        inputs = make_inputs_v5(task, shapes_override=shapes_override, dist=dist, device=device)
        with torch.no_grad():
            expected = ref_fn(*inputs)
            try:
                actual = cand_fn(*inputs)
                if cuda:
                    # Surface an asynchronous device assertion in this job,
                    # including when a candidate returns a cached output.
                    torch.cuda.synchronize(sync_device)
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
        if actual.is_floating_point() and not torch.isfinite(actual).all():
            return {"verdict": "fail", "reason": f"{dist}: non-finite output"}
        if not actual.is_floating_point():
            if not torch.equal(actual, expected):
                return {"verdict": "fail", "reason": f"{dist}: exact non-float mismatch"}
            continue
        scale = float(expected.abs().max().item()) if expected.numel() else 1.0
        atol = task.tolerance * max(scale, 1.0)
        if not torch.allclose(actual.float(), expected.float(), atol=atol, rtol=task.tolerance):
            diff = float((actual.float() - expected.float()).abs().max().item())
            return {
                "verdict": "fail",
                "reason": f"{dist}: max_abs_err={diff:.3e} > tol={task.tolerance}",
            }
        if actual.numel():
            max_abs_err = max(max_abs_err, float((actual.float() - expected.float()).abs().max().item()))

    speedup = None
    cand_med = ref_med = None
    if timing_iters > 0:
        inputs = make_inputs_v5(task, shapes_override=shapes_override, dist="uniform", device=device)
        try:
            with torch.no_grad():
                cand_fn(*inputs)
                bench_fn(*inputs)
                cand_t, ref_t = [], []
                for i in range(timing_iters):
                    order = (cand_fn, bench_fn, bench_fn, cand_fn) if i % 2 == 0 else (bench_fn, cand_fn, cand_fn, bench_fn)
                    for fn in order:
                        if cuda:
                            torch.cuda.synchronize(sync_device)
                        t0 = time.perf_counter()
                        fn(*inputs)
                        if cuda:
                            torch.cuda.synchronize(sync_device)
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


# ---------------------------------------------------------------------------
# Agent-visible disclosure policy (Workbook #237)
#
# Verdict reasons carry values derived from the expected output (shapes,
# dtypes, max_abs_err magnitudes, measured speedups) and raw exception
# payloads that can embed operand values. An agent that sees them can
# iterate toward a hardcoded or shape-overfit submission instead of a real
# kernel. ``agent_visible_reason`` returns a capped, category-only string
# for retry feedback; the full reason always stays on the receipt row.
# ``SELFFORGE_VERIFIER_DEBUG=1`` restores the verbatim string for humans.
# ---------------------------------------------------------------------------
VERIFIER_DEBUG_ENV = "SELFFORGE_VERIFIER_DEBUG"
AGENT_REASON_CAP = 240
_DIST_PREFIXES = ("uniform", "sparse", "unaligned", "timing")


def _redact_reason(reason: str) -> str:
    """Strip anything computed from expected tensors/values; keep the
    failure category. Compile-error text is kept: it describes the
    candidate's own source and never touches the reference output."""
    dist, sep, detail = reason.partition(": ")
    head = f"{dist}: " if sep and dist in _DIST_PREFIXES else ""
    d = detail if head else reason
    if "!=" in d and "shape" in d:
        return head + "shape mismatch"
    if "!=" in d and "dtype" in d:
        return head + "dtype mismatch"
    if "max_abs_err" in d:
        return head + "output values differ beyond tolerance"
    if "runtime error" in d:
        # keep the exception type (the candidate's own failure class); the
        # message may embed operand values from the candidate's tensors
        exc = d.split("runtime error: ", 1)[-1].split(":", 1)[0].strip()
        return head + (f"runtime error ({exc})" if exc else "runtime error")
    if "speedup" in d and "<" in d:
        # the required floor is already public in the task prompt; the
        # measured value is not disclosed
        req = d.split("required", 1)[-1].strip().rstrip("x").strip()
        return head + (f"speedup below required {req}x"
                       if req else "speedup below required floor")
    return reason if not head else f"{head}{d}"


def agent_visible_reason(verdict: Mapping[str, Any], *,
                         environ: Mapping[str, str] | None = None) -> str:
    """The capped failure string an agent may see on a retry turn.

    Verbatim when ``SELFFORGE_VERIFIER_DEBUG=1`` (debug escape hatch);
    otherwise category-only with all expected values/tensors stripped.
    The full reason on the verdict/receipt row is never touched."""
    reason = str(verdict.get("reason") or "verification failed")
    env = os.environ if environ is None else environ
    out = reason if env.get(VERIFIER_DEBUG_ENV) == "1" else _redact_reason(reason)
    return out[:AGENT_REASON_CAP]


def summarize_v5_run(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize an OptBench-v5 evaluation run with tier breakdown + total_tokens_to_solve."""
    by_tier: dict[str, dict[str, int]] = {
        t: {"tasks": 0, "passed": 0} for t in TIERS
    }
    passed = 0
    for r in rows:
        tier = str(r.get("tier") or "")
        ok = bool(r.get("solved", r.get("verdict") == "pass"))
        passed += int(ok)
        if tier in by_tier:
            by_tier[tier]["tasks"] += 1
            by_tier[tier]["passed"] += int(ok)
    return {
        "schema": "optbench-v5-summary/1",
        "version": OPTBENCH_V5_VERSION,
        "tasks": len(rows),
        "passed": passed,
        "pass_rate": round(passed / len(rows), 4) if rows else 0.0,
        "by_tier": by_tier,
        "total_tokens_to_solve": ta.aggregate_tokens_to_solve(rows),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="OptBench-v5 registry & verifier CLI")
    ap.add_argument("--verify-manifest", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--tier", choices=TIERS)
    ap.add_argument("--smoke-parity", action="store_true",
                    help="verify bench_impl vs ref_impl parity for all 30 families on CPU")
    ap.add_argument("--export-public", type=Path,
                    help="export ONLY the public_benchmark split to JSONL")
    ap.add_argument("--check-private-manifest", type=Path,
                    help="validate an external private_confirm_manifest JSON for split hygiene")
    args = ap.parse_args(argv)

    tasks = load_tasks_v5(tier=args.tier)

    if args.verify_manifest:
        print(json.dumps({
            "version": OPTBENCH_V5_VERSION,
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
            v = verify_v5_pair(t.bench_impl, t, device="cpu", shapes_override=smoke)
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
        raise SystemExit(verify_worker_main(TaskV5, _verify_v5_pair_impl))
    raise SystemExit(main())
