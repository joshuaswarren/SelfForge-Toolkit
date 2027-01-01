#!/usr/bin/env python3
"""Advanced Adapter & Model Souping Toolkit + Zero-Cost Evaluator CLI (#15594).

Builds cleanly on ``scripts/moe_soup.py``, ``scripts/rl_release_gate.py`` (#89),
``scripts/dwm_curvature_lib.py`` (#90), and ``scripts/preference_train.py`` (#94)
to provide zero-training-cost post-training souping levers for both full-weight
state dicts and PEFT LoRA adapters:

1. **TIES-Merging** (Yadav et al., NeurIPS 2023): Trim noisy low-magnitude
   deltas, Elect weighted consensus sign, Disjoint Merge agreeing coordinates.
   Supports layer-index scoping (e.g. Qwen4-35B-A3B's 10 full-attention layers
   ``{3, 7, 11, 15, 19, 23, 27, 31, 35, 39}``) so sign-flipping RL noise is
   stripped before blending.
2. **DARE-TIES** (Yu et al., ICML 2024): Deterministic seeded Bernoulli drop
   with ``1 / (1 - p)`` unbiased rescaling on non-anchor deltas before TIES.
3. **Model Breadcrumbs** (Davari & Belilovsky, ECCV 2024): Double-sided mask
   removing both noisy small tails (bottom ``beta``) and extreme RL outlier
   spikes (top ``gamma``) that drive BPB regressions.
4. **SLERP** (Spherical Linear Interpolation): Exact FP64 spherical geodesic
   interpolation per tensor preserving weight norms across orthogonal deltas.
5. **Per-Layer / Layer-Type Differential Souping**: Independent blend weights
   (``alpha``) by semantic layer type (``full_attn_q``, ``full_attn_k``,
   ``full_attn_v``, ``full_attn_o``, ``moe_router``, ``moe_expert``,
   ``linear_attn``, ``mlp``, ``embed_head``) plus per-layer-index overrides.
6. **Curvature-DWM-Guided Delta Souping**: Projects RL deltas through the
   damped inverse benign input Hessian ``(H_b + rho * mean(diag(H_b)) * I)^{-1}``
   via ``dwm_curvature_lib.solve_damped_cholesky`` so high-curvature benign
   Python/language directions are protected while low-curvature kernel gains
   pass through.
7. **Exact LoRA Delta-Space Merging**: Avoids naive ``A/B`` cross-term
   corruption by forming ``Delta W = (alpha / r) * (B @ A)`` per target module,
   applying any merge algorithm above, and re-factorizing via truncated SVD
   back to a drop-in PEFT ``(lora_A, lora_B)`` adapter (or exact rank-concat
   linear soup matching Gen-7's ``r=64, alpha=128`` recipe bit-for-bit).
8. **Zero-Cost Adapter Soup Evaluator CLI**: The default ``--grid exact``
   materializes the single zero-loss rank-concat candidate; the research
   sweeps (``--grid default``: Uniform, Curvature-DWM, TIES, DARE-TIES,
   Breadcrumbs, SLERP, Layer-Typed, SWUDI; ``--grid ties-micro``) remain
   available explicitly, evaluating over held-out SFT + RL adapters and
   promoting ONLY if strictly beating the prior flagship incumbent with zero
   regressions on any guard metric.

Usage:
    # Default (--grid exact): ONE zero-loss exact rank-concat soup candidate on
    # CPU from SFT + RL adapters (plain LoRA; no SVD, no rank truncation). With
    # equal-rank/equal-alpha parents it matches the Gen-7 ``r=64, alpha=128``
    # recipe bit-for-bit; heterogeneous parent ranks/alphas are merged exactly
    # by scaling each concatenated B block to its own alpha/r ratio, and the
    # saved PEFT config records the matching ``r`` / ``lora_alpha``.
    python3 scripts/adapter_soup_lab.py \
        --sft /path/to/sft_adapter --rl /path/to/rl_adapter \
        --out-dir /tmp/gen7-soup-grid --build-grid-only

    # Legacy research sweeps remain available explicitly:
    #   --grid default     the original 9-candidate research sweep (SVD re-factorization)
    #   --grid ties-micro  the 24-candidate TIES/Breadcrumbs-TIES micro-sweep
    # Evaluate every candidate via a live GPU eval command and enforce zero-regression gate
    python3 scripts/adapter_soup_lab.py \
        --sft /path/to/sft_adapter --rl /path/to/rl_adapter \
        --out-dir /tmp/gen7-soup-sweep --grid default \
        --incumbent-metrics incumbent.json --sft-metrics sft.json \
        --eval-cmd "python3 eval_adapter.py --adapter {adapter_dir}"
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dwm_curvature_lib as dwm  # noqa: E402

StateDict = Mapping[str, torch.Tensor]

# Qwen4-35B-A3B (40 layers, 3:1 GDN-to-full-attention hybrid): the 10 full-attention layers.
QWEN4_FULL_ATTN_LAYERS: frozenset[int] = frozenset({3, 7, 11, 15, 19, 23, 27, 31, 35, 39})

_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")

LAYER_TYPES: tuple[str, ...] = (
    "full_attn_q",
    "full_attn_k",
    "full_attn_v",
    "full_attn_o",
    "linear_attn",
    "moe_router",
    "moe_expert",
    "mlp",
    "embed_head",
    "other",
)

# Default layer-type differential RL weights: preserve Q/K routing stability,
# router gates, and embeddings while giving V/O value-writing projections higher
# RL capacity (aligned with MoE attention-only post-training findings).
DEFAULT_LAYER_TYPE_RL_WEIGHTS: dict[str, float] = {
    "full_attn_q": 0.15,
    "full_attn_k": 0.10,
    "full_attn_v": 0.30,
    "full_attn_o": 0.25,
    "linear_attn": 0.0,
    "moe_router": 0.0,
    "moe_expert": 0.05,
    "mlp": 0.15,
    "embed_head": 0.0,
    "other": 0.10,
}


# ---------------------------------------------------------------------------
# Tensor key classification & validation helpers
# ---------------------------------------------------------------------------

def extract_layer_index(key: str) -> int | None:
    """Return integer transformer layer index from a tensor/module key, or None."""
    m = _LAYER_IDX_RE.search(key)
    return int(m.group(1)) if m else None


def classify_tensor_key(key: str) -> str:
    """Classify a state-dict or PEFT LoRA key into a canonical layer type."""
    low = key.lower()
    if any(tok in low for tok in ("embed_tokens", "lm_head", "wte", "wpe")):
        return "embed_head"
    if any(tok in low for tok in ("linear_attn", "gdn", "deltanet", "conv1d")):
        return "linear_attn"
    if any(tok in low for tok in ("self_attn", ".attn.")):
        if "q_proj" in low or ".q." in low:
            return "full_attn_q"
        if "k_proj" in low or ".k." in low:
            return "full_attn_k"
        if "v_proj" in low or ".v." in low:
            return "full_attn_v"
        if "o_proj" in low or ".o." in low:
            return "full_attn_o"
    if any(tok in low for tok in ("mlp.gate.", "mlp.gate_weight", ".router.", "block_sparse_moe.gate")):
        return "moe_router"
    if re.search(r"(?:^|\.)gate\.(?:weight|lora_)", low) and "gate_proj" not in low:
        return "moe_router"
    if any(tok in low for tok in ("experts.", "shared_expert")):
        return "moe_expert"
    if any(tok in low for tok in ("gate_proj", "up_proj", "down_proj", ".mlp.")):
        return "mlp"
    if any(tok in low for tok in ("layernorm", "rmsnorm", "input_layernorm", "post_attention_layernorm", ".norm.")):
        return "embed_head"
    return "other"


def _validate_same_schema(state_dicts: Sequence[StateDict]) -> list[str]:
    if not state_dicts:
        raise ValueError("Expected at least one state dict")
    keys = list(state_dicts[0].keys())
    key_set = set(keys)
    for idx, sd in enumerate(state_dicts[1:], start=1):
        if set(sd.keys()) != key_set:
            only0 = sorted(key_set - set(sd.keys()))[:5]
            onlyi = sorted(set(sd.keys()) - key_set)[:5]
            raise ValueError(
                f"state dict #{idx} keys differ: missing={only0}, extra={onlyi}"
            )
        for k in keys:
            a, b = state_dicts[0][k], sd[k]
            if a.shape != b.shape:
                raise ValueError(f"{k}: shape mismatch {tuple(a.shape)} vs {tuple(b.shape)}")
            if a.dtype != b.dtype:
                raise ValueError(f"{k}: dtype mismatch {a.dtype} vs {b.dtype}")
            if not a.is_floating_point():
                if not torch.equal(a, b):
                    raise ValueError(f"{k}: non-float tensor differs; refusing to average")
            else:
                if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
                    raise ValueError(f"{k}: non-finite values detected")
    for k in keys:
        a = state_dicts[0][k]
        if a.is_floating_point() and not torch.isfinite(a).all():
            raise ValueError(f"{k}: non-finite values in state dict #0")
    return keys


def _in_layer_scope(key: str, layer_indices: frozenset[int] | None) -> bool:
    if layer_indices is None:
        return True
    idx = extract_layer_index(key)
    return idx is not None and idx in layer_indices


def _normalize_weights(weights: Sequence[float], n: int) -> list[float]:
    if len(weights) != n:
        raise ValueError(f"Expected {n} weights, got {len(weights)}")
    # a bool is not a weight: float(True) is 1.0 and would silently scale a
    # model by its truthiness
    if any(isinstance(w, bool) for w in weights):
        raise ValueError(f"Weights must be numbers, not bools, got {weights!r}")
    if any(isinstance(w, bool) for w in weights):
        raise ValueError(f"Weights must be numbers, not bools, got {weights!r}")
    try:
        vals = [float(w) for w in weights]
    except OverflowError:
        # a JSON whole number past the float range is not a weight we can scale by
        raise ValueError(f"Weights must be finite and >= 0, got {weights!r}") from None
    if any(not math.isfinite(w) or w < 0.0 for w in vals):
        raise ValueError(f"Weights must be finite and >= 0, got {weights!r}")
    total = sum(vals)
    if not math.isfinite(total):
        peak = max(vals)
        vals = [w / peak for w in vals]
        total = sum(vals)
    if total <= 0.0:
        raise ValueError("Sum of weights must be > 0")
    return [w / total for w in vals]


# ---------------------------------------------------------------------------
# Exact LoRA adapter <-> effective Delta-W conversion + rank-concat soup
# ---------------------------------------------------------------------------

def is_lora_state_dict(sd: StateDict) -> bool:
    """True when the state dict consists of PEFT LoRA A/B weight pairs."""
    has_a = any(".lora_A." in k for k in sd)
    has_b = any(".lora_B." in k for k in sd)
    return has_a and has_b


def validate_plain_lora_config(cfg: Mapping[str, Any], *, source: str = "adapter") -> None:
    """Refuse PEFT configs whose scaling/layout the plain-LoRA soup does not implement.

    The exact concat soup and the delta-space merges assume PEFT's plain LoRA
    convention ``Delta W = (lora_alpha / r) * B @ A`` with ONE global rank and
    alpha per adapter. Configs that change that contract would make a souped
    adapter mean something different once reloaded by PEFT, so they fail closed:

    * ``peft_type`` other than ``LORA`` (e.g. IA3 rescaling vectors) — the
      ``lora_A``/``lora_B`` tensors would not be B@A factors at all.
    * ``use_rslora`` — scaling becomes ``alpha / sqrt(r)`` instead of ``alpha / r``.
    * ``use_dora`` — adds a magnitude vector that plain B@A souping ignores.
    * non-empty ``rank_pattern`` / ``alpha_pattern`` — per-module rank/alpha
      overrides; a single saved ``r`` / ``lora_alpha`` could not reproduce the merge.
    * non-empty ``layer_replication`` — replicated modules share reshaped
      weights that this lab does not model.
    """
    peft_type = cfg.get("peft_type")
    if peft_type is not None and str(peft_type).upper() != "LORA":
        raise ValueError(
            f"{source}: peft_type {peft_type!r} is not plain LoRA; refusing to soup")
    if bool(cfg.get("use_rslora", False)):
        raise ValueError(
            f"{source}: use_rslora=true scales by alpha/sqrt(r), which the "
            f"plain-LoRA soup (alpha/r) does not implement")
    if bool(cfg.get("use_dora", False)):
        raise ValueError(
            f"{source}: use_dora=true adds magnitude vectors that plain-LoRA "
            f"B@A souping does not implement")
    for pattern in ("rank_pattern", "alpha_pattern", "layer_replication"):
        if cfg.get(pattern):
            raise ValueError(
                f"{source}: non-empty {pattern} is a per-module rank/alpha/layout "
                f"pattern the plain-LoRA soup does not implement")


def lora_parent_rank(sd: StateDict) -> int:
    """The single LoRA rank of an adapter, read from its tensors.

    Raises when the adapter mixes per-module ranks (PEFT ``rank_pattern``):
    rank-concat and the saved single-``r`` config could not stay consistent.
    """
    ranks = {int(sd[ka].shape[0]) for _, ka, _ in _lora_pairs(sd)}
    if len(ranks) != 1:
        raise ValueError(
            f"mixed per-module LoRA ranks {sorted(ranks)} (rank_pattern) are "
            f"not supported: a single saved r could not match the tensors")
    return ranks.pop()


def _lora_pairs(sd: StateDict) -> list[tuple[str, str, str]]:
    """Return sorted list of ``(module_prefix, key_A, key_B)`` tuples."""
    pairs: list[tuple[str, str, str]] = []
    for k in sorted(sd.keys()):
        if ".lora_A." in k:
            kb = k.replace(".lora_A.", ".lora_B.")
            if kb not in sd:
                raise ValueError(f"Missing matching lora_B key for {k!r}")
            prefix = k.split(".lora_A.", 1)[0]
            pairs.append((prefix, k, kb))
    if not pairs:
        raise ValueError("No .lora_A. / .lora_B. tensor pairs found")
    if len({prefix for prefix, _, _ in pairs}) != len(pairs):
        raise ValueError("multiple LoRA adapter pairs for the same module")
    paired = {k for _, ka, kb in pairs for k in (ka, kb)}
    orphan_b = sorted(k for k in sd if ".lora_B." in k and k not in paired)
    if orphan_b:
        raise ValueError(f"lora_B without matching lora_A: {orphan_b[:5]}")
    # PEFT writes a frozen copy of the wrapped base weight as
    # ``<module>.base_layer.weight`` when it saves an adapter (e.g. for an
    # lm_head target). That tensor is not adapter data: the adapter always
    # loads onto a real base model that already supplies it, so dropping it
    # is correct rather than silent loss. Trained extras land under
    # ``modules_to_save.*`` keys, which still trip the strict error below.
    non_lora = sorted(k for k in sd if k not in paired and ".base_layer." not in k)
    if non_lora:
        raise ValueError(
            f"LoRA state dict has non-LoRA tensors that delta conversion would "
            f"silently drop: {non_lora[:5]}")
    return pairs


def lora_to_effective_deltas(
    sd: StateDict,
    *,
    lora_alpha: float,
    r: int | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, Any]]]:
    """Compute exact FP64 effective weight deltas ``Delta W = (alpha / r) * B @ A``.

    Returns ``(deltas_by_prefix, meta_by_prefix)``.
    """
    deltas: dict[str, torch.Tensor] = {}
    meta: dict[str, dict[str, Any]] = {}
    for prefix, ka, kb in _lora_pairs(sd):
        A = sd[ka]
        B = sd[kb]
        rank = int(r) if r is not None else int(A.shape[0])
        if r is not None and rank != int(A.shape[0]):
            raise ValueError(f"{prefix}: r={rank} does not match A rank {int(A.shape[0])}")
        if A.shape[0] != B.shape[1]:
            raise ValueError(f"{prefix}: rank mismatch A={tuple(A.shape)} vs B={tuple(B.shape)}")
        scale = float(lora_alpha) / float(rank)
        dW = (B.to(torch.float64) @ A.to(torch.float64)) * scale
        deltas[prefix] = dW
        meta[prefix] = {
            "key_A": ka,
            "key_B": kb,
            "dtype": A.dtype,
            "in_rank": int(A.shape[0]),
            "out_dim": int(B.shape[0]),
            "in_dim": int(A.shape[1]),
        }
    return deltas, meta


def effective_deltas_to_lora(
    deltas: Mapping[str, torch.Tensor],
    meta: Mapping[str, Mapping[str, Any]],
    *,
    target_rank: int,
    lora_alpha: float,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Re-factorize effective ``Delta W`` back to PEFT ``(lora_A, lora_B)`` via SVD.

    Because ``(alpha / r) * B_new @ A_new = U_r diag(S_r) Vh_r``, we absorb
    ``sqrt(S_r)`` symmetrically into ``A_new`` and ``B_new`` (scaled by
    ``sqrt(r / alpha)``) for well-conditioned downstream merging.
    Returns ``(lora_state_dict, per_module_fro_error_pct)``.
    """
    if target_rank <= 0:
        raise ValueError(f"target_rank must be > 0, got {target_rank}")
    if lora_alpha <= 0.0:
        raise ValueError(f"lora_alpha must be > 0, got {lora_alpha}")

    out: dict[str, torch.Tensor] = {}
    err_pct: dict[str, float] = {}
    inv_scale_sqrt = math.sqrt(float(target_rank) / float(lora_alpha))

    for prefix, dW in deltas.items():
        m = meta[prefix]
        dW64 = dW.to(torch.float64)
        U, S, Vh = torch.linalg.svd(dW64, full_matrices=False)
        k = min(int(target_rank), int(S.shape[0]))
        U_k = U[:, :k]
        S_k = S[:k]
        Vh_k = Vh[:k, :]

        # Pad with zeros if target_rank > min(d_out, d_in)
        sqrt_s = torch.sqrt(S_k.clamp(min=0.0)) * inv_scale_sqrt
        A_k = sqrt_s.unsqueeze(1) * Vh_k
        B_k = U_k * sqrt_s.unsqueeze(0)

        if k < target_rank:
            A_full = torch.zeros((target_rank, dW64.shape[1]), dtype=torch.float64)
            B_full = torch.zeros((dW64.shape[0], target_rank), dtype=torch.float64)
            A_full[:k, :] = A_k
            B_full[:, :k] = B_k
            A_k, B_k = A_full, B_full

        recon = (B_k @ A_k) * (float(lora_alpha) / float(target_rank))
        denom = float(torch.linalg.norm(dW64).item())
        err = float(torch.linalg.norm(dW64 - recon).item()) / max(denom, 1e-12) * 100.0
        err_pct[prefix] = round(err, 5)

        dtype = m["dtype"]
        out[m["key_A"]] = A_k.to(dtype=dtype).contiguous()
        out[m["key_B"]] = B_k.to(dtype=dtype).contiguous()

    return out, err_pct


def _validate_concat_lora_parents(parent_sds: Sequence[StateDict]) -> None:
    """Refuse parent adapters the exact rank-concat cannot merge faithfully.

    Rejects: different target-module sets (incompatible bases / layouts),
    inconsistent A/B shapes or dtypes across parents, orphan or auxiliary
    (non-LoRA) tensors, and non-floating tensors. Parent RANKS may differ —
    unequal parent ranks are supported and concatenated.
    """
    if len(parent_sds) < 2:
        raise ValueError("concat soup needs at least two parent adapters")
    base_keys = set(parent_sds[0].keys())
    for idx, sd in enumerate(parent_sds[1:], start=1):
        keys_i = set(sd.keys())
        if keys_i != base_keys:
            missing = sorted(base_keys - keys_i)[:5]
            extra = sorted(keys_i - base_keys)[:5]
            raise ValueError(
                f"incompatible parent layouts: adapter #{idx} target modules "
                f"differ from adapter #0 (missing={missing}, extra={extra})")
    for sd in parent_sds:
        lora_parent_rank(sd)
    for prefix, ka, kb in _lora_pairs(parent_sds[0]):
        a0, b0 = parent_sds[0][ka], parent_sds[0][kb]
        if not (a0.is_floating_point() and b0.is_floating_point()):
            raise ValueError(f"{prefix}: LoRA A/B tensors must be floating point")
        for idx, sd in enumerate(parent_sds[1:], start=1):
            ai, bi = sd[ka], sd[kb]
            if ai.shape[1] != a0.shape[1] or bi.shape[0] != b0.shape[0]:
                raise ValueError(
                    f"{prefix}: incompatible base shapes across parents: "
                    f"A{tuple(a0.shape)} vs A{tuple(ai.shape)}, "
                    f"B{tuple(b0.shape)} vs B{tuple(bi.shape)} (adapter #{idx})")
            if ai.shape[0] != bi.shape[1]:
                raise ValueError(
                    f"{prefix}: adapter #{idx} rank mismatch A={tuple(ai.shape)} "
                    f"vs B={tuple(bi.shape)}")
            if ai.dtype != a0.dtype or bi.dtype != b0.dtype:
                raise ValueError(
                    f"{prefix}: dtype mismatch across parents "
                    f"({a0.dtype}/{b0.dtype} vs {ai.dtype}/{bi.dtype}); the exact "
                    f"concat requires one shared dtype")


def concat_lora_output_config(
    parent_ranks: Sequence[int],
    parent_alphas: Sequence[float],
) -> tuple[int, float]:
    """The ``(r, lora_alpha)`` a saved rank-concat adapter must carry.

    The soup keeps the SFT parent's scale ratio ``s = alpha_sft / r_sft`` as the
    output ``alpha / r`` ratio, so ``r_out = sum(r_i)`` and
    ``alpha_out = s * r_out``. With equal-rank ``r`` equal-alpha ``a`` parents
    that is the Gen-7 ``(2r, 2a)`` recipe. ``alpha_out`` may be fractional for
    odd heterogeneous combinations; callers write an int when it is integral.
    """
    ranks = [int(r) for r in parent_ranks]
    alphas = [float(a) for a in parent_alphas]
    if len(ranks) != len(alphas):
        raise ValueError("parent_ranks and parent_alphas length must match")
    if len(ranks) < 2:
        raise ValueError("concat output config needs at least two parents")
    if any(isinstance(r, bool) or r <= 0 for r in ranks):
        raise ValueError(f"parent ranks must be positive, got {parent_ranks!r}")
    if any(isinstance(a, bool) or not math.isfinite(a) or a <= 0.0 for a in alphas):
        raise ValueError(f"parent alphas must be finite and > 0, got {parent_alphas!r}")
    r_out = sum(ranks)
    alpha_out = (alphas[0] / ranks[0]) * r_out
    return r_out, alpha_out


def concat_lora_soup(
    sft_sd: StateDict,
    rl_sd: StateDict,
    *,
    w_sft: float = 0.80,
    layer_indices: frozenset[int] | None = None,
    extra_rl_sds: Sequence[StateDict] | None = None,
    parent_alphas: Sequence[float] | None = None,
) -> dict[str, torch.Tensor]:
    """Exact rank-concatenated linear LoRA soup (zero SVD loss).

    Concatenates ``lora_A`` along rank dim 0 and scales ``lora_B`` blocks along
    rank dim 1. With equal-rank ``r``, equal-alpha parents the resulting
    ``r_out = 2*r``, ``alpha_out = 2*alpha`` adapter reproduces
    ``w_sft * dW_sft + (1 - w_sft) * dW_rl`` up to floating-point rounding
    (the same factor layout as Gen-7 ``build_soup.py``).

    * ``extra_rl_sds``: further RL checkpoints, each weighted
      ``(1 - w_sft) / n_rl`` (the same weighting the ``linear`` research
      candidate applies to ``--extra-rl``).
    * ``parent_alphas``: each parent's PEFT ``lora_alpha`` (SFT first). When
      given, every concatenated B block is scaled by
      ``w_i * (alpha_i / r_i) / (alpha_sft / r_sft)`` so unequal parent ranks
      AND alphas merge exactly. When ``None`` (historical two-way calls),
      parents are assumed to share one alpha/r ratio, i.e. blocks are scaled by
      ``w_i`` only. The SFT ratio defines the output config — see
      :func:`concat_lora_output_config` — so out-of-scope modules keep the
      exact SFT delta under the saved config.
    * ``layer_indices``: only these transformer layers are souped; every other
      module keeps the exact SFT delta, expressed as ``[A_sft; 0]`` /
      ``[B_sft | 0]`` at the concatenated rank so the saved single-``r`` config
      stays loadable by real PEFT.
    """
    if isinstance(w_sft, bool) or not (0.0 <= w_sft <= 1.0 and math.isfinite(w_sft)):
        raise ValueError(f"w_sft must be in [0, 1], got {w_sft!r}")
    parents = [sft_sd, rl_sd, *(extra_rl_sds or [])]
    n = len(parents)
    _validate_concat_lora_parents(parents)
    if parent_alphas is None:
        ratios: list[float | None] = [None] * n
    else:
        if len(parent_alphas) != n:
            raise ValueError(
                f"parent_alphas length must match the parent count ({n}), "
                f"got {parent_alphas!r}")
        for a in parent_alphas:
            if isinstance(a, bool) or not math.isfinite(float(a)) or float(a) <= 0.0:
                raise ValueError(f"parent alphas must be finite and > 0, got {parent_alphas!r}")
        parent_ranks = [lora_parent_rank(sd) for sd in parents]
        ratios = [float(a) / r for a, r in zip(parent_alphas, parent_ranks)]
    s_out = ratios[0]
    w_rl_each = (1.0 - float(w_sft)) / (n - 1)
    weights = [float(w_sft)] + [w_rl_each] * (n - 1)
    out: dict[str, torch.Tensor] = {}
    for prefix, ka, kb in _lora_pairs(sft_sd):
        As = [sd[ka] for sd in parents]
        Bs = [sd[kb] for sd in parents]
        r_out = sum(int(A.shape[0]) for A in As)
        if not _in_layer_scope(prefix, layer_indices):
            # Outside the scoped modules the full SFT delta is retained, not
            # the w_sft blend. It is expressed in the concatenated rank
            # ([A_sft; 0] / [B_sft | 0]) so every module shares r_out and the
            # saved single-r config stays loadable by real PEFT; alpha_out /
            # r_out equals the SFT alpha/r ratio, so the reconstructed delta
            # is the exact SFT delta.
            a0, b0 = As[0], Bs[0]
            pad_rows = r_out - int(a0.shape[0])
            out[ka] = torch.cat(
                [a0, a0.new_zeros((pad_rows, a0.shape[1]))], dim=0).contiguous()
            out[kb] = torch.cat(
                [b0, b0.new_zeros((b0.shape[0], pad_rows))], dim=1).contiguous()
            continue
        out[ka] = torch.cat(As, dim=0).contiguous()
        blocks = []
        for B, w, ratio in zip(Bs, weights, ratios):
            factor = w * (1.0 if ratio is None else ratio / s_out)
            # PyTorch scalar mul uses FP32 opmath for FP16/BF16 without materializing a wide B.
            blocks.append(B * factor)
        out[kb] = torch.cat(blocks, dim=1).contiguous()
    return out


# ---------------------------------------------------------------------------
# Core souping & merging algorithms (operate on delta or full-weight dicts)
# ---------------------------------------------------------------------------

def _merge_linear_tensor(
    tensors: Sequence[torch.Tensor],
    ws: Sequence[float],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """In-place FP64 weighted sum for one tensor."""
    acc = torch.zeros_like(tensors[0], dtype=torch.float64)
    for t, w in zip(tensors, ws):
        if w != 0.0:
            acc.add_(t.to(torch.float64), alpha=w)
    return acc.to(dtype=out_dtype)


def merge_linear(
    state_dicts: Sequence[StateDict],
    weights: Sequence[float],
    *,
    layer_indices: frozenset[int] | None = None,
    anchor_idx: int = 0,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Weighted linear soup ``sum_i w_i * sd[i]`` with optional layer scoping."""
    keys = _validate_same_schema(state_dicts)
    if type(anchor_idx) is not int or anchor_idx not in range(len(state_dicts)):
        raise ValueError(f"anchor_idx must name a checkpoint at index 0 to {len(state_dicts) - 1}, got {anchor_idx!r}")
    ws = _normalize_weights(weights, len(state_dicts))
    out: dict[str, torch.Tensor] = {}
    merged_keys = 0
    for k in keys:
        t0 = state_dicts[anchor_idx][k]
        if not t0.is_floating_point() or not _in_layer_scope(k, layer_indices):
            out[k] = t0.clone()
            continue
        out[k] = _merge_linear_tensor([sd[k] for sd in state_dicts], ws, t0.dtype)
        merged_keys += 1
    return out, {"method": "linear", "weights": ws, "merged_keys": merged_keys, "total_keys": len(keys)}


def _validate_density(density: float) -> float:
    # True == 1.0 numerically, so a bool density would silently mean "keep all"
    if isinstance(density, bool) or not (0.0 < density <= 1.0):
        raise ValueError(f"density must be in (0, 1], got {density!r}")
    return float(density)


def _trim_tensor_inplace(delta: torch.Tensor, density: float) -> torch.Tensor:
    """In-place top-``density`` magnitude trim; computes ``abs`` once and avoids copies."""
    density = _validate_density(density)
    n = delta.numel()
    if density >= 1.0 or n == 0:
        return delta
    k = max(1, int(math.ceil(n * density)))
    if k >= n:
        return delta
    abs_d = delta.abs()
    # kthvalue finds the (N - k + 1)-th smallest element = k-th largest threshold.
    thresh = torch.kthvalue(abs_d.reshape(-1), n - k + 1).values
    delta.masked_fill_(~(abs_d >= thresh), 0.0)
    return delta


def _trim_tensor(delta: torch.Tensor, density: float) -> torch.Tensor:
    """Keep top-``density`` fraction of entries by absolute magnitude; zero rest."""
    _validate_density(density)
    return _trim_tensor_inplace(delta.clone(), density)


def _exact_quantile_1d(abs_d: torch.Tensor, q: float) -> float:
    """O(N) exact linear-interpolation quantile via ``torch.kthvalue``.

    Matches ``torch.quantile(abs_d, q, interpolation="linear")`` while avoiding
    an O(N log N) full sort and supporting tensors with ``numel() > 2**24``
    (where ``torch.quantile`` raises ``RuntimeError`` on 30B-35B embeddings).
    """
    n = abs_d.numel()
    if n == 0:
        return 0.0
    if q <= 0.0:
        return float(abs_d.min().item())
    if q >= 1.0:
        return float(abs_d.max().item())
    pos = float(q) * (n - 1)
    lo_idx = int(math.floor(pos))
    hi_idx = int(math.ceil(pos))
    v_lo = float(torch.kthvalue(abs_d, lo_idx + 1).values.item())
    if lo_idx == hi_idx:
        return v_lo
    v_hi = float(torch.kthvalue(abs_d, hi_idx + 1).values.item())
    return v_lo + (pos - lo_idx) * (v_hi - v_lo)


def _breadcrumbs_mask_inplace(delta: torch.Tensor, beta: float, gamma: float) -> float:
    """In-place double-sided magnitude mask (Breadcrumbs); returns kept fraction."""
    n = delta.numel()
    if n <= 2 or (beta == 0.0 and gamma == 0.0):
        return 1.0
    abs_d = delta.abs()
    flat = abs_d.reshape(-1)
    lo = _exact_quantile_1d(flat, beta) if beta > 0.0 else -1.0
    hi = _exact_quantile_1d(flat, 1.0 - gamma) if gamma > 0.0 else float("inf")
    drop = (abs_d < lo) | (abs_d > hi) | abs_d.isnan()
    kept_frac = 1.0 - float(torch.count_nonzero(drop).item()) / float(n)
    delta.masked_fill_(drop, 0.0)
    return kept_frac


def _merge_ties_tensor(
    tensors: Iterable[torch.Tensor],
    ws: Sequence[float],
    *,
    density: float,
    base_tensor: torch.Tensor | None,
    anchor_idx: int,
    scale: float,
    out_dtype: torch.dtype,
    dare_keep_prob: float | None = None,
    dare_preserve_anchor: bool = True,
    dare_gen: torch.Generator | None = None,
    breadcrumbs_beta: float = 0.0,
    breadcrumbs_gamma: float = 0.0,
) -> tuple[torch.Tensor, float, float, float]:
    """Fused in-place per-tensor TIES / DARE-TIES / Breadcrumbs-TIES kernel.

    Operates on one tensor across checkpoints without materializing full-model
    intermediate dicts or redundant FP64 copies, using 1-byte bool sign masks
    and reusing trimmed buffers in place for disjoint denominator accumulation.
    """
    base = base_tensor.to(torch.float64) if base_tensor is not None else None
    inv_keep = (1.0 / dare_keep_prob) if (dare_keep_prob is not None and dare_keep_prob < 1.0) else 1.0

    trimmed: list[torch.Tensor] = []
    for i, t in enumerate(tensors):
        delta = t.to(torch.float64)
        if delta is t:
            delta = delta.clone()  # .to() aliases same-dtype input; we mutate in place below
        if base is not None:
            delta.sub_(base)
        if dare_keep_prob is not None and dare_keep_prob < 1.0 and not (dare_preserve_anchor and i == anchor_idx):
            drop_mask = torch.rand(delta.shape, generator=dare_gen) >= dare_keep_prob
            delta.masked_fill_(drop_mask, 0.0)
            delta.mul_(inv_keep)
        if breadcrumbs_beta > 0.0 or breadcrumbs_gamma > 0.0:
            _breadcrumbs_mask_inplace(delta, breadcrumbs_beta, breadcrumbs_gamma)
        _trim_tensor_inplace(delta, density)
        trimmed.append(delta)

    # Elect sign by weighted total mass (tie-break toward anchor sign).
    # With ``base_tensor`` set, the anchor's own task vector is identically
    # zero, so an exact weighted-mass tie elects sign 0 -> the coordinate
    # is dropped (no consensus), never silently inherited from one side.
    mass = torch.zeros_like(trimmed[0])
    for tr, w in zip(trimmed, ws):
        # Two-rounding form (mul then add), NOT add_(alpha=) — FMA single-rounds
        # and breaks exact tie detection that TIES sign election depends on
        # (bit-exactness against the un-fused reference, issue: soup bench).
        mass = mass + tr * w
    elected_pos = mass > 0
    elected_neg = mass < 0
    tie = mass == 0
    if tie.any():
        anchor_tr = trimmed[anchor_idx]
        elected_pos |= tie & (anchor_tr > 0)
        elected_neg |= tie & (anchor_tr < 0)
    del mass, tie

    # Disjoint merge: weighted mean over strictly sign-agreeing non-zero trimmed entries.
    # Reuse each ``tr`` buffer in place for ``den`` after updating ``num``.
    num = torch.zeros_like(trimmed[0])
    den = torch.zeros_like(trimmed[0])
    agreed = 0.0
    total_nz = 0.0
    for tr, w in zip(trimmed, ws):
        total_nz += float(torch.count_nonzero(tr).item())
        same_sign = ((tr > 0) & elected_pos) | ((tr < 0) & elected_neg)
        agreed += float(torch.count_nonzero(same_sign).item())
        tr.masked_fill_(~same_sign, 0.0)
        tr.mul_(w)
        num.add_(tr)
        tr.zero_()
        tr.masked_fill_(same_sign, w)
        den.add_(tr)

    active = den > 0
    den.masked_fill_(~active, 1.0)
    num.div_(den)
    if scale != 1.0:
        num.mul_(scale)
    if base is not None:
        num.add_(base)
    active_frac = float(torch.count_nonzero(active).item()) / float(active.numel()) if active.numel() > 0 else 0.0
    return num.to(dtype=out_dtype), agreed, total_nz, active_frac


def merge_ties(
    state_dicts: Sequence[StateDict],
    weights: Sequence[float],
    *,
    density: float = 0.35,
    base_sd: StateDict | None = None,
    layer_indices: frozenset[int] | None = None,
    anchor_idx: int = 0,
    scale: float = 1.0,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """TIES-Merging (Trim, Elect Sign, Disjoint Merge; Yadav et al. 2023).

    When ``base_sd`` is provided, task vectors are ``sd[i] - base_sd`` and the
    merged vector is added back to ``base_sd``. When ``base_sd`` is None (e.g.,
    effective LoRA delta matrices ``Delta W_i``), ``state_dicts`` are already
    task deltas relative to zero.

    When ``layer_indices`` is set (e.g. ``QWEN4_FULL_ATTN_LAYERS``), tensors
    outside those layers are copied verbatim from ``state_dicts[anchor_idx]``.
    """
    keys = _validate_same_schema(state_dicts)
    if type(anchor_idx) is not int or anchor_idx not in range(len(state_dicts)):
        raise ValueError(f"anchor_idx must name a checkpoint at index 0 to {len(state_dicts) - 1}, got {anchor_idx!r}")
    if base_sd is not None:
        _validate_same_schema([base_sd, state_dicts[0]])
    density = _validate_density(density)
    ws = _normalize_weights(weights, len(state_dicts))
    scale = float(scale)
    if not math.isfinite(scale):
        raise ValueError("scale must be finite")

    out: dict[str, torch.Tensor] = {}
    agree_rates: list[float] = []
    nonzero_rates: list[float] = []
    merged_keys = 0

    for k in keys:
        t_anchor = state_dicts[anchor_idx][k]
        if not t_anchor.is_floating_point() or not _in_layer_scope(k, layer_indices):
            out[k] = t_anchor.clone()
            continue

        merged_t, agreed, total_nz, active_frac = _merge_ties_tensor(
            [sd[k] for sd in state_dicts],
            ws,
            density=density,
            base_tensor=base_sd[k] if base_sd is not None else None,
            anchor_idx=anchor_idx,
            scale=scale,
            out_dtype=t_anchor.dtype,
        )
        out[k] = merged_t
        merged_keys += 1
        if total_nz > 0:
            agree_rates.append(agreed / total_nz)
        nonzero_rates.append(active_frac)

    return out, {
        "method": "ties",
        "density": float(density),
        "weights": ws,
        "scale": scale,
        "merged_keys": merged_keys,
        "mean_sign_agreement": round(sum(agree_rates) / len(agree_rates), 4) if agree_rates else 1.0,
        "mean_active_fraction": round(sum(nonzero_rates) / len(nonzero_rates), 4) if nonzero_rates else 0.0,
    }


def merge_dare_ties(
    state_dicts: Sequence[StateDict],
    weights: Sequence[float],
    *,
    drop_rate: float = 0.50,
    density: float = 0.40,
    base_sd: StateDict | None = None,
    layer_indices: frozenset[int] | None = None,
    anchor_idx: int = 0,
    preserve_anchor: bool = True,
    seed: int = 42,
    scale: float = 1.0,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """DARE-TIES (Drop And REscale + TIES; Yu et al. 2024).

    Applies deterministic seeded Bernoulli dropout ``p = drop_rate`` with
    ``1 / (1 - p)`` rescaling to task vectors fused per tensor with TIES so
    no second full-model copy is materialized in RAM. By default
    ``preserve_anchor=True`` keeps the SFT anchor intact and applies DARE only
    to RL/secondary task vectors so clean SFT capabilities are never randomly
    dropped.
    """
    if isinstance(drop_rate, bool) or not (0.0 <= drop_rate < 1.0):
        raise ValueError(f"drop_rate must be in [0, 1), got {drop_rate!r}")
    keys = _validate_same_schema(state_dicts)
    if type(anchor_idx) is not int or anchor_idx not in range(len(state_dicts)):
        raise ValueError(f"anchor_idx must name a checkpoint at index 0 to {len(state_dicts) - 1}, got {anchor_idx!r}")
    if base_sd is not None:
        _validate_same_schema([base_sd, state_dicts[0]])
    density = _validate_density(density)
    ws = _normalize_weights(weights, len(state_dicts))
    scale = float(scale)
    if not math.isfinite(scale):
        raise ValueError("scale must be finite")

    keep_prob = 1.0 - float(drop_rate)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    out: dict[str, torch.Tensor] = {}
    agree_rates: list[float] = []
    nonzero_rates: list[float] = []
    merged_keys = 0

    for k in keys:
        t_anchor = state_dicts[anchor_idx][k]
        if not t_anchor.is_floating_point() or not _in_layer_scope(k, layer_indices):
            out[k] = t_anchor.clone()
            continue

        merged_t, agreed, total_nz, active_frac = _merge_ties_tensor(
            [sd[k] for sd in state_dicts],
            ws,
            density=density,
            base_tensor=base_sd[k] if base_sd is not None else None,
            anchor_idx=anchor_idx,
            scale=scale,
            out_dtype=t_anchor.dtype,
            dare_keep_prob=keep_prob,
            dare_preserve_anchor=preserve_anchor,
            dare_gen=gen,
        )
        out[k] = merged_t
        merged_keys += 1
        if total_nz > 0:
            agree_rates.append(agreed / total_nz)
        nonzero_rates.append(active_frac)

    return out, {
        "method": "dare_ties",
        "density": float(density),
        "weights": ws,
        "scale": scale,
        "merged_keys": merged_keys,
        "mean_sign_agreement": round(sum(agree_rates) / len(agree_rates), 4) if agree_rates else 1.0,
        "mean_active_fraction": round(sum(nonzero_rates) / len(nonzero_rates), 4) if nonzero_rates else 0.0,
        "drop_rate": float(drop_rate),
        "seed": int(seed),
        "preserve_anchor": bool(preserve_anchor),
    }


def _merge_breadcrumbs_tensor(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    alpha: float,
    beta: float,
    gamma: float,
) -> tuple[torch.Tensor, float]:
    """In-place per-tensor Model Breadcrumbs kernel."""
    a64 = a.to(torch.float64)
    delta = b.to(torch.float64)
    if delta is b:
        delta = delta.clone()  # .to() aliases same-dtype input; we mutate in place below
    delta.sub_(a64)
    kept_frac = _breadcrumbs_mask_inplace(delta, beta, gamma)
    delta.mul_(float(alpha))
    delta.add_(a64)
    return delta.to(dtype=a.dtype), kept_frac


def merge_breadcrumbs(
    sft_sd: StateDict,
    rl_sd: StateDict,
    *,
    alpha: float = 0.20,
    beta: float = 0.20,
    gamma: float = 0.02,
    layer_indices: frozenset[int] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Model Breadcrumbs (Davari & Belilovsky, ECCV 2024).

    For the RL delta ``d = rl - sft``, removes BOTH:
      - bottom ``beta`` magnitude fraction (small noisy RL drift)
      - top ``gamma`` magnitude fraction (extreme RL outlier spikes that hurt BPB)
    and returns ``sft + alpha * masked_d``.
    """
    if not (0.0 <= beta < 1.0 and 0.0 <= gamma < 1.0 and beta + gamma < 1.0):
        raise ValueError(f"Need beta >= 0, gamma >= 0, beta + gamma < 1; got beta={beta}, gamma={gamma}")
    keys = _validate_same_schema([sft_sd, rl_sd])
    out: dict[str, torch.Tensor] = {}
    kept_fracs: list[float] = []
    merged_keys = 0

    for k in keys:
        a, b = sft_sd[k], rl_sd[k]
        if not a.is_floating_point() or not _in_layer_scope(k, layer_indices):
            out[k] = a.clone()
            continue
        merged_t, kept_frac = _merge_breadcrumbs_tensor(a, b, alpha=alpha, beta=beta, gamma=gamma)
        out[k] = merged_t
        kept_fracs.append(kept_frac)
        merged_keys += 1

    return out, {
        "method": "breadcrumbs",
        "alpha": float(alpha),
        "beta": float(beta),
        "gamma": float(gamma),
        "merged_keys": merged_keys,
        "mean_kept_fraction": round(sum(kept_fracs) / len(kept_fracs), 4) if kept_fracs else 0.0,
    }


def merge_breadcrumbs_ties(
    state_dicts: Sequence[StateDict],
    weights: Sequence[float],
    *,
    density: float = 0.35,
    beta: float = 0.20,
    gamma: float = 0.02,
    base_sd: StateDict | None = None,
    layer_indices: frozenset[int] | None = None,
    anchor_idx: int = 0,
    scale: float = 1.0,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Breadcrumbs-TIES: Breadcrumbs outlier/noise masking fused per tensor with TIES.

    Each task delta ``d = sd[i] - base`` keeps only magnitudes in
    ``[quantile(beta), quantile(1 - gamma)]`` — the bottom ``beta`` small-noise
    drift and top ``gamma`` extreme outliers are zeroed exactly as in
    :func:`merge_breadcrumbs` — then TIES elects the sign and disjoint-merges
    the surviving coordinates without materializing a second full-model copy.
    """
    if not (0.0 <= beta < 1.0 and 0.0 <= gamma < 1.0 and beta + gamma < 1.0):
        raise ValueError(
            f"Need beta >= 0, gamma >= 0, beta + gamma < 1; got beta={beta}, gamma={gamma}")
    keys = _validate_same_schema(state_dicts)
    if type(anchor_idx) is not int or anchor_idx not in range(len(state_dicts)):
        raise ValueError(f"anchor_idx must name a checkpoint at index 0 to {len(state_dicts) - 1}, got {anchor_idx!r}")
    if base_sd is not None:
        _validate_same_schema([base_sd, state_dicts[0]])
    density = _validate_density(density)
    ws = _normalize_weights(weights, len(state_dicts))
    scale = float(scale)
    if not math.isfinite(scale):
        raise ValueError("scale must be finite")

    out: dict[str, torch.Tensor] = {}
    agree_rates: list[float] = []
    nonzero_rates: list[float] = []
    merged_keys = 0

    for k in keys:
        t_anchor = state_dicts[anchor_idx][k]
        if not t_anchor.is_floating_point() or not _in_layer_scope(k, layer_indices):
            out[k] = t_anchor.clone()
            continue

        merged_t, agreed, total_nz, active_frac = _merge_ties_tensor(
            [sd[k] for sd in state_dicts],
            ws,
            density=density,
            base_tensor=base_sd[k] if base_sd is not None else None,
            anchor_idx=anchor_idx,
            scale=scale,
            out_dtype=t_anchor.dtype,
            breadcrumbs_beta=beta,
            breadcrumbs_gamma=gamma,
        )
        out[k] = merged_t
        merged_keys += 1
        if total_nz > 0:
            agree_rates.append(agreed / total_nz)
        nonzero_rates.append(active_frac)

    return out, {
        "method": "breadcrumbs_ties",
        "density": float(density),
        "weights": ws,
        "scale": scale,
        "merged_keys": merged_keys,
        "mean_sign_agreement": round(sum(agree_rates) / len(agree_rates), 4) if agree_rates else 1.0,
        "mean_active_fraction": round(sum(nonzero_rates) / len(nonzero_rates), 4) if nonzero_rates else 0.0,
        "beta": float(beta),
        "gamma": float(gamma),
    }


def _merge_slerp_tensor(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    t: float,
    dot_threshold: float,
) -> tuple[torch.Tensor, bool]:
    """In-place FP64 SLERP for one tensor; returns ``(result, fell_back_to_lerp)``."""
    v0 = a.to(torch.float64)
    if v0 is a:
        v0 = v0.clone()  # .to() aliases same-dtype input; we mutate in place below
    v1 = b.to(torch.float64)
    n0 = float(torch.linalg.norm(v0).item())
    n1 = float(torch.linalg.norm(v1).item())
    if n0 < 1e-12 or n1 < 1e-12:
        v0.mul_(1.0 - t)
        v0.add_(v1, alpha=t)
        return v0.to(dtype=a.dtype), True
    dot = max(-1.0, min(1.0, float(torch.dot(v0.reshape(-1), v1.reshape(-1)).item()) / (n0 * n1)))
    if abs(dot) > dot_threshold:
        v0.mul_(1.0 - t)
        v0.add_(v1, alpha=t)
        return v0.to(dtype=a.dtype), True
    omega = math.acos(dot)
    sin_omega = math.sin(omega)
    c0 = math.sin((1.0 - t) * omega) / sin_omega
    c1 = math.sin(t * omega) / sin_omega
    interp_norm = (1.0 - t) * n0 + t * n1
    v0.mul_(c0 * (interp_norm / n0))
    v0.add_(v1, alpha=c1 * (interp_norm / n1))
    return v0.to(dtype=a.dtype), False


def merge_slerp(
    sft_sd: StateDict,
    rl_sd: StateDict,
    *,
    t: float = 0.20,
    dot_threshold: float = 0.9995,
    layer_indices: frozenset[int] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Exact FP64 Spherical Linear Interpolation (SLERP) from ``sft`` (t=0) to ``rl`` (t=1)."""
    if not (0.0 <= t <= 1.0 and math.isfinite(t)):
        raise ValueError(f"t must be in [0, 1], got {t!r}")
    keys = _validate_same_schema([sft_sd, rl_sd])
    out: dict[str, torch.Tensor] = {}
    lerp_fallbacks = 0
    merged_keys = 0

    for k in keys:
        a, b = sft_sd[k], rl_sd[k]
        if not a.is_floating_point() or not _in_layer_scope(k, layer_indices):
            out[k] = a.clone()
            continue
        merged_t, fell_back = _merge_slerp_tensor(a, b, t=t, dot_threshold=dot_threshold)
        out[k] = merged_t
        if fell_back:
            lerp_fallbacks += 1
        merged_keys += 1

    return out, {
        "method": "slerp",
        "t": float(t),
        "merged_keys": merged_keys,
        "lerp_fallbacks": lerp_fallbacks,
    }


def _merge_layer_typed_tensor(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    alpha: float,
    use_ties_trim: bool,
    ties_density: float,
) -> torch.Tensor:
    """In-place per-tensor differential layer-typed blend."""
    if alpha == 0.0:
        return a.clone()
    a64 = a.to(torch.float64)
    delta = b.to(torch.float64)
    if delta is b:
        delta = delta.clone()  # .to() aliases same-dtype input; we mutate in place below
    delta.sub_(a64)
    if use_ties_trim:
        _trim_tensor_inplace(delta, ties_density)
    delta.mul_(alpha)
    delta.add_(a64)
    return delta.to(dtype=a.dtype)


def merge_layer_typed(
    sft_sd: StateDict,
    rl_sd: StateDict,
    *,
    rl_weights_by_type: Mapping[str, float] | None = None,
    layer_alpha_overrides: Mapping[int, float] | None = None,
    layer_indices: frozenset[int] | None = None,
    use_ties_trim: bool = False,
    ties_density: float = 0.50,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Per-Layer / Layer-Type Differential Souping.

    Applies independent RL blend alphas ``alpha(key)`` by semantic layer type
    (``full_attn_q``, ``full_attn_k``, ``full_attn_v``, ``full_attn_o``,
    ``moe_router``, ``moe_expert``, ``linear_attn``, ``mlp``, ``embed_head``),
    optionally overridden by ``layer_alpha_overrides[layer_idx]`` and optionally
    combined with TIES magnitude trimming on the RL delta ``rl - sft``.
    """
    keys = _validate_same_schema([sft_sd, rl_sd])
    type_map = dict(DEFAULT_LAYER_TYPE_RL_WEIGHTS)
    if rl_weights_by_type:
        for k_type, val in rl_weights_by_type.items():
            if k_type not in LAYER_TYPES:
                raise ValueError(f"Unknown layer type {k_type!r}; expected one of {LAYER_TYPES}")
            if not (0.0 <= float(val) <= 1.0 and math.isfinite(float(val))):
                raise ValueError(f"RL weight for {k_type!r} must be in [0, 1], got {val!r}")
            type_map[k_type] = float(val)

    out: dict[str, torch.Tensor] = {}
    counts_by_type: dict[str, int] = {}
    alphas_used: dict[str, float] = {}

    for k in keys:
        a, b = sft_sd[k], rl_sd[k]
        if not a.is_floating_point():
            out[k] = a.clone()
            continue
        ltype = classify_tensor_key(k)
        lidx = extract_layer_index(k)
        counts_by_type[ltype] = counts_by_type.get(ltype, 0) + 1

        if not _in_layer_scope(k, layer_indices):
            alpha = 0.0
        elif layer_alpha_overrides is not None and lidx is not None and lidx in layer_alpha_overrides:
            alpha = float(layer_alpha_overrides[lidx])
        else:
            alpha = float(type_map.get(ltype, 0.0))

        alphas_used[k] = alpha
        out[k] = _merge_layer_typed_tensor(
            a, b, alpha=alpha, use_ties_trim=use_ties_trim, ties_density=ties_density,
        )

    return out, {
        "method": "layer_typed",
        "rl_weights_by_type": type_map,
        "use_ties_trim": bool(use_ties_trim),
        "ties_density": float(ties_density) if use_ties_trim else None,
        "counts_by_type": counts_by_type,
        "scoped_layers": sorted(layer_indices) if layer_indices is not None else None,
    }


def merge_curvature_dwm_soup(
    sft_sd: StateDict,
    rl_sd: StateDict,
    hessians: Mapping[str, torch.Tensor] | None = None,
    *,
    alpha: float = 0.25,
    rho: float = 10.0,
    layer_indices: frozenset[int] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Curvature-DWM-guided RL delta souping (built on ``dwm_curvature_lib.py`` #90).

    For every 2-D matrix key ``[d_out, d_in]`` with a matching benign input
    Hessian ``H [d_in, d_in]`` (or 1-D diagonal Fisher/second-moment proxy
    ``h_diag [d_in]``), preconditions the RL delta ``dW = rl - sft`` by the
    normalized inverse damped Hessian:

        H_lambda = H + (rho * mean(diag(H))) * I
        dW_curv  = dW @ (rho * mean(diag(H)) * H_lambda^{-1})

    High-curvature benign input directions (e.g. Python syntax/reasoning) are
    damped by ``rho / (lambda_i + rho)`` while near-zero benign curvature
    directions pass through at weight ~1.0. Falls back to standard linear blend
    for keys without a Hessian entry.
    """
    keys = _validate_same_schema([sft_sd, rl_sd])
    out: dict[str, torch.Tensor] = {}
    curvature_keys = 0
    energy_ratios: list[float] = []

    for k in keys:
        a, b = sft_sd[k], rl_sd[k]
        if not a.is_floating_point() or not _in_layer_scope(k, layer_indices):
            out[k] = a.clone()
            continue
        delta = b.to(torch.float64) - a.to(torch.float64)
        H = hessians.get(k) if hessians else None
        if H is not None and delta.ndim == 2:
            d_in = delta.shape[1]
            if H.ndim == 1 and H.shape[0] == d_in:
                h_vec = H.to(torch.float64).clamp(min=0.0)
                damp = max(float(rho) * float(h_vec.mean().item()), 1e-8)
                scale_vec = damp / (h_vec + damp)
                d_curv = delta * scale_vec.unsqueeze(0)
                e_before = float(((delta * delta) * h_vec.unsqueeze(0)).sum().item())
                e_after = float(((d_curv * d_curv) * h_vec.unsqueeze(0)).sum().item())
            elif H.ndim == 2 and H.shape == (d_in, d_in):
                H64 = 0.5 * (H.to(torch.float64) + H.to(torch.float64).T)
                damp = max(float(rho) * float(torch.diag(H64).mean().item()), 1e-8)
                L = dwm.solve_damped_cholesky(H64, rho=rho)
                # Solve H_lambda X = delta^T -> X = H_lambda^{-1} delta^T
                X = torch.cholesky_solve(delta.T, L)
                d_curv = (damp * X).T
                e_before = float((delta * (delta @ H64)).sum().item())
                e_after = float((d_curv * (d_curv @ H64)).sum().item())
            else:
                raise ValueError(f"{k}: Hessian shape {tuple(H.shape)} incompatible with delta {tuple(delta.shape)}")
            energy_ratios.append(e_after / max(e_before, 1e-12))
            curvature_keys += 1
            out[k] = (a.to(torch.float64) + float(alpha) * d_curv).to(dtype=a.dtype)
        else:
            out[k] = (a.to(torch.float64) + float(alpha) * delta).to(dtype=a.dtype)

    return out, {
        "method": "curvature_dwm",
        "alpha": float(alpha),
        "rho": float(rho),
        "curvature_keys": curvature_keys,
        "mean_benign_energy_ratio": round(sum(energy_ratios) / len(energy_ratios), 5) if energy_ratios else 1.0,
    }


# ---------------------------------------------------------------------------
# Closed-form Frobenius-normalized SWUDI / ASWUDI spectral merging
# (arXiv:2606.07289, clean-room implementation)
# ---------------------------------------------------------------------------

# Keys merged by averaging their task vectors instead of the 2-D spectral closed
# form: embeddings, LM head, norms, biases and MoE routers.
SWUDI_EXCLUDED_KEY_TOKENS: tuple[str, ...] = (
    "embed_tokens",
    "lm_head",
    "norm",
    "bias",
    "moe_router",
    "router",
)

_SWUDI_EIG_EPS = 1e-12


def is_swudi_excluded(key: str) -> bool:
    """True when ``key`` is excluded from the SWUDI/ASWUDI 2-D spectral solve."""
    low = key.lower()
    if any(tok in low for tok in SWUDI_EXCLUDED_KEY_TOKENS):
        return True
    return classify_tensor_key(key) == "moe_router"


def swudi_kept_rank(eigvals: torch.Tensor, rank_ratio: float | None) -> int:
    """Number of leading ``C`` eigen-directions the spectral filter keeps.

    With ``rank_ratio=r`` this is ``ceil(r * d_in)``. With ``rank_ratio=None``
    (ASWUDI) it is the participation-ratio rank of the singular values
    ``sqrt(lambda_k)`` of the stacked normalized task vectors:
    ``K = ceil((sum_k sqrt(lambda_k))^2 / sum_k lambda_k)``.
    """
    lam = torch.as_tensor(eigvals, dtype=torch.float64).clamp(min=0.0).flatten()
    k = lam.numel()
    if k == 0:
        return 0
    if rank_ratio is None:
        total = float(lam.sum().item())
        if total <= 0.0:
            return 0
        root_sum = float(lam.sqrt().sum().item())
        keep = int(math.ceil(root_sum * root_sum / total))
    else:
        r = float(rank_ratio)
        if not (0.0 < r <= 1.0):
            raise ValueError(f"rank_ratio must be in (0, 1], got {rank_ratio!r}")
        keep = int(math.ceil(r * k))
    return max(0, min(k, keep))


def swudi_spectral_filter(
    eigvals: torch.Tensor,
    *,
    exp_time: float | None = 1300.0,
    rank_ratio: float | None = 0.65,
) -> torch.Tensor:
    """Closed-form spectral filter ``h_k`` over descending ``C`` eigenvalues.

    * **SWUDI** (``rank_ratio=r``, ``exp_time=t``):
      ``h_k = 1[k <= ceil(r * d_in)] * (1 - exp(-t * lambda_k))``. The soft
      factor is the WUDI gradient flow stopped at time ``t``.
    * **ASWUDI** (``rank_ratio=None``): hard mask ``1[k <= K]`` with the
      adaptive participation-ratio rank from :func:`swudi_kept_rank`.
    * ``exp_time=None`` drops the soft factor, leaving the hard mask only.

    ``eigvals`` must be sorted descending (as after ``torch.linalg.eigh``);
    negative eigenvalues are clamped to zero.
    """
    lam = torch.as_tensor(eigvals, dtype=torch.float64).clamp(min=0.0).flatten()
    k = lam.numel()
    h = torch.zeros_like(lam)
    if k == 0:
        return h
    keep = swudi_kept_rank(lam, rank_ratio)
    if keep:
        h[:keep] = 1.0
    if exp_time is not None:
        t = float(exp_time)
        if not math.isfinite(t) or t < 0.0:
            raise ValueError(f"exp_time must be finite and >= 0, got {exp_time!r}")
        h = h * (1.0 - torch.exp(-t * lam))
    return h


def _swudi_filter_truncated(
    lam_desc: torch.Tensor,
    *,
    full_dim: int,
    exp_time: float | None = 1300.0,
    rank_ratio: float | None = 0.65,
) -> tuple[int, torch.Tensor, float]:
    """Evaluate :func:`swudi_spectral_filter` over the leading eigenvalues only.

    When a Gram matrix of dimension ``full_dim`` has rank at most ``r <= full_dim``
    (e.g. a LoRA core or dual Gram matrix), all remaining ``full_dim - r``
    eigenvalues are identically zero. This returns ``(kept_rank, h_leading,
    filter_sum)`` matching the full ``full_dim`` spectrum without materializing
    the trailing zero eigenvalues.
    """
    lam = torch.as_tensor(lam_desc, dtype=torch.float64).clamp(min=0.0).flatten()
    if full_dim == 0:
        return 0, torch.zeros_like(lam), 0.0
    if rank_ratio is None:
        keep = swudi_kept_rank(lam, None)
    else:
        r = float(rank_ratio)
        if not (0.0 < r <= 1.0):
            raise ValueError(f"rank_ratio must be in (0, 1], got {rank_ratio!r}")
        keep = max(0, min(int(full_dim), int(math.ceil(r * int(full_dim)))))
    h = torch.zeros_like(lam)
    keep_leading = min(keep, lam.numel())
    if keep_leading:
        h[:keep_leading] = 1.0
    if exp_time is not None:
        t = float(exp_time)
        if not math.isfinite(t) or t < 0.0:
            raise ValueError(f"exp_time must be finite and >= 0, got {exp_time!r}")
        h = h * (1.0 - torch.exp(-t * lam))
        filter_sum = float(h.sum().item())
    else:
        filter_sum = float(keep)
    return keep, h, filter_sum


def swudi_normal_equations(
    task_vectors: Sequence[torch.Tensor],
    *,
    init_weights: Sequence[float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Frobenius-normalized WUDI normal equations ``(C, D, tau_init)``.

    For 2-D task vectors ``tau_i`` of shape ``[d_out, d_in]``::

        C = sum_i tau_i^T tau_i / ||tau_i||_F^2      [d_in, d_in]
        D = sum_i tau_i tau_i^T tau_i / ||tau_i||_F^2 [d_out, d_in]
        tau_init = sum_i w_i tau_i                 sum_i w_i = 1, w_i >= 0

    ``tau_init`` is a convex combination of the task vectors: the spectral
    correction only ever interpolates inside their hull, so a collinear
    same-domain set (sign_agreement ~= 1.0) can never inflate the merged
    vector to ``n`` times a single adapter's magnitude. ``init_weights=None``
    defaults to the uniform mean; an explicit sequence is renormalized to
    sum 1 (e.g. ``[0.8, 0.2]`` to anchor at the chosen SFT/RL blend point).

    The per-expert ``1 / ||tau_i||_F^2`` weighting makes ``C`` invariant to any
    positive rescaling of an individual task vector (a heterogeneous adapter
    norm spread leaves the normal matrix, and its condition number, unchanged).
    All-zero task vectors contribute nothing.
    """
    mats = [t.to(torch.float64) for t in task_vectors]
    if not mats:
        raise ValueError("swudi requires at least one task vector")
    ws = _normalize_weights(
        init_weights if init_weights is not None else [1.0] * len(mats),
        len(mats))
    if mats[0].dim() != 2:
        raise ValueError(f"swudi task vectors must be 2-D, got shape {tuple(mats[0].shape)}")
    d_out, d_in = mats[0].shape
    C = torch.zeros(d_in, d_in, dtype=torch.float64)
    D = torch.zeros(d_out, d_in, dtype=torch.float64)
    tau_init = torch.zeros(d_out, d_in, dtype=torch.float64)
    use_left_assoc = 2 * d_out < d_in
    for t, w in zip(mats, ws):
        if t.dim() != 2 or t.shape != (d_out, d_in):
            raise ValueError(
                f"swudi task vector shape {tuple(t.shape)} does not match {tuple(mats[0].shape)}"
            )
        f2 = float((t * t).sum().item())
        if f2 <= _SWUDI_EIG_EPS:
            continue
        if w != 0.0:
            tau_init.add_(t, alpha=w)
        inv = 1.0 / f2
        if use_left_assoc:
            C.addmm_(t.T, t, alpha=inv)
            D.addmm_(t @ t.T, t, alpha=inv)
        else:
            vtv = t.T @ t
            C.add_(vtv, alpha=inv)
            D.addmm_(t, vtv, alpha=inv)
    return C, D, tau_init


def swudi_solve_2d(
    task_vectors: Sequence[torch.Tensor],
    *,
    exp_time: float | None = 1300.0,
    rank_ratio: float | None = 0.65,
    init_weights: Sequence[float] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Closed-form Frobenius-normalized SWUDI/ASWUDI solution for one 2-D layer.

    With ``C = Q diag(lambda) Q^T`` (descending eigenvalues) the merged task
    vector is::

        tau_m = tau_init + (D - tau_init C) Q diag(h_k / lambda_k) Q^T

    where ``h_k`` is :func:`swudi_spectral_filter`. Null-space directions
    (``lambda_k <= eps``) get zero gain, so the ``1 / lambda_k`` inversion is
    never taken on an unsupported direction.

    When the stacked task vectors are wide (``m * d_out < d_in``, e.g. GQA
    ``k_proj`` / ``v_proj``), solves the exact ``(m * d_out) x (m * d_out)``
    dual Gram eigendecomposition without materializing the ``d_in x d_in``
    normal matrix ``C``. In the primal regime, uses the spectral identity
    ``(tau_init C) Q = (tau_init Q) diag(lambda)`` restricted to active
    eigenmodes with ``gain > 0``.
    """
    mats = [t.to(torch.float64) for t in task_vectors]
    if not mats:
        raise ValueError("swudi requires at least one task vector")
    ws = _normalize_weights(
        init_weights if init_weights is not None else [1.0] * len(mats),
        len(mats))
    if mats[0].dim() != 2:
        raise ValueError(f"swudi task vectors must be 2-D, got shape {tuple(mats[0].shape)}")
    d_out, d_in = mats[0].shape
    active: list[tuple[torch.Tensor, float, float]] = []
    for t, w in zip(mats, ws):
        if t.dim() != 2 or t.shape != (d_out, d_in):
            raise ValueError(
                f"swudi task vector shape {tuple(t.shape)} does not match {tuple(mats[0].shape)}"
            )
        f2 = float((t * t).sum().item())
        if not (f2 <= _SWUDI_EIG_EPS):
            active.append((t, w, f2))

    method = "swudi" if rank_ratio is not None else "aswudi"
    exp_out = None if exp_time is None else float(exp_time)
    ratio_out = None if rank_ratio is None else float(rank_ratio)

    if not active:
        return torch.zeros(d_out, d_in, dtype=torch.float64), {
            "method": method,
            "kept_rank": 0,
            "d_in": d_in,
            "d_out": d_out,
            "eig_max": 0.0,
            "filter_sum": 0.0,
            "exp_time": exp_out,
            "rank_ratio": ratio_out,
            "init_weights": ws,
        }

    # Validate spectral filter hyperparameters up front so bad configs fail
    # before paying for Gram construction or eigendecomposition.
    if ratio_out is not None and not (0.0 < ratio_out <= 1.0):
        raise ValueError(f"rank_ratio must be in (0, 1], got {rank_ratio!r}")
    if exp_out is not None and (not math.isfinite(exp_out) or exp_out < 0.0):
        raise ValueError(f"exp_time must be finite and >= 0, got {exp_time!r}")

    m = len(active)
    r_dual = m * d_out
    use_dual = r_dual < d_in
    if use_dual:
        # Exact dual Gram formulation: U = [tau_i / ||tau_i||_F] has shape [r_dual, d_in].
        # G = U @ U^T shares the exact non-zero eigenvalues of C = U^T @ U, and for every
        # eigenvector v_k of G (q_k = lambda_k^{-1/2} U^T v_k), the sqrt(lambda_k) factors
        # cancel analytically in (D - tau_init C) q_k (h_k / lambda_k) q_k^T.
        norms = [math.sqrt(f2) for _, _, f2 in active]
        U = torch.cat([t / f for (t, _, _), f in zip(active, norms)], dim=0)
        G = U @ U.T
        eigvals, eigvecs = torch.linalg.eigh(0.5 * (G + G.T))
        lam = eigvals.flip(0).clamp(min=0.0)
        kept_rank, h, filter_sum = _swudi_filter_truncated(
            lam, full_dim=d_in, exp_time=exp_time, rank_ratio=rank_ratio)
        if 0 < kept_rank < d_in:
            # A degenerate eigenvalue straddling the rank cut leaves the kept
            # direction inside the repeated-eigenvalue cluster to the
            # eigensolver's tie-break, which differs between the dual and
            # primal decompositions. Keep the previous (primal) selection.
            last_kept = float(lam[min(kept_rank, r_dual) - 1])
            first_dropped = float(lam[kept_rank]) if kept_rank < r_dual else 0.0
            if last_kept - first_dropped <= 1e-9 * max(float(lam[0]), 1e-300):
                use_dual = False
    if use_dual:
        n_act = int(torch.count_nonzero((lam > _SWUDI_EIG_EPS) & (h > 0.0)).item())
        W_total = torch.zeros((d_out, r_dual), dtype=torch.float64)
        diag_idx = torch.arange(d_out)
        for i, ((_, w_i, _), f_i) in enumerate(zip(active, norms)):
            if w_i != 0.0:
                W_total[diag_idx, i * d_out + diag_idx] = w_i * f_i
        if n_act > 0:
            # Active modes form a descending prefix; in ascending eigvecs they are
            # the trailing slice [r_dual - n_act:], avoiding a full V copy.
            lam_a = lam[:n_act].flip(0)
            h_a = h[:n_act].flip(0)
            gain_a = h_a / lam_a
            V_a = eigvecs[:, r_dual - n_act:]
            A_g = torch.zeros((d_out, n_act), dtype=torch.float64)
            A_w = torch.zeros((d_out, n_act), dtype=torch.float64)
            for i, ((_, w_i, _), f_i) in enumerate(zip(active, norms)):
                sl = slice(i * d_out, (i + 1) * d_out)
                Vi = V_a[sl, :]
                A_g.addmm_(G[sl, sl], Vi, alpha=f_i)
                if w_i != 0.0:
                    A_w.add_(Vi, alpha=w_i * f_i)
            W_total.addmm_(A_g * gain_a - A_w * h_a, V_a.T)
        merged = W_total @ U
    else:
        # Primal regime: accumulate C (and D alongside vtv unless exp_time == 0
        # or rank_ratio <= 1/3 guarantees the chained DQ_a path is strictly cheaper).
        build_D = (
            (exp_out is None or exp_out > 0.0)
            and (ratio_out is None or ratio_out > (1.0 / 3.0))
        )
        C = torch.zeros((d_in, d_in), dtype=torch.float64)
        D = torch.zeros((d_out, d_in), dtype=torch.float64) if build_D else None
        tau_init = torch.zeros((d_out, d_in), dtype=torch.float64)
        use_left_assoc = 2 * d_out < d_in
        for t, w, f2 in active:
            if w != 0.0:
                tau_init.add_(t, alpha=w)
            inv = 1.0 / f2
            if D is None:
                C.addmm_(t.T, t, alpha=inv)
            elif use_left_assoc:
                C.addmm_(t.T, t, alpha=inv)
                D.addmm_(t @ t.T, t, alpha=inv)
            else:
                vtv = t.T @ t
                C.add_(vtv, alpha=inv)
                D.addmm_(t, vtv, alpha=inv)
        eigvals, eigvecs = torch.linalg.eigh(0.5 * (C + C.T))
        # argsort(descending=True) reproduces the dense baseline's selection
        # inside a tied eigenspace: flip(0) would take the LAST eigenvector
        # of a repeated-eigenvalue cluster where the baseline takes the first.
        order = torch.argsort(eigvals, descending=True)
        lam = eigvals[order].clamp(min=0.0)
        kept_rank, h, filter_sum = _swudi_filter_truncated(
            lam, full_dim=d_in, exp_time=exp_time, rank_ratio=rank_ratio)
        n_act = int(torch.count_nonzero((lam > _SWUDI_EIG_EPS) & (h > 0.0)).item())
        if n_act == 0:
            merged = tau_init
        else:
            lam_a = lam[:n_act].flip(0)
            h_a = h[:n_act].flip(0)
            gain_a = h_a / lam_a
            Q_a = eigvecs[:, order[:n_act].flip(0)]
            if D is not None:
                DQ_a = D @ Q_a
            elif d_out < 2 * n_act and d_out < d_in:
                DQ_a = torch.zeros((d_out, n_act), dtype=torch.float64)
                for t, _, f2 in active:
                    DQ_a.addmm_(t @ t.T, t @ Q_a, alpha=1.0 / f2)
            else:
                DQ_a = torch.zeros((d_out, n_act), dtype=torch.float64)
                for t, _, f2 in active:
                    DQ_a.addmm_(t, t.T @ (t @ Q_a), alpha=1.0 / f2)
            proj = DQ_a * gain_a - (tau_init @ Q_a) * h_a
            merged = tau_init + proj @ Q_a.T

    info = {
        "method": method,
        "kept_rank": kept_rank,
        "d_in": d_in,
        "d_out": d_out,
        "eig_max": float(lam[0].item()),
        "filter_sum": filter_sum,
        "exp_time": exp_out,
        "rank_ratio": ratio_out,
        "init_weights": ws,
    }
    return merged, info


def merge_swudi(
    state_dicts: Sequence[StateDict],
    *,
    exp_time: float | None = 1300.0,
    rank_ratio: float | None = 0.65,
    scaling_factor: float = 1.0,
    base_sd: StateDict | None = None,
    layer_indices: frozenset[int] | None = None,
    anchor_idx: int = 0,
    init_weights: Sequence[float] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Closed-form Frobenius-normalized SWUDI / ASWUDI spectral merging.

    Clean-room implementation of arXiv:2606.07289. With ``base_sd`` given the
    task vectors are ``sd[i] - base_sd`` and the merged vector is added back to
    the base; with ``base_sd=None`` the inputs are task vectors already (the
    exact LoRA delta space ``build_soup_candidate`` feeds in).

    Per 2-D key the WUDI normal equation ``tau C = D`` is solved in closed form
    with the spectral filter ``h_k`` (see :func:`swudi_spectral_filter`).
    Embeddings / LM head / norms / biases / MoE routers (``is_swudi_excluded``),
    non-2-D tensors and keys outside ``layer_indices`` are merged by averaging
    their task vectors instead; non-floating tensors are copied from the anchor.

    ``exp_time=None, rank_ratio=None`` selects ASWUDI (no soft filter, adaptive
    participation-ratio rank per layer).
    """
    keys = _validate_same_schema(state_dicts)
    if type(anchor_idx) is not int or anchor_idx not in range(len(state_dicts)):
        raise ValueError(f"anchor_idx must name a checkpoint at index 0 to {len(state_dicts) - 1}, got {anchor_idx!r}")
    method = "swudi" if rank_ratio is not None else "aswudi"
    out: dict[str, torch.Tensor] = {}
    spectral_keys = 0
    averaged_keys = 0
    kept_ranks: list[int] = []
    for k in keys:
        t_anchor = state_dicts[anchor_idx][k]
        if not t_anchor.is_floating_point() or not _in_layer_scope(k, layer_indices):
            out[k] = t_anchor.clone()
            continue
        base = (
            base_sd[k].to(torch.float64)
            if base_sd is not None
            else torch.zeros((), dtype=torch.float64)
        )
        taus = [sd[k].to(torch.float64) - base for sd in state_dicts]
        if t_anchor.dim() != 2 or is_swudi_excluded(k):
            tau_avg = torch.stack(taus).mean(dim=0)
            out[k] = (base + float(scaling_factor) * tau_avg).to(dtype=t_anchor.dtype)
            averaged_keys += 1
            continue
        merged_tau, sinfo = swudi_solve_2d(
            taus, exp_time=exp_time, rank_ratio=rank_ratio,
            init_weights=init_weights)
        out[k] = (base + float(scaling_factor) * merged_tau).to(dtype=t_anchor.dtype)
        spectral_keys += 1
        kept_ranks.append(int(sinfo["kept_rank"]))

    return out, {
        "method": method,
        "exp_time": None if exp_time is None else float(exp_time),
        "rank_ratio": None if rank_ratio is None else float(rank_ratio),
        "scaling_factor": float(scaling_factor),
        "spectral_keys": spectral_keys,
        "averaged_keys": averaged_keys,
        "mean_kept_rank": round(sum(kept_ranks) / len(kept_ranks), 3) if kept_ranks else 0.0,
    }


def merge_aswudi(
    state_dicts: Sequence[StateDict],
    *,
    scaling_factor: float = 1.0,
    base_sd: StateDict | None = None,
    layer_indices: frozenset[int] | None = None,
    anchor_idx: int = 0,
    init_weights: Sequence[float] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """ASWUDI: SWUDI with no soft filter and the adaptive participation-ratio rank."""
    return merge_swudi(
        state_dicts,
        exp_time=None,
        rank_ratio=None,
        scaling_factor=scaling_factor,
        base_sd=base_sd,
        layer_indices=layer_indices,
        anchor_idx=anchor_idx,
        init_weights=init_weights,
    )


# ---------------------------------------------------------------------------
# Exact QR-core subspace algebra for LoRA souping (zero dense d_out x d_in)
# ---------------------------------------------------------------------------

_LORA_SUBSPACE_METHODS = frozenset({
    "linear",
    "slerp",
    "layer_typed",
    "swudi",
    "aswudi",
    "curvature_dwm",
})


def _extract_lora_parents(
    parent_sds: Sequence[StateDict],
    parent_alphas: Sequence[float],
    *,
    active_count: int,
) -> tuple[list[str], dict[str, list[tuple[torch.Tensor, torch.Tensor, float]]], dict[str, dict[str, Any]]]:
    """Validate LoRA parent state dicts and return per-module ``(B, A, scale)`` factors.

    Performs the same pair, rank, schema, and finiteness checks as
    :func:`lora_to_effective_deltas` + :func:`_validate_same_schema` in
    ``O(r * (d_out + d_in))`` time and memory without expanding ``B @ A``.
    """
    parsed_maps: list[dict[str, tuple[torch.Tensor, torch.Tensor, float]]] = []
    meta: dict[str, dict[str, Any]] = {}
    prefixes: list[str] = []

    for idx, (sd, alpha) in enumerate(zip(parent_sds, parent_alphas, strict=True)):
        pairs = _lora_pairs(sd)
        cur: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
        for prefix, ka, kb in pairs:
            A = sd[ka]
            B = sd[kb]
            if A.ndim != 2 or B.ndim != 2:
                raise ValueError(f"{prefix}: expected 2-D LoRA factors, got A={tuple(A.shape)} B={tuple(B.shape)}")
            rank = int(A.shape[0])
            if rank != int(B.shape[1]):
                raise ValueError(f"{prefix}: rank mismatch A={tuple(A.shape)} vs B={tuple(B.shape)}")
            scale = float(alpha) / float(rank)
            cur[prefix] = (B, A, scale)
            if idx == 0:
                prefixes.append(prefix)
                meta[prefix] = {
                    "key_A": ka,
                    "key_B": kb,
                    "dtype": A.dtype,
                    "in_rank": rank,
                    "out_dim": int(B.shape[0]),
                    "in_dim": int(A.shape[1]),
                }
        parsed_maps.append(cur)

    # Validate cross-parent schema and finiteness over the parents consumed by the method.
    key_set = set(prefixes)
    for idx in range(1, active_count):
        cur = parsed_maps[idx]
        if set(cur.keys()) != key_set:
            only0 = sorted(key_set - set(cur.keys()))[:5]
            onlyi = sorted(set(cur.keys()) - key_set)[:5]
            raise ValueError(
                f"state dict #{idx} keys differ: missing={only0}, extra={onlyi}"
            )
        for prefix in prefixes:
            b0, a0, _ = parsed_maps[0][prefix]
            bi, ai, _ = cur[prefix]
            shape0 = (int(b0.shape[0]), int(a0.shape[1]))
            shapei = (int(bi.shape[0]), int(ai.shape[1]))
            if shape0 != shapei:
                raise ValueError(f"{prefix}: shape mismatch {shape0} vs {shapei}")
            if not (torch.isfinite(a0).all() and torch.isfinite(b0).all()
                    and torch.isfinite(ai).all() and torch.isfinite(bi).all()):
                raise ValueError(f"{prefix}: non-finite values detected")
    for prefix in prefixes:
        b0, a0, _ = parsed_maps[0][prefix]
        if not (torch.isfinite(a0).all() and torch.isfinite(b0).all()):
            raise ValueError(f"{prefix}: non-finite values in state dict #0")

    factors_by_prefix = {
        prefix: [parsed_maps[idx][prefix] for idx in range(active_count)]
        for prefix in prefixes
    }
    return prefixes, factors_by_prefix, meta


def _qr_core_basis(
    factors: Sequence[tuple[torch.Tensor, torch.Tensor, float]],
    prefix: str,
) -> tuple[torch.Tensor | None, torch.Tensor | None, list[torch.Tensor]]:
    """Build an orthonormal thin-QR subspace ``(Q_B, Q_A)`` and ``r_b x r_a`` cores.

    Each parent ``Delta W_i = scale_i * B_i @ A_i`` is represented exactly as
    ``Q_B @ M_i @ Q_A.T`` where ``Q_B^T Q_B = I_{r_b}`` and ``Q_A^T Q_A = I_{r_a}``.
    Parents are Frobenius-balanced before stacking into QR so heterogeneous
    norm spreads (e.g. 14x-1e8x) preserve full FP64 accuracy in both factors.
    """
    b_parts: list[torch.Tensor] = []
    a_parts: list[torch.Tensor] = []
    entries: list[tuple[slice, float] | None] = []
    offset = 0

    for B_i, A_i, scale_i in factors:
        B64 = B_i.to(torch.float64)
        A64 = A_i.to(torch.float64)
        n_b = float(torch.linalg.norm(B64).item())
        n_a = float(torch.linalg.norm(A64).item())
        if n_b == 0.0 or n_a == 0.0 or scale_i == 0.0:
            entries.append(None)
            continue
        gamma = float(scale_i) * n_b * n_a
        if not math.isfinite(gamma):
            raise ValueError(f"{prefix}: non-finite values detected")
        r_i = int(A64.shape[0])
        b_parts.append(B64 / n_b)
        a_parts.append((A64 / n_a).T)
        entries.append((slice(offset, offset + r_i), gamma))
        offset += r_i

    if not b_parts:
        return None, None, [torch.zeros((0, 0), dtype=torch.float64) for _ in factors]

    B_stack = b_parts[0] if len(b_parts) == 1 else torch.cat(b_parts, dim=1)
    A_stack = a_parts[0] if len(a_parts) == 1 else torch.cat(a_parts, dim=1)
    Q_B, R_B = torch.linalg.qr(B_stack, mode="reduced")
    Q_A, R_A = torch.linalg.qr(A_stack, mode="reduced")
    r_b, r_a = int(Q_B.shape[1]), int(Q_A.shape[1])

    cores: list[torch.Tensor] = []
    for entry in entries:
        if entry is None:
            cores.append(torch.zeros((r_b, r_a), dtype=torch.float64))
        else:
            sl, gamma = entry
            M_i = (R_B[:, sl] @ R_A[:, sl].T) * gamma
            if not torch.isfinite(M_i).all():
                raise ValueError(f"{prefix}: non-finite values detected")
            cores.append(M_i)
    return Q_B, Q_A, cores


def _core_to_lora_factors(
    Q_B: torch.Tensor | None,
    Q_A: torch.Tensor | None,
    core: torch.Tensor,
    *,
    d_out: int,
    d_in: int,
    target_rank: int,
    lora_alpha: float,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Re-factorize ``Delta W = Q_B @ core @ Q_A.T`` to PEFT ``(lora_A, lora_B)``.

    Performs the exact SVD on the tiny ``r_b x r_a`` core rather than the
    ``d_out x d_in`` matrix, returning ``(A_out, B_out, fro_error_pct)``.
    """
    if Q_B is None or Q_A is None or core.numel() == 0 or float(core.abs().max().item()) == 0.0:
        return (
            torch.zeros((target_rank, d_in), dtype=out_dtype),
            torch.zeros((d_out, target_rank), dtype=out_dtype),
            0.0,
        )
    U_c, S_c, Vh_c = torch.linalg.svd(core, full_matrices=False)
    k = min(int(target_rank), int(S_c.shape[0]))
    inv_scale_sqrt = math.sqrt(float(target_rank) / float(lora_alpha))
    sqrt_s = torch.sqrt(S_c[:k].clamp(min=0.0)) * inv_scale_sqrt

    B_k = (Q_B @ U_c[:, :k]) * sqrt_s.unsqueeze(0)
    A_k = sqrt_s.unsqueeze(1) * (Vh_c[:k, :] @ Q_A.T)
    if k < target_rank:
        A_full = torch.zeros((target_rank, d_in), dtype=torch.float64)
        B_full = torch.zeros((d_out, target_rank), dtype=torch.float64)
        A_full[:k, :] = A_k
        B_full[:, :k] = B_k
        A_k, B_k = A_full, B_full

    denom = float(torch.linalg.norm(S_c).item())
    tail = float(torch.linalg.norm(S_c[k:]).item()) if k < int(S_c.shape[0]) else 0.0
    err_pct = round(tail / max(denom, 1e-12) * 100.0, 5)
    return A_k.to(dtype=out_dtype).contiguous(), B_k.to(dtype=out_dtype).contiguous(), err_pct


def _lora_subspace_soup(
    spec: SoupSpec,
    p: Mapping[str, Any],
    sft_sd: StateDict,
    rl_sd: StateDict,
    *,
    w_sft: float,
    layer_scope: frozenset[int] | None,
    lora_alpha: float,
    target_rank: int | None,
    hessians: Mapping[str, torch.Tensor] | None,
    extra_rl_sds: Sequence[StateDict] | None,
    rl_lora_alpha: float | None,
    extra_lora_alphas: Sequence[float] | None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Exact low-rank QR-core LoRA soup for linear, SLERP, layer-typed, SWUDI,
    ASWUDI, and Curvature-DWM without expanding ``d_out x d_in`` deltas."""
    extras = list(extra_rl_sds or [])
    alphas = list(extra_lora_alphas) if extra_lora_alphas is not None else [lora_alpha] * len(extras)
    if len(alphas) != len(extras):
        raise ValueError("extra_lora_alphas length must match extra_rl_sds")

    parent_sds = [sft_sd, rl_sd, *extras]
    parent_alphas = [
        float(lora_alpha),
        float(rl_lora_alpha) if rl_lora_alpha is not None else float(lora_alpha),
        *[float(a) for a in alphas],
    ]
    two_parent_only = spec.method in ("slerp", "layer_typed", "curvature_dwm")
    active_count = 2 if two_parent_only else len(parent_sds)

    prefixes, factors_by_prefix, meta = _extract_lora_parents(
        parent_sds, parent_alphas, active_count=active_count)
    in_rank = meta[prefixes[0]]["in_rank"]
    out_rank = int(target_rank or in_rank)
    if out_rank <= 0:
        raise ValueError(f"target_rank must be > 0, got {out_rank}")
    if lora_alpha <= 0.0:
        raise ValueError(f"lora_alpha must be > 0, got {lora_alpha}")

    n_rl = 1 + len(extras)
    weights = [w_sft] + [(1.0 - w_sft) / n_rl] * n_rl

    # Validate method-specific parameters before touching modules.
    method = spec.method
    ws: list[float] = []
    slerp_t = 0.0
    slerp_dot_threshold = 0.9995
    type_map: dict[str, float] = {}
    layer_alpha_overrides: Mapping[int, float] | None = None
    swudi_exp: float | None = None
    swudi_rank: float | None = None
    swudi_scale = 1.0
    curv_alpha = 0.25
    curv_rho = 10.0

    if method == "linear":
        ws = _normalize_weights(weights, len(parent_sds))
    elif method == "slerp":
        slerp_t = float(p.get("t", 0.20))
        if not (0.0 <= slerp_t <= 1.0 and math.isfinite(slerp_t)):
            raise ValueError(f"t must be in [0, 1], got {slerp_t!r}")
    elif method == "layer_typed":
        type_map = dict(DEFAULT_LAYER_TYPE_RL_WEIGHTS)
        rl_weights_by_type = p.get("rl_weights_by_type")
        if rl_weights_by_type:
            for k_type, val in rl_weights_by_type.items():
                if k_type not in LAYER_TYPES:
                    raise ValueError(f"Unknown layer type {k_type!r}; expected one of {LAYER_TYPES}")
                if not (0.0 <= float(val) <= 1.0 and math.isfinite(float(val))):
                    raise ValueError(f"RL weight for {k_type!r} must be in [0, 1], got {val!r}")
                type_map[k_type] = float(val)
        layer_alpha_overrides = p.get("layer_alpha_overrides")
    elif method in ("swudi", "aswudi"):
        if method == "aswudi":
            swudi_exp, swudi_rank = None, None
        else:
            raw_exp = p.get("exp_time", 1300.0)
            raw_rank = p.get("rank_ratio", 0.65)
            swudi_exp = None if raw_exp is None else float(raw_exp)
            swudi_rank = None if raw_rank is None else float(raw_rank)
        swudi_scale = float(p.get("scaling_factor", 1.0))
        raw_init = p.get("init_weights", weights)
        ws = _normalize_weights(
            raw_init if raw_init is not None else [1.0] * len(parent_sds),
            len(parent_sds))
    elif method == "curvature_dwm":
        curv_alpha = float(p.get("alpha", 0.25))
        curv_rho = float(p.get("rho", 10.0))

    lora_out: dict[str, torch.Tensor] = {}
    err_pct: dict[str, float] = {}
    merged_keys = 0
    lerp_fallbacks = 0
    counts_by_type: dict[str, int] = {}
    spectral_keys = 0
    averaged_keys = 0
    kept_ranks: list[int] = []
    curvature_keys = 0
    energy_ratios: list[float] = []

    def _emit_sft_only(prefix: str, m: Mapping[str, Any], sft_factor: tuple[torch.Tensor, torch.Tensor, float]) -> None:
        Q_B, Q_A, cores = _qr_core_basis([sft_factor], prefix)
        A_k, B_k, e_pct = _core_to_lora_factors(
            Q_B, Q_A, cores[0],
            d_out=m["out_dim"], d_in=m["in_dim"],
            target_rank=out_rank, lora_alpha=lora_alpha, out_dtype=m["dtype"])
        lora_out[m["key_A"]] = A_k
        lora_out[m["key_B"]] = B_k
        err_pct[prefix] = e_pct

    for prefix in prefixes:
        m = meta[prefix]
        d_out, d_in = m["out_dim"], m["in_dim"]
        factors = factors_by_prefix[prefix]
        in_scope = _in_layer_scope(prefix, layer_scope)

        if method == "layer_typed":
            ltype = classify_tensor_key(prefix)
            lidx = extract_layer_index(prefix)
            counts_by_type[ltype] = counts_by_type.get(ltype, 0) + 1
            if not in_scope:
                alpha = 0.0
            elif layer_alpha_overrides is not None and lidx is not None and lidx in layer_alpha_overrides:
                alpha = float(layer_alpha_overrides[lidx])
            else:
                alpha = float(type_map.get(ltype, 0.0))
            if alpha == 0.0:
                _emit_sft_only(prefix, m, factors[0])
                continue
            Q_B, Q_A, cores = _qr_core_basis(factors, prefix)
            core_out = cores[0] + alpha * (cores[1] - cores[0])
            A_k, B_k, e_pct = _core_to_lora_factors(
                Q_B, Q_A, core_out, d_out=d_out, d_in=d_in,
                target_rank=out_rank, lora_alpha=lora_alpha, out_dtype=m["dtype"])
            lora_out[m["key_A"]] = A_k
            lora_out[m["key_B"]] = B_k
            err_pct[prefix] = e_pct
            continue

        if not in_scope:
            _emit_sft_only(prefix, m, factors[0])
            continue

        Q_B, Q_A, cores = _qr_core_basis(factors, prefix)

        if method == "linear":
            core_out = torch.zeros_like(cores[0])
            for M_i, w_i in zip(cores, ws):
                if w_i != 0.0:
                    core_out.add_(M_i, alpha=w_i)
            merged_keys += 1
            Q_A_out = Q_A

        elif method == "slerp":
            M0, M1 = cores[0], cores[1]
            n0 = float(torch.linalg.norm(M0).item())
            n1 = float(torch.linalg.norm(M1).item())
            if n0 < 1e-12 or n1 < 1e-12:
                core_out = (1.0 - slerp_t) * M0 + slerp_t * M1
                lerp_fallbacks += 1
            else:
                dot = max(-1.0, min(1.0, float((M0 * M1).sum().item()) / (n0 * n1)))
                if abs(dot) > slerp_dot_threshold:
                    core_out = (1.0 - slerp_t) * M0 + slerp_t * M1
                    lerp_fallbacks += 1
                else:
                    omega = math.acos(dot)
                    sin_omega = math.sin(omega)
                    c0 = math.sin((1.0 - slerp_t) * omega) / sin_omega
                    c1 = math.sin(slerp_t * omega) / sin_omega
                    interp_norm = (1.0 - slerp_t) * n0 + slerp_t * n1
                    core_out = M0 * (c0 * (interp_norm / n0)) + M1 * (c1 * (interp_norm / n1))
            merged_keys += 1
            Q_A_out = Q_A

        elif method in ("swudi", "aswudi"):
            if is_swudi_excluded(prefix):
                core_out = torch.zeros_like(cores[0])
                inv_n = swudi_scale / float(len(cores))
                for M_i in cores:
                    core_out.add_(M_i, alpha=inv_n)
                averaged_keys += 1
            elif Q_B is None or Q_A is None:
                core_out = cores[0]
                spectral_keys += 1
                kept_ranks.append(0)
            else:
                r_b, r_a = int(Q_B.shape[1]), int(Q_A.shape[1])
                C_c = torch.zeros((r_a, r_a), dtype=torch.float64)
                D_c = torch.zeros((r_b, r_a), dtype=torch.float64)
                M_init = torch.zeros((r_b, r_a), dtype=torch.float64)
                for M_i, w_i in zip(cores, ws):
                    f2 = float((M_i * M_i).sum().item())
                    if f2 <= _SWUDI_EIG_EPS:
                        continue
                    if w_i != 0.0:
                        M_init.add_(M_i, alpha=w_i)
                    mtm = M_i.T @ M_i
                    inv = 1.0 / f2
                    C_c.add_(mtm, alpha=inv)
                    D_c.addmm_(M_i, mtm, alpha=inv)
                if float(C_c.abs().max().item()) == 0.0:
                    core_out = torch.zeros((r_b, r_a), dtype=torch.float64)
                    kept_ranks.append(0)
                else:
                    eigvals_c, eigvecs_c = torch.linalg.eigh(0.5 * (C_c + C_c.T))
                    lam_c = eigvals_c.flip(0).clamp(min=0.0)
                    Q_c = eigvecs_c.flip(1)
                    k_rank, h_c, _ = _swudi_filter_truncated(
                        lam_c, full_dim=d_in, exp_time=swudi_exp, rank_ratio=swudi_rank)
                    gain_c = torch.where(
                        lam_c > _SWUDI_EIG_EPS,
                        h_c / lam_c.clamp(min=_SWUDI_EIG_EPS),
                        torch.zeros_like(lam_c),
                    )
                    residual_c = D_c - M_init @ C_c
                    merged_c = M_init + ((residual_c @ Q_c) * gain_c) @ Q_c.T
                    core_out = merged_c * swudi_scale if swudi_scale != 1.0 else merged_c
                    kept_ranks.append(int(k_rank))
                spectral_keys += 1
            Q_A_out = Q_A

        else:  # curvature_dwm
            M0, M1 = cores[0], cores[1]
            M_d = M1 - M0
            H = hessians.get(prefix) if hessians else None
            if H is None:
                core_out = M0 + curv_alpha * M_d
                Q_A_out = Q_A
            elif H.ndim == 1 and H.shape[0] == d_in:
                h_vec = H.to(torch.float64).clamp(min=0.0)
                damp = max(curv_rho * float(h_vec.mean().item()), 1e-8)
                scale_vec = damp / (h_vec + damp)
                if Q_B is None or Q_A is None:
                    energy_ratios.append(0.0)
                    curvature_keys += 1
                    core_out = M0
                    Q_A_out = Q_A
                else:
                    hQA = Q_A * h_vec.unsqueeze(1)
                    e_before = float((M_d * (M_d @ (Q_A.T @ hQA))).sum().item())
                    e_after = float((M_d * (M_d @ (Q_A.T @ (hQA * (scale_vec * scale_vec).unsqueeze(1))))).sum().item())
                    energy_ratios.append(e_after / max(e_before, 1e-12))
                    curvature_keys += 1
                    W_right_T = Q_A @ M0.T + (Q_A * scale_vec.unsqueeze(1)) @ (curv_alpha * M_d).T
                    Q_A_out, R_A_out = torch.linalg.qr(W_right_T, mode="reduced")
                    core_out = R_A_out.T
            elif H.ndim == 2 and H.shape == (d_in, d_in):
                H64 = 0.5 * (H.to(torch.float64) + H.to(torch.float64).T)
                damp = max(curv_rho * float(torch.diag(H64).mean().item()), 1e-8)
                L = dwm.solve_damped_cholesky(H64, rho=curv_rho)
                if Q_B is None or Q_A is None:
                    energy_ratios.append(0.0)
                    curvature_keys += 1
                    core_out = M0
                    Q_A_out = Q_A
                else:
                    Z = torch.cholesky_solve(Q_A, L)
                    e_before = float((M_d * (M_d @ (Q_A.T @ (H64 @ Q_A)))).sum().item())
                    e_after = (damp * damp) * float((M_d * (M_d @ (Z.T @ (H64 @ Z)))).sum().item())
                    energy_ratios.append(e_after / max(e_before, 1e-12))
                    curvature_keys += 1
                    W_right_T = Q_A @ M0.T + Z @ ((curv_alpha * damp) * M_d).T
                    Q_A_out, R_A_out = torch.linalg.qr(W_right_T, mode="reduced")
                    core_out = R_A_out.T
            else:
                raise ValueError(
                    f"{prefix}: Hessian shape {tuple(H.shape)} incompatible with delta {(d_out, d_in)}"
                )

        A_k, B_k, e_pct = _core_to_lora_factors(
            Q_B, Q_A_out, core_out, d_out=d_out, d_in=d_in,
            target_rank=out_rank, lora_alpha=lora_alpha, out_dtype=m["dtype"])
        lora_out[m["key_A"]] = A_k
        lora_out[m["key_B"]] = B_k
        err_pct[prefix] = e_pct

    if method == "linear":
        info: dict[str, Any] = {
            "method": "linear",
            "weights": ws,
            "merged_keys": merged_keys,
            "total_keys": len(prefixes),
        }
    elif method == "slerp":
        info = {
            "method": "slerp",
            "t": float(slerp_t),
            "merged_keys": merged_keys,
            "lerp_fallbacks": lerp_fallbacks,
        }
    elif method == "layer_typed":
        info = {
            "method": "layer_typed",
            "rl_weights_by_type": type_map,
            "use_ties_trim": False,
            "ties_density": None,
            "counts_by_type": counts_by_type,
            "scoped_layers": sorted(layer_scope) if layer_scope is not None else None,
        }
    elif method in ("swudi", "aswudi"):
        info = {
            "method": "swudi" if swudi_rank is not None else "aswudi",
            "exp_time": None if swudi_exp is None else float(swudi_exp),
            "rank_ratio": None if swudi_rank is None else float(swudi_rank),
            "scaling_factor": float(swudi_scale),
            "spectral_keys": spectral_keys,
            "averaged_keys": averaged_keys,
            "mean_kept_rank": round(sum(kept_ranks) / len(kept_ranks), 3) if kept_ranks else 0.0,
        }
    else:
        info = {
            "method": "curvature_dwm",
            "alpha": float(curv_alpha),
            "rho": float(curv_rho),
            "curvature_keys": curvature_keys,
            "mean_benign_energy_ratio": round(sum(energy_ratios) / len(energy_ratios), 5) if energy_ratios else 1.0,
        }

    info["name"] = spec.name
    info["lora_mode"] = True
    info["svd_max_fro_error_pct"] = max(err_pct.values()) if err_pct else 0.0
    info["svd_mean_fro_error_pct"] = round(sum(err_pct.values()) / max(len(err_pct), 1), 5)
    info["target_rank"] = out_rank
    return lora_out, info


# ---------------------------------------------------------------------------
# Unified candidate builder (supports both PEFT LoRA and dense state dicts)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SoupSpec:
    """Declarative specification for one zero-training-cost soup candidate."""

    name: str
    method: str
    params: dict[str, Any]


def default_soup_grid(
    *,
    full_attn_only: bool = False,
    has_hessians: bool = False,
) -> list[SoupSpec]:
    """Standard zero-cost soup grid for SelfForge post-RL sweeps."""
    scope = sorted(QWEN4_FULL_ATTN_LAYERS) if full_attn_only else None
    grid = [
        SoupSpec("uniform_80_20", "linear", {"w_sft": 0.80, "layer_indices": scope}),
        SoupSpec("uniform_90_10", "linear", {"w_sft": 0.90, "layer_indices": scope}),
        SoupSpec("ties_80_20_d35", "ties", {"w_sft": 0.80, "density": 0.35, "layer_indices": scope}),
        SoupSpec("dare_ties_80_20_p50_d40", "dare_ties", {
            "w_sft": 0.80, "drop_rate": 0.50, "density": 0.40, "seed": 42, "layer_indices": scope,
        }),
        SoupSpec("breadcrumbs_a20_b20_g02", "breadcrumbs", {
            "alpha": 0.20, "beta": 0.20, "gamma": 0.02, "layer_indices": scope,
        }),
        SoupSpec("slerp_t20", "slerp", {"t": 0.20, "layer_indices": scope}),
        SoupSpec("swudi_r65_t1300", "swudi", {
            "exp_time": 1300.0, "rank_ratio": 0.65, "layer_indices": scope,
        }),
        SoupSpec("aswudi_adaptive", "aswudi", {"layer_indices": scope}),
        SoupSpec("layer_typed_attn_vo_heavy", "layer_typed", {
            "rl_weights_by_type": {
                "full_attn_q": 0.10, "full_attn_k": 0.05,
                "full_attn_v": 0.30, "full_attn_o": 0.25,
            },
            "use_ties_trim": True,
            "ties_density": 0.40,
            "layer_indices": scope,
        }),
    ]
    if has_hessians:
        grid.append(SoupSpec("curvature_dwm_a25_rho10", "curvature_dwm", {
            "alpha": 0.25, "rho": 10.0, "layer_indices": scope,
        }))
    return grid


def ties_micro_sweep_grid(
    *,
    full_attn_only: bool = False,
    breadcrumbs_beta: float = 0.20,
    breadcrumbs_gamma: float = 0.02,
) -> list[SoupSpec]:
    """Ready-to-run TIES/Breadcrumbs-TIES micro-sweep around ties_80_20_d35.

    12 TIES + 12 Breadcrumbs-TIES candidates on density
    {0.20, 0.25, 0.30, 0.35} x sft_weight {0.85, 0.90, 0.92} — the neighbourhood
    of the 99/110 CloudRift winner, targeting 100/110 with zero BPB
    regression. Breadcrumbs-TIES keeps the winner's default beta/gamma trims.
    """
    scope = sorted(QWEN4_FULL_ATTN_LAYERS) if full_attn_only else None
    grid: list[SoupSpec] = []
    for w_sft in (0.85, 0.90, 0.92):
        tag = f"{int(round(w_sft * 100))}_{int(round((1.0 - w_sft) * 100))}"
        for density in (0.20, 0.25, 0.30, 0.35):
            d = f"d{int(round(density * 100))}"
            grid.append(SoupSpec(f"ties_{tag}_{d}", "ties", {
                "w_sft": w_sft, "density": density, "layer_indices": scope,
            }))
            grid.append(SoupSpec(f"bties_{tag}_{d}", "breadcrumbs_ties", {
                "w_sft": w_sft, "density": density,
                "beta": breadcrumbs_beta, "gamma": breadcrumbs_gamma,
                "layer_indices": scope,
            }))
    return grid


def exact_soup_grid(
    *,
    full_attn_only: bool = False,
    lora: bool = True,
    w_sft: float = 0.80,
) -> list[SoupSpec]:
    """The clean default exact grid: ONE zero-loss candidate, no SVD anywhere.

    Plain-LoRA parents get the exact rank-concat soup ``concat_lora``: the
    concatenated ``(r_out, alpha_out)`` adapter reproduces
    ``w_sft * dW_sft + (1 - w_sft) * dW_rl`` bit-for-bit (Gen-7 ``r=64,
    alpha=128`` recipe for equal parents). Dense full-weight parents get the
    equally exact weighted-linear candidate (dense souping never factorizes).
    ``full_attn_only`` scopes both to the Qwen4 full-attention layers; modules
    outside the scope retain the SFT delta exactly.
    """
    if isinstance(w_sft, bool) or not (math.isfinite(w_sft) and 0.0 <= w_sft <= 1.0):
        raise ValueError(f"w_sft must be in [0, 1], got {w_sft!r}")
    scope = sorted(QWEN4_FULL_ATTN_LAYERS) if full_attn_only else None
    tag = f"{int(round(w_sft * 100))}_{int(round((1.0 - w_sft) * 100))}"
    params = {"w_sft": w_sft, "layer_indices": scope}
    if lora:
        return [SoupSpec(f"concat_{tag}", "concat_lora", params)]
    return [SoupSpec(f"linear_{tag}", "linear", params)]


def build_soup_candidate(
    spec: SoupSpec,
    sft_sd: StateDict,
    rl_sd: StateDict,
    *,
    lora_alpha: float = 64.0,
    target_rank: int | None = None,
    hessians: Mapping[str, torch.Tensor] | None = None,
    extra_rl_sds: Sequence[StateDict] | None = None,
    rl_lora_alpha: float | None = None,
    extra_lora_alphas: Sequence[float] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Build one soup candidate from SFT + RL (plus optional extra RL checkpoints).

    Automatically detects PEFT LoRA state dicts and runs TIES / DARE-TIES /
    Breadcrumbs / SLERP / Layer-Typed / Curvature-DWM in exact effective
    ``Delta W = (alpha/r) B @ A`` space before SVD re-factorization back to
    PEFT ``(lora_A, lora_B)``.
    """
    p = dict(spec.params)

    def number(key: str, default: float) -> float:
        value = p.get(key, default)
        if isinstance(value, bool):
            raise ValueError(f"{spec.name}: {key} must be a number, not a boolean")
        return float(value)

    raw_layers = p.get("layer_indices")
    layer_scope = frozenset(raw_layers) if raw_layers is not None else None
    lora_mode = is_lora_state_dict(sft_sd)
    w_sft = number("w_sft", 0.80)

    if lora_mode != is_lora_state_dict(rl_sd):
        raise ValueError(
            "incompatible soup parents: SFT and RL must both be plain-LoRA "
            "adapters or both be dense state dicts; mixed LoRA/dense souping "
            "would silently misinterpret one side")
    if lora_mode:
        for i, extra in enumerate(extra_rl_sds or []):
            if not is_lora_state_dict(extra):
                raise ValueError(
                    f"extra RL adapter #{i + 1} is not a plain-LoRA state dict "
                    f"while SFT/RL are; refusing to mix")

    # Exact rank-concat fast path for LoRA: zero-SVD weighted B@A soup over all
    # parents (SFT first), optionally scoped to specific layers.
    if lora_mode and spec.method == "concat_lora":
        parent_sds = [sft_sd, rl_sd, *(extra_rl_sds or [])]
        alphas = list(extra_lora_alphas) if extra_lora_alphas is not None else [
            lora_alpha] * len(extra_rl_sds or [])
        if len(alphas) != len(extra_rl_sds or []):
            raise ValueError("extra_lora_alphas length must match extra_rl_sds")
        parent_alphas = [
            float(lora_alpha),
            float(rl_lora_alpha) if rl_lora_alpha is not None else float(lora_alpha),
            *[float(a) for a in alphas],
        ]
        sd_out = concat_lora_soup(
            sft_sd, rl_sd, w_sft=w_sft, layer_indices=layer_scope,
            extra_rl_sds=extra_rl_sds or None, parent_alphas=parent_alphas)
        parent_ranks = [lora_parent_rank(sd) for sd in parent_sds]
        out_r, out_alpha = concat_lora_output_config(parent_ranks, parent_alphas)
        return sd_out, {
            "name": spec.name,
            "method": "concat_lora",
            "w_sft": w_sft,
            "lora_mode": True,
            "layer_scope": sorted(layer_scope) if layer_scope is not None else None,
            "parent_ranks": parent_ranks,
            "parent_alphas": parent_alphas,
            "out_r": out_r,
            "out_alpha": out_alpha,
        }

    # Exact QR-core subspace fast path for low-rank-preserving LoRA soups:
    # runs linear, SLERP, non-TIES layer-typed, SWUDI/ASWUDI, and Curvature-DWM
    # in the exact R x R orthonormal factor basis without materializing d_out x d_in
    # deltas or running full d_in x d_in eigendecompositions / dense SVDs.
    if (
        lora_mode
        and spec.method in _LORA_SUBSPACE_METHODS
        and not (spec.method == "layer_typed" and bool(p.get("use_ties_trim", False)))
    ):
        return _lora_subspace_soup(
            spec, p, sft_sd, rl_sd,
            w_sft=w_sft,
            layer_scope=layer_scope,
            lora_alpha=lora_alpha,
            target_rank=target_rank,
            hessians=hessians,
            extra_rl_sds=extra_rl_sds,
            rl_lora_alpha=rl_lora_alpha,
            extra_lora_alphas=extra_lora_alphas,
        )

    if lora_mode:
        d_sft, meta = lora_to_effective_deltas(sft_sd, lora_alpha=lora_alpha)
        # Each adapter's Delta W is (its own alpha / r) * B @ A; reusing the
        # SFT alpha for a differently-scaled RL/extra adapter silently
        # rescales its task vector (e.g. alpha 16 read as 64 = 4x weight).
        d_rl, _ = lora_to_effective_deltas(
            rl_sd, lora_alpha=float(rl_lora_alpha) if rl_lora_alpha is not None else lora_alpha)
        alphas = list(extra_lora_alphas) if extra_lora_alphas is not None else [lora_alpha] * len(extra_rl_sds or [])
        if len(alphas) != len(extra_rl_sds or []):
            raise ValueError("extra_lora_alphas length must match extra_rl_sds")
        d_extras = [lora_to_effective_deltas(e, lora_alpha=float(a))[0]
                    for e, a in zip(extra_rl_sds or [], alphas, strict=True)]
        work_sft, work_rl, work_extras = d_sft, d_rl, d_extras
        in_rank = next(iter(meta.values()))["in_rank"]
        out_rank = int(target_rank or in_rank)
    else:
        work_sft, work_rl, work_extras = sft_sd, rl_sd, list(extra_rl_sds or [])
        meta = {}
        out_rank = 0

    all_sds = [work_sft, work_rl, *work_extras]
    n_rl = 1 + len(work_extras)
    weights = [w_sft] + [(1.0 - w_sft) / n_rl] * n_rl

    if spec.method == "linear":
        merged, info = merge_linear(all_sds, weights, layer_indices=layer_scope)
    elif spec.method == "ties":
        ties_base = None if lora_mode else work_sft
        ties_scale = number("scale", 1.0 if lora_mode else (1.0 - w_sft))
        merged, info = merge_ties(
            all_sds, weights,
            density=number("density", 0.35),
            base_sd=ties_base,
            layer_indices=layer_scope,
            scale=ties_scale,
        )
    elif spec.method == "dare_ties":
        dare_base = None if lora_mode else work_sft
        dare_scale = number("scale", 1.0 if lora_mode else (1.0 - w_sft))
        merged, info = merge_dare_ties(
            all_sds, weights,
            drop_rate=number("drop_rate", 0.50),
            density=number("density", 0.40),
            base_sd=dare_base,
            layer_indices=layer_scope,
            seed=int(p.get("seed", 42)),
            scale=dare_scale,
        )
    elif spec.method == "breadcrumbs":
        merged, info = merge_breadcrumbs(
            work_sft, work_rl,
            alpha=float(p.get("alpha", 0.20)),
            beta=float(p.get("beta", 0.20)),
            gamma=float(p.get("gamma", 0.02)),
            layer_indices=layer_scope,
        )
    elif spec.method == "breadcrumbs_ties":
        bties_base = None if lora_mode else work_sft
        bties_scale = number("scale", 1.0 if lora_mode else (1.0 - w_sft))
        merged, info = merge_breadcrumbs_ties(
            all_sds, weights,
            density=number("density", 0.35),
            beta=number("beta", 0.20),
            gamma=number("gamma", 0.02),
            base_sd=bties_base,
            layer_indices=layer_scope,
            scale=bties_scale,
        )
    elif spec.method == "slerp":
        merged, info = merge_slerp(
            work_sft, work_rl,
            t=float(p.get("t", 0.20)),
            layer_indices=layer_scope,
        )
    elif spec.method == "layer_typed":
        merged, info = merge_layer_typed(
            work_sft, work_rl,
            rl_weights_by_type=p.get("rl_weights_by_type"),
            layer_alpha_overrides=p.get("layer_alpha_overrides"),
            layer_indices=layer_scope,
            use_ties_trim=bool(p.get("use_ties_trim", False)),
            ties_density=float(p.get("ties_density", 0.50)),
        )
    elif spec.method in ("swudi", "aswudi"):
        # Dense weights have no pretrained base here: the SFT dict is the anchor
        # (same convention as dense TIES). LoRA mode passes exact deltas.
        swudi_base = None if lora_mode else work_sft
        if spec.method == "aswudi":
            swudi_exp, swudi_rank = None, None
        else:
            raw_exp = p.get("exp_time", 1300.0)
            raw_rank = p.get("rank_ratio", 0.65)
            swudi_exp = None if raw_exp is None else float(raw_exp)
            swudi_rank = None if raw_rank is None else float(raw_rank)
        merged, info = merge_swudi(
            all_sds,
            exp_time=swudi_exp,
            rank_ratio=swudi_rank,
            scaling_factor=float(p.get("scaling_factor", 1.0)),
            base_sd=swudi_base,
            layer_indices=layer_scope,
            # Convex-weighted tau_init anchored at the spec's own SFT/RL
            # blend point — never the raw sum that collapsed to 0/60.
            init_weights=p.get("init_weights", weights),
        )
    elif spec.method == "curvature_dwm":
        merged, info = merge_curvature_dwm_soup(
            work_sft, work_rl, hessians=hessians,
            alpha=float(p.get("alpha", 0.25)),
            rho=float(p.get("rho", 10.0)),
            layer_indices=layer_scope,
        )
    else:
        raise ValueError(f"Unsupported soup method: {spec.method!r}")

    info["name"] = spec.name
    info["lora_mode"] = lora_mode
    if lora_mode:
        lora_out, svd_err = effective_deltas_to_lora(
            merged, meta, target_rank=out_rank, lora_alpha=lora_alpha,
        )
        info["svd_max_fro_error_pct"] = max(svd_err.values()) if svd_err else 0.0
        info["svd_mean_fro_error_pct"] = round(sum(svd_err.values()) / max(len(svd_err), 1), 5)
        info["target_rank"] = out_rank
        return lora_out, info

    return merged, info


# ---------------------------------------------------------------------------
# Zero-Cost Adapter Soup Evaluator & Strict Zero-Regression Promotion Gate
# ---------------------------------------------------------------------------

DEFAULT_PRIMARY_METRIC = ("optbench_v4", "higher")
DEFAULT_GUARD_METRICS: dict[str, str] = {
    "python_bpb": "lower",
    "coding_canary": "higher",
}


def _finite_metric(metrics: Mapping[str, Any], key: str, label: str) -> float:
    if key not in metrics:
        raise ValueError(f"{label} missing required metric {key!r}")
    val = metrics[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{label} metric {key!r} is not a number: {val!r}")
    try:
        fval = float(val)
    except OverflowError:
        # a whole number past the float range: float("9"*400)-scale ingress
        raise ValueError(f"{label} metric {key!r} is not finite: {val!r}") from None
    if not math.isfinite(fval):
        raise ValueError(f"{label} metric {key!r} is not finite: {val!r}")
    return fval


def evaluate_promotion_gate(
    candidate_metrics: Mapping[str, Any],
    incumbent_metrics: Mapping[str, Any],
    *,
    sft_metrics: Mapping[str, Any] | None = None,
    primary_metric: tuple[str, str] = DEFAULT_PRIMARY_METRIC,
    guard_metrics: Mapping[str, str] = DEFAULT_GUARD_METRICS,
    min_primary_gain: float = 1e-9,
) -> dict[str, Any]:
    """Strict zero-regression promotion gate.

    A soup candidate is eligible for promotion ONLY when:
      1. It strictly beats ``incumbent_metrics`` on ``primary_metric`` by at
         least ``min_primary_gain``.
      2. It has ZERO regressions (strictly worse) against ``incumbent_metrics``
         AND (when supplied) ``sft_metrics`` on every metric in ``guard_metrics``.
      3. All compared metrics are finite numbers (fail-closed on NaN/inf/missing).
    """
    p_name, p_dir = primary_metric
    c_prim = _finite_metric(candidate_metrics, p_name, "candidate")
    i_prim = _finite_metric(incumbent_metrics, p_name, "incumbent")
    gain = (c_prim - i_prim) if p_dir == "higher" else (i_prim - c_prim)
    beats_primary = gain > min_primary_gain

    regressions: list[dict[str, Any]] = []
    for g_name, g_dir in guard_metrics.items():
        c_val = _finite_metric(candidate_metrics, g_name, "candidate")
        refs = [("incumbent", incumbent_metrics)]
        if sft_metrics is not None and g_name in sft_metrics:
            refs.append(("sft", sft_metrics))
        for ref_name, ref_map in refs:
            if g_name not in ref_map:
                continue
            r_val = _finite_metric(ref_map, g_name, ref_name)
            worse = (c_val < r_val) if g_dir == "higher" else (c_val > r_val)
            if worse:
                regressions.append({
                    "metric": g_name,
                    "reference": ref_name,
                    "candidate": c_val,
                    "ref_value": r_val,
                    "direction": g_dir,
                })

    eligible = beats_primary and not regressions
    return {
        "eligible": eligible,
        "beats_primary": beats_primary,
        "primary_metric": p_name,
        "primary_gain": round(gain, 6),
        "regressions": regressions,
    }


def evaluate_soup_sweep(
    sft_sd: StateDict,
    rl_sd: StateDict,
    eval_fn: Callable[[str, dict[str, torch.Tensor]], Mapping[str, Any]],
    incumbent_metrics: Mapping[str, Any],
    *,
    specs: Sequence[SoupSpec] | None = None,
    sft_metrics: Mapping[str, Any] | None = None,
    primary_metric: tuple[str, str] = DEFAULT_PRIMARY_METRIC,
    guard_metrics: Mapping[str, str] = DEFAULT_GUARD_METRICS,
    lora_alpha: float = 64.0,
    target_rank: int | None = None,
    hessians: Mapping[str, torch.Tensor] | None = None,
    extra_rl_sds: Sequence[StateDict] | None = None,
    rl_lora_alpha: float | None = None,
    extra_lora_alphas: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Run a zero-training-cost sweep over soup candidates and pick a winner if and only if strictly better."""
    grid = list(specs) if specs is not None else default_soup_grid(has_hessians=bool(hessians))
    p_name, p_dir = primary_metric
    rows: list[dict[str, Any]] = []
    n_evaluated = 0
    best_row: dict[str, Any] | None = None
    best_sd: dict[str, torch.Tensor] | None = None

    for spec in grid:
        cand_sd, build_info = build_soup_candidate(
            spec, sft_sd, rl_sd,
            lora_alpha=lora_alpha,
            target_rank=target_rank,
            hessians=hessians,
            extra_rl_sds=extra_rl_sds,
            rl_lora_alpha=rl_lora_alpha,
            extra_lora_alphas=extra_lora_alphas,
        )
        try:
            metrics = dict(eval_fn(spec.name, cand_sd))
            gate = evaluate_promotion_gate(
                metrics, incumbent_metrics,
                sft_metrics=sft_metrics,
                primary_metric=primary_metric,
                guard_metrics=guard_metrics,
            )
        except Exception as exc:  # fail-closed: a failed eval leg is INCOMPLETE, never eligible
            metrics = {}
            gate = {"eligible": False, "verdict": "INCOMPLETE", "reason": str(exc)}
        row = {
            "name": spec.name,
            "method": spec.method,
            "build": build_info,
            "metrics": metrics,
            "gate": gate,
        }
        rows.append(row)
        if gate.get("verdict") != "INCOMPLETE":
            n_evaluated += 1
        if gate["eligible"]:
            if best_row is None:
                best_row, best_sd = row, cand_sd
            else:
                # Prefer highest primary gain, then lowest total_tokens_to_solve if reported
                g_new = gate["primary_gain"]
                g_old = best_row["gate"]["primary_gain"]
                if g_new > g_old:
                    best_row, best_sd = row, cand_sd
                elif g_new == g_old:
                    t_new = metrics.get("total_tokens_to_solve")
                    t_old = best_row["metrics"].get("total_tokens_to_solve")
                    if isinstance(t_new, (int, float)) and isinstance(t_old, (int, float)) and t_new < t_old:
                        best_row, best_sd = row, cand_sd

    decision = "PROMOTE" if best_row is not None else "HOLD"
    return {
        "schema": "adapter-soup-sweep/1",
        "decision": decision,
        "winner": best_row["name"] if best_row else None,
        "winner_metrics": best_row["metrics"] if best_row else None,
        "winner_state_dict": best_sd,
        "evaluated": n_evaluated,
        "primary_metric": {"name": p_name, "direction": p_dir},
        "guard_metrics": dict(guard_metrics),
        "incumbent_metrics": dict(incumbent_metrics),
        "sft_metrics": dict(sft_metrics) if sft_metrics is not None else None,
        "candidates": rows,
    }


def render_sweep_markdown(report: Mapping[str, Any]) -> str:
    """Render a concise Markdown leaderboard for a soup sweep receipt."""
    p_name = report["primary_metric"]["name"]
    guards = list(report["guard_metrics"].keys())
    cols = ["Candidate", "Method", p_name, *guards, "Tokens to Solve", "Verdict"]
    lines = [
        "# Zero-Cost Adapter Soup Sweep",
        "",
        f"Decision: **{report['decision']}**"
        + (f" (winner: `{report['winner']}`)" if report.get("winner") else " (incumbent retained)"),
        "",
        "| " + " | ".join(cols) + " |",
        "|" + "|".join(["---"] * len(cols)) + "|",
    ]
    for r in report["candidates"]:
        m = r["metrics"]
        g = r["gate"]
        reg_metrics = list(dict.fromkeys(x["metric"] for x in g.get("regressions") or []))
        verdict = "ELIGIBLE" if g["eligible"] else (
            f"INCOMPLETE ({str(g.get('reason') or 'eval failed')[:40]})"
            if g.get("verdict") == "INCOMPLETE"
            else ("REGRESSED (" + ",".join(reg_metrics) + ")"
                  if reg_metrics else "NO_GAIN")
        )
        toks = m.get("total_tokens_to_solve", "—")
        vals = [
            f"`{r['name']}`",
            r["method"],
            str(m.get(p_name, "—")),
            *[str(m.get(k, "—")) for k in guards],
            str(toks),
            verdict,
        ]
        lines.append("| " + " | ".join(vals) + " |")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Safetensors / PEFT directory IO + CLI
# ---------------------------------------------------------------------------

def _peft_config_alpha(alpha: float) -> int | float:
    """Write ``lora_alpha`` as an int when integral (real PEFT configs), else float.

    Heterogeneous rank-concats can produce a fractional alpha/r ratio; the
    saved value must still satisfy ``alpha_out / r_out == SFT alpha / r`` so a
    real PEFT load reproduces the merged delta exactly.
    """
    alpha = float(alpha)
    if not math.isfinite(alpha) or alpha <= 0.0:
        raise ValueError(f"lora_alpha must be finite and > 0, got {alpha!r}")
    return int(alpha) if alpha.is_integer() else alpha


def load_adapter_dir(adapter_dir: Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    from safetensors.torch import load_file

    st_path = adapter_dir / "adapter_model.safetensors"
    cfg_path = adapter_dir / "adapter_config.json"
    if not st_path.is_file():
        raise FileNotFoundError(f"Missing {st_path}")
    sd = load_file(str(st_path))
    cfg = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {}
    return sd, cfg


def save_adapter_dir(
    sd: Mapping[str, torch.Tensor],
    out_dir: Path,
    *,
    template_dir: Path | None = None,
    cfg_override: Mapping[str, Any] | None = None,
) -> Path:
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    # Write through a sibling temp file so a crash mid-save can never leave a
    # truncated adapter_model.safetensors at the final path.
    final = out_dir / "adapter_model.safetensors"
    tmp = out_dir / f".adapter_model.safetensors.tmp-{os.getpid()}"
    try:
        save_file(dict(sd), str(tmp), metadata={"format": "pt"})
        os.replace(tmp, final)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    cfg: dict[str, Any] = {}
    if template_dir is not None and (template_dir / "adapter_config.json").is_file():
        cfg = json.loads((template_dir / "adapter_config.json").read_text())
        for fname in ("researcher-reciprocity-license-1.0.txt", "train.jsonl.manifest.json"):
            src = template_dir / fname
            if src.is_file():
                shutil.copy2(src, out_dir / fname)
    if cfg_override:
        cfg.update(cfg_override)
    if cfg:
        (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    return out_dir


@contextmanager
def staged_grid(out_dir: Path) -> Iterator[Path]:
    """Publish a complete grid with one rename, without overwriting an existing run."""
    if out_dir.is_symlink() or (out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir()))):
        raise ValueError(f"{out_dir} must be a new or empty directory")
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{out_dir.name}.staging-", dir=out_dir.parent) as tmp:
        stage = Path(tmp) / "grid"
        stage.mkdir()
        yield stage
        # Directory rename also refuses a destination that became nonempty meanwhile.
        os.replace(stage, out_dir)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Zero-Cost Adapter Soup Lab & Evaluator CLI")
    ap.add_argument("--sft", type=Path, required=True, help="Stage-1 SFT adapter directory")
    ap.add_argument("--rl", type=Path, required=True, help="Stage-2 RL adapter directory")
    ap.add_argument("--extra-rl", type=Path, action="append", default=[],
                    help="Optional extra RL checkpoints (e.g. rl-35, rl-70, rl-105). "
                         "Weighted (1 - w_sft) / n_rl each, as documented: the "
                         "TIES/DARE research grids and the exact concat soup all "
                         "follow that weighting")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for grid & sweep receipt")
    ap.add_argument("--full-attn-only", action="store_true",
                    help="Scope souping to Qwen4-35B-A3B 10 full-attention layers "
                         "(modules outside the scope keep the SFT delta)")
    ap.add_argument("--grid", choices=["exact", "default", "ties-micro"], default="exact",
                    help="Candidate grid: exact (default) builds ONE zero-SVD "
                         "rank-concat soup candidate; 'default' is the legacy "
                         "9-candidate research sweep (SVD re-factorization); "
                         "'ties-micro' is the TIES/Breadcrumbs-TIES micro-sweep "
                         "around ties_80_20_d35")
    ap.add_argument("--build-grid-only", action="store_true",
                    help="Build all candidate adapter dirs on CPU without running eval")
    ap.add_argument("--incumbent-metrics", type=Path, help="JSON file of incumbent flagship metrics")
    ap.add_argument("--sft-metrics", type=Path, help="Optional JSON file of Stage-1 SFT metrics")
    ap.add_argument("--eval-cmd", type=str,
                    help="Shell command template with {adapter_dir} and {name} returning metrics JSON on stdout")
    ap.add_argument("--primary-metric", default="optbench_v4")
    args = ap.parse_args(argv)

    if not args.build_grid_only:
        for name in ("promoted_winner", "candidates", "sweep_receipt.json", "leaderboard.md"):
            path = args.out_dir / name
            if path.exists() or path.is_symlink():
                ap.error(f"{path} already exists; use a fresh --out-dir for an evaluation")

    sft_sd, sft_cfg = load_adapter_dir(args.sft)
    rl_sd, rl_cfg = load_adapter_dir(args.rl)
    extra_sds, extra_cfgs = [], []
    for p in args.extra_rl:
        sd, cfg = load_adapter_dir(p)
        extra_sds.append(sd)
        extra_cfgs.append(cfg)
    lora_alpha = float(sft_cfg.get("lora_alpha", 64.0))
    rl_lora_alpha = float(rl_cfg.get("lora_alpha", lora_alpha))
    extra_lora_alphas = [float(c.get("lora_alpha", lora_alpha)) for c in extra_cfgs]
    rank = int(sft_cfg.get("r", 32))

    # Plain-LoRA parents must implement exactly the features the soup models:
    # refuse mismatched layouts, auxiliary/nonlinear PEFT variants, and
    # rank/alpha patterns this lab does not implement — never silently accept.
    lora_mode = is_lora_state_dict(sft_sd)
    if lora_mode:
        parents = [("sft", sft_sd, sft_cfg), ("rl", rl_sd, rl_cfg)] + [
            (f"extra-rl #{i}", sd, cfg)
            for i, (sd, cfg) in enumerate(zip(extra_sds, extra_cfgs), start=1)]
        for label, sd, cfg in parents:
            if not is_lora_state_dict(sd):
                ap.error(
                    f"--{label} is not a plain-LoRA state dict while --sft is; "
                    f"mixed LoRA/dense parents are not supported")
            try:
                validate_plain_lora_config(cfg, source=label)
                cfg_r = cfg.get("r")
                tensor_r = lora_parent_rank(sd)
                if cfg_r is not None and int(cfg_r) != tensor_r:
                    raise ValueError(
                        f"config r={cfg_r} does not match adapter tensor rank {tensor_r}")
            except ValueError as exc:
                ap.error(f"{label}: {exc}")

    specs = (exact_soup_grid(full_attn_only=args.full_attn_only, lora=lora_mode)
             if args.grid == "exact"
             else ties_micro_sweep_grid(full_attn_only=args.full_attn_only)
             if args.grid == "ties-micro"
             else default_soup_grid(full_attn_only=args.full_attn_only))

    # Candidates that concat ranks need the saved (r, lora_alpha) to describe
    # the concatenated tensors, not the parents' (r, alpha).
    concat_names = {s.name for s in specs if s.method == "concat_lora"}
    concat_override: dict[str, Any] | None = None
    if lora_mode and concat_names:
        parent_ranks = [lora_parent_rank(sd) for sd in (sft_sd, rl_sd, *extra_sds)]
        out_r, out_alpha = concat_lora_output_config(
            parent_ranks, [lora_alpha, rl_lora_alpha, *extra_lora_alphas])
        concat_override = {"r": int(out_r), "lora_alpha": _peft_config_alpha(out_alpha)}

    def _save_cfg_override(name: str, info: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if info is not None and "out_r" in info:
            return {"r": int(info["out_r"]), "lora_alpha": _peft_config_alpha(info["out_alpha"])}
        if concat_override is not None and name in concat_names:
            return dict(concat_override)
        return {"r": rank, "lora_alpha": int(lora_alpha)}

    if args.build_grid_only:
        manifest: list[dict[str, Any]] = []
        with staged_grid(args.out_dir) as staging:
            for spec in specs:
                cand_sd, info = build_soup_candidate(
                    spec, sft_sd, rl_sd,
                    lora_alpha=lora_alpha, target_rank=rank, extra_rl_sds=extra_sds,
                    rl_lora_alpha=rl_lora_alpha, extra_lora_alphas=extra_lora_alphas,
                )
                save_adapter_dir(
                    cand_sd, staging / spec.name,
                    template_dir=args.sft,
                    cfg_override=_save_cfg_override(spec.name, info),
                )
                info["adapter_dir"] = str(args.out_dir / spec.name)
                manifest.append(info)
            (staging / "sweep_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(
            {"built": len(manifest), "out_dir": str(args.out_dir), "grid": args.grid},
            indent=2))
        return 0

    if not args.incumbent_metrics or not args.eval_cmd:
        ap.error("--incumbent-metrics and --eval-cmd are required unless --build-grid-only is set")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    incumbent = json.loads(args.incumbent_metrics.read_text())
    sft_m = json.loads(args.sft_metrics.read_text()) if args.sft_metrics else None

    def _run_eval(name: str, cand_sd: dict[str, torch.Tensor]) -> Mapping[str, Any]:
        dest = save_adapter_dir(
            cand_sd, args.out_dir / "candidates" / name,
            template_dir=args.sft,
            cfg_override=_save_cfg_override(name),
        )
        cmd = args.eval_cmd.format(adapter_dir=str(dest), name=name)
        proc = subprocess.run(shlex.split(cmd), capture_output=True, text=True, check=True)
        return json.loads(proc.stdout.strip().splitlines()[-1])

    report = evaluate_soup_sweep(
        sft_sd, rl_sd, _run_eval, incumbent,
        specs=specs, sft_metrics=sft_m,
        primary_metric=(args.primary_metric, "higher"),
        lora_alpha=lora_alpha, target_rank=rank, extra_rl_sds=extra_sds,
        rl_lora_alpha=rl_lora_alpha, extra_lora_alphas=extra_lora_alphas,
    )
    winner_sd = report.pop("winner_state_dict")
    if report["decision"] == "PROMOTE" and winner_sd is not None:
        save_adapter_dir(
            winner_sd, args.out_dir / "promoted_winner",
            template_dir=args.sft,
            cfg_override=_save_cfg_override(str(report["winner"])),
        )
    (args.out_dir / "sweep_receipt.json").write_text(json.dumps(report, indent=2) + "\n")
    md = render_sweep_markdown(report)
    (args.out_dir / "leaderboard.md").write_text(md)
    print(md)
    if report["evaluated"] == 0:
        # every eval leg failed (e.g. a mistyped --eval-cmd): that is an
        # unusable sweep, not a "no candidate was good enough" HOLD
        print("[soup] error: no candidate was evaluated", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
