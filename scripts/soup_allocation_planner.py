#!/usr/bin/env python3
"""Checkpoint-soup & EMA-window allocation planner (WB #284, #16317).

The "Weight-Averaging Allocation Law" is the geometric allocation rule from
Model Stock (Jang et al., ECCV 2024, arXiv:2403.19522): given a pre-trained
anchor ``w0`` and ``N`` fine-tuned checkpoints whose deltas ``w_i - w0`` make
mean pairwise angle ``theta``, the weight closest to the center of the
fine-tuned distribution sits at

    w_H = t* * w_centroid + (1 - t*) * w0,   t* = N cos t / ((N-1) cos t + 1)

where ``w_centroid`` is any convex combination of the checkpoints. This module
plans that allocation without ever training: it picks a trailing window of
checkpoints, assigns the within-centroid weights (uniform soup or an
exponential EMA window), splits ``t*`` between centroid and anchor, and then
verifies every materialized candidate on a caller-supplied held-out eval
against the anchor AND every single checkpoint in the window. A candidate only
wins by strictly beating the best reference on the primary metric with zero
guard regressions — the same fail-closed gate semantics as
``moe_soup.beats_all`` / ``adapter_soup_lab.evaluate_promotion_gate``.

TIES floor: SelfForge soup policy never trims below density 0.30 (below that
the disjoint-merge mask starves low-magnitude shared deltas; the 99/110
CloudRift sweep family lives at 0.30-0.40). Every plan enforces
``density = max(requested, TIES_DENSITY_FLOOR)`` and records both values, so a
caller asking for a thinner trim is visibly clamped rather than silently
allowed.

Nothing here downloads weights: checkpoints are state dicts in memory (tests
use synthetic tensors) or local ``*.safetensors`` files passed on the CLI.

Usage:
    # Plan only: prints the candidate allocation table as JSON.
    python3 scripts/soup_allocation_planner.py \\
        --anchor /path/to/base.safetensors \\
        --ckpt step4000=/path/to/ckpt_4000.safetensors \\
        --ckpt step5000=/path/to/ckpt_5000.safetensors \\
        --ckpt step6000=/path/to/ckpt_6000.safetensors \\
        --window-sizes 2,3 --ema-decays 0.7,0.9

    # Plan + held-out-verified selection: each candidate is materialized into a
    # workdir and scored by an eval command writing a metrics JSON to {out}.
    python3 scripts/soup_allocation_planner.py \\
        --anchor base.safetensors --ckpt a=a.safetensors --ckpt b=b.safetensors \\
        --eval-cmd 'python3 eval_holdout.py --ckpt {sd_dir} --out {out}' \\
        --primary-metric holdout_bpb --primary-direction lower \\
        --guard-metric python_bpb:lower --guard-metric canary:higher \\
        --out selection.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

StateDict = Mapping[str, torch.Tensor]

# SelfForge TIES floor (WB #284): never plan a trim thinner than 30%.
TIES_DENSITY_FLOOR = 0.30

DEFAULT_WINDOW_SIZES: tuple[int, ...] = (2, 3)
DEFAULT_EMA_DECAYS: tuple[float, ...] = (0.7, 0.9)
DEFAULT_PRIMARY_METRIC = ("holdout_bpb", "lower")

# L2-cache-friendly tile sizes (FP64 scratch stays cache-resident on CPU;
# GPU uses larger tiles to amortize kernel launch overhead).
_CPU_TILE_ELEMS = 16_384
_CPU_TIES_TILE_ELEMS = 32_768
_CPU_HIST_TILE_ELEMS = 32_768
_CPU_SELECT_MAX_ELEMS = 2_097_152
_GPU_TILE_ELEMS = 4_194_304
_F64_TOP16_OFFSET = 3 if sys.byteorder == "little" else 0


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _float_keys(sd: StateDict) -> list[str]:
    return [k for k, t in sd.items() if t.is_floating_point()]


def _validate_schema(anchor: StateDict, sds: Mapping[str, StateDict]) -> list[str]:
    """All dicts must share the key set; float tensors same shape/dtype."""
    keys = list(anchor)
    float_keys = _float_keys(anchor)
    if not float_keys:
        raise ValueError("anchor has no floating-point tensors")
    for name, sd in sds.items():
        if set(sd) != set(keys):
            diff = sorted(set(sd) ^ set(keys))
            raise ValueError(f"checkpoint {name!r} keys differ from anchor: {diff[:5]}")
        for k in float_keys:
            a, b = anchor[k], sd[k]
            if a.shape != b.shape:
                raise ValueError(f"{name!r}/{k}: shape {tuple(b.shape)} vs anchor {tuple(a.shape)}")
            if a.dtype != b.dtype:
                raise ValueError(f"{name!r}/{k}: dtype {b.dtype} vs anchor {a.dtype}")
    return float_keys


def _flat_view(t: torch.Tensor) -> torch.Tensor:
    return t.view(-1) if t.is_contiguous() else t.reshape(-1)


def _is_finite_tensor(t: torch.Tensor) -> bool:
    """Exact finiteness check; avoids slow PyTorch CPU BF16/FP16 isfinite loops."""
    numel = t.numel()
    if numel == 0:
        return True
    if t.device.type == "cpu" and t.is_contiguous():
        dt = t.dtype
        if dt is torch.bfloat16:
            u = t.view(torch.uint16).numpy().reshape(-1)
            for s in range(0, numel, _CPU_HIST_TILE_ELEMS):
                if np.any((u[s:s + _CPU_HIST_TILE_ELEMS] & 0x7F80) == 0x7F80):
                    return False
            return True
        if dt is torch.float16:
            u = t.view(torch.uint16).numpy().reshape(-1)
            for s in range(0, numel, _CPU_HIST_TILE_ELEMS):
                if np.any((u[s:s + _CPU_HIST_TILE_ELEMS] & 0x7C00) == 0x7C00):
                    return False
            return True
        if dt is torch.float32:
            u = t.view(torch.uint32).numpy().reshape(-1)
            for s in range(0, numel, _CPU_HIST_TILE_ELEMS):
                if np.any((u[s:s + _CPU_HIST_TILE_ELEMS] & 0x7F800000) == 0x7F800000):
                    return False
            return True
        if dt is torch.float64:
            arr = t.numpy().reshape(-1)
            for s in range(0, numel, _CPU_HIST_TILE_ELEMS):
                if not np.isfinite(arr[s:s + _CPU_HIST_TILE_ELEMS]).all():
                    return False
            return True
    return bool(torch.isfinite(t).all())


def _load_f64(src: torch.Tensor, dst: torch.Tensor, f32_buf: torch.Tensor | None) -> None:
    """Copy a 1D tile into FP64 scratch (bit-exact FP16->FP32->FP64 fast path on CPU)."""
    if f32_buf is not None and src.dtype is torch.float16 and src.device.type == "cpu":
        tmp = f32_buf[:src.numel()]
        tmp.copy_(src)
        dst.copy_(tmp)
    else:
        dst.copy_(src)


def _check_finite(
    sd: StateDict,
    float_keys: Sequence[str],
    label: str,
    verified: set[tuple[int, int]] | None = None,
) -> None:
    for k in float_keys:
        t = sd[k]
        if verified is not None and not t.is_inference():
            sig = (id(t), t._version)
            if sig in verified:
                continue
            if not _is_finite_tensor(t):
                raise ValueError(f"{label}: non-finite values in {k!r}")
            verified.add(sig)
        elif not _is_finite_tensor(t):
            raise ValueError(f"{label}: non-finite values in {k!r}")


# ---------------------------------------------------------------------------
# Geometry: checkpoint deltas vs the anchor
# ---------------------------------------------------------------------------

def delta_vector(sd: StateDict, anchor: StateDict, float_keys: Sequence[str]) -> torch.Tensor:
    """Flattened fp64 task vector ``sd - anchor`` over all floating tensors."""
    return torch.cat([(sd[k].to(torch.float64) - anchor[k].to(torch.float64)).reshape(-1)
                      for k in float_keys])


def delta_cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    """Cosine between two flattened delta vectors, clamped to [-1, 1]."""
    denom = float(a.norm()) * float(b.norm())
    if denom <= 0.0:
        raise ValueError("zero-magnitude delta: cosine is undefined")
    return max(-1.0, min(1.0, float(torch.dot(a.reshape(-1), b.reshape(-1)).item()) / denom))


def _mean_cosine_from_gram(gram: torch.Tensor) -> float:
    """Mean pairwise cosine over strict upper triangle of a Gram matrix."""
    g = gram.detach().cpu()
    n = g.shape[0]
    norms = [math.sqrt(max(0.0, float(g[i, i].item()))) for i in range(n)]
    acc, count = 0.0, 0
    for i in range(n):
        ni = norms[i]
        for j in range(i + 1, n):
            denom = ni * norms[j]
            if denom <= 0.0:
                raise ValueError("zero-magnitude delta: cosine is undefined")
            acc += max(-1.0, min(1.0, float(g[i, j].item()) / denom))
            count += 1
    return acc / count


def _delta_gram_matrix(
    anchor: StateDict,
    checkpoints: Mapping[str, StateDict],
    names: Sequence[str],
    float_keys: Sequence[str],
) -> torch.Tensor:
    """Stream L2-tiled FP64 deltas into the symmetric Gram matrix ``D @ D.T``.

    Casts each anchor tile once, packs small tensors into shared tiles so BLAS-3
    ``addmm_`` amortizes overhead, and keeps peak working memory at ``O(N * tile)``
    instead of materializing ``N`` full-model FP64 task vectors.
    """
    m = len(names)
    dev = anchor[float_keys[0]].device
    tile = _CPU_TILE_ELEMS if dev.type == "cpu" else _GPU_TILE_ELEMS
    gram = torch.zeros((m, m), dtype=torch.float64, device=dev)
    anchor_buf = torch.empty(tile, dtype=torch.float64, device=dev)
    delta_buf = torch.empty((m, tile), dtype=torch.float64, device=dev)
    has_fp16 = dev.type == "cpu" and any(anchor[k].dtype is torch.float16 for k in float_keys)
    f32_buf = torch.empty(tile, dtype=torch.float32, device=dev) if has_fp16 else None

    pos = 0
    for k in float_keys:
        a_flat = _flat_view(anchor[k])
        numel = a_flat.numel()
        if numel == 0:
            continue
        c_flats = [_flat_view(checkpoints[name][k]) for name in names]
        offset = 0
        while offset < numel:
            take = min(tile - pos, numel - offset)
            end = offset + take
            a_dst = anchor_buf[:take]
            _load_f64(a_flat[offset:end], a_dst, f32_buf)
            for i, cf in enumerate(c_flats):
                row = delta_buf[i, pos:pos + take]
                _load_f64(cf[offset:end], row, f32_buf)
                row.sub_(a_dst)
            pos += take
            offset = end
            if pos == tile:
                gram.addmm_(delta_buf, delta_buf.T)
                pos = 0
    if pos > 0:
        d = delta_buf[:, :pos]
        gram.addmm_(d, d.T)
    return gram


def mean_pairwise_cosine(deltas: Sequence[torch.Tensor]) -> float:
    """Mean cosine over all unordered pairs; the Model Stock theta estimate."""
    n = len(deltas)
    if n < 2:
        raise ValueError(f"mean pairwise cosine needs >= 2 deltas, got {n}")
    flats = [_flat_view(d) for d in deltas]
    numel = flats[0].numel()
    dev = flats[0].device
    if all(f.numel() == numel and f.device == dev for f in flats):
        if numel == 0:
            raise ValueError("zero-magnitude delta: cosine is undefined")
        tile = _CPU_TILE_ELEMS if dev.type == "cpu" else _GPU_TILE_ELEMS
        if numel <= tile:
            mat = torch.stack([f.to(torch.float64) for f in flats])
            gram = mat @ mat.T
        else:
            gram = torch.zeros((n, n), dtype=torch.float64, device=dev)
            buf = torch.empty((n, tile), dtype=torch.float64, device=dev)
            has_fp16 = dev.type == "cpu" and any(f.dtype is torch.float16 for f in flats)
            f32_buf = torch.empty(tile, dtype=torch.float32, device=dev) if has_fp16 else None
            for s in range(0, numel, tile):
                e = min(s + tile, numel)
                take = e - s
                sub = buf[:, :take]
                for i, f in enumerate(flats):
                    _load_f64(f[s:e], sub[i], f32_buf)
                gram.addmm_(sub, sub.T)
        if bool(torch.isfinite(gram.diagonal()).all()):
            return _mean_cosine_from_gram(gram)
    acc, count = 0.0, 0
    for i in range(n):
        for j in range(i + 1, n):
            acc += delta_cosine(deltas[i], deltas[j])
            count += 1
    return acc / count


# ---------------------------------------------------------------------------
# The allocation law
# ---------------------------------------------------------------------------

def model_stock_t(n: int, cos_theta: float) -> float:
    """Optimal centroid-vs-anchor allocation ``t* = N cos / ((N-1) cos + 1)``.

    Clamped to [0, 1]: at ``cos = 1`` the checkpoints agree and ``t* = 1``
    (pure centroid); at ``cos <= 0`` the deltas point apart and the anchor
    keeps all the weight (``t* = 0``). ``cos -> -1`` would divide by zero —
    the clamp turns that regime into ``t* = 0`` too.
    """
    if n < 2:
        raise ValueError(f"model_stock_t needs >= 2 checkpoints, got {n}")
    if not (isinstance(cos_theta, (int, float)) and math.isfinite(cos_theta)):
        raise ValueError(f"cos_theta must be finite, got {cos_theta!r}")
    cos_theta = max(-1.0, min(1.0, float(cos_theta)))
    denom = (n - 1) * cos_theta + 1.0
    if denom <= 0.0 or cos_theta <= 0.0:
        return 0.0
    return max(0.0, min(1.0, n * cos_theta / denom))


def uniform_weights(k: int) -> list[float]:
    if k < 1:
        raise ValueError(f"window size must be >= 1, got {k}")
    return [1.0 / k] * k


def ema_window_weights(k: int, decay: float) -> list[float]:
    """EMA weights over a window of ``k`` checkpoints, oldest -> newest.

    ``w_i ∝ decay ** (k - 1 - i)`` so the newest checkpoint carries the most
    mass. ``decay = 1`` degenerates to uniform; ``decay -> 0`` to last-only.
    """
    if k < 1:
        raise ValueError(f"window size must be >= 1, got {k}")
    if not (isinstance(decay, (int, float)) and math.isfinite(decay) and 0.0 < decay <= 1.0):
        raise ValueError(f"decay must be a finite number in (0, 1], got {decay!r}")
    raw = [float(decay) ** (k - 1 - i) for i in range(k)]
    total = sum(raw)
    return [r / total for r in raw]


def enforce_density_floor(requested: float) -> float:
    """Clamp a requested TIES density to the 0.30 floor; reject non-positive."""
    if not (isinstance(requested, (int, float)) and math.isfinite(requested) and requested > 0):
        raise ValueError(f"density must be a finite number > 0, got {requested!r}")
    return min(1.0, max(float(requested), TIES_DENSITY_FLOOR))


# ---------------------------------------------------------------------------
# Plans
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AllocationPlan:
    """One candidate soup allocation.

    ``weights`` is a convex within-centroid allocation over ``window``
    (oldest -> newest). ``t_star`` is the centroid-vs-anchor split from the
    allocation law, so the materialized soup is
    ``(1 - t*) * anchor + t* * sum_i weights[i] * ckpt_i`` — or the TIES
    equivalent with per-checkpoint deltas trimmed at ``density``.
    """

    name: str
    strategy: str                       # "uniform" | "ema_window"
    window: tuple[str, ...]
    weights: tuple[float, ...]
    t_star: float
    cos_theta: float
    density: float
    merge: str = "linear"               # "linear" | "ties"
    requested_density: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def anchor_weight(self) -> float:
        return 1.0 - self.t_star

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "strategy": self.strategy,
            "merge": self.merge,
            "window": list(self.window),
            "weights": dict(zip(self.window, self.weights)),
            "t_star": round(self.t_star, 6),
            "anchor_weight": round(self.anchor_weight, 6),
            "cos_theta": round(self.cos_theta, 6),
            "density": self.density,
            "requested_density": self.requested_density,
            **({"extra": self.extra} if self.extra else {}),
        }


def plan_allocations(
    checkpoints: Mapping[str, StateDict],
    anchor: StateDict,
    *,
    window_sizes: Sequence[int] = DEFAULT_WINDOW_SIZES,
    ema_decays: Sequence[float] = DEFAULT_EMA_DECAYS,
    density: float = TIES_DENSITY_FLOOR,
    merge: str = "linear",
) -> list[AllocationPlan]:
    """Build the candidate set for one anchor + ordered checkpoint pool.

    ``checkpoints`` is an insertion-ordered name -> state-dict map, oldest to
    newest (the order a trainer wrote them). For each trailing window of size
    ``k`` the plan set carries one uniform allocation and one EMA-window
    allocation per decay; all share the window's Model Stock ``t*`` and the
    enforced density.
    """
    if merge not in ("linear", "ties"):
        raise ValueError(f"merge must be 'linear' or 'ties', got {merge!r}")
    names = list(checkpoints)
    n = len(names)
    if n < 2:
        raise ValueError(f"need >= 2 checkpoints to plan a soup, got {n}")
    enforced_density = enforce_density_floor(density)
    float_keys = _validate_schema(anchor, checkpoints)

    sizes = sorted({k for k in window_sizes if 1 < k <= n} | {min(2, n)})
    decays = [float(d) for d in ema_decays]
    for d in decays:
        ema_window_weights(2, d)  # validates range

    # Checkpoints outside the widest window still get finiteness checks, but
    # only the trailing `max_window` checkpoints enter any Gram submatrix.
    max_window = sizes[-1]
    for name in names[:-max_window]:
        _check_finite(checkpoints[name], float_keys, name)

    active_names = names[-max_window:]
    gram = _delta_gram_matrix(anchor, checkpoints, active_names, float_keys)
    fallback_deltas: dict[str, torch.Tensor] | None = None
    if not bool(torch.isfinite(gram.diagonal()).all()):
        for name in active_names:
            _check_finite(checkpoints[name], float_keys, name)
        fallback_deltas = {
            name: delta_vector(checkpoints[name], anchor, float_keys)
            for name in active_names
        }

    plans: list[AllocationPlan] = []
    used_names: set[str] = set()

    def _name(base: str) -> str:
        """Plan names must be unique: selection receipts key on them."""
        name, i = base, 2
        while name in used_names:
            name, i = f"{base}#{i}", i + 1
        used_names.add(name)
        return name

    for k in sizes:
        window = tuple(names[-k:])
        if fallback_deltas is not None:
            cos_theta = mean_pairwise_cosine([fallback_deltas[c] for c in window])
        else:
            start = max_window - k
            cos_theta = _mean_cosine_from_gram(gram[start:, start:])
        t_star = model_stock_t(k, cos_theta)
        tag = f"k{k}_t{int(round(t_star * 100))}"
        common = {
            "window": window,
            "t_star": t_star,
            "cos_theta": cos_theta,
            "density": enforced_density,
            "requested_density": float(density),
            "merge": merge,
        }
        plans.append(AllocationPlan(
            name=_name(f"uniform_{tag}"), strategy="uniform",
            weights=tuple(uniform_weights(k)), **common))
        for d in decays:
            # Percent-precision decay tag: two decays rounding alike at one
            # decimal (0.95 and 1.0 both gave "ema10") must not share a name.
            plans.append(AllocationPlan(
                name=_name(f"ema{int(round(d * 100)):02d}_{tag}"), strategy="ema_window",
                weights=tuple(ema_window_weights(k, d)),
                extra={"decay": d}, **common))
    return plans


# ---------------------------------------------------------------------------
# Materialization
# ---------------------------------------------------------------------------

def _select_kth_narrow(arr: np.ndarray, k: int) -> float:
    """Iterative MSB 16-bit radix narrowing on finite non-negative float64."""
    while arr.size > 4096:
        u = arr.view(np.uint64)
        umin = int(u.min())
        umax = int(u.max())
        if umin == umax:
            return float(arr[0])
        shift = max(0, (umin ^ umax).bit_length() - 16)
        keys = ((u >> np.uint64(shift)) & np.uint64(0xFFFF)).astype(np.intp)
        hist = np.bincount(keys, minlength=65536)
        cs = np.cumsum(hist)
        b = int(np.searchsorted(cs, k, side="right"))
        k -= int(cs[b - 1]) if b > 0 else 0
        sub = arr[keys == b]
        if sub.size == arr.size:
            break
        arr = sub
    return float(arr[0]) if arr.size <= 1 else float(np.partition(arr, k)[k])


def _select_kth_f64(arr: np.ndarray, k: int) -> float:
    """Exact k-th smallest (0-indexed) finite non-negative float64.

    Top-16-bit IEEE-754 bucket select (sign=0, 11-bit exponent, top 4 mantissa
    bits -> 0..32767) followed by MSB radix narrowing and ``np.partition``.
    O(N) worst-case even under heavy quantized BF16/FP16 ties.
    """
    n = arr.size
    if n <= 1:
        return float(arr[0])
    if n <= 4096:
        return float(np.partition(arr, k)[k])
    keys = arr.view(np.uint16)[_F64_TOP16_OFFSET::4]
    hist = np.bincount(keys, minlength=32768)
    cs = np.cumsum(hist)
    b = int(np.searchsorted(cs, k, side="right"))
    rem = k - (int(cs[b - 1]) if b > 0 else 0)
    sub = arr[keys == b]
    if sub.size <= 1:
        return float(sub[0])
    su = sub.view(np.uint64)
    if int(su.min()) == int(su.max()):
        return float(sub[0])
    return _select_kth_narrow(sub, rem)


class _MaterializeScratch:
    """Reusable FP64/FP32 scratch buffers shared across tensors in one materialize call."""

    def __init__(self) -> None:
        self.select_a: torch.Tensor | None = None
        self.select_d: torch.Tensor | None = None
        self.select_f32: torch.Tensor | None = None
        self.tile_base: torch.Tensor | None = None
        self.tile_acc: torch.Tensor | None = None
        self.tile_tmp: torch.Tensor | None = None
        self.tile_den: torch.Tensor | None = None
        self.tile_prod: torch.Tensor | None = None
        self.tile_D: torch.Tensor | None = None
        self.tile_f32: torch.Tensor | None = None

    def ensure_select_cpu(self, numel: int, need_f32: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if self.select_a is None or self.select_a.numel() < numel:
            self.select_a = torch.empty(numel, dtype=torch.float64)
            self.select_d = torch.empty(numel, dtype=torch.float64)
        if need_f32 and (self.select_f32 is None or self.select_f32.numel() < numel):
            self.select_f32 = torch.empty(numel, dtype=torch.float32)
        return self.select_a[:numel], self.select_d[:numel], (self.select_f32[:numel] if need_f32 else None)

    def ensure_linear(
        self, tile: int, dev: torch.device, need_f32: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if self.tile_base is None or self.tile_base.device != dev or self.tile_base.numel() < tile:
            self.tile_base = torch.empty(tile, dtype=torch.float64, device=dev)
            self.tile_acc = torch.empty(tile, dtype=torch.float64, device=dev)
            self.tile_tmp = torch.empty(tile, dtype=torch.float64, device=dev)
        if need_f32 and (self.tile_f32 is None or self.tile_f32.device != dev or self.tile_f32.numel() < tile):
            self.tile_f32 = torch.empty(tile, dtype=torch.float32, device=dev)
        return (
            self.tile_base[:tile],
            self.tile_acc[:tile],
            self.tile_tmp[:tile],
            self.tile_f32[:tile] if need_f32 else None,
        )

    def ensure_ties(
        self, w_count: int, tile: int, dev: torch.device, need_f32: bool,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None
    ]:
        if (
            self.tile_base is None or self.tile_base.device != dev or self.tile_base.numel() < tile
            or self.tile_den is None or self.tile_den.device != dev or self.tile_den.numel() < tile
            or self.tile_prod is None or self.tile_prod.device != dev or self.tile_prod.numel() < tile
        ):
            self.tile_base = torch.empty(tile, dtype=torch.float64, device=dev)
            self.tile_acc = torch.empty(tile, dtype=torch.float64, device=dev)
            self.tile_tmp = torch.empty(tile, dtype=torch.float64, device=dev)
            self.tile_den = torch.empty(tile, dtype=torch.float64, device=dev)
            self.tile_prod = torch.empty(tile, dtype=torch.float64, device=dev)
        if (
            self.tile_D is None or self.tile_D.device != dev
            or self.tile_D.shape[0] < w_count or self.tile_D.shape[1] < tile
        ):
            self.tile_D = torch.empty((w_count, tile), dtype=torch.float64, device=dev)
        if need_f32 and (self.tile_f32 is None or self.tile_f32.device != dev or self.tile_f32.numel() < tile):
            self.tile_f32 = torch.empty(tile, dtype=torch.float32, device=dev)
        return (
            self.tile_base[:tile],
            self.tile_D[:w_count, :tile],
            self.tile_acc[:tile],
            self.tile_tmp[:tile],
            self.tile_den[:tile],
            self.tile_prod[:tile],
            self.tile_f32[:tile] if need_f32 else None,
        )


def _ties_thresholds_for_tensor(
    a_flat: torch.Tensor,
    ckpt_flats: Sequence[torch.Tensor],
    density: float,
    scratch: _MaterializeScratch,
    thresh_cache: dict[tuple[int, int, int, int, float], float] | None = None,
    orig_anchor: torch.Tensor | None = None,
    orig_ckpts: Sequence[torch.Tensor] | None = None,
) -> list[float]:
    """Exact per-checkpoint TIES magnitude thresholds for one tensor.

    On CPU, tensors up to ``_CPU_SELECT_MAX_ELEMS`` use a single reusable FP64
    buffer + top-16-bit IEEE-754 bucket selection (anchor cast once across all
    checkpoints); larger tensors stream a 2-pass top-16-bit histogram so peak
    working memory stays bounded. Non-CPU tensors stay on-device.
    """
    numel = a_flat.numel()
    w = len(ckpt_flats)
    k_keep = max(1, int(math.ceil(numel * density)))
    if numel == 0 or density >= 1.0 or k_keep >= numel:
        return [0.0] * w
    nth = numel - k_keep

    out: list[float | None] = [None] * w
    cache_keys: list[tuple[int, int, int, int, float] | None] = [None] * w
    need: list[int] = []
    if (thresh_cache is not None and orig_anchor is not None and orig_ckpts is not None
            and not orig_anchor.is_inference()
            and not any(c.is_inference() for c in orig_ckpts)):
        a_id, a_ver = id(orig_anchor), orig_anchor._version
        for i, c_orig in enumerate(orig_ckpts):
            ck = (a_id, a_ver, id(c_orig), c_orig._version, density)
            cache_keys[i] = ck
            hit = thresh_cache.get(ck)
            if hit is not None:
                out[i] = hit
            else:
                need.append(i)
    else:
        need = list(range(w))

    if not need:
        return [float(x) for x in out]

    dev = a_flat.device
    if dev.type != "cpu":
        base = a_flat.to(torch.float64)
        buf = torch.empty(numel, dtype=torch.float64, device=dev)
        for i in need:
            buf.copy_(ckpt_flats[i]).sub_(base).abs_()
            th = float(torch.kthvalue(buf, nth + 1).values.item())
            out[i] = th
            if thresh_cache is not None and cache_keys[i] is not None:
                thresh_cache[cache_keys[i]] = th
        return [float(x) for x in out]

    need_f32 = a_flat.dtype is torch.float16
    if numel <= _CPU_SELECT_MAX_ELEMS:
        buf_a, buf_d, f32_buf = scratch.ensure_select_cpu(numel, need_f32)
        _load_f64(a_flat, buf_a, f32_buf)
        buf_np = buf_d.numpy()
        for i in need:
            _load_f64(ckpt_flats[i], buf_d, f32_buf)
            buf_d.sub_(buf_a).abs_()
            th = _select_kth_f64(buf_np, nth)
            out[i] = th
            if thresh_cache is not None and cache_keys[i] is not None:
                thresh_cache[cache_keys[i]] = th
        return [float(x) for x in out]

    # Huge tensors (> _CPU_SELECT_MAX_ELEMS): bounded-memory streaming 2-pass top-16-bit select
    tile = _CPU_HIST_TILE_ELEMS
    buf_a, buf_c, f32_buf = scratch.ensure_select_cpu(tile, need_f32)
    c_np = buf_c.numpy()
    hists = [np.zeros(32768, dtype=np.int64) for _ in need]
    zeros = [0] * len(need)
    for s in range(0, numel, tile):
        length = min(tile, numel - s)
        ba, bc = buf_a[:length], buf_c[:length]
        _load_f64(a_flat[s:s + length], ba, f32_buf)
        cn = c_np[:length]
        for j, i in enumerate(need):
            _load_f64(ckpt_flats[i][s:s + length], bc, f32_buf)
            bc.sub_(ba).abs_()
            zeros[j] += length - int(np.count_nonzero(cn.view(np.uint64)))
            hists[j] += np.bincount(cn.view(np.uint16)[_F64_TOP16_OFFSET::4], minlength=32768)

    pending: list[tuple[int, int, int, np.ndarray]] = []
    pos_list: list[int] = []
    for j, i in enumerate(need):
        if zeros[j] > nth:
            out[i] = 0.0
            if thresh_cache is not None and cache_keys[i] is not None:
                thresh_cache[cache_keys[i]] = 0.0
            continue
        cs = np.cumsum(hists[j])
        bucket = int(np.searchsorted(cs, nth, side="right"))
        rem = nth - (int(cs[bucket - 1]) if bucket > 0 else 0)
        bcount = int(hists[j][bucket])
        pending.append((i, bucket, rem, np.empty(bcount, dtype=np.float64)))
        pos_list.append(0)

    if pending:
        for s in range(0, numel, tile):
            length = min(tile, numel - s)
            ba, bc = buf_a[:length], buf_c[:length]
            _load_f64(a_flat[s:s + length], ba, f32_buf)
            cn = c_np[:length]
            for p_idx, (i, bucket, _rem, cand) in enumerate(pending):
                _load_f64(ckpt_flats[i][s:s + length], bc, f32_buf)
                bc.sub_(ba).abs_()
                m = cn.view(np.uint16)[_F64_TOP16_OFFSET::4] == bucket
                if m.any():
                    sub = cn[m]
                    k = sub.size
                    p0 = pos_list[p_idx]
                    cand[p0:p0 + k] = sub
                    pos_list[p_idx] = p0 + k
        for i, _bucket, rem, cand in pending:
            th = _select_kth_narrow(cand, rem)
            out[i] = th
            if thresh_cache is not None and cache_keys[i] is not None:
                thresh_cache[cache_keys[i]] = th

    return [float(x) for x in out]


def _materialize_linear_tensor(
    a: torch.Tensor,
    ckpts: Sequence[torch.Tensor],
    weights: Sequence[float],
    t_star: float,
    scratch: _MaterializeScratch,
) -> torch.Tensor:
    """L2-tiled linear soup: ``(anchor + t_star * sum_i w_i * (ckpt_i - anchor)).to(a.dtype)``."""
    out = torch.empty(a.shape, dtype=a.dtype, device=a.device)
    numel = a.numel()
    if numel == 0:
        return out
    a_flat = _flat_view(a)
    c_flats = [_flat_view(c) for c in ckpts]
    out_flat = out.view(-1)
    dev = a.device
    tile = min(numel, _CPU_TILE_ELEMS if dev.type == "cpu" else _GPU_TILE_ELEMS)
    need_f32 = dev.type == "cpu" and a.dtype is torch.float16
    base_t, acc_t, tmp_t, f32_buf = scratch.ensure_linear(tile, dev, need_f32)
    for s in range(0, numel, tile):
        length = min(tile, numel - s)
        bt, at, tt = base_t[:length], acc_t[:length], tmp_t[:length]
        _load_f64(a_flat[s:s + length], bt, f32_buf)
        at.zero_()
        for cf, w in zip(c_flats, weights):
            _load_f64(cf[s:s + length], tt, f32_buf)
            tt.sub_(bt).mul_(w)
            at.add_(tt)
        at.mul_(t_star)
        bt.add_(at)
        out_flat[s:s + length].copy_(bt)
    return out


def _materialize_ties_tensor(
    a: torch.Tensor,
    ckpts: Sequence[torch.Tensor],
    weights: Sequence[float],
    t_star: float,
    density: float,
    scratch: _MaterializeScratch,
    thresh_cache: dict[tuple[int, int, int, int, float], float] | None = None,
) -> torch.Tensor:
    """L2-tiled TIES trim-elect-merge + anchor pullback with reusable scratch.

    Uses exact IEEE-754 ``hardshrink(d, nextafter(th, 0.0))`` for magnitude
    trimming (``|d| <= nextafter(th, 0.0) <=> |d| < th``) and the signed
    positive-part identity ``max(d * s, 0)`` so disjoint-merge numerator and
    denominator accumulate directly in FP64 without boolean mask tensors.
    Explicit ``mul`` + ``add_`` avoids FMA rounding asymmetry on exact
    sign-election ties (e.g. ``w * x + w * (-x) == 0``).
    """
    out = torch.empty(a.shape, dtype=a.dtype, device=a.device)
    numel = a.numel()
    if numel == 0:
        return out
    a_flat = _flat_view(a)
    c_flats = [_flat_view(c) for c in ckpts]
    out_flat = out.view(-1)
    thresholds = _ties_thresholds_for_tensor(
        a_flat, c_flats, density, scratch,
        thresh_cache=thresh_cache, orig_anchor=a, orig_ckpts=ckpts,
    )
    lambds = [math.nextafter(th, 0.0) if th > 0.0 else -1.0 for th in thresholds]

    dev = a.device
    w_count = len(ckpts)
    tile = min(numel, _CPU_TIES_TILE_ELEMS if dev.type == "cpu" else _GPU_TILE_ELEMS)
    need_f32 = dev.type == "cpu" and a.dtype is torch.float16
    base_t, d_buf, mass_t, num_t, den_t, prod_t, f32_buf = scratch.ensure_ties(w_count, tile, dev, need_f32)
    hardshrink_out = torch.ops.aten.hardshrink.out

    for s in range(0, numel, tile):
        length = min(tile, numel - s)
        bt = base_t[:length]
        d_sub = d_buf[:, :length]
        mt = mass_t[:length]
        nt = num_t[:length]
        dt = den_t[:length]
        pt = prod_t[:length]
        _load_f64(a_flat[s:s + length], bt, f32_buf)
        mt.zero_()
        for i, (cf, w, lb) in enumerate(zip(c_flats, weights, lambds)):
            row = d_sub[i]
            _load_f64(cf[s:s + length], row, f32_buf)
            row.sub_(bt)
            if lb >= 0.0:
                hardshrink_out(row, lb, out=row)
            torch.mul(row, w, out=pt)
            mt.add_(pt)
        mt.sign_()
        # Vectorized sign agreement across all checkpoints: for finite d and
        # elected_sign s in {-1, 0, +1}, max(d * s, 0) equals |d| iff d and s
        # are nonzero with the same sign, and 0 otherwise.
        d_sub.mul_(mt).clamp_(min=0.0)
        nt.zero_()
        for i, w in enumerate(weights):
            torch.mul(d_sub[i], w, out=pt)
            nt.add_(pt)
        d_sub.sign_()
        dt.zero_()
        for i, w in enumerate(weights):
            d_sub[i].mul_(w)
            dt.add_(d_sub[i])
        dt.masked_fill_(dt <= 0.0, 1.0)
        nt.div_(dt).mul_(mt).mul_(t_star)
        bt.add_(nt)
        out_flat[s:s + length].copy_(bt)
    return out


def _materialize_impl(
    plan: AllocationPlan,
    anchor: StateDict,
    checkpoints: Mapping[str, StateDict],
    *,
    verified_finite: set[tuple[int, int]] | None = None,
    thresh_cache: dict[tuple[int, int, int, int, float], float] | None = None,
    scratch: _MaterializeScratch | None = None,
) -> dict[str, torch.Tensor]:
    missing = [c for c in plan.window if c not in checkpoints]
    if missing:
        raise ValueError(f"plan {plan.name!r} references unknown checkpoints: {missing}")
    if len(plan.weights) != len(plan.window):
        raise ValueError(f"plan {plan.name!r}: weights/window length mismatch")
    total = float(sum(plan.weights))
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(f"plan {plan.name!r}: weights must sum to 1.0, got {total}")
    if not (0.0 <= plan.t_star <= 1.0):
        raise ValueError(f"plan {plan.name!r}: t_star {plan.t_star} outside [0, 1]")
    if plan.merge == "ties" and plan.density < TIES_DENSITY_FLOOR:
        raise ValueError(
            f"plan {plan.name!r}: density {plan.density} violates the "
            f"{TIES_DENSITY_FLOOR} TIES floor")

    sds = {c: checkpoints[c] for c in plan.window}
    float_keys = _validate_schema(anchor, sds)
    _check_finite(anchor, float_keys, "anchor", verified=verified_finite)
    for name in plan.window:
        _check_finite(checkpoints[name], float_keys, name, verified=verified_finite)
        for k in anchor:
            a, b = anchor[k], checkpoints[name][k]
            if not a.is_floating_point() and not torch.equal(a, b):
                raise ValueError(f"{name!r}/{k}: non-float tensor differs from anchor")

    work = scratch if scratch is not None else _MaterializeScratch()
    out: dict[str, torch.Tensor] = {}
    for k, a in anchor.items():
        if not a.is_floating_point():
            out[k] = a.clone()
            continue
        ckpts_k = [checkpoints[c][k] for c in plan.window]
        if plan.merge == "ties":
            out[k] = _materialize_ties_tensor(
                a, ckpts_k, plan.weights, plan.t_star, plan.density, work,
                thresh_cache=thresh_cache,
            )
        else:
            out[k] = _materialize_linear_tensor(a, ckpts_k, plan.weights, plan.t_star, work)
    return out


def materialize(
    plan: AllocationPlan,
    anchor: StateDict,
    checkpoints: Mapping[str, StateDict],
) -> dict[str, torch.Tensor]:
    """Build the planned soup as a new state dict; inputs are never aliased.

    ``linear``: ``anchor + t* * sum_i w_i (sd_i - anchor)`` accumulated in
    float64 and cast back once. ``ties``: the same anchor pull-back applied to
    the TIES merged delta (trim-elect-merge at the plan's floored density),
    matching ``adapter_soup_lab.merge_ties(base_sd=anchor, scale=t*)``.
    """
    return _materialize_impl(plan, anchor, checkpoints)


def _trim_top_density(delta: torch.Tensor, density: float) -> torch.Tensor:
    """Keep the top-``density`` fraction of entries by |delta|; zero the rest."""
    flat_abs = delta.abs().reshape(-1)
    numel = flat_abs.numel()
    k = max(1, int(math.ceil(numel * density)))
    if k >= numel:
        return delta.clone()
    nth = numel - k
    if flat_abs.device.type == "cpu":
        arr = flat_abs.numpy() if flat_abs.dtype is torch.float64 else flat_abs.to(torch.float64).numpy()
        thresh = _select_kth_f64(arr, nth)
    else:
        thresh = float(torch.kthvalue(flat_abs, nth + 1).values.item())
    if thresh <= 0.0:
        return delta.clone()
    if delta.dtype is torch.float64:
        return torch.nn.functional.hardshrink(delta, math.nextafter(thresh, 0.0))
    out = delta.clone()
    out.reshape(-1).masked_fill_(flat_abs < thresh, 0.0)
    return out


def _ties_merge_deltas(
    deltas: Sequence[torch.Tensor],
    weights: Sequence[float],
    density: float,
) -> torch.Tensor:
    """Trim, Elect Sign, Disjoint Merge (Yadav et al. 2023) over task deltas.

    Same semantics as ``adapter_soup_lab.merge_ties`` restricted to delta
    space: per-checkpoint magnitude trim at ``density``, weighted-mass sign
    election, then a weighted mean over strictly sign-agreeing kept entries.
    An exact weighted-mass tie elects no sign and the coordinate stays at
    zero, matching ``merge_ties(base_sd=anchor)`` where the anchor's own task
    vector is identically zero and its tie-break therefore cannot inherit
    either side.
    """
    trimmed = [_trim_top_density(d, density) for d in deltas]
    mass = torch.zeros_like(deltas[0])
    prod = torch.empty_like(mass)
    for tr, w in zip(trimmed, weights):
        torch.mul(tr, w, out=prod)
        mass.add_(prod)
    elected_sign = mass.sign_()

    num = torch.zeros_like(mass)
    den = torch.zeros_like(mass)
    for tr, w in zip(trimmed, weights):
        tr.mul_(elected_sign).clamp_(min=0.0)
        torch.mul(tr, w, out=prod)
        num.add_(prod)
        tr.sign_().mul_(w)
        den.add_(tr)
    den.masked_fill_(den <= 0.0, 1.0)
    return num.div_(den).mul_(elected_sign)


# ---------------------------------------------------------------------------
# Holdout-verified selection
# ---------------------------------------------------------------------------

def _finite_metric(metrics: Mapping[str, Any], key: str, label: str) -> float:
    val = metrics.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"{label} metric {key!r} is not a finite number: {val!r}")
    return float(val)


def holdout_gate(
    candidate: Mapping[str, Any],
    references: Mapping[str, Mapping[str, Any]],
    *,
    primary: tuple[str, str] = DEFAULT_PRIMARY_METRIC,
    guards: Mapping[str, str] | None = None,
    min_primary_gain: float = 0.0,
) -> dict[str, Any]:
    """ELIGIBLE only if the candidate strictly beats EVERY reference.

    On the primary metric the candidate must clear each reference by more than
    ``min_primary_gain``; on every guard metric it must not regress against any
    reference. Non-finite or missing metrics fail closed via ValueError (the
    caller turns that into an INCOMPLETE row, never an eligible one).
    """
    if not references:
        raise ValueError("holdout_gate needs at least one reference")
    p_name, p_dir = primary
    c_prim = _finite_metric(candidate, p_name, "candidate")

    margins: dict[str, float] = {}
    regressions: list[dict[str, Any]] = []
    for ref_name, ref in references.items():
        r_prim = _finite_metric(ref, p_name, f"reference {ref_name!r}")
        margins[ref_name] = (c_prim - r_prim) if p_dir == "higher" else (r_prim - c_prim)
        for g_name, g_dir in (guards or {}).items():
            c_val = _finite_metric(candidate, g_name, "candidate")
            r_val = _finite_metric(ref, g_name, f"reference {ref_name!r}")
            worse = (c_val < r_val) if g_dir == "higher" else (c_val > r_val)
            if worse:
                regressions.append({
                    "metric": g_name, "reference": ref_name,
                    "candidate": c_val, "ref_value": r_val, "direction": g_dir,
                })
    worst = min(margins.values())
    return {
        "eligible": bool(worst > min_primary_gain and not regressions),
        "worst_primary_margin": round(worst, 8),
        "primary_margins": {k: round(v, 8) for k, v in margins.items()},
        "regressions": regressions,
    }


def select_on_holdout(
    plans: Sequence[AllocationPlan],
    anchor: StateDict,
    checkpoints: Mapping[str, StateDict],
    eval_fn: Callable[[StateDict], Mapping[str, Any]],
    *,
    primary: tuple[str, str] = DEFAULT_PRIMARY_METRIC,
    guards: Mapping[str, str] | None = None,
    min_primary_gain: float = 0.0,
) -> dict[str, Any]:
    """Materialize every plan, score it on the holdout, gate, pick a winner.

    ``eval_fn(state_dict) -> metrics`` is the caller's held-out evaluator.
    References are the anchor plus every checkpoint appearing in any plan's
    window, each scored once. Decision is ``PROMOTE`` only when a candidate is
    eligible (strict primary win and zero guard regressions against EVERY
    reference); the eligible candidate with the best primary value wins.
    """
    if not plans:
        raise ValueError("select_on_holdout needs at least one plan")
    # Reference labels are namespaced so a checkpoint literally named "anchor"
    # can neither be deduplicated away nor clobber the real anchor's entry.
    ref_sds: dict[str, StateDict] = {"anchor": anchor}
    for plan in plans:
        for c in plan.window:
            if c not in checkpoints:
                raise ValueError(f"plan {plan.name!r} references unknown checkpoint {c!r}")
            ref_sds.setdefault(f"checkpoint:{c}", checkpoints[c])

    references: dict[str, Mapping[str, Any]] = {
        label: dict(eval_fn(sd)) for label, sd in ref_sds.items()
    }

    rows: list[dict[str, Any]] = []
    best_idx: int | None = None
    best_val: float = 0.0
    p_name, p_dir = primary
    verified_finite: set[tuple[int, int]] = set()
    thresh_cache: dict[tuple[int, int, int, int, float], float] = {}
    scratch = _MaterializeScratch()
    for idx, plan in enumerate(plans):
        row: dict[str, Any] = {"index": idx, "plan": plan.as_dict()}
        try:
            sd = _materialize_impl(
                plan, anchor, checkpoints,
                verified_finite=verified_finite,
                thresh_cache=thresh_cache,
                scratch=scratch,
            )
            row["metrics"] = dict(eval_fn(sd))
            row["gate"] = holdout_gate(
                row["metrics"], references,
                primary=primary, guards=guards, min_primary_gain=min_primary_gain)
        except (ValueError, RuntimeError) as exc:
            row["gate"] = {"eligible": False, "verdict": "INCOMPLETE", "reason": str(exc)}
        gate = row["gate"]
        if gate.get("eligible"):
            c_val = float(row["metrics"][p_name])
            better = (c_val > best_val) if p_dir == "higher" else (c_val < best_val)
            if best_idx is None or better:
                best_idx, best_val = idx, c_val
        rows.append(row)

    best = rows[best_idx] if best_idx is not None else None
    return {
        "schema": "soup-allocation/1",
        "decision": "PROMOTE" if best is not None else "HOLD",
        "winner": best["plan"]["name"] if best else None,
        "winner_index": best_idx,
        "winner_plan": best["plan"] if best else None,
        "winner_metrics": best["metrics"] if best else None,
        "primary_metric": {"name": p_name, "direction": p_dir},
        "guard_metrics": dict(guards or {}),
        "ties_density_floor": TIES_DENSITY_FLOOR,
        "references": references,
        "candidates": rows,
    }


# ---------------------------------------------------------------------------
# CLI: plan from local safetensors + optional held-out selection
# ---------------------------------------------------------------------------

def _load_sd(path: Path) -> dict[str, torch.Tensor]:
    """Load a state dict from a safetensors file or a dir containing one."""
    from safetensors.torch import load_file
    if path.is_dir():
        for cand in ("model.safetensors", "adapter_model.safetensors"):
            if (path / cand).is_file():
                path = path / cand
                break
        else:
            found = sorted(path.glob("*.safetensors"))
            if len(found) != 1:
                raise ValueError(f"{path}: expected a single *.safetensors, found {len(found)}")
            path = found[0]
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    return dict(load_file(str(path)))


def _save_sd(sd: StateDict, out_dir: Path) -> None:
    from safetensors.torch import save_file
    out_dir.mkdir(parents=True, exist_ok=True)
    # Write through a sibling temp file so a crash mid-save can never leave a
    # truncated model.safetensors at the final path.
    final = out_dir / "model.safetensors"
    tmp = out_dir / f".model.safetensors.tmp-{os.getpid()}"
    try:
        save_file(dict(sd), str(tmp), metadata={"format": "pt"})
        os.replace(tmp, final)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _run_eval_cmd(template: str, ctx: Mapping[str, str], timeout: float) -> dict[str, Any]:
    """One eval leg: metrics JSON from ``{out}`` file or last stdout line.

    Fail-closed: a nonzero exit is a failed leg even when the harness also
    emitted a parseable metrics JSON — a crashed evaluator's partial receipt
    must never count as a measurement (unlike ``soup_grid_eval``, which
    documents accepting any exit status when a receipt lands).
    """
    wants_out = "{out}" in template
    if wants_out:
        Path(ctx["out"]).unlink(missing_ok=True)
    try:
        proc = subprocess.run(template.format(**ctx), shell=True,
                              capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise RuntimeError("eval command timed out") from None
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        detail = f": {tail[-1][:300]}" if tail else ""
        raise RuntimeError(f"eval exit {proc.returncode}{detail}")
    parsed: dict[str, Any] | None = None
    if wants_out:
        out_path = Path(ctx["out"])
        if out_path.is_file():
            try:
                parsed = json.loads(out_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                parsed = None
    else:
        lines = (proc.stdout or "").strip().splitlines()
        if lines:
            try:
                parsed = json.loads(lines[-1])
            except json.JSONDecodeError:
                parsed = None
    if not isinstance(parsed, dict):
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        raise RuntimeError(tail[-1][:300] if tail else f"eval exit {proc.returncode}")
    return parsed


def _parse_metric_dir(spec: str) -> tuple[str, str]:
    name, sep, direction = spec.partition(":")
    if not sep or direction not in ("higher", "lower") or not name:
        raise argparse.ArgumentTypeError(
            f"metric spec must be NAME:higher|NAME:lower, got {spec!r}")
    return name, direction


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--anchor", required=True, type=Path,
                    help="anchor checkpoint (safetensors file or dir)")
    ap.add_argument("--ckpt", action="append", required=True, metavar="NAME=PATH",
                    help="checkpoint, oldest -> newest as given (repeatable)")
    ap.add_argument("--window-sizes", default=",".join(map(str, DEFAULT_WINDOW_SIZES)))
    ap.add_argument("--ema-decays", default=",".join(map(str, DEFAULT_EMA_DECAYS)))
    ap.add_argument("--density", type=float, default=TIES_DENSITY_FLOOR,
                    help=f"requested TIES density (floored at {TIES_DENSITY_FLOOR})")
    ap.add_argument("--merge", choices=("linear", "ties"), default="linear")
    ap.add_argument("--eval-cmd", default=None,
                    help="held-out eval template with {sd_dir} {name} {out}; "
                         "enables select_on_holdout instead of plan-only output")
    ap.add_argument("--eval-timeout", type=float, default=3600.0)
    ap.add_argument("--primary-metric", default=DEFAULT_PRIMARY_METRIC[0])
    ap.add_argument("--primary-direction", choices=("higher", "lower"),
                    default=DEFAULT_PRIMARY_METRIC[1])
    ap.add_argument("--guard-metric", action="append", type=_parse_metric_dir, default=[])
    ap.add_argument("--min-primary-gain", type=float, default=0.0)
    ap.add_argument("--workdir", type=Path, default=None,
                    help="dir for materialized candidates (default: temp dir)")
    ap.add_argument("--materialize-winner", type=Path, default=None,
                    help="also write the winning soup to this dir")
    ap.add_argument("--out", type=Path, default=None, help="write JSON report here")
    args = ap.parse_args(argv)

    anchor = _load_sd(args.anchor)
    checkpoints: dict[str, dict[str, torch.Tensor]] = {}
    for spec in args.ckpt:
        name, sep, path = spec.partition("=")
        if not sep or not name:
            ap.error(f"--ckpt must be NAME=PATH, got {spec!r}")
        if name in checkpoints:
            ap.error(f"duplicate checkpoint name {name!r}")
        checkpoints[name] = _load_sd(Path(path))

    plans = plan_allocations(
        checkpoints, anchor,
        window_sizes=[int(x) for x in args.window_sizes.split(",") if x.strip()],
        ema_decays=[float(x) for x in args.ema_decays.split(",") if x.strip()],
        density=args.density, merge=args.merge)
    guards = dict(args.guard_metric)
    primary = (args.primary_metric, args.primary_direction)

    if args.eval_cmd is None:
        report: dict[str, Any] = {
            "schema": "soup-allocation/1",
            "decision": "PLANNED",
            "ties_density_floor": TIES_DENSITY_FLOOR,
            "plans": [p.as_dict() for p in plans],
        }
    else:
        tmp = tempfile.TemporaryDirectory(prefix="soup-alloc-") if args.workdir is None else None
        workdir = args.workdir or Path(tmp.name)  # type: ignore[union-attr]

        def eval_fn(sd: StateDict) -> Mapping[str, Any]:
            slot = f"eval_{time.monotonic_ns()}"
            sd_dir = workdir / slot
            _save_sd(sd, sd_dir)
            return _run_eval_cmd(args.eval_cmd, {
                "sd_dir": str(sd_dir), "name": slot,
                "out": str(workdir / f"{slot}.json")}, args.eval_timeout)

        report = select_on_holdout(
            plans, anchor, checkpoints, eval_fn,
            primary=primary, guards=guards, min_primary_gain=args.min_primary_gain)
        if args.materialize_winner and report["winner_index"] is not None:
            # Index into the same plans list the selection ran over — matching
            # by name could export a different plan when names collide.
            winner = plans[report["winner_index"]]
            _save_sd(materialize(winner, anchor, checkpoints), args.materialize_winner)
        if tmp is not None:
            tmp.cleanup()

    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
