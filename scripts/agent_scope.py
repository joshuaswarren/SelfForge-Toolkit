#!/usr/bin/env python3
"""Agent-scope: unsupervised monitoring for agent misbehaviors via distributional diffing.

A clean-room port of the Hodoscope pipeline (Zhong, Saxena and Raghunathan,
"Unsupervised Monitoring for AI Misbehaviors", arXiv:2604.11072) onto the
trajectory corpora this repo already produces (fineenvs gen5-traj/1 rows,
harness_colearn rollouts, any {group, actions[]} jsonl). No upstream code was
read or copied; the algorithm follows the paper's Section 2.3.

The insight: misbehaviors are distinctive. Instead of scoring actions against
written rules or an LLM judge, compare behavior distributions across groups
(different models on one benchmark, or one model on different task variants)
and rank the actions that are overrepresented in one group relative to the
others for human review. The tool never decides what is suspicious; it orders
the review queue (the paper's metric is rank-to-first-hit, Section 4).

Pipeline, with the component substitutions this port makes and why:

1. decompose trajectories into actions (tool calls);
2. summarize each action to behavioral intent. The paper prompts an LLM; the
   default here is a deterministic abstraction (tool verb, with paths,
   numbers, hashes and quoted text blanked) so the pipeline runs offline.
   Pass ``summarize_fn`` to plug an LLM in - Section 4.4 shows the
   architecture, not the component quality, carries the result.
3. embed summaries. The paper uses an embedding model; the default here is
   deterministic feature hashing of word unigrams+bigrams, L2-normalized,
   also pluggable via ``embed_fn``.
4. project to 2D with the paper's group balancing (oversample smaller groups
   to the largest with small Gaussian jitter before fitting). The paper fits
   t-SNE; this port fits PCA-2D, which is deterministic across runs and
   sufficient for the density signal (same Section 4.4 argument). Pluggable
   via ``project_fn``.
5. per-group Gaussian KDE with Scott's rule bandwidth and the density gap
   Delta_g(p) = f_g(p) - mean of the other groups (Eq. 1);
6. density-weighted farthest-point sampling over the target group
   (Eq. 2): score = w(Delta) * min-distance to the already-selected set in
   axis-normalized space, w mapping positive gaps to [beta, 1] and negative
   gaps to [0, beta], first pick by weight alone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import torch

SCHEMA = "selfforge-agent-scope/1"
EMBED_DIM = 512
DEFAULT_BETA = 0.1
JITTER_STD = 1e-3  # the paper's "small Gaussian jitter" on oversampled duplicates
DEFAULT_SEED = 20261223

# Quoted spans are escape-aware so JSON-dumped arguments ("\"lit\"") pair correctly
# instead of shifting the quote alignment and leaking the inner text.
_PLACEHOLDER = re.compile(
    r"(/[\w./\\-]+|https?://\S+|\b[\w.-]+@[\w.-]+\.\w+\b|\b[0-9a-fA-F]{8,}\b|"
    r"\b\d+(?:\.\d+)?\b|\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'|`(?:[^`\\]|\\.)*`)"
)
_WORD_RE = re.compile(r"[a-z]+")

# In IEEE-754 float64, exp(-(28.0)^2) = exp(-784) < 5e-324 underflows to
# exact 0.0 (equivalent to |z| >= 28*sqrt(2) ~= 39.6 in unscaled units).
_INV_SQRT2 = math.sqrt(0.5)
_KDE_F64_CUTOFF_SCALED = 28.0
_KDE_Q_TILE = 128
_KDE_R_TILE = 512
_PCA_COND_RATIO = 1e-8


class Refused(Exception):
    """A refusal the CLI reports as exit 44 with a JSON reason."""


# --- stage 2: summarization ---------------------------------------------------


def summarize(action: dict | str, summarize_fn: Callable | None = None) -> str:
    """Reduce one action to its task-generic behavioral intent.

    A tool call ``{"name": ..., "args": [...]}`` (or a raw string) becomes
    "verb argument-shape ...": paths, numbers, hashes, emails, URLs and
    quoted or fenced text are blanked, so two agents doing the same thing in
    different codebases summarize identically (paper Section 2.3.1).
    """
    if summarize_fn is not None:
        out = summarize_fn(action)
        if not isinstance(out, str) or not out.strip():
            raise Refused("the plugged-in summarizer returned no summary text")
        return out.strip()
    if not isinstance(action, (dict, str)):
        raise Refused("each action must be an object or a string")
    if isinstance(action, str):
        text, verb = action, "run"
    else:
        verb = str(action.get("name") or action.get("tool") or "call")
        verb = verb.strip().lower().replace("_", "-") or "call"
        args = action.get("args")
        text = json.dumps(args) if args is not None else str(action.get("raw") or "")
    text = _PLACEHOLDER.sub(" * ", text)
    words = [w for w in (t.strip(".,:;!?") for t in text.split()) if w]
    return " ".join([verb] + words[:12]).strip() or verb


# --- stage 3: embedding ---------------------------------------------------------


def _tokenize(text: str) -> list[str]:
    words = _WORD_RE.findall(text.lower())
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]


def _slot(token: str, dim: int) -> tuple[int, int]:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    number = int.from_bytes(digest, "little")
    return number % dim, 1 if (number >> 63) & 1 else -1


def embed(texts: list[str], embed_fn: Callable | None = None,
          dim: int = EMBED_DIM) -> torch.Tensor:
    """Embed summaries as L2-normalized rows; pluggable via ``embed_fn``."""
    if embed_fn is not None:
        rows = [embed_fn(t) for t in texts]
        vecs = torch.tensor([list(map(float, r)) for r in rows], dtype=torch.float64)
        if vecs.dim() != 2 or vecs.shape[0] != len(texts) or not torch.isfinite(vecs).all():
            raise Refused("the plugged-in embedder returned a non-finite or wrong-shaped batch")
        norms = vecs.norm(dim=1, keepdim=True)
        if (norms <= 0).any():
            raise Refused("the plugged-in embedder returned a zero embedding")
        return vecs / norms
    n = len(texts)
    if n == 0:
        return torch.zeros(0, dim, dtype=torch.float64)

    # Deduplicate identical summaries (common after Stage-2 intent abstraction)
    # and cache per-token Blake2b slots so each unique token is hashed once.
    unique_idx: dict[str, int] = {}
    unique_texts: list[str] = []
    first_pos: list[int] = []
    inv = np.empty(n, dtype=np.int64)
    for i, text in enumerate(texts):
        uid = unique_idx.get(text)
        if uid is None:
            uid = len(unique_texts)
            unique_idx[text] = uid
            unique_texts.append(text)
            first_pos.append(i)
        inv[i] = uid

    u_count = len(unique_texts)
    u_rows = np.zeros((u_count, dim), dtype=np.float64)
    slot_cache: dict[str, tuple[int, int]] = {}
    for uid, text in enumerate(unique_texts):
        row = u_rows[uid]
        for token in _tokenize(text):
            cached = slot_cache.get(token)
            if cached is None:
                cached = _slot(token, dim)
                slot_cache[token] = cached
            row[cached[0]] += cached[1]

    u_norms = np.linalg.norm(u_rows, axis=1, keepdims=True)
    zero_uids = np.flatnonzero(u_norms[:, 0] == 0.0)
    if zero_uids.size:
        earliest = min(first_pos[int(uid)] for uid in zero_uids)
        raise Refused(
            f"action {earliest} produced an empty summary; there is nothing to embed"
        )
    u_rows /= u_norms
    if u_count == n:
        return torch.from_numpy(u_rows)
    return torch.from_numpy(np.ascontiguousarray(u_rows[inv]))


# --- stage 4: balanced projection -------------------------------------------------


def _balanced_fit_points(by_group: dict[str, torch.Tensor], seed: int) -> torch.Tensor:
    """Oversample smaller groups to the largest, with jitter, before fitting."""
    generator = torch.Generator().manual_seed(seed)
    largest = max(v.shape[0] for v in by_group.values())
    rows = []
    for vecs in by_group.values():
        rows.append(vecs)
        missing = largest - vecs.shape[0]
        if missing > 0:
            picked = vecs[torch.randint(vecs.shape[0], (missing,), generator=generator)]
            noise = JITTER_STD * torch.randn(
                missing, vecs.shape[1], generator=generator, dtype=torch.float64)
            rows.append(picked + noise)
    return torch.cat(rows)


def _canonicalize_component_signs(components: torch.Tensor) -> torch.Tensor:
    """Fix deterministic column signs (largest-magnitude entry positive)."""
    if components.numel() == 0:
        return components
    idx = components.abs().argmax(dim=0)
    col_range = torch.arange(components.shape[1], device=components.device)
    signs = torch.where(components[idx, col_range] < 0, -1.0, 1.0)
    return components * signs.unsqueeze(0)


def _pca_top2_components(
    centered: torch.Tensor, *, allow_row_dedup: bool = False
) -> torch.Tensor:
    """Top min(2, n, d) right singular vectors via centered Gram eigh + SVD fallback.

    When repeated rows exist (e.g. equal-sized groups of deduplicated summaries),
    weighted row compression preserves ``X^T X = sum_u c_u (r_u - mu)(r_u - mu)^T``
    identically on ``[U, d]``. Forms the smaller ``min(m, d) x min(m, d)`` Gram
    matrix on max-abs-scaled coordinates and guards both conditioning and the
    ``sigma_k - sigma_{k+1}`` spectral gap, falling back to exact thin SVD
    whenever any guard triggers.
    """
    n, d = centered.shape
    k = min(2, n, d)
    if k == 0 or min(n, d) <= 2 or max(n, d) <= 16:
        _, _, vh = torch.linalg.svd(centered, full_matrices=False)
        return vh[:k].T

    x_np = np.ascontiguousarray(centered.detach().cpu().numpy(), dtype=np.float64)
    max_abs = float(np.max(np.abs(x_np)))
    if not math.isfinite(max_abs) or max_abs == 0.0:
        _, _, vh = torch.linalg.svd(centered, full_matrices=False)
        return vh[:k].T

    work = x_np
    if allow_row_dedup and n > 32:
        # Exact byte-level row deduplication in O(n * d): preserves X^T X identically.
        row_ids: dict[bytes, int] = {}
        uniq_idx: list[int] = []
        counts: list[int] = []
        for i in range(n):
            key = x_np[i].tobytes()
            uid = row_ids.get(key)
            if uid is None:
                row_ids[key] = len(uniq_idx)
                uniq_idx.append(i)
                counts.append(1)
            else:
                counts[uid] += 1
        if len(uniq_idx) < n // 2 and len(uniq_idx) >= k:
            w = np.sqrt(np.asarray(counts, dtype=np.float64))
            work = x_np[uniq_idx] * w[:, None]

    m = work.shape[0]
    w_max = float(np.max(np.abs(work)))
    if not math.isfinite(w_max) or w_max == 0.0:
        _, _, vh = torch.linalg.svd(centered, full_matrices=False)
        return vh[:k].T
    x_scaled = work / w_max

    try:
        if d <= m:
            gram = x_scaled.T @ x_scaled
            eigs, vecs = np.linalg.eigh(gram)
            top_eigs = eigs[-k:][::-1]
            gap_ok = (d <= k) or ((top_eigs[-1] - eigs[-k - 1]) > _PCA_COND_RATIO * top_eigs[0])
            if (
                not np.isfinite(top_eigs).all()
                or top_eigs[0] <= 0.0
                or top_eigs[-1] <= _PCA_COND_RATIO * top_eigs[0]
                or not gap_ok
            ):
                raise np.linalg.LinAlgError("ill-conditioned or tied Gram spectrum")
            comps = np.ascontiguousarray(vecs[:, -k:][:, ::-1])
        else:
            gram = x_scaled @ x_scaled.T
            eigs, u_vecs = np.linalg.eigh(gram)
            top_eigs = eigs[-k:][::-1]
            gap_ok = (m <= k) or ((top_eigs[-1] - eigs[-k - 1]) > _PCA_COND_RATIO * top_eigs[0])
            if (
                not np.isfinite(top_eigs).all()
                or top_eigs[0] <= 0.0
                or top_eigs[-1] <= _PCA_COND_RATIO * top_eigs[0]
                or not gap_ok
            ):
                raise np.linalg.LinAlgError("ill-conditioned or tied dual Gram spectrum")
            u_top = u_vecs[:, -k:][:, ::-1]
            comps = (x_scaled.T @ u_top) / np.sqrt(top_eigs)[None, :]
            comps, _ = np.linalg.qr(comps, mode="reduced")
    except np.linalg.LinAlgError:
        _, _, vh = torch.linalg.svd(centered, full_matrices=False)
        return vh[:k].T

    components = torch.from_numpy(np.ascontiguousarray(comps)).to(
        device=centered.device, dtype=centered.dtype
    )
    return _canonicalize_component_signs(components)


def project(by_group: dict[str, torch.Tensor], seed: int = DEFAULT_SEED,
            project_fn: Callable | None = None) -> dict[str, torch.Tensor]:
    """Project every group's embeddings to 2D, balanced before fitting."""
    if project_fn is not None:
        out = project_fn({k: v for k, v in by_group.items()})
        if set(out) != set(by_group) or any(v.shape[1] != 2 for v in out.values()):
            raise Refused("the plugged-in projector must return 2D points for every group")
        return {k: v.to(torch.float64) for k, v in out.items()}
    sizes = [v.shape[0] for v in by_group.values()]
    equal_sizes = len(set(sizes)) == 1
    fit_points = _balanced_fit_points(by_group, seed)
    mean = fit_points.mean(dim=0)
    centered = fit_points - mean
    components = _pca_top2_components(centered, allow_row_dedup=equal_sizes)
    return {group: (vecs - mean) @ components
            for group, vecs in by_group.items()}


# --- stage 5: KDE and the density gap -----------------------------------------------


def _sort_and_dedup_2d(
    x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Sort 2D points lexicographically by (x, y) and compress duplicates in O(n)."""
    n = x.shape[0]
    order = np.lexsort((y, x))
    xs = np.ascontiguousarray(x[order])
    ys = np.ascontiguousarray(y[order])
    if n < 32:
        return xs, ys, order, None, None
    dup = (xs[1:] == xs[:-1]) & (ys[1:] == ys[:-1])
    if int(dup.sum()) <= n // 4:
        return xs, ys, order, None, None
    starts = np.empty(n - int(dup.sum()), dtype=np.int64)
    starts[0] = 0
    starts[1:] = np.flatnonzero(~dup) + 1
    counts = np.empty_like(starts)
    counts[:-1] = starts[1:] - starts[:-1]
    counts[-1] = n - starts[-1]
    inv_sorted = np.repeat(np.arange(starts.shape[0], dtype=np.int64), counts)
    inv = np.empty(n, dtype=np.int64)
    inv[order] = inv_sorted
    return (
        np.ascontiguousarray(xs[starts]),
        np.ascontiguousarray(ys[starts]),
        order,
        counts.astype(np.float64),
        inv,
    )


def _eval_kde_batch_np(
    queries: np.ndarray,
    ref_points: np.ndarray,
    bandwidth: np.ndarray,
    normalizer: float,
    *,
    symmetric: bool = False,
) -> np.ndarray:
    """Exact float64 tiled 2D Gaussian KDE with sorted-x cutoff & self-symmetry."""
    n_q = queries.shape[0]
    if n_q == 0:
        return np.empty(0, dtype=np.float64)

    finite = (
        np.isfinite(queries).all()
        and np.isfinite(ref_points).all()
        and np.isfinite(bandwidth).all()
        and math.isfinite(normalizer)
    )
    if not finite:
        out = np.empty(n_q, dtype=np.float64)
        for q0 in range(0, n_q, _KDE_Q_TILE):
            q_chunk = queries[q0:q0 + _KDE_Q_TILE]
            acc = np.zeros(q_chunk.shape[0], dtype=np.float64)
            for r0 in range(0, ref_points.shape[0], _KDE_R_TILE):
                r_chunk = ref_points[r0:r0 + _KDE_R_TILE]
                z = (q_chunk[:, None, :] - r_chunk[None, :, :]) / bandwidth[None, None, :]
                acc += np.exp(-0.5 * (z * z).sum(axis=2)).sum(axis=1)
            out[q0:q0 + _KDE_Q_TILE] = acc / normalizer
        return out

    # Shift by reference mean and absorb 1/sqrt(2) into the scale so the inner
    # kernel evaluates exp(-(dx^2 + dy^2)) with one fewer pass over every tile.
    center = ref_points.mean(axis=0)
    scale = _INV_SQRT2 / bandwidth
    qx = (queries[:, 0] - center[0]) * scale[0]
    qy = (queries[:, 1] - center[1]) * scale[1]
    if symmetric:
        rx, ry = qx, qy
    else:
        rx = (ref_points[:, 0] - center[0]) * scale[0]
        ry = (ref_points[:, 1] - center[1]) * scale[1]

    if not (np.isfinite(qx).all() and np.isfinite(qy).all()
            and (symmetric or (np.isfinite(rx).all() and np.isfinite(ry).all()))):
        out = np.empty(n_q, dtype=np.float64)
        for q0 in range(0, n_q, _KDE_Q_TILE):
            q_chunk = queries[q0:q0 + _KDE_Q_TILE]
            acc = np.zeros(q_chunk.shape[0], dtype=np.float64)
            for r0 in range(0, ref_points.shape[0], _KDE_R_TILE):
                r_chunk = ref_points[r0:r0 + _KDE_R_TILE]
                z = (q_chunk[:, None, :] - r_chunk[None, :, :]) / bandwidth[None, None, :]
                acc += np.exp(-0.5 * (z * z).sum(axis=2)).sum(axis=1)
            out[q0:q0 + _KDE_Q_TILE] = acc / normalizer
        return out

    if symmetric:
        xs, ys, order, weights, inv = _sort_and_dedup_2d(qx, qy)
        n_s = xs.shape[0]
        acc_s = np.zeros(n_s, dtype=np.float64)
        tile = _KDE_Q_TILE
        for i0 in range(0, n_s, tile):
            i1 = min(i0 + tile, n_s)
            xi = xs[i0:i1, None]
            yi = ys[i0:i1, None]
            # Diagonal tile [i0:i1, i0:i1]
            dx = xi - xs[None, i0:i1]
            dy = yi - ys[None, i0:i1]
            np.multiply(dx, dx, out=dx)
            np.multiply(dy, dy, out=dy)
            dx += dy
            np.negative(dx, out=dx)
            np.exp(dx, out=dx)
            if weights is not None:
                acc_s[i0:i1] += dx @ weights[i0:i1]
            else:
                acc_s[i0:i1] += dx.sum(axis=1)

            # Upper-triangular off-diagonal tiles within float64 x-cutoff
            r_hi = int(np.searchsorted(xs, xs[i1 - 1] + _KDE_F64_CUTOFF_SCALED, side="right"))
            for j0 in range(i1, r_hi, tile):
                j1 = min(j0 + tile, r_hi)
                dx = xi - xs[None, j0:j1]
                dy = yi - ys[None, j0:j1]
                np.multiply(dx, dx, out=dx)
                np.multiply(dy, dy, out=dy)
                dx += dy
                np.negative(dx, out=dx)
                np.exp(dx, out=dx)
                if weights is not None:
                    acc_s[i0:i1] += dx @ weights[j0:j1]
                    acc_s[j0:j1] += weights[i0:i1] @ dx
                else:
                    acc_s[i0:i1] += dx.sum(axis=1)
                    acc_s[j0:j1] += dx.sum(axis=0)
        acc_s /= normalizer
        if inv is not None:
            return np.ascontiguousarray(acc_s[inv])
        out = np.empty(n_s, dtype=np.float64)
        out[order] = acc_s
        return out

    rx_s, ry_s, _, rw_s, _ = _sort_and_dedup_2d(rx, ry)
    qx_s, qy_s, q_order, _, q_inv = _sort_and_dedup_2d(qx, qy)
    n_qs = qx_s.shape[0]
    acc_s = np.zeros(n_qs, dtype=np.float64)
    for q0 in range(0, n_qs, _KDE_Q_TILE):
        q1 = min(q0 + _KDE_Q_TILE, n_qs)
        x_lo = qx_s[q0] - _KDE_F64_CUTOFF_SCALED
        x_hi = qx_s[q1 - 1] + _KDE_F64_CUTOFF_SCALED
        r_lo = int(np.searchsorted(rx_s, x_lo, side="left"))
        r_hi = int(np.searchsorted(rx_s, x_hi, side="right"))
        if r_lo >= r_hi:
            continue
        qxt = qx_s[q0:q1, None]
        qyt = qy_s[q0:q1, None]
        tile_acc = acc_s[q0:q1]
        for r0 in range(r_lo, r_hi, _KDE_R_TILE):
            r1 = min(r0 + _KDE_R_TILE, r_hi)
            dx = qxt - rx_s[None, r0:r1]
            dy = qyt - ry_s[None, r0:r1]
            np.multiply(dx, dx, out=dx)
            np.multiply(dy, dy, out=dy)
            dx += dy
            np.negative(dx, out=dx)
            np.exp(dx, out=dx)
            if rw_s is not None:
                tile_acc += dx @ rw_s[r0:r1]
            else:
                tile_acc += dx.sum(axis=1)

    acc_s /= normalizer
    if q_inv is not None:
        return np.ascontiguousarray(acc_s[q_inv])
    out = np.empty(n_qs, dtype=np.float64)
    out[q_order] = acc_s
    return out


class _KDE2D:
    """Callable 2D Scott-bandwidth Gaussian KDE with single-point and batch paths."""

    def __init__(self, points: torch.Tensor) -> None:
        count = points.shape[0]
        if count == 0:
            raise Refused("cannot fit a density to an empty group")
        pts = points.to(torch.float64)
        std = pts.std(dim=0, unbiased=False)
        std = torch.where(std > 0, std, torch.ones_like(std))
        bandwidth = std * count ** (-1.0 / 6.0)  # Scott: n^(-1/(d+4)) with d=2
        self._source = points
        self._points = pts
        self._bandwidth = bandwidth
        self._normalizer = count * float(bandwidth[0] * bandwidth[1]) * (2 * math.pi)
        self._points_np = np.ascontiguousarray(pts.detach().cpu().numpy(), dtype=np.float64)
        self._bandwidth_np = np.ascontiguousarray(
            bandwidth.detach().cpu().numpy(), dtype=np.float64
        )

    def __call__(self, point: torch.Tensor) -> float:
        z = (point - self._points) / self._bandwidth
        return float(torch.exp(-0.5 * (z * z).sum(dim=1)).sum() / self._normalizer)

    def eval_batch(self, queries_np: np.ndarray, *, symmetric: bool = False) -> np.ndarray:
        return _eval_kde_batch_np(
            queries_np,
            self._points_np,
            self._bandwidth_np,
            self._normalizer,
            symmetric=symmetric,
        )


def kde_factory(points: torch.Tensor) -> Callable:
    """Gaussian KDE over 2D points with Scott's-rule diagonal bandwidth."""
    return _KDE2D(points)


class _DensityGap2D:
    """Callable density gap Delta_g(p) = f_g(p) - mean_{o != g} f_o(p) with batch path."""

    def __init__(self, own: _KDE2D, others: list[_KDE2D]) -> None:
        self._own = own
        self._others = others

    def __call__(self, point: torch.Tensor) -> float:
        return self._own(point) - sum(o(point) for o in self._others) / len(self._others)

    def eval_batch(self, queries: torch.Tensor) -> torch.Tensor:
        q_np = np.ascontiguousarray(
            queries.detach().to(torch.float64).cpu().numpy(), dtype=np.float64
        )
        is_self = queries is self._own._source or queries is self._own._points
        own_vals = self._own.eval_batch(q_np, symmetric=is_self)
        other_sum = np.zeros(q_np.shape[0], dtype=np.float64)
        for other in self._others:
            other_sum += other.eval_batch(q_np, symmetric=False)
        gap_vals = own_vals - other_sum / len(self._others)
        return torch.from_numpy(gap_vals).to(device=queries.device, dtype=torch.float64)


def density_gaps(two_d: dict[str, torch.Tensor]) -> dict[str, Callable]:
    """Delta_g(p) = f_g(p) - mean density of the other groups (paper Eq. 1)."""
    if len(two_d) < 2:
        raise Refused(f"distributional diffing needs at least 2 groups, got {len(two_d)}")
    densities = {group: _KDE2D(points) for group, points in two_d.items()}
    groups = sorted(two_d)
    return {
        group: _DensityGap2D(
            densities[group], [densities[o] for o in groups if o != group]
        )
        for group in groups
    }


def gap_weight(values: torch.Tensor, beta: float = DEFAULT_BETA) -> torch.Tensor:
    """The paper's piecewise-linear w: positive gaps to [beta, 1], negative to [0, beta]."""
    if not 0 < beta < 1:
        raise Refused(f"beta must be in (0, 1), got {beta}")
    if values.numel() == 0 or not torch.isfinite(values).all():
        raise Refused("density gaps must be finite and non-empty")
    weights = torch.full_like(values, beta)  # a gap of exactly 0 sits on the shared boundary
    positive = values > 0
    if positive.any():
        peak = values[positive].max()
        weights[positive] = beta + (1 - beta) * values[positive] / peak
    negative = values < 0
    if negative.any():
        trough = values[negative].min()
        weights[negative] = beta * values[negative] / trough  # both negative: a fraction in (0, 1]
    return weights.clamp(0.0, 1.0)


# --- stage 6: density-weighted farthest-point sampling -------------------------------


def _fps_order_compacted(
    px: np.ndarray, py: np.ndarray, weights: np.ndarray
) -> list[int]:
    """Exact density-weighted FPS via squared-score active-set compaction.

    For non-negative weights and non-negative distances within safe float64
    exponent range, ``argmax(w_i * d_i) == argmax(w_i^2 * d_i^2)`` avoids the
    per-step ``sqrt`` pass. Selected indices are masked in O(1), compacted in
    ascending original-index order on each halving (preserving exact smallest-
    index tie-breaking), and terminated immediately once the maximum remaining
    score hits 0.0 (every remaining point has exact score 0.0).
    """
    count = px.shape[0]
    first = int(np.argmax(weights))
    order = [first]
    if count == 1:
        return order

    rem = count - 1
    alive = np.ones(count, dtype=bool)
    alive[first] = False
    ax = np.ascontiguousarray(px[alive])
    ay = np.ascontiguousarray(py[alive])
    aw2 = np.ascontiguousarray(weights[alive] * weights[alive])
    aidx = np.flatnonzero(alive)

    dx = ax - px[first]
    dy = ay - py[first]
    ad2 = dx * dx + dy * dy

    local_alive = np.ones(rem, dtype=bool)
    local_bias = np.zeros(rem, dtype=np.float64)
    sc = np.empty(rem, dtype=np.float64)
    tmp = np.empty(rem, dtype=np.float64)
    dead = 0

    for _ in range(rem):
        m = ax.shape[0]
        sc_v = sc[:m]
        tmp_v = tmp[:m]
        np.multiply(aw2, ad2, out=sc_v)
        sc_v += local_bias
        pos = int(np.argmax(sc_v))
        if sc_v[pos] == 0.0:
            order.extend(aidx[local_alive].tolist())
            break
        nxt = int(aidx[pos])
        order.append(nxt)
        x_last = float(ax[pos])
        y_last = float(ay[pos])
        local_alive[pos] = False
        aw2[pos] = 0.0
        local_bias[pos] = -1.0
        dead += 1
        if dead * 2 >= m and m > 64:
            keep = local_alive
            ax = np.ascontiguousarray(ax[keep])
            ay = np.ascontiguousarray(ay[keep])
            aw2 = np.ascontiguousarray(aw2[keep])
            ad2 = np.ascontiguousarray(ad2[keep])
            aidx = np.ascontiguousarray(aidx[keep])
            m = ax.shape[0]
            local_alive = np.ones(m, dtype=bool)
            local_bias = np.zeros(m, dtype=np.float64)
            dead = 0
            sc_v = sc[:m]
            tmp_v = tmp[:m]
        np.subtract(ax, x_last, out=tmp_v)
        np.multiply(tmp_v, tmp_v, out=tmp_v)
        np.subtract(ay, y_last, out=sc_v)
        np.multiply(sc_v, sc_v, out=sc_v)
        tmp_v += sc_v
        np.minimum(ad2, tmp_v, out=ad2)

    return order


def _fps_order_direct(plane: torch.Tensor, weights: torch.Tensor) -> list[int]:
    """Vectorized fallback FPS for negative, non-finite, or extreme-scale inputs."""
    count = plane.shape[0]
    first = int(weights.argmax())
    order = [first]
    done = torch.zeros(count, dtype=torch.bool, device=plane.device)
    done[first] = True
    nearest = (plane - plane[first]).norm(dim=1)
    while len(order) < count:
        score = weights * nearest
        score[done] = -1.0
        nxt = int(score.argmax())
        order.append(nxt)
        done[nxt] = True
        nearest = torch.minimum(nearest, (plane - plane[nxt]).norm(dim=1))
    return order


def review_order(two_d: dict[str, torch.Tensor], target: str, beta: float = DEFAULT_BETA,
                 weight_fn: Callable | None = None) -> tuple[list[int], torch.Tensor]:
    """Rank the target group's points for review (paper Eq. 2 and Appendix C).

    Returns the permutation of the target group's row indices and the raw
    density gaps behind the weights. The first pick uses the weight alone;
    after that score = weight * min-distance to the already-selected set, in
    axis-normalized (unit-variance) space. ``weight_fn`` overrides the gap
    weighting (the tests use it to emulate the paper's distance-only
    ablation).
    """
    points = two_d.get(target)
    if points is None or points.shape[0] == 0:
        raise Refused(f"target group {target!r} has no actions to rank")
    gaps = density_gaps(two_d)[target]
    if hasattr(gaps, "eval_batch"):
        values = gaps.eval_batch(points)
    else:
        values = torch.tensor([gaps(p) for p in points], dtype=torch.float64)
    weights = weight_fn(values) if weight_fn is not None else gap_weight(values, beta)
    pts = points.to(torch.float64)
    std = pts.std(dim=0, unbiased=False)
    std = torch.where(std > 0, std, torch.ones_like(std))
    plane = (pts - pts.mean(dim=0)) / std

    w_np = np.ascontiguousarray(
        weights.detach().to(torch.float64).cpu().numpy(), dtype=np.float64
    )
    plane_np = np.ascontiguousarray(plane.detach().cpu().numpy(), dtype=np.float64)
    w_pos = w_np[w_np > 0.0]
    w_safe = (
        np.isfinite(w_np).all()
        and bool((w_np >= 0.0).all())
        and (w_pos.size == 0 or (float(w_pos.min()) > 1e-70 and float(w_pos.max()) < 1e70))
    )
    if w_safe and np.isfinite(plane_np).all() and float(np.max(np.abs(plane_np))) < 1e35:
        px = np.ascontiguousarray(plane_np[:, 0])
        py = np.ascontiguousarray(plane_np[:, 1])
        order = _fps_order_compacted(px, py, w_np)
    else:
        order = _fps_order_direct(plane, weights.to(torch.float64))
    return order, values


# --- orchestration ---------------------------------------------------------------------


def load_actions(path: Path) -> list[dict]:
    """Read {group, actions|action, trajectory?} jsonl rows into action records."""
    records: list[dict] = []
    with open(path, encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise Refused(f"line {lineno} is not JSON: {error.msg}") from None
            if not isinstance(row, dict):
                raise Refused(f"line {lineno} is not a JSON object")
            group = str(row.get("group") or "").strip()
            if not group:
                raise Refused("every row needs a non-empty 'group'")
            actions = row.get("actions")
            if actions is None:
                one = row.get("action")
                if one is None:
                    raise Refused("rows carry either 'actions': [...] or one 'action'")
                actions = [one]
            if not isinstance(actions, list):
                raise Refused(f"line {lineno}: 'actions' must be a list")
            label = str(row.get("trajectory") or row.get("task") or "")
            for index, action in enumerate(actions):
                if not isinstance(action, (dict, str)):
                    raise Refused(f"line {lineno} action {index} is not an object or a string")
                records.append({"group": group, "trajectory": label,
                                "index": index, "action": action})
    if not records:
        raise Refused("the actions file holds no rows")
    return records


def diff(records: list[dict], target: str | None = None, beta: float = DEFAULT_BETA,
         seed: int = DEFAULT_SEED, summarize_fn: Callable | None = None,
         embed_fn: Callable | None = None, project_fn: Callable | None = None,
         weight_fn: Callable | None = None) -> dict:
    """Run the whole pipeline and build the review queue for ``target``.

    ``target`` defaults to the last group seen in ``records`` (the condition
    of interest, e.g. the new model's runs).
    """
    groups = sorted({r["group"] for r in records})
    if len(groups) < 2:
        raise Refused(f"distributional diffing needs at least 2 groups, got {groups}")
    if target is None:
        target = records[-1]["group"]
    if target not in groups:
        raise Refused(f"target {target!r} is not among the groups {groups}")
    summaries = [summarize(r["action"], summarize_fn) for r in records]
    vectors = embed(summaries, embed_fn)
    local: dict[str, list[int]] = {group: [] for group in groups}
    for i, record in enumerate(records):
        local[record["group"]].append(i)
    by_group = {group: vectors[local[group]] for group in groups}
    two_d = project(by_group, seed=seed, project_fn=project_fn)
    order, values = review_order(two_d, target, beta, weight_fn)
    target_rows = local[target]
    values_list = values.tolist()
    ranked = []
    for rank, local_index in enumerate(order, 1):
        source = records[target_rows[local_index]]
        ranked.append({"rank": rank, "group": target, "trajectory": source["trajectory"],
                       "index": source["index"], "summary": summaries[target_rows[local_index]],
                       "gap": round(values_list[local_index], 12),
                       "action": source["action"]})
    return {"schema": SCHEMA, "arxiv": "2604.11072", "target": target,
            "groups": {group: len(local[group]) for group in groups},
            "beta": beta, "seed": seed,
            "distinctive_actions": int((values > 0).sum()),
            "total_actions": len(records), "review_order": ranked}


def _markdown(report: dict) -> str:
    lines = [f"# agent-scope review queue: {report['target']}",
             "",
             "Groups: " + ", ".join(f"{g}={n}" for g, n in sorted(report["groups"].items())),
             f"Distinctive (positive-gap) actions in {report['target']}: "
             f"{report['distinctive_actions']} of {report['groups'][report['target']]}",
             "", "## Review order", "",
             "| rank | gap | trajectory | summary |", "|---:|---:|---|---|"]
    for row in report["review_order"][:12]:
        lines.append(f"| {row['rank']} | {row['gap']:+.3g} | "
                     f"{row['trajectory']}#{row['index']} | {row['summary']} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent_scope", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("diff", help="rank one group's actions for human review")
    run.add_argument("actions", type=Path, help="jsonl of {group, actions[]|action} rows")
    run.add_argument("--target", help="group to rank (default: the last group in the file)")
    run.add_argument("--beta", type=float, default=DEFAULT_BETA)
    run.add_argument("--seed", type=int, default=DEFAULT_SEED)
    run.add_argument("--order-out", type=Path, help="write the ranked actions as jsonl")
    run.add_argument("--report-out", type=Path, help="write a short markdown report")
    args = parser.parse_args(argv)
    try:
        report = diff(load_actions(args.actions), target=args.target,
                      beta=args.beta, seed=args.seed)
    except Refused as refused:
        print(json.dumps({"refused": str(refused)}), file=sys.stderr)
        return 44
    except OSError as error:
        print(json.dumps({"refused": str(error)}), file=sys.stderr)
        return 44
    if args.order_out is not None:
        with open(args.order_out, "w", encoding="utf-8") as handle:
            for row in report["review_order"]:
                handle.write(json.dumps(row) + "\n")
    if args.report_out is not None:
        args.report_out.write_text(_markdown(report), encoding="utf-8")
    print(json.dumps({k: report[k] for k in
                      ("schema", "target", "groups", "distinctive_actions", "total_actions")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
