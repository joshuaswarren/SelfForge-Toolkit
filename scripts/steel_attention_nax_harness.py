#!/usr/bin/env python3
"""Host-only check of the key-block arithmetic in MLX's fused attention kernels.

MLX's full-attention Metal kernels walk the key sequence in blocks and decide,
per query block, which key blocks to read and which of those need an
element-wise causal / sliding-window mask. A slip there gives wrong attention
without crashing, and only shows on a GPU. This module mirrors that integer
arithmetic in plain Python and compares it, element by element, with the mask
MLX's unfused fallback builds - so a change to the arithmetic can be checked
on any machine before hardware time is spent on it (Workbook #335).

Mirrored, from ml-explore/mlx v0.33.0 (commit e3bfb832):

  * ``attention_nax`` and ``attention_nax_dsplit`` in
    ``mlx/backend/metal/kernels/steel/attn/kernels/steel_attention_nax.h``
    (GPUs with Neural Accelerators, M5 family),
  * ``attention`` in ``.../steel_attention.h`` (every other Apple GPU): the
    same range arithmetic, with one ``window_masked`` predicate per element,
  * the causal skip test of ``attention_split_nax``,
  * the sequence-length part of ``has_fused_kernel`` in
    ``mlx/backend/metal/scaled_dot_product_attention.cpp``.

What this cannot show: anything about Metal execution. Tile loads, the MMA,
the online softmax, half-precision rounding and the row/column layout of a
simdgroup matrix are not modelled; rows are assumed to map to positions the
way the kernel's ``base_row`` / ``base_col`` expressions say. A clean run here
means the block arithmetic agrees with the definition, not that the kernel is
correct. ``verify_header`` checks that a given header still contains the
mirrored statements; if it does not, the mirror must be re-read against it.

The quoted kernel statements in ``ANCHORS`` are Copyright (c) Apple Inc. and
used under the MIT License of ml-explore/mlx.

    python3 scripts/steel_attention_nax_harness.py --sweep
    python3 scripts/steel_attention_nax_harness.py \
        --header mlx/backend/metal/kernels/steel/attn/kernels/steel_attention_nax.h
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Iterator

MLX_VERSION = "0.33.0"
MLX_COMMIT = "e3bfb83227c593f289824ee011d1e13e1f44ceb7"
# Revisions the mirror was read against. `main` is the head on 2026-12-24: #5182 made the window end of
# the key range 64-bit, and #5214 added a windowed backward for GPUs without Neural Accelerators.
REVISIONS = {"v0.33.0": MLX_COMMIT, "main": "3495c5546d00c3de399f76d01a7325182c4563f8"}
INT_MAX = 2**31 - 1

# (BQ, BK) the host picks for the full-attention kernels in v0.33.0.
BLOCK_SIZES = {
    "nax": (64, 32),         # sdpa_full_self_attention_nax
    "nax_d512": (32, 32),    # ... head dim 512
    "steel": (32, 32),       # sdpa_full_self_attention_metal, head dim < 128
    "steel_bk16": (32, 16),  # ... head dim >= 128 (except fp16 d256 on 'd' GPUs)
}

# "per_flag": steel_attention_nax.h tests one condition per raised block flag.
# "predicate": steel_attention.h applies window_masked(r, c) once a flag is up.
ELEMENT_MASKS = ("per_flag", "predicate")


# --------------------------------------------------------------- C semantics


def i32(x: int) -> int:
    """Value of ``x`` stored in a 32-bit ``int`` (two's-complement wrap)."""
    return (x + 2**31) % 2**32 - 2**31


def cdiv(a: int, b: int) -> int:
    """C integer division: truncates toward zero (Python's ``//`` floors)."""
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


# ------------------------------------------------------------ host parameters


@dataclass(frozen=True)
class AttnParams:
    """The fields of ``mlx::steel::AttnParams`` the block arithmetic reads."""

    qL: int
    kL: int
    BQ: int
    BK: int
    NQ: int
    NK: int
    NQ_aligned: int
    NK_aligned: int
    qL_rem: int
    kL_rem: int
    qL_off: int
    align_Q: bool
    align_K: bool


def host_params(qL: int, kL: int, bq: int, bk: int, *, widen: bool = False) -> AttnParams:
    """What ``sdpa_full_self_attention_{nax,metal}`` put in ``AttnParams``.

    ``widen`` is what the NAX host does to a causal call without an array mask
    at head dim 256 or 512, when K and V are slices of a longer cache: it
    rounds ``kL`` up to whole key blocks and keeps the offset of the true
    ``kL``, so the causal mask has to hide the rows past the end.
    """
    if qL < 1 or kL < 1 or bq < 1 or bk < 1:
        raise ValueError("qL, kL, bq and bk must be >= 1")
    qL_off = kL - qL
    if widen:
        kL = (kL + bk - 1) // bk * bk
    nq_aligned, nk_aligned = qL // bq, kL // bk
    return AttnParams(
        qL=qL, kL=kL, BQ=bq, BK=bk,
        NQ=(qL + bq - 1) // bq, NK=(kL + bk - 1) // bk,
        NQ_aligned=nq_aligned, NK_aligned=nk_aligned,
        qL_rem=qL - nq_aligned * bq, kL_rem=kL - nk_aligned * bk,
        qL_off=qL_off,
        align_Q=qL % bq == 0, align_K=kL % bk == 0,
    )


def fused_refusal(
    qL: int, kL: int, *, window_size: int = -1, do_causal: bool = False,
    has_arr_mask: bool = False, output_logsumexp: bool = False,
    revision: str = "v0.33.0", nax: bool = True,
) -> str | None:
    """Why ``has_fused_kernel`` turns a call away, or ``None`` if it does not.

    Only the tests on sequence lengths, window and training are mirrored; head
    dims, dtype and device are the caller's business. ``output_logsumexp`` is
    what MLX sets while tracing gradients on a GPU with a float query. ``nax``
    (a GPU with Neural Accelerators) matters on ``main`` only.
    """
    if revision not in REVISIONS:
        raise ValueError(f"unknown revision {revision!r}; known: {sorted(REVISIONS)}")
    if window_size > 0 and qL > 8 and qL > kL:
        return "full attention with a window needs qL <= kL"
    if revision == "main":
        if output_logsumexp and (window_size > 0 or has_arr_mask) and nax:
            return "the backward pass with a window or an array mask is NYI on NAX GPUs"
        if output_logsumexp and qL <= 8:
            return "the vector attention kernel does not produce a logsumexp"
    elif output_logsumexp and window_size > 0:
        return "window support for backward attention is NYI"
    elif output_logsumexp and has_arr_mask:
        return "the backward pass does not support an array mask"
    if qL > 8:
        if do_causal and not has_arr_mask and qL > kL:
            return "full attention with a causal mask needs qL <= kL"
    elif qL > kL:
        return "the vector kernel needs qL <= kL"
    return None


def in_kernel_domain(qL: int, kL: int, *, window_size: int, do_causal: bool) -> bool:
    """True if the host can send these lengths to a full-attention kernel.

    Block sizes in a sweep are scaled down, so the ``qL > 8`` routing threshold
    is left out: this is the part of ``fused_refusal`` that concerns the
    arithmetic.
    """
    return not ((window_size > 0 or do_causal) and qL > kL)


# ------------------------------------------------------------ kernel mirror


@dataclass(frozen=True)
class BlockPlan:
    """Per query block: the key blocks read and the ones that get edge masks."""

    q_min: int
    q_max: int
    kb_start: int
    kb_lim: int
    kb_min_causal: int
    kb_win_lo: int
    kb_win_hi: int


def block_plan(
    p: AttnParams, tid_x: int, *, do_causal: bool, window_size: int, range64: bool = False,
) -> BlockPlan:
    """The statements between ``int kb_lim = params->NK;`` and the key loop.

    ``range64`` is the arithmetic of ``main``: the window's upper end is worked
    out in ``int64_t`` and cut to the key blocks before it is narrowed.
    """
    BQ, BK, W = p.BQ, p.BK, window_size
    has_window = W > 0

    kb_lim = p.NK
    kb_min_causal = p.NK
    kb_start = 0
    kb_win_lo = 0
    kb_win_hi = p.NK

    q_max = i32((tid_x + 1) * BQ + p.qL_off)
    q_min = max(0, i32(tid_x * BQ + p.qL_off))

    if do_causal:
        kb_lim = cdiv(i32(q_max + BK - 1), BK)
        kb_lim = min(p.NK, kb_lim)
        kb_min_causal = cdiv(q_min, BK)
    elif has_window and range64:
        kb_lim = min(p.NK, cdiv(q_max + W - 1 + BK - 1, BK))
    elif has_window:
        k_max = i32(q_max + W - 1)
        kb_lim = cdiv(i32(k_max + BK - 1), BK)
        kb_lim = min(p.NK, kb_lim)

    if has_window:
        k_min = max(0, i32(q_min - W + 1))
        kb_start = cdiv(k_min, BK)
        common_k_min = max(0, i32(q_max - W))
        common_k_max = min(p.NK * BK, q_min + W) if range64 else i32(q_min + W)
        kb_win_lo = cdiv(i32(common_k_min + BK - 1), BK)
        kb_win_hi = cdiv(common_k_max, BK)

    return BlockPlan(q_min, q_max, kb_start, kb_lim, kb_min_causal, kb_win_lo, kb_win_hi)


def block_flags(plan: BlockPlan, kb: int, *, do_causal: bool, window_size: int):
    """``is_causal_masked``, ``is_win_lo_masked``, ``is_win_hi_masked``."""
    has_window = window_size > 0
    return (
        do_causal and kb >= plan.kb_min_causal,
        has_window and kb < plan.kb_win_lo,
        has_window and not do_causal and kb >= plan.kb_win_hi,
    )


def _element_hidden(
    r: int, c: int, flags: tuple[bool, bool, bool], *,
    do_causal: bool, window_size: int, element_mask: str,
) -> bool:
    causal_masked, lo_masked, hi_masked = flags
    if not (causal_masked or lo_masked or hi_masked):
        return False
    W = window_size
    if W <= 0:
        return do_causal and r < c
    if element_mask == "predicate":  # steel_attention.h: window_masked(r, c)
        return (do_causal and r < c) or i32(r - c) >= W or (
            not do_causal and i32(c - r) >= W)
    return (
        (causal_masked and r < c)
        or (lo_masked and i32(r - c) >= W)
        or (hi_masked and i32(c - r) >= W)
    )


def kernel_visible(
    p: AttnParams, *, do_causal: bool, window_size: int, element_mask: str = "per_flag",
    range64: bool = False,
) -> tuple[int, ...]:
    """Per query row, a bitmask (bit ``c`` set) of the keys the kernel keeps."""
    if element_mask not in ELEMENT_MASKS:
        raise ValueError(f"element_mask must be one of {ELEMENT_MASKS}")
    rows = [0] * p.qL
    for tid_x in range(p.NQ):
        plan = block_plan(p, tid_x, do_causal=do_causal, window_size=window_size, range64=range64)
        first = tid_x * p.BQ
        n_rows = min(p.BQ, p.qL - first)  # store_rows drops rows past qL
        for kb in range(plan.kb_start, plan.kb_lim):
            flags = block_flags(plan, kb, do_causal=do_causal, window_size=window_size)
            ragged = not p.align_K and kb == p.NK_aligned
            n_cols = p.kL_rem if ragged else p.BK
            masked = flags[0] or flags[1] or flags[2]
            if not masked:
                bits = ((1 << n_cols) - 1) << (kb * p.BK)
                for j in range(n_rows):
                    rows[first + j] |= bits
                continue
            for j in range(n_rows):
                r = i32(first + p.qL_off + j)
                bits = 0
                for jj in range(n_cols):
                    c = kb * p.BK + jj
                    if not _element_hidden(
                        r, c, flags, do_causal=do_causal, window_size=window_size,
                        element_mask=element_mask,
                    ):
                        bits |= 1 << c
                rows[first + j] |= bits
    return tuple(rows)


@lru_cache(maxsize=4096)
def reference_visible(qL: int, kL: int, *, do_causal: bool, window_size: int) -> tuple[int, ...]:
    """The mask of the unfused fallback in ``mlx/fast.cpp``, as row bitmasks.

    Query ``i`` sits at position ``i + (kL - qL)``; it sees key ``c`` when
    ``|pos - c| < window_size`` (if a window is set) and ``pos >= c`` (if
    causal).
    """
    rows = []
    for i in range(qL):
        pos = i + (kL - qL)
        bits = 0
        for c in range(kL):
            if window_size > 0 and abs(pos - c) >= window_size:
                continue
            if do_causal and pos < c:
                continue
            bits |= 1 << c
        rows.append(bits)
    return tuple(rows)


def split_kernel_visible(qL: int, kL: int, bk: int) -> tuple[int, ...]:
    """``attention_split_nax`` with ``do_causal``: block skip test plus element test."""
    p = host_params(qL, kL, 1, bk)
    rows = [0] * qL
    for kb in range(p.NK):
        ragged = not p.align_K and kb == p.NK_aligned
        n_cols = p.kL_rem if ragged else bk
        block_is_masked = (kb + 1) * bk > p.qL_off + 1
        for i in range(qL):
            q_pos = p.qL_off + i
            for jj in range(n_cols):
                c = kb * bk + jj
                if block_is_masked and c > q_pos:
                    continue
                rows[i] |= 1 << c
    return tuple(rows)


def vjp_tile_skipped(
    i0: int, bq_len: int, j0: int, bk_len: int, diag_off: int, *, do_causal: bool, window_size: int,
) -> bool:
    """The two ``continue`` tests of ``sdpa_vjp_blocked`` on ``main`` (#5214)."""
    if do_causal and j0 > i0 + bq_len - 1 + diag_off:
        return True
    return window_size > 0 and (
        i0 + diag_off - (j0 + bk_len - 1) >= window_size
        or (not do_causal and j0 - (i0 + bq_len - 1 + diag_off) >= window_size))


def vjp_visible(
    qL: int, kL: int, bq: int, bk: int, *, do_causal: bool, window_size: int,
) -> tuple[tuple[int, ...], int]:
    """(row bitmasks, tiles run for nothing) of the blocked backward on ``main``:
    the tile skip above, then the element test of ``sdpa_vjp_ds_impl``."""
    diag_off, rows, wasted = kL - qL, [0] * qL, 0
    for j0 in range(0, kL, bk):
        bk_len = min(bk, kL - j0)
        for i0 in range(0, qL, bq):
            bq_len = min(bq, qL - i0)
            if vjp_tile_skipped(i0, bq_len, j0, bk_len, diag_off,
                                do_causal=do_causal, window_size=window_size):
                continue
            seen = 0
            for row in range(i0, i0 + bq_len):
                r = row + diag_off
                bits = 0
                for c in range(j0, j0 + bk_len):
                    masked = (do_causal and c > r) or (window_size > 0 and (
                        r - c >= window_size or (not do_causal and c - r >= window_size)))
                    bits |= (not masked) << c
                rows[row] |= bits
                seen |= bits
            wasted += not seen
    return tuple(rows), wasted


# ----------------------------------------------------------------- comparing


@dataclass(frozen=True)
class Case:
    qL: int
    kL: int
    bq: int
    bk: int
    do_causal: bool
    window_size: int
    element_mask: str = "per_flag"
    range64: bool = False  # the key range of `main` instead of v0.33.0


@dataclass(frozen=True)
class Mismatch:
    case: Case
    row: int            # first query row that differs
    extra: list[int]    # keys the kernel keeps, the definition hides
    missing: list[int]  # keys the kernel hides or never reads


def _bits(mask: int) -> list[int]:
    return [i for i in range(mask.bit_length()) if mask >> i & 1]


def _first_mismatch(case: Case, got: tuple[int, ...]) -> Mismatch | None:
    want = reference_visible(
        case.qL, case.kL, do_causal=case.do_causal, window_size=case.window_size)
    for row, (g, w) in enumerate(zip(got, want)):
        if g != w:
            return Mismatch(case, row, _bits(g & ~w), _bits(w & ~g))
    return None


def check_case(case: Case) -> Mismatch | None:
    p = host_params(case.qL, case.kL, case.bq, case.bk)
    return _first_mismatch(case, kernel_visible(
        p, do_causal=case.do_causal, window_size=case.window_size,
        element_mask=case.element_mask, range64=case.range64,
    ))


def _vjp(case: Case) -> tuple[tuple[int, ...], int]:
    return vjp_visible(case.qL, case.kL, case.bq, case.bk,
                       do_causal=case.do_causal, window_size=case.window_size)


def check_vjp_case(case: Case) -> Mismatch | None:
    """``check_case`` for the backward; ``bq`` and ``bk`` are the tile sizes."""
    return _first_mismatch(case, _vjp(case)[0])


def wasted_blocks(case: Case) -> int:
    """Key blocks a query block reads although none of its rows sees a key there."""
    p = host_params(case.qL, case.kL, case.bq, case.bk)
    want = reference_visible(
        case.qL, case.kL, do_causal=case.do_causal, window_size=case.window_size)
    wasted = 0
    for tid_x in range(p.NQ):
        plan = block_plan(p, tid_x, do_causal=case.do_causal, window_size=case.window_size,
                          range64=case.range64)
        seen = 0
        for i in range(tid_x * p.BQ, min(p.qL, (tid_x + 1) * p.BQ)):
            seen |= want[i]
        for kb in range(plan.kb_start, plan.kb_lim):
            if not seen >> (kb * p.BK) & ((1 << p.BK) - 1):
                wasted += 1
    return wasted


def grid(
    max_len: int, block_sizes: Iterable[tuple[int, int]],
    *, element_masks: Iterable[str] = ELEMENT_MASKS, range64: bool = False,
) -> Iterator[Case]:
    """Every (qL, kL) up to ``max_len``, each window that can change the mask
    plus one that cannot, with and without the causal mask."""
    element_masks = tuple(element_masks)
    for bq, bk in block_sizes:
        for qL in range(1, max_len + 1):
            for kL in range(1, max_len + 1):
                for window in (-1, *range(1, max(qL, kL) + 2)):
                    for causal in (False, True):
                        for em in element_masks if window > 0 else element_masks[:1]:
                            yield Case(qL, kL, bq, bk, causal, window, em, range64)


@dataclass
class SweepReport:
    cases: int = 0
    in_domain: int = 0
    mismatches_in_domain: int = 0
    mismatches_out_of_domain: int = 0
    wasted_blocks_in_domain: int = 0
    first_in_domain: Mismatch | None = None
    first_out_of_domain: Mismatch | None = None

    @property
    def ok(self) -> bool:
        return self.mismatches_in_domain == 0


def sweep(cases: Iterable[Case], *, backward: bool = False) -> SweepReport:
    """Compare kernel and definition; split results by the host's length gate."""
    rep = SweepReport()
    check = check_vjp_case if backward else check_case
    for case in cases:
        rep.cases += 1
        inside = in_kernel_domain(
            case.qL, case.kL, window_size=case.window_size, do_causal=case.do_causal)
        bad = check(case)
        if inside:
            rep.in_domain += 1
            rep.wasted_blocks_in_domain += _vjp(case)[1] if backward else wasted_blocks(case)
            if bad:
                rep.mismatches_in_domain += 1
                rep.first_in_domain = rep.first_in_domain or bad
        elif bad:
            rep.mismatches_out_of_domain += 1
            rep.first_out_of_domain = rep.first_out_of_domain or bad
    return rep


def window_is_noop(qL: int, kL: int, window_size: int) -> bool:
    """A window at least as long as both sequences hides nothing.

    Positions span ``[kL - qL, kL)`` and keys ``[0, kL)``, so the largest
    distance is ``max(qL, kL) - 1``.
    """
    return window_size >= max(qL, kL)


# ---------------------------------------------------- branch coverage of shapes

Signature = tuple[int, int, str, bool, bool, bool, bool, bool, bool, bool, bool]


def branch_signatures(case: Case) -> set[Signature]:
    """Distinct branch combinations the kernel takes over all (query, key) blocks.

    One tuple per visited key block: BQ, BK, mode, ragged last query block,
    ragged last key block, the three edge-mask flags, whether the key walk
    starts after block 0, and whether it stops before the last block. A query
    block that reads no key block adds one tuple of its own. This is a proxy
    for coverage chosen here, not something MLX defines.
    """
    p = host_params(case.qL, case.kL, case.bq, case.bk)
    mode = ("causal" if case.do_causal else "full") + ("+window" if case.window_size > 0 else "")
    out: set[Signature] = set()
    for tid_x in range(p.NQ):
        plan = block_plan(p, tid_x, do_causal=case.do_causal, window_size=case.window_size,
                          range64=case.range64)
        ragged_q = not p.align_Q and tid_x == p.NQ_aligned
        late_start, early_stop = plan.kb_start > 0, plan.kb_lim < p.NK
        head = (p.BQ, p.BK, mode, ragged_q)
        if plan.kb_lim <= plan.kb_start:
            out.add((*head, False, False, False, False, late_start, early_stop, True))
        for kb in range(plan.kb_start, plan.kb_lim):
            flags = block_flags(
                plan, kb, do_causal=case.do_causal, window_size=case.window_size)
            ragged_k = not p.align_K and kb == p.NK_aligned
            out.add((*head, ragged_k, *flags, late_start, early_stop, False))
    return out


def signatures(cases: Iterable[Case]) -> set[Signature]:
    out: set[Signature] = set()
    for case in cases:
        out |= branch_signatures(case)
    return out


def minimal_cover(cases: Iterable[Case]) -> list[Case]:
    """Greedy pick of cases whose signatures cover those of all ``cases``.

    Ties go to the smaller ``qL * kL``, so the list is cheap to run on a GPU.
    """
    pool = [(c, branch_signatures(c)) for c in cases]
    todo: set[Signature] = set()
    for _, sigs in pool:
        todo |= sigs
    picked: list[Case] = []
    while todo:
        best = max(
            pool,
            key=lambda cs: (len(cs[1] & todo), -cs[0].qL * cs[0].kL, -cs[0].qL, -cs[0].kL),
        )
        picked.append(best[0])
        todo -= best[1]
    return picked


# Window shapes of python/tests/test_fast_sdpa.py (v0.33.0) that reach a
# full-attention kernel on Metal: (test, head dim, qL, kL, window sizes), each
# with and without the causal mask. The file's other window tests are
# CUDA-only, use the vector kernels (qL <= 8), or take gradients (fallback).
UPSTREAM_METAL_WINDOW_TESTS = (
    ("test_sdpa_window_size", 64, (16,), (16, 33), (1, 3, 16, 100)),
    ("test_sdpa_window_large", 128, (2050,), (2050, 4096), (1024, 2048)),
)

BACKENDS = {
    # backend -> ((block-size name, element mask, head dims it serves), ...)
    # On a NAX GPU head dim 192 goes to the steel kernel, and so does float32 with TF32 off. 72 and 80
    # reach the NAX kernel only padded to 96, which the host never does while gradients are traced.
    "nax": (("nax", "per_flag", (64, 96, 128, 256)),
            ("nax_d512", "per_flag", (512,))),
    # fp16 head dim 256 on 'd' GPUs uses BK 32; not modelled.
    "steel": (("steel", "predicate", (64, 72, 80, 96)),
              ("steel_bk16", "predicate", (128, 192, 256))),
}

_EDGE_LENGTHS = (9, 16, 31, 32, 33, 63, 64, 65, 96, 97, 128, 130, 200)
_EDGE_WINDOWS = (1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 131, 201)


def upstream_cases(backend: str) -> list[Case]:
    """The upstream window shapes, with the block sizes ``backend`` gives them."""
    out = []
    for _test, head_dim, q_lens, k_lens, windows in UPSTREAM_METAL_WINDOW_TESTS:
        for name, element_mask, head_dims in BACKENDS[backend]:
            if head_dim not in head_dims:
                continue
            bq, bk = BLOCK_SIZES[name]
            out += [
                Case(qL, kL, bq, bk, causal, window, element_mask)
                for qL in q_lens for kL in k_lens if qL <= kL
                for window in windows for causal in (False, True)
            ]
    return out


def edge_cases(backend: str) -> list[Case]:
    """Windowed shapes around the block edges, for every block size of
    ``backend``; only lengths the host sends to a full-attention kernel."""
    return [
        Case(qL, kL, *BLOCK_SIZES[name], causal, window, element_mask)
        for name, element_mask, _ in BACKENDS[backend]
        for qL in _EDGE_LENGTHS for kL in _EDGE_LENGTHS if qL <= kL
        for window in _EDGE_WINDOWS for causal in (False, True)
    ]


def coverage_report(backend: str) -> dict:
    """Windowed branch combinations of ``edge_cases`` the upstream window tests
    leave unrun on ``backend``, and a short list of shapes that runs them all."""
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; known: {sorted(BACKENDS)}")
    pool = edge_cases(backend)
    universe = signatures(pool)
    upstream = signatures(upstream_cases(backend))
    by_block_size = {
        f"BQ{bq}_BK{bk}": {
            "branch_combinations": sum(1 for s in universe if s[:2] == (bq, bk)),
            "run_by_upstream_window_tests": sum(
                1 for s in universe & upstream if s[:2] == (bq, bk)),
        }
        for bq, bk in sorted({(c.bq, c.bk) for c in pool})
    }
    return {
        "backend": backend,
        "edge_shapes": len(pool),
        "branch_combinations": len(universe),
        "run_by_upstream_window_tests": len(universe & upstream),
        "by_block_size": by_block_size,
        "not_run": sorted(universe - upstream),
        "cover": [asdict(c) for c in minimal_cover(pool)],
    }


# ------------------------------------------------------------- header anchors

_RANGE = """
int kb_lim = params->NK;
int kb_min_causal = params->NK;
int kb_start = 0;
int kb_win_lo = 0;
int kb_win_hi = params->NK;
const int q_max = (tid.x + 1) * BQ + params->qL_off;
const int q_min = max(0, int(tid.x) * BQ + params->qL_off);
if (do_causal) {
kb_lim = (q_max + BK - 1) / BK;
kb_lim = min(params->NK, kb_lim);
kb_min_causal = (q_min / BK);
} else if (has_window) {
int k_max = q_max + window_size - 1;
kb_lim = (k_max + BK - 1) / BK;
kb_lim = min(params->NK, kb_lim);
}
if (has_window) {
int k_min = max(0, q_min - window_size + 1);
kb_start = k_min / BK;
K += kb_start * BK * params->K_strides[2];
V += kb_start * BK * params->V_strides[2];
auto common_k_min = max(0, q_max - window_size);
auto common_k_max = q_min + window_size;
kb_win_lo = (common_k_min + BK - 1) / BK;
kb_win_hi = common_k_max / BK;
}
"""
# `main` since #5182.
_RANGE64 = _RANGE.replace("""
int k_max = q_max + window_size - 1;
kb_lim = (k_max + BK - 1) / BK;
kb_lim = min(params->NK, kb_lim);
""", """
int64_t k_max = int64_t(q_max) + window_size - 1;
int64_t kb_lim_64 = (k_max + BK - 1) / BK;
kb_lim = min(int64_t(params->NK), kb_lim_64);
""").replace("""
auto common_k_min = max(0, q_max - window_size);
auto common_k_max = q_min + window_size;
""", """
int common_k_min = max(0, q_max - window_size);
int64_t common_k_max =
min(int64_t(params->NK) * BK, int64_t(q_min) + window_size);
""")
_FLAGS = """
const bool is_causal_masked = do_causal && (kb >= kb_min_causal);
const bool is_win_lo_masked = has_window && (kb < kb_win_lo);
const bool is_win_hi_masked = has_window && !do_causal && (kb >= kb_win_hi);
if (is_causal_masked || is_win_lo_masked || is_win_hi_masked) {
"""

# name -> (statements, times they must appear). Comments and layout are ignored.
ANCHORS: dict[str, dict[str, tuple[str, int]]] = {
    "steel_attention_nax.h": {
        "window constant": ("constant bool has_window = window_size > 0;", 1),
        "key range": (_RANGE, 2),
        "key loop": ("for (int kb = kb_start; kb < kb_lim; kb++) {", 2),
        "block flags": (_FLAGS, 2),
        "base row": ("const int base_row = tid.x * BQ + params->qL_off + tm;", 2),
        "base col": ("const int base_col = kb * BK;", 4),
        "element mask": (
            """
            if (has_window) {
            if (is_causal_masked) {
            fg[loc] = (r < c) ? neg_inf : fg[loc];
            }
            if (is_win_lo_masked) {
            fg[loc] = ((r - c) >= window_size) ? neg_inf : fg[loc];
            }
            if (is_win_hi_masked) {
            fg[loc] = ((c - r) >= window_size) ? neg_inf : fg[loc];
            }
            } else if (do_causal) {
            fg[loc] = (r < c) ? neg_inf : fg[loc];
            }
            """, 2),
        "ragged keys": (
            "fg[loc] = ((col_pos + jj) < params->kL_rem) ? fg[loc] : neg_inf;", 2),
        "split position": ("q_pos[i] = params->qL_off + r;", 1),
        "split skip": ("if (do_causal && (kb + 1) * BK > params->qL_off + 1) {", 1),
        "split element": ("fg[loc] = (col_pos + jj > q_pos[ii]) ? neg_inf : fg[loc];", 1),
    },
    "steel_attention.h": {
        "window constant": ("constant bool has_window = window_size > 0;", 1),
        "predicate": (
            """
            METAL_FUNC bool window_masked(int r, int c) {
            return (do_causal && r < c) ||
            (has_window &&
            ((r - c) >= window_size || (!do_causal && (c - r) >= window_size)));
            }
            """, 1),
        "key range": (_RANGE, 1),
        "key loop": ("for (int kb = kb_start; kb < kb_lim; kb++) {", 1),
        "block flags": (_FLAGS, 1),
        "row position": (
            "const int row_pos = tid.x * BQ + params->qL_off + tm + sm + (i * stile_t::kFragRows);",
            1),
        "element mask": (
            """
            if (has_window) {
            if (window_masked(row_pos, (col_pos + jj))) {
            Stile.frag_at(i, j)[jj] = neg_inf;
            }
            } else if (do_causal) {
            if (row_pos < (col_pos + jj)) {
            Stile.frag_at(i, j)[jj] = neg_inf;
            }
            }
            """, 1),
    },
}

def anchors(kernel: str, revision: str) -> dict[str, tuple[str, int]]:
    """``ANCHORS`` holds v0.33.0; on ``main`` only the key range differs."""
    found = ANCHORS[kernel]
    return found if revision == "v0.33.0" else found | {"key range": (_RANGE64, found["key range"][1])}


# sha256 of the files the mirror was read against.
AUDITED_SHA256 = {
    "steel_attention_nax.h": {
        "v0.33.0": "4c8d4c7b8126cfcf24e4c0867fc2213c3f66fef78849acc2372a07795f864baf",
        "main": "4265b86984f6814e6f30ef58d32952ec07a670517aa5fc523f323125dcab6e46",
    },
    "steel_attention.h": {
        "v0.33.0": "6c5261ceae4a38808b2cc5d247f598a6d353f5b7411cbe0856de703dbe98c495",
        "main": "6372b841a61e03fd47380bf916697ddab59d2a0896e59f6d5a10f74528d134ed",
    },
}

_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)


def normalize_source(text: str) -> str:
    """Drop comments and all whitespace, so only the tokens' characters remain."""
    return re.sub(r"\s+", "", _COMMENT.sub("", text))


@dataclass(frozen=True)
class HeaderReport:
    kernel: str
    sha256: str
    audited_revision: bool   # byte-identical to a file the mirror was read against
    problems: list[str]      # anchors missing or present the wrong number of times
    revision: str = "v0.33.0"  # whose statements it has, or is closest to

    @property
    def ok(self) -> bool:
        return not self.problems


def verify_header(text: str, kernel: str) -> HeaderReport:
    """Check that ``text`` still contains every statement the mirror models, as
    one of ``REVISIONS`` has them. A file that mixes two of them is drift."""
    if kernel not in ANCHORS:
        raise ValueError(f"unknown kernel file {kernel!r}; known: {sorted(ANCHORS)}")
    flat = normalize_source(text)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    best, best_off = None, None
    for revision in REVISIONS:
        problems, off = [], 0
        for name, (snippet, want) in anchors(kernel, revision).items():
            got = flat.count(normalize_source(snippet))
            if got != want:
                problems.append(f"{name}: expected {want} occurrence(s), found {got}")
                off += abs(got - want)
        if best_off is None or off < best_off:
            best_off, best = off, HeaderReport(
                kernel, digest, digest in AUDITED_SHA256[kernel].values(), problems, revision)
    return best


# ------------------------------------------------------------------------ CLI


def _sweep_grids(max_len: int) -> list[tuple[str, list[Case], bool]]:
    """(name, cases, whether they are for the backward)"""
    sizes = [(4, 2), (4, 4), (2, 4), (8, 2)]
    small = list(grid(max_len, sizes))
    # Real block sizes on a few lengths around the block edges.
    lens = (9, 31, 32, 33, 64, 65, 130)
    real = [
        Case(qL, kL, bq, bk, causal, window, "predicate" if name.startswith("steel") else "per_flag")
        for name, (bq, bk) in BLOCK_SIZES.items()
        for qL in lens for kL in lens
        for window in (-1, 1, 16, 17, 32, 33, 64, 131)
        for causal in (False, True)
    ]
    # The largest windows an int holds, which v0.33.0 cannot take without a causal mask.
    huge = [replace(case, window_size=INT_MAX - less, range64=True)
            for case in real if case.window_size == 1 for less in (0, 64, 130)]
    return [
        ("v0.33.0, scaled-down blocks, exhaustive", small, False),
        ("v0.33.0, its block sizes, sampled", real, False),
        ("main, scaled-down blocks, exhaustive", [replace(case, range64=True) for case in small], False),
        ("main, its block sizes, sampled", [replace(case, range64=True) for case in real], False),
        ("main, windows near INT_MAX", huge, False),
        ("main, backward tiles, exhaustive", list(grid(max_len, sizes, element_masks=("per_flag",))), True),
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--header", type=Path, action="append", default=[],
                    help="steel_attention_nax.h or steel_attention.h to check for the mirrored statements")
    ap.add_argument("--sweep", action="store_true", help="compare mirror and definition over the grids")
    ap.add_argument("--cover", choices=sorted(BACKENDS), action="append", default=[],
                    help="list shapes that run every branch combination on this backend")
    ap.add_argument("--max-len", type=int, default=12, help="largest qL/kL of the exhaustive grid")
    ap.add_argument("--json", action="store_true", help="print one JSON object instead of text")
    args = ap.parse_args(argv)
    if not (args.header or args.sweep or args.cover):
        ap.error("nothing to do: pass --header, --sweep and/or --cover")
    if args.max_len < 1:
        ap.error("--max-len must be at least 1: the exhaustive grids would have no cases")

    out: dict = {"mlx_version": MLX_VERSION, "mlx_commit": MLX_COMMIT,
                 "headers": [], "sweeps": [], "coverage": []}
    ok = True
    for path in args.header:
        try:
            rep = verify_header(path.read_text(encoding="utf-8"), path.name)
        except (OSError, ValueError) as error:
            ap.error(str(error))  # exit 2: exit 1 says that a header drifted
        ok &= rep.ok
        out["headers"].append({"path": str(path), **asdict(rep), "ok": rep.ok})
    if args.sweep:
        for name, cases, backward in _sweep_grids(args.max_len):
            rep = sweep(cases, backward=backward)
            ok &= rep.ok
            out["sweeps"].append({"grid": name, **asdict(rep), "ok": rep.ok})
    out["coverage"] = [coverage_report(backend) for backend in args.cover]

    if args.json:
        print(json.dumps(out, indent=2, sort_keys=True))
    else:
        for h in out["headers"]:
            state = "ok" if h["ok"] else "DRIFT"
            rev = f"audited {h['revision']} file" if h["audited_revision"] else "not an audited file"
            print(f"{state}: {h['path']} ({rev}, sha256 {h['sha256'][:12]})")
            for problem in h["problems"]:
                print(f"  {problem}")
        for s in out["sweeps"]:
            state = "ok" if s["ok"] else "MISMATCH"
            print(
                f"{state}: {s['grid']}: {s['cases']} cases, {s['in_domain']} inside the host gate, "
                f"{s['mismatches_in_domain']} mismatch(es) inside, "
                f"{s['mismatches_out_of_domain']} outside, "
                f"{s['wasted_blocks_in_domain']} wasted key block(s)"
            )
            for key in ("first_in_domain", "first_out_of_domain"):
                if s[key]:
                    print(f"  {key}: {s[key]}")
        for c in out["coverage"]:
            print(
                f"{c['backend']}: {c['branch_combinations']} windowed branch combinations over "
                f"{c['edge_shapes']} edge shapes; upstream's window tests run "
                f"{c['run_by_upstream_window_tests']}; {len(c['cover'])} shapes run all:"
            )
            for size, n in c["by_block_size"].items():
                print(f"  {size}: upstream runs {n['run_by_upstream_window_tests']} "
                      f"of {n['branch_combinations']}")
            for s in c["cover"]:
                mask = "causal" if s["do_causal"] else "none"
                print(f"  BQ {s['bq']} BK {s['bk']}  qL {s['qL']:>4} kL {s['kL']:>4}  "
                      f"window {s['window_size']:>4}  mask {mask}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
