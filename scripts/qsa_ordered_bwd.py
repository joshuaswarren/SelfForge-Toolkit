"""Deterministic key-tile-major backward for block-sparse QSA attention.

QSA (``scripts/kvqsa_distill.py``) routes each query row to a few r-token key
blocks. The backward of that attention has to add every selecting query's
contribution into the key and value gradient of the block it picked. Written
query-major that is a scatter: many programs add into the same (key block,
head), and the usual Triton way to do it is ``tl.atomic_add``, whose arrival
order is the scheduler's. The low bits of dK and dV then change from run to
run, and so do the LoRA gradients computed from them.

This module writes the same sums key-tile-major (clean-room, from the
algorithm; no upstream code), Gen-8 variant for Qwen4-35B-A3B grouped-query
attention:

* ``inverse_routing`` inverts the selection table into one window per key
  block: the (query row, slot) pairs that picked it, in ascending row order,
  with a count. The window is pinned at ``QSA_ROUTING_WINDOW`` = 2048, the
  Gen-8 routing window: a key tile is visible only to the query rows of one
  2048-token span and each row contributes at most one slot, so a table
  whose busiest tile needs a wider window is refused, never truncated.
* ``triton_qsa_dk_dv`` runs one Triton program per (key block, kv head).
  That program owns the tile's dK and dV for its kv head, walks the window
  in order and accumulates the group of query heads behind the kv head in a
  fixed order, then stores once. Nothing else writes the tile and there is
  no atomic and no reduction anywhere in the walk, so each sum is a
  function of the inputs alone.
* ``fixed_order_dk_dv`` is the same walk in torch, so the kernel's output
  can be required bit for bit and not only within a tolerance.
* ``select_blocks`` is the routing step at the end of its leak anneal: ReLU
  is applied in place so the [T, n_blocks] score tensor is not copied, and
  block ids come back in the smallest integer dtype that holds them
  (``block_id_dtype``).

Honest scope: this fixes the order of the dK and dV accumulation of one
block-sparse attention. dQ is a per-row reduction with one writer per row
and is a torch expression here. The kernel runs on CPU through
``TRITON_INTERPRET=1`` and has not been timed on a GPU; nothing here claims
to be faster than an atomic version. On a GPU a compiler may contract
``a * b + c`` into one rounded FMA where torch rounds twice, so outside the
interpreter compare within a tolerance, not bit for bit.
"""
# No `from __future__ import annotations` in this file: it turns the kernel's
# `tl.constexpr` annotations into strings, which Triton's CPU interpreter then
# does not recognise, and every constexpr becomes a runtime argument.
import math
from typing import Optional

import torch

try:  # triton is optional: the torch reference and the gates never need it
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - exercised where triton is absent
    triton = None
    tl = None

# Gen-8 routing window: a key tile is visible to the query rows of one
# 2048-token span at most, and top-k selection gives each row one slot per
# tile, so no key tile ever has more than 2048 contributors. inverse_routing
# refuses a table that needs a wider window rather than silently
# truncating it.
QSA_ROUTING_WINDOW = 2048

# Largest block count each integer dtype can hold: ids run 0..n_blocks-1 and
# the "no block" sentinel is n_blocks itself.
_BLOCK_ID_DTYPES = ((255, torch.uint8), (32767, torch.int16), (2**31 - 1, torch.int32))


def block_id_dtype(n_blocks: int) -> torch.dtype:
    """The smallest integer dtype that holds every id and the sentinel."""
    if n_blocks < 1:
        raise ValueError(f"n_blocks must be at least 1, got {n_blocks}")
    for cap, dtype in _BLOCK_ID_DTYPES:
        if n_blocks <= cap:
            return dtype
    raise ValueError(f"{n_blocks} blocks do not fit any integer dtype here")


def _check_blocks(blocks: torch.Tensor, n_blocks: int) -> None:
    if blocks.dim() != 2:
        raise ValueError("blocks must be a 2-D [tokens, slots] table")
    if blocks.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError(f"block ids must be an integer dtype, got {blocks.dtype}")
    ids = blocks.to(torch.int64)
    if bool(((ids < 0) | (ids > n_blocks)).any()):
        raise ValueError(f"block ids must be in [0, {n_blocks}) or equal the sentinel {n_blocks}")


def _check_scores(scores: torch.Tensor, n_blocks: Optional[int]) -> int:
    if scores.dim() != 2:
        raise ValueError("scores must be a 2-D [tokens, n_blocks] tensor")
    if n_blocks is not None and scores.shape[1] != n_blocks:
        raise ValueError(f"scores has {scores.shape[1]} columns, expected n_blocks={n_blocks}")
    return scores.shape[1]


def select_blocks(scores: torch.Tensor, k_blocks: int, n_blocks: Optional[int] = None) -> torch.Tensor:
    """Routing choice from ``scores`` [T, n_blocks]; the ReLU is done in place.

    The routing head's leak anneals to 0, so at the end of training its
    activation is a ReLU. ``scores`` is that tensor and it is modified: this
    returns the same storage with every negative score set to 0 and no second
    [T, n_blocks] copy. A block the row cannot see (-inf before the ReLU)
    comes back as the sentinel ``n_blocks``, never as a selected block.
    """
    n_blocks = _check_scores(scores, n_blocks)
    k_blocks = int(k_blocks)
    if not 1 <= k_blocks <= n_blocks:
        raise ValueError(f"k_blocks must be in [1, {n_blocks}], got {k_blocks}")
    visible = torch.isfinite(scores)
    # relu_ turns -inf into 0, which would let an invisible block tie with a
    # visible one: put -inf back there, still in place, so it sorts last.
    scores.relu_().masked_fill_(~visible, float("-inf"))
    chosen = torch.topk(scores, k=k_blocks, dim=1).indices
    chosen[~torch.gather(visible, 1, chosen)] = n_blocks
    return chosen.to(block_id_dtype(n_blocks))


def inverse_routing(blocks: torch.Tensor, n_blocks: int,
                    max_window: Optional[int] = QSA_ROUTING_WINDOW):
    """Invert a selection table into one window per key block.

    Returns ``(rows, slots, counts)``: for key block ``b``, the first
    ``counts[b]`` entries of ``rows[b]`` and ``slots[b]`` are the query rows
    and the slots that picked it, in ascending row order; the rest of the
    window is -1. ``max_window`` — the Gen-8 ``QSA_ROUTING_WINDOW`` by
    default — refuses a table that breaks the window contract: a block picked
    twice by one row, or by rows that do not fit one ``max_window``-row span.
    A window that silently truncated would drop gradient. Pass ``None`` to
    lift the contract.
    """
    _check_blocks(blocks, n_blocks)
    ids = blocks.to(torch.int64)
    n_tokens, n_slots = ids.shape
    picked = ids != n_blocks
    rows = torch.arange(n_tokens, dtype=torch.int64).unsqueeze(1).expand(n_tokens, n_slots)[picked]
    slots = torch.arange(n_slots, dtype=torch.int64).expand(n_tokens, n_slots)[picked]
    # Stable sorts from the least to the most significant key: slot, row, block.
    order = torch.argsort(slots, stable=True)
    order = order[torch.argsort(rows[order], stable=True)]
    order = order[torch.argsort(ids[picked][order], stable=True)]
    rows, slots, tiles = rows[order], slots[order], ids[picked][order]
    counts = torch.bincount(tiles, minlength=n_blocks).to(torch.int32)
    width = max(int(counts.max()), 1) if counts.numel() else 1
    if max_window is not None and width > max_window:
        raise ValueError(
            f"the busiest key block has {width} contributors, more than max_window={max_window}")
    first = torch.cumsum(counts, dim=0, dtype=torch.int64) - counts.to(torch.int64)
    if max_window is not None:
        if bool(((tiles[1:] == tiles[:-1]) & (rows[1:] == rows[:-1])).any()):
            raise ValueError("a query row selects the same key block more than once")
        used = counts > 0
        spans = rows[(first + counts - 1)[used]] - rows[first[used]] + 1
        if bool((spans > max_window).any()):
            raise ValueError(f"a key block's query rows span {int(spans.max())} rows, "
                             f"more than max_window={max_window}")
    window_rows = torch.full((n_blocks, width), -1, dtype=torch.int32)
    window_slots = torch.full((n_blocks, width), -1, dtype=torch.int32)
    window_rows[tiles, torch.arange(rows.numel()) - first[tiles]] = rows.to(torch.int32)
    window_slots[tiles, torch.arange(rows.numel()) - first[tiles]] = slots.to(torch.int32)
    return window_rows, window_slots, counts


def _check_backward_inputs(q, dout, p, ds, blocks, n_blocks, kv_heads):
    if q.dim() != 3:
        raise ValueError("q must be [tokens, heads, head_dim]")
    n_tokens, heads, head_dim = q.shape
    _check_power_of_two("head_dim", head_dim)
    if not (isinstance(kv_heads, int) and 1 <= kv_heads <= heads and heads % kv_heads == 0):
        raise ValueError(f"kv_heads must be a positive divisor of q's {heads} heads, got {kv_heads}")
    _check_blocks(blocks, n_blocks)
    n_slots = blocks.shape[1]
    if blocks.shape[0] != n_tokens:
        raise ValueError("blocks needs one row per query row")
    block_size = -(-n_tokens // n_blocks)
    for name, x in (("q", q), ("dout", dout)):
        if x.shape != q.shape:
            raise ValueError(f"{name} must have q's shape {tuple(q.shape)}, got {tuple(x.shape)}")
        if x.dtype != torch.float32:
            raise ValueError(f"{name} must be float32, got {x.dtype}")
    for name, x in (("p", p), ("ds", ds)):
        if x.shape != (n_tokens, n_slots, block_size, heads):
            raise ValueError(f"{name} must be [tokens, slots, block_size, heads] = "
                             f"{(n_tokens, n_slots, block_size, heads)}, got {tuple(x.shape)}")
        if x.dtype != torch.float32:
            raise ValueError(f"{name} must be float32, got {x.dtype}")
    return block_size


def _check_power_of_two(name: str, value: int) -> int:
    if value < 1 or value & (value - 1):
        raise ValueError(f"{name} must be a power of two, got {value}")
    return value


def fixed_order_dk_dv(q, dout, p, ds, blocks, n_blocks, kv_heads=None):
    """dK and dV by the same walk the kernel takes, in torch.

    Every (key block, kv head) takes its contributors in ascending query-row
    order, and the query heads of the kv head's group in ascending head
    order: one multiply and one add per element and nothing fused.
    ``kv_heads`` defaults to q's head count (multi-head attention); p and ds
    carry one weight column per query head either way.
    """
    if kv_heads is None:
        kv_heads = q.shape[1] if q.dim() == 3 else 0
    block_size = _check_backward_inputs(q, dout, p, ds, blocks, n_blocks, kv_heads)
    n_tokens, heads, head_dim = q.shape
    group = heads // kv_heads
    window_rows, window_slots, counts = inverse_routing(blocks, n_blocks)
    scaled_q = q * (1.0 / math.sqrt(head_dim))
    dk = q.new_zeros(n_tokens, kv_heads, head_dim)
    dv = q.new_zeros(n_tokens, kv_heads, head_dim)
    for block in range(n_blocks):
        lo, hi = block * block_size, min((block + 1) * block_size, n_tokens)
        if lo >= hi:  # a selected block past the last token holds nothing to write, as the kernel's mask says
            continue
        for kv in range(kv_heads):
            for j in range(int(counts[block])):
                row, slot = int(window_rows[block, j]), int(window_slots[block, j])
                for g in range(group):
                    h = kv * group + g
                    dk[lo:hi, kv] += ds[row, slot, : hi - lo, h, None] * scaled_q[row, h][None, :]
                    dv[lo:hi, kv] += p[row, slot, : hi - lo, h, None] * dout[row, h][None, :]
    return dk, dv


if triton is not None:

    @triton.jit
    def _qsa_dk_dv_kernel(q_ptr, dout_ptr, p_ptr, ds_ptr, rows_ptr, slots_ptr, counts_ptr,
                          dk_ptr, dv_ptr, n_tokens, width, scale_inv,
                          H: tl.constexpr, KV: tl.constexpr, G: tl.constexpr,
                          D: tl.constexpr, R: tl.constexpr, K: tl.constexpr):
        # One program per (key block, kv head); it alone writes this tile's
        # dK and dV for that kv head. The G query heads of the group
        # accumulate inside the walk, contributors in row order, heads in
        # ascending order.
        block = tl.program_id(0)
        kv = tl.program_id(1)
        tok = tl.arange(0, R)
        tok_valid = block * R + tok < n_tokens
        dim = tl.arange(0, D)
        acc_dk = tl.zeros((R, D), dtype=tl.float32)
        acc_dv = tl.zeros((R, D), dtype=tl.float32)
        count = tl.load(counts_ptr + block)
        for j in range(count):
            row = tl.load(rows_ptr + block * width + j).to(tl.int64)
            slot = tl.load(slots_ptr + block * width + j).to(tl.int64)
            picked = ((row * K + slot) * R + tok) * H
            for g in range(G):
                h = kv * G + g
                q_row = tl.load(q_ptr + (row * H + h) * D + dim) * scale_inv
                d_row = tl.load(dout_ptr + (row * H + h) * D + dim)
                ds_vals = tl.load(ds_ptr + picked + h, mask=tok_valid, other=0.0)
                p_vals = tl.load(p_ptr + picked + h, mask=tok_valid, other=0.0)
                acc_dk += ds_vals[:, None] * q_row[None, :]
                acc_dv += p_vals[:, None] * d_row[None, :]
        out = ((block * R + tok).to(tl.int64)[:, None] * KV + kv) * D + dim[None, :]
        tl.store(dk_ptr + out, acc_dk, mask=tok_valid[:, None])
        tl.store(dv_ptr + out, acc_dv, mask=tok_valid[:, None])

    def triton_qsa_dk_dv(q, dout, p, ds, blocks, n_blocks,
                         max_window: Optional[int] = QSA_ROUTING_WINDOW, *, kv_heads=None):
        """dK and dV in one Triton program per (key block, kv head), no atomics.

        float32 only; ``head_dim`` and the block size must be powers of two.
        ``kv_heads`` defaults to q's head count (multi-head attention); for
        grouped-query attention each kv head's program accumulates its query
        group in order. ``max_window`` is passed to ``inverse_routing`` and
        refuses, never truncates; it defaults to the Gen-8
        ``QSA_ROUTING_WINDOW``.
        """
        if kv_heads is None:
            kv_heads = q.shape[1] if q.dim() == 3 else 0
        _check_power_of_two("block_size",
                            _check_backward_inputs(q, dout, p, ds, blocks, n_blocks, kv_heads))
        n_tokens, heads, head_dim = q.shape
        window_rows, window_slots, counts = inverse_routing(blocks, n_blocks, max_window)
        q, dout, p, ds = (x.contiguous() for x in (q, dout, p, ds))
        dk = q.new_zeros(n_tokens, kv_heads, head_dim)
        dv = q.new_zeros(n_tokens, kv_heads, head_dim)
        _qsa_dk_dv_kernel[(n_blocks, kv_heads)](
            q, dout, p, ds, window_rows, window_slots, counts, dk, dv,
            n_tokens, window_rows.shape[1], 1.0 / math.sqrt(head_dim),
            H=heads, KV=kv_heads, G=heads // kv_heads, D=head_dim, R=p.shape[2], K=p.shape[1])
        return dk, dv

else:  # pragma: no cover

    def triton_qsa_dk_dv(*args, **kwargs):
        raise RuntimeError("triton is not installed; use fixed_order_dk_dv")


def qsa_attention_forward(q, k, v, blocks, n_blocks):
    """Block-sparse attention over each row's selected blocks (torch reference).

    Grouped-query aware: ``q`` is [tokens, q_heads, head_dim] and ``k``/``v``
    are [tokens, kv_heads, head_dim] with ``kv_heads`` a divisor of
    ``q_heads`` (equal counts give plain multi-head attention). Returns
    ``(out, p, k_sel, v_sel)``: ``out`` [T, q_heads, head_dim], ``p``
    [T, slots, block_size, q_heads] (the softmax weights where each selected
    token sits, one column per query head) and the gathered keys and values
    [T, slots, block_size, kv_heads, head_dim]. Every query row must select
    at least one token.
    """
    if q.dim() != 3:
        raise ValueError("q must be [tokens, heads, head_dim]")
    n_tokens, heads, head_dim = q.shape
    if k.dim() != 3 or k.shape != v.shape:
        raise ValueError("k and v must be [tokens, kv_heads, head_dim] with equal shapes")
    kv_heads = k.shape[1]
    if k.shape[0] != n_tokens or k.shape[2] != head_dim or kv_heads < 1 or heads % kv_heads:
        raise ValueError(
            f"k/v need q's token count and head_dim, and kv_heads ({kv_heads}) "
            f"must divide q_heads ({heads})")
    for name, x in (("q", q), ("k", k), ("v", v)):
        if x.dtype != torch.float32:
            raise ValueError(f"{name} must be float32, got {x.dtype}")
    # Before any indexing: a negative id would read the last tile, silently.
    _check_blocks(blocks, n_blocks)
    if blocks.shape[0] != n_tokens:
        raise ValueError("blocks needs one row per query row")
    ids = blocks.to(torch.int64)
    block_size = -(-n_tokens // n_blocks)
    n_slots = ids.shape[1]
    group = heads // kv_heads
    token = ids.unsqueeze(-1) * block_size + torch.arange(block_size).unsqueeze(0).unsqueeze(0)
    valid = (ids != n_blocks).unsqueeze(-1) & (token < n_tokens)
    token = token.clamp(max=n_tokens - 1)
    k_sel, v_sel = k[token], v[token]
    qg = q.reshape(n_tokens, kv_heads, group, head_dim)
    scores = torch.einsum("tvhd,tkrvd->tkrvh", qg, k_sel) * (1.0 / math.sqrt(head_dim))
    scores = scores.masked_fill(~valid.unsqueeze(-1).unsqueeze(-1), float("-inf"))
    flat = scores.permute(0, 3, 4, 1, 2).reshape(n_tokens, heads, -1)
    if bool(torch.isinf(flat).all(dim=-1).any()):
        raise ValueError("every query row must select at least one token")
    p = torch.softmax(flat, dim=-1).reshape(n_tokens, kv_heads, group, n_slots, block_size)
    p = p.permute(0, 3, 4, 1, 2)  # [T, slots, block_size, kv_heads, group]
    out = torch.einsum("tkrvh,tkrvd->tvhd", p, v_sel).reshape(n_tokens, heads, head_dim)
    return out, p.reshape(n_tokens, n_slots, block_size, heads), k_sel, v_sel


def qsa_attention_backward(q, k, v, blocks, n_blocks, dout, kernel: bool = False):
    """dQ, dK and dV of ``qsa_attention_forward`` for the given ``dout``.

    dK and dV are [T, kv_heads, head_dim] and come from
    ``triton_qsa_dk_dv`` when ``kernel`` is set and from the torch walk
    otherwise; the two agree bit for bit in the interpreter.
    """
    out, p, k_sel, v_sel = qsa_attention_forward(q, k, v, blocks, n_blocks)
    if dout.shape != q.shape or dout.dtype != torch.float32:
        raise ValueError(f"dout must be float32 with q's shape {tuple(q.shape)}")
    n_tokens, heads, head_dim = q.shape
    kv_heads = k.shape[1]
    group = heads // kv_heads
    n_slots, block_size = p.shape[1], p.shape[2]
    dout5 = dout.reshape(n_tokens, kv_heads, group, head_dim)
    p5 = p.reshape(n_tokens, n_slots, block_size, kv_heads, group)
    dp = torch.einsum("tvhd,tkrvd->tkrvh", dout5, v_sel)
    ds = p5 * (dp - (dout5 * out.reshape_as(dout5)).sum(dim=-1)[:, None, None, :, :])
    dq = torch.einsum("tkrvh,tkrvd->tvhd", ds, k_sel) * (1.0 / math.sqrt(head_dim))
    dq = dq.reshape(n_tokens, heads, head_dim)
    write_dk_dv = triton_qsa_dk_dv if kernel else fixed_order_dk_dv
    dk, dv = write_dk_dv(q, dout, p, ds.reshape(n_tokens, n_slots, block_size, heads),
                       blocks, n_blocks, kv_heads=kv_heads)
    return dq, dk, dv
