"""Deterministic MoE dispatch/combine: stable argsort + scatter + fixed-axis sum.

The usual MoE combine accumulates each expert's output into its token's row
with ``out.index_add_(0, token_idx, contrib)``. On CUDA that is an atomicAdd,
so the order the ``top_k`` contributions land in is a race, and in BF16 a
different order is a different rounding: the same token can come out with
different bits depending on what else was in the batch (about 1.6e-2 absolute
in the PreTrainBench ApexLM report, which fixed it this way; the harness is
MIT, the weights and traces are unlicensed and this file copies none of them).

The fix has no accumulation order to race on:

1. ``sort_assignments``: a *stable* argsort of the flattened ``[N, top_k]``
   expert ids groups assignments by expert and keeps (token, slot) order
   inside each expert, so every expert sees its tokens in the same order on
   every run.
2. Each expert runs on its contiguous slice.
3. ``torch.scatter`` writes every expert output back to its own
   (token, slot) cell. The scatter index is a permutation, so no two writes
   share a cell.
4. ``view(N, top_k, H).sum(dim=1)`` reduces over the slot axis only. That
   axis has length ``top_k`` for every token, so the order is a function of
   ``top_k`` alone: independent of N, of how tokens were batched, and of which
   experts they picked.

This pairs with ``det_reduce.py`` (fixed-order row reductions) and the
rollout-parity gate: the same property, ``output = f(this token only)``, for the
MoE combine.

Honest scope: this makes the forward combine bitwise batch-invariant when the
experts themselves are (an expert whose matmul tiling changes with its row
count, as vendor GEMMs do, still needs a batch-invariant kernel; pair it with
that). The slot order inside a token is part of the fixed order, so listing a
token's ``top_k`` slots in another order can change the last bit. The backward
pass of ``index_select`` is an ``index_add_``; this module claims inference
determinism, not backward determinism.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

_INT_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)


def _check_ids(topk_ids: torch.Tensor, num_experts: int) -> None:
    if topk_ids.dim() != 2:
        raise ValueError("topk_ids must be a 2-D [tokens, top_k] tensor")
    if topk_ids.dtype not in _INT_DTYPES:
        raise ValueError(f"topk_ids must be an integer tensor, got {topk_ids.dtype}")
    if topk_ids.numel() and (int(topk_ids.min()) < 0 or int(topk_ids.max()) >= num_experts):
        raise ValueError(f"expert id out of range [0, {num_experts})")


def sort_assignments(topk_ids: torch.Tensor, num_experts: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Stable grouping of the ``N * top_k`` (token, slot) assignments by expert.

    Returns ``(order, counts)``: ``order[p]`` is the flat ``token * top_k + slot``
    index at sorted position ``p``; ``counts[e]`` is how many assignments
    expert ``e`` received. Ties keep their original order.
    """
    _check_ids(topk_ids, num_experts)
    flat = topk_ids.reshape(-1).to(torch.int64)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=num_experts)
    return order, counts


def moe_forward(x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor,
                experts: Sequence[Callable[[torch.Tensor], torch.Tensor]]) -> torch.Tensor:
    """Reference MoE layer: route ``x`` rows to ``experts`` and combine deterministically.

    ``x`` is ``[N, H]``; ``topk_ids`` and ``topk_weights`` are ``[N, top_k]``;
    each expert maps ``[m, H] -> [m, H]``. Shared experts and the router that
    produced ``topk_ids`` stay with the caller.
    """
    if x.dim() != 2:
        raise ValueError("x must be a 2-D [tokens, hidden] tensor")
    num_experts = len(experts)
    _check_ids(topk_ids, num_experts)
    if topk_ids.shape != topk_weights.shape or topk_ids.shape[0] != x.shape[0]:
        raise ValueError(f"shape mismatch: x {tuple(x.shape)}, topk_ids {tuple(topk_ids.shape)}, "
                         f"topk_weights {tuple(topk_weights.shape)}")
    n, k = topk_ids.shape
    hidden = x.shape[1]
    if n == 0 or k == 0:
        return torch.zeros_like(x)

    order, counts = sort_assignments(topk_ids, num_experts)
    xs = x.index_select(0, order // k)
    pieces = []
    for e, chunk in enumerate(xs.split(counts.tolist())):
        if chunk.shape[0] == 0:
            continue
        y = experts[e](chunk)
        if y.shape != chunk.shape:
            raise ValueError(f"expert {e} returned shape {tuple(y.shape)} for input {tuple(chunk.shape)}")
        pieces.append(y)
    sorted_out = torch.cat(pieces)
    cells = torch.scatter(torch.empty_like(sorted_out), 0,
                          order.unsqueeze(1).expand(-1, hidden), sorted_out)
    weighted = cells.view(n, k, hidden) * topk_weights.to(cells.dtype).unsqueeze(-1)
    return weighted.sum(dim=1)
