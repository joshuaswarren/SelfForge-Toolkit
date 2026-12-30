"""Collate async rollout evidence into flat, token-aligned NPO/GRPO inputs.

Workers supply numeric sampled IDs/logprobs and CSR sampler support (one
row per token, in arrival order). Group IDs identify a *rollout cohort*,
not a task across policy versions. The caller decides when a cohort is
complete, or provides already computed advantages for sample-level replay.
No vocabulary-sized tensor or decoded token string is needed here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    if __package__:
        from .prime_rl_icepop import TokenSupport
    else:
        from prime_rl_icepop import TokenSupport

NPO_TOP_K = 128
_OVERFLOW_TILE_ENTRIES = 1 << 20


@torch.no_grad()
def rollout_advantages(rewards: Tensor, group_ids: Tensor, *, eps: float = 1e-6) -> Tensor:
    """Population-std GRPO across completed cohorts, in input rollout order.

    IDs can be sparse and interleaved. Match ``delight.group_advantages``:
    constant or near-constant cohorts contribute zero. Reductions operate on
    the compact cohort index, not a padded [cohorts, max_cohort_size] matrix.
    """
    values = rewards.float()
    _, group, counts = torch.unique(group_ids.to(values.device), return_inverse=True, return_counts=True)
    sums = values.new_zeros(counts.shape).scatter_add_(0, group, values)
    centered = values - (sums / counts)[group]
    variance = values.new_zeros(counts.shape).scatter_add_(0, group, centered.square()) / counts
    std = variance.sqrt()
    high = values.new_full(counts.shape, -torch.inf).scatter_reduce_(0, group, values, "amax")
    low = values.new_full(counts.shape, torch.inf).scatter_reduce_(0, group, values, "amin")
    flat = (std <= eps) | (high == low)
    return torch.where(flat[group], 0.0, centered / (std[group] + eps))


@torch.no_grad()
def support_to_top_k_tensors(
    support: TokenSupport, *, max_k: int = NPO_TOP_K,
) -> tuple[Tensor, Tensor, Tensor]:
    """Pack CSR into (token IDs, sampler logprobs, valid bits) for NPO.

    Keep input order for rows that already fit and take the largest
    logprobs for overflowing rows. Missing entries are (0, -inf, False).
    Never renormalize the head: NPO needs the omitted mass for its tail.
    Offsets use TokenSupport's host-CSR convention; payloads stay on their
    existing device. Equal-width heads can share storage with the input.
    """
    logprobs = getattr(support, "logprobs", None)
    if logprobs is None:
        raise ValueError("TokenSupport must carry sampler logprobs for NPO")
    num_rows = support.offsets.numel() - 1
    if num_rows < 1:
        raise ValueError("TokenSupport has no rows")
    if max_k < 1:
        raise ValueError("max_k must be positive")
    logprobs = logprobs.detach()
    lengths = support.offsets.diff()
    largest = int(lengths.max())
    k = min(max_k, max(largest, 1))
    device = support.ids.device
    if largest == 0:
        return (torch.zeros((num_rows, k), device=device, dtype=torch.long),
                logprobs.new_full((num_rows, k), -torch.inf),
                torch.zeros((num_rows, k), device=device, dtype=torch.bool))
    if largest == k and int(lengths.min()) == k:
        return (support.ids.reshape(num_rows, k).long(), logprobs.reshape(num_rows, k),
                torch.ones((num_rows, k), device=device, dtype=torch.bool))

    starts = support.offsets[:-1]
    starts_dev, lengths_dev = torch.stack((starts, lengths)).to(device, non_blocking=True)
    columns = torch.arange(k, device=device)
    valid = columns < lengths_dev[:, None]
    source = (starts_dev[:, None] + columns).clamp_max_(support.ids.numel() - 1)

    if largest > k:
        # vLLM can include the sampled token in addition to the head. Group
        # only overflow rows by length, preserving their true topk width and
        # never padding the whole batch to the widest row.
        rows = (lengths > k).nonzero().flatten()
        ordered_widths, order = lengths[rows].sort()
        widths, counts = ordered_widths.unique_consecutive(return_counts=True)
        rows = rows[order]
        segments = rows.split(counts.tolist())
        for width, segment in zip(widths.tolist(), segments):
            tile_cols = torch.arange(width, device=device)
            for tile in segment.split(max(1, _OVERFLOW_TILE_ENTRIES // width)):
                tile = tile.to(device, non_blocking=True)
                index = starts_dev[tile, None] + tile_cols
                rank = logprobs.index_select(0, index.flatten()).view_as(index).topk(k, dim=-1).indices
                source.index_copy_(0, tile, index.gather(-1, rank))

    # Finalize the indices before gathering so overflow rows aren't packed twice.
    flat = source.flatten()
    invalid = ~valid
    ids = support.ids.index_select(0, flat).view_as(source).long().masked_fill_(invalid, 0)
    scores = logprobs.index_select(0, flat).view_as(source).masked_fill_(invalid, -torch.inf)
    return ids, scores, valid


@dataclass(frozen=True)
class PackedRLVRBatch:
    """Flat generated-token inputs; worker row order is unchanged."""

    labels: Tensor
    inference_logprobs: Tensor
    advantages: Tensor
    loss_mask: Tensor
    top_token_ids: Tensor
    top_sampler_logp: Tensor
    top_valid_mask: Tensor

    def npo_inputs(self) -> dict[str, Tensor]:
        """Keyword inputs for npo_loss_from_logits with [tokens, vocab] logits."""
        return dict(labels=self.labels, advantages=self.advantages, loss_mask=self.loss_mask,
                    top_token_ids=self.top_token_ids, top_sampler_logp=self.top_sampler_logp,
                    top_valid_mask=self.top_valid_mask)

    def grpo_inputs(self) -> dict[str, Tensor]:
        """Keyword inputs shared with the IcePop/GRPO token loss."""
        return dict(inference_logprobs=self.inference_logprobs,
                    advantages=self.advantages, loss_mask=self.loss_mask)


@torch.no_grad()
def pack_rlvr_batch(
    support: TokenSupport, *, labels: Tensor, inference_logprobs: Tensor,
    rollout_lengths: Tensor, rewards: Tensor | None = None, group_ids: Tensor | None = None,
    sample_advantages: Tensor | None = None, loss_mask: Tensor | None = None, max_k: int = NPO_TOP_K,
) -> PackedRLVRBatch:
    """Pack one trainer batch without a Python loop over tokens or cohorts.

    ``rollout_lengths`` partitions the flat sampler rows in rollout order.
    Supply either rewards + cohort IDs or ready sample-level advantages.
    ``labels`` and ``inference_logprobs`` are the *sampled* tokens and their
    logprobs; the sampled token need not be in the packed NPO head. Packed
    tensors go to the support payload's device, not through a CPU roundtrip.
    The caller aligns causal trainer logits to these same rows before loss.
    """
    if sample_advantages is None:
        if rewards is None or group_ids is None:
            raise ValueError("supply rewards and group_ids, or sample_advantages")
        sample_advantages = rollout_advantages(rewards, group_ids)
    elif rewards is not None or group_ids is not None:
        raise ValueError("supply only one source of rollout advantages")
    device = support.ids.device
    labels = labels.detach().to(device, dtype=torch.long, non_blocking=True)
    logprobs = inference_logprobs.detach().to(device, non_blocking=True)
    mask = (torch.ones_like(labels, dtype=torch.bool) if loss_mask is None
            else loss_mask.to(device, dtype=torch.bool, non_blocking=True))
    advantages = torch.repeat_interleave(
        sample_advantages.detach().to(device, dtype=torch.float32, non_blocking=True),
        rollout_lengths.to(device, dtype=torch.long, non_blocking=True), output_size=support.num_rows,
    ).masked_fill_(~mask, 0.0)
    top_ids, top_logprobs, top_valid = support_to_top_k_tensors(support, max_k=max_k)
    return PackedRLVRBatch(labels, logprobs, advantages, mask, top_ids, top_logprobs, top_valid)
