#!/usr/bin/env python3
"""Same-input microbenchmark for the async RLVR trainer handoff (CPU or CUDA)."""
from __future__ import annotations

import argparse
import math
import statistics
import time

import torch

if __package__:
    from .delight import group_advantages
    from .prime_rl_icepop import TokenSupport
    from .rlvr_rollout_pack import NPO_TOP_K, PackedRLVRBatch, pack_rlvr_batch
else:
    from delight import group_advantages
    from prime_rl_icepop import TokenSupport
    from rlvr_rollout_pack import NPO_TOP_K, PackedRLVRBatch, pack_rlvr_batch


@torch.no_grad()
def scalar_support(support, max_k=NPO_TOP_K):
    """Row-at-a-time LoRA-NPO #410 baseline; no sorting on rows that fit."""
    n = support.num_rows
    k = min(max_k, max(int(support.offsets.diff().max()), 1))
    device = support.ids.device
    ids = torch.zeros((n, k), dtype=torch.long, device=device)
    scores = support.logprobs.new_full((n, k), -math.inf)
    valid = torch.zeros((n, k), dtype=torch.bool, device=device)
    for row in range(n):
        start, stop = int(support.offsets[row]), int(support.offsets[row + 1])
        if start == stop:
            continue
        row_ids = support.ids[start:stop].long()
        row_scores = support.logprobs[start:stop]
        if stop - start > k:
            order = row_scores.topk(k).indices
            row_ids, row_scores = row_ids[order], row_scores[order]
        width = row_ids.numel()
        ids[row, :width] = row_ids
        scores[row, :width] = row_scores
        valid[row, :width] = True
    return ids, scores, valid


@torch.no_grad()
def scalar_batch(support, *, labels, inference_logprobs, rollout_lengths, rewards, group_ids, loss_mask):
    """Existing GRPO reducer once per cohort + NPO packer once per token row."""
    per_rollout = torch.empty_like(rewards, dtype=torch.float32)
    for group in group_ids.unique():
        member = group_ids == group
        per_rollout[member] = group_advantages(rewards[member])[0]
    device = support.ids.device
    mask = loss_mask.to(device)
    per_token = torch.cat([per_rollout[i].expand(n) for i, n in enumerate(rollout_lengths.tolist())])
    return PackedRLVRBatch(labels.to(device), inference_logprobs.to(device),
                           per_token.to(device).masked_fill_(~mask, 0), mask, *scalar_support(support))


def _fixture(device, ragged):
    # 24 concurrent cohorts of four, interleaved by arrival. All metadata is
    # already parsed in both arms; this measures the tensor handoff, not JSON.
    group = torch.arange(24).repeat(4)
    rollout_lengths = 48 + torch.arange(group.numel()) % 65
    rewards = ((torch.arange(group.numel()) % 7) < 3).float()
    n = int(rollout_lengths.sum())
    rows = torch.arange(n)
    widths = torch.full_like(rows, 128)
    if ragged:
        widths[rows % 5 == 0] = 129  # head plus sampled token outside it
        widths[rows % 7 == 0] = 48
        widths[rows % 13 == 0] = 0   # masked context/padding positions
    offsets = torch.cat((torch.zeros(1, dtype=torch.long), widths.cumsum(0)))
    owners = torch.repeat_interleave(rows, widths, output_size=int(offsets[-1]))
    columns = torch.arange(owners.numel()) - offsets[owners]
    # Distinct values in each row, in a deliberately unsorted order. Sum of
    # the recorded probabilities is less than one (the tail is real).
    scores = -math.log(256) - ((columns * 5) % 131).float() / 128
    ids = ((owners * 29 + columns * 199) % 65521).to(torch.int32)
    support = TokenSupport(ids.to(device), offsets, (widths <= 128).to(device), scores.to(device))
    return support, dict(labels=(rows * 23 % 65521).to(device), inference_logprobs=torch.full((n,), -8., device=device),
                         rollout_lengths=rollout_lengths, rewards=rewards, group_ids=group, loss_mask=(widths > 0).to(device))


def assert_equal(actual, expected):
    for field, lhs in vars(actual).items():
        rhs = getattr(expected, field)
        if field == "advantages":
            torch.testing.assert_close(lhs, rhs, rtol=1e-5, atol=1e-6)
        else:
            torch.testing.assert_close(lhs, rhs, rtol=0, atol=0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--repeats", type=int, choices=range(1, 21), default=5)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    device = torch.device(args.device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    print(f"PyTorch {torch.__version__}, {device}, 1 CPU thread; median of {args.repeats} paired runs.\n")
    print("| Workload | Token rows | Baseline ms | Vectorized ms | Speedup |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for ragged in (False, True):
        support, inputs = _fixture(device, ragged)
        expected = scalar_batch(support, **inputs)
        assert_equal(pack_rlvr_batch(support, **inputs), expected)
        samples = ([], [])
        functions = (scalar_batch, pack_rlvr_batch)
        for repeat in range(args.repeats):
            for variant in ((0, 1) if repeat % 2 == 0 else (1, 0)):
                sync()
                start = time.perf_counter()
                out = functions[variant](support, **inputs)
                sync()
                samples[variant].append(time.perf_counter() - start)
                assert_equal(out, expected)
        old, new = map(statistics.median, samples)
        kind = "Ragged, including 129-entry rows" if ragged else "Uniform top-128"
        print(f"| {kind} | {support.num_rows} | {old * 1000:.2f} | {new * 1000:.2f} | {old / new:.2f}x |", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
