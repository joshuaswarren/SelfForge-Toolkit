#!/usr/bin/env python3
"""Matched CPU ABBA timing for the RLVR handoff and negative-preference loss."""
import argparse
import runpy
import statistics
import time
from functools import partial

import torch
from torch.nn import functional as F

if __package__:
    from .bench_rlvr_rollout_pack import _fixture, assert_equal
    from .npo_rlvr import negative_preference_loss
    from .rlvr_rollout_pack import pack_rlvr_batch
else:
    from bench_rlvr_rollout_pack import _fixture, assert_equal
    from npo_rlvr import negative_preference_loss
    from rlvr_rollout_pack import pack_rlvr_batch


def scalar_loss(policy, reference, *, rollout_lengths, rewards, loss_mask, beta=0.1):
    penalties = []
    start = 0
    for width, reward in zip(rollout_lengths.tolist(), rewards.tolist()):
        stop = start + width
        mask = loss_mask[start:stop]
        if reward <= 0 and mask.any():
            log_ratio = policy[start:stop][mask].sum() - reference[start:stop][mask].sum()
            penalties.append(-2 / beta * F.logsigmoid(-beta * log_ratio))
        start = stop
    return torch.stack(penalties).mean() if penalties else policy[:0].sum()


def measure(name, baseline, candidate, *, blocks, calls=1):
    functions = (baseline, candidate)
    samples = ([], [])
    for variant in (0, 1, 1, 0):
        functions[variant]()
    for _ in range(blocks):
        for variant in (0, 1, 1, 0):
            start = time.perf_counter_ns()
            for _ in range(calls):
                functions[variant]()
            samples[variant].append((time.perf_counter_ns() - start) / calls / 1e6)
    old, new = map(statistics.median, samples)
    print(f"| {name} | {old:.3f} | {new:.3f} | {old / new:.2f}x |", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, default=9)
    parser.add_argument("--previous-pack", help="Path to the baseline rlvr_rollout_pack.py, e.g. from git show")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(f"PyTorch {torch.__version__}, CPU, 1 thread, {args.blocks} ABBA blocks.")
    print("| Workload | Baseline ms | Candidate ms | Speedup |\n| --- | ---: | ---: | ---: |")
    if args.previous_pack:
        previous = runpy.run_path(args.previous_pack)["pack_rlvr_batch"]
        for ragged in (False, True):
            support, kwargs = _fixture(torch.device("cpu"), ragged)
            a, b = (partial(fn, support, **kwargs) for fn in (previous, pack_rlvr_batch))
            assert_equal(a(), b())
            measure(f"{'Ragged' if ragged else 'Uniform'} pack, {support.num_rows} tokens",
                    a, b, blocks=args.blocks, calls=3)

    for n in (96, 384):
        rng = torch.Generator().manual_seed(392)
        lengths = torch.randint(48, 113, (n,), generator=rng)
        total = int(lengths.sum())
        policy = (-5 + torch.randn(total, generator=rng) / 10).requires_grad_()
        reference = -5 + torch.randn(total, generator=rng) / 10
        kwargs = dict(rollout_lengths=lengths, rewards=(torch.arange(n) % 3 == 0).float(),
                      loss_mask=torch.arange(total) % 9 != 0)

        def loss_and_grad(fn):
            loss = fn(policy, reference, **kwargs)
            return loss.detach(), torch.autograd.grad(loss, policy)[0]

        a, b = (partial(loss_and_grad, fn) for fn in (scalar_loss, negative_preference_loss))
        torch.testing.assert_close(a(), b())
        measure(f"Negative preference fwd+bwd, {n} rollouts / {total} tokens", a, b, blocks=args.blocks)


if __name__ == "__main__":
    main()
