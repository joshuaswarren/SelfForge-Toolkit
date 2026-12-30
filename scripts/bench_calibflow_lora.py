#!/usr/bin/env python3
"""Matched CPU ABBA for factor-space vs dense CalibFlow, with a rank-concat parity check."""

from __future__ import annotations

import argparse
import platform
import runpy
import statistics
import sys
import time
from pathlib import Path

import torch

if __package__:
    from .adapter_soup_lab import concat_lora_output_config, concat_lora_soup
    from .calibflow_lora import calibflow_merge_lora
    from .calibflow_merge import calibflow_merge
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from adapter_soup_lab import concat_lora_output_config, concat_lora_soup
    from calibflow_lora import calibflow_merge_lora
    from calibflow_merge import calibflow_merge


def _case(out_dim: int, width: int, count: int, rank: int, act_rows: int, seed: int):
    rng = torch.Generator().manual_seed(seed)
    base = torch.randn((out_dim, width), generator=rng) / width**0.5
    lora_a = [torch.randn((rank, width), generator=rng) * (0.05 / width**0.5) for _ in range(count)]
    lora_b = [torch.randn((out_dim, rank), generator=rng) * (0.05 / rank**0.5) for _ in range(count)]
    scales = [0.5 + 0.25 * i for i in range(count)]
    acts = [torch.randn((act_rows, width), generator=rng) for _ in range(count)]
    general = torch.randn((act_rows, width), generator=rng)
    specialists = [base + s * (b @ a) for a, b, s in zip(lora_a, lora_b, scales)]
    return base, specialists, lora_a, lora_b, scales, acts, general


def _verified_error(got, expected, *, atol, label):
    torch.testing.assert_close(got, expected, rtol=0, atol=atol, msg=lambda detail: f"{label}: {detail}")
    return (got - expected).abs().max().item()


def _verify_rank_concat(lora_a, lora_b, scales):
    key_a, key_b = "layer.lora_A.weight", "layer.lora_B.weight"
    parents = [{key_a: a, key_b: b} for a, b in zip(lora_a, lora_b, strict=True)]
    ranks = [a.shape[0] for a in lora_a]
    alphas = [r * s for r, s in zip(ranks, scales, strict=True)]
    n = len(parents)
    factors = concat_lora_soup(*parents[:2], w_sft=1 / n, extra_rl_sds=parents[2:], parent_alphas=alphas)
    rank, alpha = concat_lora_output_config(ranks, alphas)
    if not rank == sum(ranks) == factors[key_a].shape[0] == factors[key_b].shape[1]:
        raise AssertionError("rank-concat did not preserve the sum of parent ranks")
    delta = (alpha / rank) * (factors[key_b].double() @ factors[key_a].double())
    expected = sum(s * (b.double() @ a.double()) for a, b, s in zip(lora_a, lora_b, scales, strict=True)) / n
    return rank, _verified_error(delta, expected, atol=1e-8, label="rank-concat")


def _timed(merge):
    cpu, wall = time.process_time(), time.perf_counter()
    merge()
    return (time.process_time() - cpu) * 1e3, (time.perf_counter() - wall) * 1e3


def _abba(dense, factor, blocks):
    dense()
    factor()
    quartets = [[_timed(merge) for merge in (dense, factor, factor, dense)] for _ in range(blocks)]
    dense_ms, factor_ms = (
        statistics.median(block[i][0] for block in quartets for i in indices) for indices in ((0, 3), (1, 2))
    )
    cpu_speedup, wall_speedup = (
        statistics.median((a1[i] + a2[i]) / (b1[i] + b2[i]) for a1, b1, b2, a2 in quartets) for i in (0, 1)
    )
    return dense_ms, factor_ms, cpu_speedup, wall_speedup


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, default=5, help="ABBA blocks per workload")
    parser.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads")
    parser.add_argument("--seed", type=int, default=18208)
    parser.add_argument("--baseline-lora", type=Path,
                        help="pre-change calibflow_lora.py instead of timing dense CalibFlow")
    args = parser.parse_args(argv)
    if min(args.blocks, args.threads) < 1:
        parser.error("--blocks and --threads must be positive")

    previous = None
    if args.baseline_lora:
        name = f"{__package__}._baseline" if __package__ else "_baseline"
        previous = runpy.run_path(str(args.baseline_lora), run_name=name)["calibflow_merge_lora"]
    torch.set_num_threads(args.threads)
    workloads = [
        ("48x768 K=4 r=8 n=24 (wide)", 48, 768, 4, 8, 24),
        ("64x1024 K=4 r=8 n=24 (wide)", 64, 1024, 4, 8, 24),
        ("512x512 K=4 r=16 n=24 (LLM)", 512, 512, 4, 16, 24),
        ("1024x1024 K=4 r=16 n=24 (LLM)", 1024, 1024, 4, 16, 24),
        ("1024x2048 K=8 r=16 n=24 (LLM)", 1024, 2048, 8, 16, 24),
    ]
    print(f"Python {platform.python_version()}, PyTorch {torch.__version__}, "
          f"{args.threads} CPU thread(s), {args.blocks} ABBA blocks, seed {args.seed}.")
    print("Timings compare only CalibFlow on prepared in-memory inputs; speedups are medians of paired ratios.\n"
          "Untimed zero-SVD rank-concat is checked against its own uniform mean delta, not CalibFlow.\n")
    baseline_label = "Prior LoRA" if previous is not None else "Dense"
    print(f"| Workload | {baseline_label} CPU ms | LoRA CPU ms | Paired CPU speedup | Paired wall speedup | "
          "CalibFlow FP32 err | CalibFlow FP64 err | Concat rank | Concat mean err |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    for name, out_d, width, k, rank, act_rows in workloads:
        base, specialists, lora_a, lora_b, scales, acts, general = _case(out_d, width, k, rank, act_rows, args.seed)

        def dense():
            return calibflow_merge(base, specialists, acts, general=general)

        def factor():
            return calibflow_merge_lora(lora_a, lora_b, acts, scales=scales, general=general)

        def baseline():
            if previous is not None:
                return previous(lora_a, lora_b, acts, scales=scales, general=general)
            return dense()

        # Check FP32 on all shapes, and FP64 on the smaller cases.
        ma_32, mb_32 = factor()
        if previous is not None:
            prior_a, prior_b = baseline()
            torch.testing.assert_close(prior_b @ prior_a, mb_32 @ ma_32, rtol=5e-5, atol=2e-8)
        diff_32 = _verified_error(mb_32 @ ma_32, dense() - base, atol=1e-7, label="CalibFlow FP32")
        concat_rank, concat_err = _verify_rank_concat(lora_a, lora_b, scales)

        if width <= 1024:
            base64 = base.double()
            spec64 = [base64 + s * (b.double() @ a.double()) for a, b, s in zip(lora_a, lora_b, scales)]
            dense_64 = calibflow_merge(
                base64, spec64, [x.double() for x in acts], general=general.double()
            ) - base64
            ma_64, mb_64 = calibflow_merge_lora(
                [a.double() for a in lora_a],
                [b.double() for b in lora_b],
                [x.double() for x in acts],
                scales=scales,
                general=general.double(),
            )
            err_64 = _verified_error(mb_64 @ ma_64, dense_64, atol=1e-11, label="CalibFlow FP64")
            err_64_str = f"{err_64:.2e}"
        else:
            err_64_str = "n/a"

        dense_ms, factor_ms, cpu, wall = _abba(baseline, factor, args.blocks)
        print(f"| {name} | {dense_ms:.2f} | {factor_ms:.2f} | {cpu:.2f}x | {wall:.2f}x | "
              f"{diff_32:.2e} | {err_64_str} | {concat_rank} | {concat_err:.2e} |", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
