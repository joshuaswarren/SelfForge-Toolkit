#!/usr/bin/env python3
"""Matched CPU ABBA: LoRA CalibFlow vs dense CalibFlow or an earlier LoRA implementation."""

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
    from .calibflow_lora import calibflow_merge_lora
    from .calibflow_merge import calibflow_merge
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from calibflow_lora import calibflow_merge_lora
    from calibflow_merge import calibflow_merge


def _case(out_dim: int, width: int, count: int, rank: int, act_rows: int, seed: int):
    rng = torch.Generator().manual_seed(seed)
    base = torch.randn((out_dim, width), generator=rng) / width**0.5
    lora_a = [torch.randn((rank, width), generator=rng) * (0.05 / width**0.5) for _ in range(count)]
    lora_b = [torch.randn((out_dim, rank), generator=rng) * (0.05 / rank**0.5) for _ in range(count)]
    scales = [2.0] * count
    acts = [torch.randn((act_rows, width), generator=rng) for _ in range(count)]
    general = torch.randn((act_rows, width), generator=rng)
    specialists = [base + s * (b @ a) for a, b, s in zip(lora_a, lora_b, scales)]
    return base, specialists, lora_a, lora_b, scales, acts, general


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, default=5, help="ABBA blocks per workload")
    parser.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads")
    parser.add_argument("--seed", type=int, default=18208)
    parser.add_argument("--baseline-lora", type=Path, help="pre-change calibflow_lora.py instead of timing dense CalibFlow")
    args = parser.parse_args(argv)
    if args.blocks < 1:
        parser.error("--blocks must be positive")

    previous = None
    if args.baseline_lora:
        name = f"{__package__}._baseline" if __package__ else "_baseline"
        previous = runpy.run_path(str(args.baseline_lora), run_name=name)["calibflow_merge_lora"]

    torch.set_num_threads(args.threads)
    workloads = [
        ("512x1024 K=16 r=4 n=0 (weight proxies only)", 512, 1024, 16, 4, 0),
        ("48x768 K=4 r=8 n=24 (wide)", 48, 768, 4, 8, 24),
        ("64x1024 K=4 r=8 n=24 (wide)", 64, 1024, 4, 8, 24),
        ("512x512 K=4 r=16 n=24 (LLM)", 512, 512, 4, 16, 24),
        ("1024x1024 K=4 r=16 n=24 (LLM)", 1024, 1024, 4, 16, 24),
        ("1024x2048 K=8 r=16 n=24 (LLM)", 1024, 2048, 8, 16, 24),
    ]
    print(f"Python {platform.python_version()}, PyTorch {torch.__version__}, {args.threads} CPU thread, {args.blocks} ABBA blocks")
    baseline_label = "Prior LoRA" if previous else "Dense"
    print(f"| Workload | {baseline_label} CPU ms | LoRA CPU ms | Speedup | Wall speedup | Dense max FP32 diff | Dense FP64 err |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")

    for name, out_d, width, k, rank, act_rows in workloads:
        base, specialists, lora_a, lora_b, scales, acts, general = _case(out_d, width, k, rank, act_rows, args.seed)

        # Exact FP64 parity check on smaller shapes (and FP32 parity on all shapes).
        dense_32 = calibflow_merge(base, specialists, acts, general=general) - base
        ma_32, mb_32 = calibflow_merge_lora(lora_a, lora_b, acts, scales=scales, general=general)
        diff_32 = (mb_32 @ ma_32 - dense_32).abs().max().item()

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
            err_64 = (mb_64 @ ma_64 - dense_64).abs().max().item()
            err_64_str = f"{err_64:.2e}"
        else:
            err_64_str = "n/a"

        def after():
            return calibflow_merge_lora(lora_a, lora_b, acts, scales=scales, general=general)

        def before():
            if previous is not None:
                return previous(lora_a, lora_b, acts, scales=scales, general=general)
            return calibflow_merge(base, specialists, acts, general=general)

        prior = before()
        after()
        if previous is not None:
            prior_a, prior_b = prior
            torch.testing.assert_close(prior_b @ prior_a, mb_32 @ ma_32, rtol=5e-5, atol=2e-8)
        arms = before, after

        cpu_a, cpu_b, wall_a, wall_b = [], [], [], []
        for _ in range(args.blocks):
            for arm in (0, 1, 1, 0):
                c0, w0 = time.process_time(), time.perf_counter()
                arms[arm]()
                dc = (time.process_time() - c0) * 1e3
                dw = (time.perf_counter() - w0) * 1e3
                if arm == 0:
                    cpu_a.append(dc)
                    wall_a.append(dw)
                else:
                    cpu_b.append(dc)
                    wall_b.append(dw)

        mc_a, mc_b = statistics.median(cpu_a), statistics.median(cpu_b)
        mw_a, mw_b = statistics.median(wall_a), statistics.median(wall_b)
        print(
            f"| {name} | {mc_a:.2f} | {mc_b:.2f} | {mc_a / mc_b:.2f}x | {mw_a / mw_b:.2f}x | {diff_32:.2e} | {err_64_str} |",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
