"""LT2 benchmark harness: forward+backward latency vs loop count.

Parameters stay constant across loop counts (weight tying); only compute scales.
Usage: python scripts/lt2_bench.py [--device cpu] [--loops 1,2,4,8,16] [--iters 20]
"""
import argparse
import statistics
import time

import torch

from lt2 import LoopedTransformerHybrid


FIXED_PARAM_BUDGET = 1_434_344  # stem + one tied block + head; loops add compute only


def bench_loop_count(n_loops, device, iters, warmup,
                     batch=8, seq_len=128, vocab=1000, d_model=256, n_heads=4):
    torch.manual_seed(0)
    model = LoopedTransformerHybrid(vocab, d_model, n_heads, n_loops).to(device)
    tokens = torch.randint(0, vocab, (batch, seq_len), device=device)
    params = sum(p.numel() for p in model.parameters())
    if params != FIXED_PARAM_BUDGET:
        raise SystemExit(f"param budget drift: expected {FIXED_PARAM_BUDGET:,}, got {params:,}")
    times = []
    for i in range(warmup + iters):
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits = model(tokens)
        logits.float().pow(2).mean().backward()
        model.zero_grad(set_to_none=True)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1000)
    return params, statistics.median(times)


def main():
    ap = argparse.ArgumentParser(description="LT2 latency vs loop count")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--loops", default="1,2,4,8,16")
    ap.add_argument("--n-heads", type=int, default=4,
                    help="head split (4 or 8 keep the 1.43M param budget at d_model=256)")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    args = ap.parse_args()

    n_heads = args.n_heads
    print(
        f"fixed params={FIXED_PARAM_BUDGET:,} "
        f"(d_model=256, n_heads={n_heads}, vocab=1000, tied core)"
    )
    print(f"{'loops':>5} {'params':>12} {'fwd+bwd ms':>12} {'ms/loop':>10} {'vs x1':>8}")
    baseline_ms = None
    for n_loops in (int(s) for s in args.loops.split(",")):
        params, ms = bench_loop_count(
            n_loops, args.device, args.iters, args.warmup, n_heads=n_heads
        )
        if baseline_ms is None:
            baseline_ms = ms
        per_loop = ms / n_loops
        vs1 = ms / baseline_ms if baseline_ms else 1.0
        print(f"{n_loops:>5} {params:>12,} {ms:>12.1f} {per_loop:>10.2f} {vs1:>8.2f}x")


if __name__ == "__main__":
    main()
