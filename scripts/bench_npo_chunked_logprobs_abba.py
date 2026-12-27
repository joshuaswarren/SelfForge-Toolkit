#!/usr/bin/env python3
"""Matched CPU ABBA benchmark for bit-exact chunked gathered log-softmax in LoRA-NPO."""
from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import struct
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import npo_rlvr  # noqa: E402
from bench_npo_active_rows import load_baseline, same_bits, saved_vocab_bytes  # noqa: E402


def _abba(before, after, rounds: int) -> dict[str, float]:
    calls = (before, after)
    wall = ([], [])
    cpu = ([], [])
    for call in calls:
        call()
    for _ in range(rounds):
        for arm in (0, 1, 1, 0):
            c0, w0 = process_time_ns(), perf_counter_ns()
            calls[arm]()
            dc = (process_time_ns() - c0) / 1e6
            dw = (perf_counter_ns() - w0) / 1e6
            cpu[arm].append(dc)
            wall[arm].append(dw)
    bw, aw = statistics.median(wall[0]), statistics.median(wall[1])
    bc, ac = statistics.median(cpu[0]), statistics.median(cpu[1])
    return {
        "before_wall_ms": bw,
        "after_wall_ms": aw,
        "wall_speedup": bw / aw,
        "before_cpu_ms": bc,
        "after_cpu_ms": ac,
        "cpu_speedup": bc / ac,
    }


def _run_logits_case(
    baseline,
    name: str,
    batch: int,
    seq: int,
    active: int,
    vocab: int,
    head: int,
    rounds: int,
    seed: int,
) -> dict[str, object]:
    rng = torch.Generator().manual_seed(seed)
    shape = (batch, seq)
    policy = torch.randn((*shape, vocab), generator=rng, dtype=torch.bfloat16).requires_grad_(True)
    anchor = torch.randn((*shape, vocab), generator=rng, dtype=torch.bfloat16)
    labels = torch.randint(0, vocab, shape, generator=rng)
    ids = torch.randint(0, vocab, (*shape, head), generator=rng)
    ids[..., 0] = labels
    sampler = torch.full((*shape, head), math.log(0.9 / head), dtype=torch.float32)
    adv = torch.randn(shape, generator=rng, dtype=torch.float32)
    mask = torch.zeros(shape, dtype=torch.bool)
    mask[:, -active:] = True

    def objective(mod):
        return mod.npo_loss_from_logits(
            policy, anchor, labels, ids, sampler, adv, mask, compute_dtype=torch.float64,
        )

    def step(mod):
        loss, metrics = objective(mod)
        grad, = torch.autograd.grad(loss, policy)
        return loss.detach(), grad, metrics

    la, ga, ma = step(baseline)
    lb, gb, mb = step(npo_rlvr)
    assert same_bits(la, lb) and same_bits(ga, gb), f"{name}: loss or gradient mismatch"
    assert ma.keys() == mb.keys() and all(
        struct.pack("<d", ma[k]) == struct.pack("<d", mb[k]) for k in ma
    ), f"{name}: metrics mismatch"
    del ga, gb

    saved_before = saved_vocab_bytes(lambda: objective(baseline)[0], vocab)
    saved_after = saved_vocab_bytes(lambda: objective(npo_rlvr)[0], vocab)
    timing = _abba(lambda: step(baseline), lambda: step(npo_rlvr), rounds)
    return {
        "name": name,
        "shape": [batch, seq, vocab],
        "active_per_seq": active,
        "head": head,
        "bit_exact": True,
        "saved_fp64_vocab_bytes": {"before": saved_before, "after": saved_after},
        **timing,
    }


def _run_token_loss_case(
    baseline,
    name: str,
    batch: int,
    seq: int,
    active: int,
    head: int,
    rounds: int,
    seed: int,
) -> dict[str, object]:
    rng = torch.Generator().manual_seed(seed)
    shape = (batch, seq)
    sp = (-torch.rand(shape, generator=rng, dtype=torch.float64) - 0.5).requires_grad_(True)
    sq = -torch.rand(shape, generator=rng, dtype=torch.float64) - 0.5
    tp = (-torch.rand((*shape, head), generator=rng, dtype=torch.float64) - 2.0).requires_grad_(True)
    tq = -torch.rand((*shape, head), generator=rng, dtype=torch.float64) - 2.0
    sampler = torch.full((*shape, head), math.log(0.9 / head), dtype=torch.float32)
    adv = torch.randn(shape, generator=rng, dtype=torch.float32)
    mask = torch.zeros(shape, dtype=torch.bool)
    mask[:, -active:] = True

    def step(mod):
        loss, metrics = mod.npo_token_loss(sp, sq, tp, tq, sampler, adv, mask, compute_dtype=torch.float64)
        gsp, gtp = torch.autograd.grad(loss, (sp, tp))
        return loss.detach(), gsp, gtp, metrics

    la, gspa, gtpa, ma = step(baseline)
    lb, gspb, gtpb, mb = step(npo_rlvr)
    assert same_bits(la, lb) and same_bits(gspa, gspb) and same_bits(gtpa, gtpb)
    assert ma.keys() == mb.keys() and all(
        struct.pack("<d", ma[k]) == struct.pack("<d", mb[k]) for k in ma
    )
    timing = _abba(lambda: step(baseline), lambda: step(npo_rlvr), rounds)
    return {
        "name": name,
        "shape": [batch, seq, head],
        "active_per_seq": active,
        "bit_exact": True,
        **timing,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True, help="Base SHA's npo_rlvr.py")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--seed", type=int, default=4591)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if args.threads < 1 or args.rounds < 1:
        ap.error("--threads and --rounds must be positive")

    torch.set_num_threads(args.threads)
    baseline = load_baseline(args.baseline)

    cases = [
        _run_logits_case(baseline, "Padded 2x512 act=48 V=32768 (CI)", 2, 512, 48, 32768, 128, args.rounds, args.seed),
        _run_logits_case(baseline, "Packed all-active 2x128 V=32768", 2, 128, 128, 32768, 128, args.rounds, args.seed + 1),
        _run_logits_case(baseline, "Qwen3/4 V=151936 1x256 act=64", 1, 256, 64, 151936, 128, args.rounds, args.seed + 2),
        _run_token_loss_case(baseline, "Direct npo_token_loss 4x512 act=48 K=128", 4, 512, 48, 128, args.rounds, args.seed + 3),
    ]
    payload = {
        "platform": platform.platform(),
        "torch": torch.__version__,
        "threads": args.threads,
        "order": "ABBA",
        "rounds": args.rounds,
        "cases": cases,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"PyTorch {torch.__version__}, {args.threads} CPU threads, {args.rounds} ABBA rounds")
        print("| Workload | Before wall ms | After wall ms | Wall speedup | CPU speedup | Saved FP64 vocab |")
        print("| --- | ---: | ---: | ---: | ---: | ---: |")
        for c in cases:
            saved = c.get("saved_fp64_vocab_bytes")
            saved_str = (
                f"{saved['before'] / (1 << 20):.1f} MiB -> {saved['after']} B"
                if isinstance(saved, dict)
                else "n/a"
            )
            print(
                f"| {c['name']} | {c['before_wall_ms']:.2f} | {c['after_wall_ms']:.2f} | "
                f"{c['wall_speedup']:.2f}x | {c['cpu_speedup']:.2f}x | {saved_str} |"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
