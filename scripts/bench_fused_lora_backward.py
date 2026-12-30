#!/usr/bin/env python3
"""Matched CUDA projection-stack benchmark (not a full-model RLVR result).

Run inside GitHub Actions on an attached SM80+ GPU. Compare factorized eager
LoRA with fused factor accumulation, keeping weights, token contents, optimizer,
checkpoint mode, and microbatch count fixed. FP8 arms both store the same E4M3FN
codes/scales: eager unpacks the full weight; fused unpacks tiles in the GEMM.
Each fitting pair is gradient/forward checked before publishing a ratio. The
largest fitting batch means the largest *tested* point, not a model/device limit.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from fused_lora_backward import GradientWindow, checkpoint_block, dequantize_e4m3, frozen_fp8_linear, fused_lora_add


def pack_fp8(value):
    rows, cols = value.shape
    ro, co = (rows + 127) // 128, (cols + 127) // 128
    blocks = F.pad(value.float(), (0, co * 128 - cols, 0, ro * 128 - rows)).reshape(ro, 128, co, 128)
    scales = blocks.abs().amax(dim=(1, 3)).div(448.0).clamp_min(torch.finfo(torch.float32).tiny)
    codes = (blocks / scales[:, None, :, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return codes.reshape(ro * 128, co * 128)[:rows, :cols].contiguous(), scales.contiguous()


class Projection(nn.Module):
    def __init__(self, i, o, r, *, storage, fused, recompute):
        super().__init__()
        weight = torch.randn(o, i, device="cuda", dtype=torch.bfloat16).mul_(1 / math.sqrt(i))
        if storage == "fp8":
            weight, scales = pack_fp8(weight)
        else:
            scales = None
        self.register_buffer("weight", weight)
        self.register_buffer("scales", scales)
        self.a = nn.Parameter(torch.randn(r, i, device="cuda").mul_(1 / math.sqrt(i)))
        # Nonzero B exercises input gradients, dA and dB from the first step.
        self.b = nn.Parameter(torch.randn(o, r, device="cuda").mul_(0.07 / math.sqrt(r)))
        self.scale, self.fused, self.recompute = 1.0, fused, recompute

    def forward(self, x):
        if self.scales is None:
            base = F.linear(x, self.weight)
        elif self.fused:
            base = frozen_fp8_linear(x, self.weight, self.scales)
        else:
            base = F.linear(x, dequantize_e4m3(self.weight, self.scales))
        if self.fused:
            return fused_lora_add(x, base, self.a, self.b, self.scale, recompute_rank=self.recompute)
        z = F.linear(x, self.a.to(torch.bfloat16))
        return torch.addmm(base.flatten(0, -2), z.flatten(0, -2), self.b.to(torch.bfloat16).T,
                           alpha=self.scale).reshape_as(base)


class Block(nn.Module):
    def __init__(self, h, inner, r, **options):
        super().__init__()
        self.up = Projection(h, inner, r, **options)
        self.down = Projection(inner, h, r, **options)

    def forward(self, x):
        return x + self.down(F.silu(self.up(x)))


def numerical_check(base, candidate, *, ceiling):
    a, b = base.float(), candidate.float()
    denom = a.norm().clamp_min(1e-7)
    error = (a - b).norm() / denom
    if not float(error) <= ceiling:
        raise RuntimeError(f"paired benchmark numerics diverged: normalized L2 {float(error):.6g} > {ceiling}")
    return float(error)


def measure(args, bsz, *, fused, checkpointed):
    torch.manual_seed(args.seed)
    model = nn.ModuleList([Block(args.hidden, args.inner, args.rank, storage=args.storage, fused=fused,
                                 recompute=args.recompute_rank) for _ in range(args.blocks)])
    pair = [(p.a, p.b) for block in model for p in (block.up, block.down)]
    params = [p for factors in pair for p in factors]
    opt = torch.optim.SGD(params, lr=1e-3)
    tokens = torch.randn(args.accum, bsz, args.seq, args.hidden, device="cuda", dtype=torch.bfloat16)
    target = torch.randn(args.accum, bsz, args.seq, args.hidden, device="cuda", dtype=torch.bfloat16)
    accumulator = GradientWindow(pair) if fused else None

    def step(*, capture=False):
        opt.zero_grad(set_to_none=True)
        out = None
        with accumulator if accumulator is not None else nullcontext():
            for micro in range(args.accum):
                y = tokens[micro]
                for block in model:
                    y = checkpoint_block(block, y, enabled=checkpointed)
                if capture and out is None:
                    out = y.detach().flatten()[:4096].float().cpu()
                loss = (y.float() - target[micro].float()).square().mean() / args.accum
                loss.backward()
        evidence = None
        if capture:
            evidence = [out] + [p.grad.detach().cpu() for p in params]
        opt.step()
        return evidence

    # Capture from identical initial weights, separate from timings and peaks.
    parity = step(capture=True)
    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    elapsed = []
    for _ in range(args.steps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        step()
        end.record()
        end.synchronize()
        elapsed.append(start.elapsed_time(end))
    median = statistics.median(elapsed)
    result = {"status": "measured", "step_ms_median": median, "step_ms_samples": elapsed,
              "tokens_per_second": 1000 * bsz * args.seq * args.accum / median,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    return result, parity


def trial(args, batch, *, fused, checkpointed):
    try:
        return measure(args, batch, fused=fused, checkpointed=checkpointed)
    except torch.cuda.OutOfMemoryError:
        return {"status": "cuda-oom"}, None
    finally:
        gc.collect()
        torch.cuda.empty_cache()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", choices=("bf16", "fp8"), default="bf16")
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--inner", type=int, default=11008)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--seq", type=int, default=2048)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=9)
    parser.add_argument("--checkpoint", choices=("both", "on", "off"), default="both")
    parser.add_argument("--recompute-rank", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        parser.exit(2, "benchmark requires a real SM80+ CUDA device, not a CPU timing proxy\n")
    if min(args.accum, args.steps, args.rank, args.blocks, args.seq, args.hidden, args.inner, *args.batches) < 1:
        parser.error("positive dimensions, microbatch sizes, and step counts are required")
    modes = [False, True] if args.checkpoint == "both" else [args.checkpoint == "on"]
    rows = []
    for chk in modes:
        for i, batch in enumerate(sorted(set(args.batches))):
            arms, proof = {}, {}
            # Alternate eager-first and fused-first to reduce systematic warm-machine bias.
            for arm in (("eager", "fused") if i % 2 == 0 else ("fused", "eager")):
                arms[arm], proof[arm] = trial(args, batch, fused=arm == "fused", checkpointed=chk)
            row = dict(batch=batch, checkpoint=chk, **arms)
            if all(values is not None for values in proof.values()):
                row["relative_forward_l2"] = numerical_check(proof["eager"][0], proof["fused"][0], ceiling=0.02)
                row["max_relative_factor_gradient_l2"] = max(
                    numerical_check(x, y, ceiling=0.035)
                    for x, y in zip(proof["eager"][1:], proof["fused"][1:], strict=True)
                )
                row["speedup"] = arms["fused"]["tokens_per_second"] / arms["eager"]["tokens_per_second"]
                row["peak_allocated_saved_bytes"] = (arms["eager"]["peak_allocated_bytes"]
                                                     - arms["fused"]["peak_allocated_bytes"])
            rows.append(row)
    biggest = {str(chk): {arm: max((r["batch"] for r in rows if r["checkpoint"] == chk
                                  and r[arm]["status"] == "measured"), default=None)
                         for arm in ("eager", "fused")} for chk in modes}
    report = {"schema": "fused-lora-cuda-bench/1", "gpu": torch.cuda.get_device_name(),
              "sm": list(torch.cuda.get_device_capability()), "torch": torch.__version__,
              "cuda": torch.version.cuda, "config": {k: v for k, v in vars(args).items() if k != "out"},
              "largest_fitting_tested_batch": biggest, "rows": rows}
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if any("speedup" in row for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
