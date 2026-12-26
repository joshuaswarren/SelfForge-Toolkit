#!/usr/bin/env python3
"""Matched ABBA of the WB #304 Fisher-ranked checkpoint transplant."""

import argparse
import importlib.util
import json
import platform
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

import catalyst_merge

NAME = "model.layers.0.mlp.experts.gate_up_proj.weight"


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("catalyst_merge_before", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def abba(before, after, rounds):
    calls, samples = (before, after), [[], []]
    for _ in range(rounds):
        for i in (0, 1, 1, 0):
            start = perf_counter_ns()
            calls[i]()
            samples[i].append((perf_counter_ns() - start) / 1e6)
    a, b = map(statistics.median, samples)
    return {"before_ms": a, "after_ms": b, "speedup": a / b,
            "before_samples_ms": samples[0], "after_samples_ms": samples[1]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True, help="Base SHA's catalyst_merge.py")
    ap.add_argument("--experts", type=int, default=4)
    ap.add_argument("--rows", type=int, default=1024)
    ap.add_argument("--cols", type=int, default=1024)
    ap.add_argument("--rho", type=float, default=0.2)
    ap.add_argument("--mode", choices=("retained", "new"), default="retained")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=7)
    args = ap.parse_args()
    if min(args.experts, args.rows, args.cols, args.threads, args.rounds) <= 0 or not 0 < args.rho <= 1:
        ap.error("dimensions, thread count and rounds must be positive, and rho in (0, 1]")

    torch.set_num_threads(args.threads)
    rng = torch.Generator().manual_seed(3151)
    shape = (args.experts, args.rows, args.cols)
    base_weights = torch.randn(shape, generator=rng, dtype=torch.bfloat16)
    before = (base_weights.float() + 0.05).to(torch.bfloat16)
    after = (before.float() + 0.08 * torch.randn(shape, generator=rng)).to(torch.bfloat16)
    # Repeated positive values exercise cutoff ties; zeros model unmeasured
    # coordinates and an entire expert whose retained data never routes to it.
    fisher = torch.randint(0, 256, shape, generator=rng).float()
    if args.experts > 1:
        fisher[-1].zero_()
    inputs = tuple({NAME: value} for value in (base_weights, before, after, fisher))
    base = load_baseline(args.baseline)

    def transplant(module):
        report = {}
        results = dict(module.merge(*inputs, rho=args.rho, fisher_on=args.mode, report=report))
        return results[NAME], report

    a, report_a = transplant(base)
    b, report_b = transplant(catalyst_merge)
    assert a.keys() == b.keys() and report_a == report_b, "merge receipt differs from base"
    for lam in a:
        assert torch.equal(a[lam].contiguous().view(torch.uint8), b[lam].contiguous().view(torch.uint8)), lam
    for mode in ("retained", "new"):
        assert torch.equal(base.fisher_mask(fisher, args.rho, mode), catalyst_merge.fisher_mask(fisher, args.rho, mode))
    del a, b

    print(json.dumps({
        "scope": "CPU Fisher selection and four-lambda transplant on loaded tensors; no checkpoint I/O",
        "platform": platform.platform(), "torch": torch.__version__, "numpy": np.__version__,
        "threads": args.threads, "shape": shape, "weight_dtype": str(base_weights.dtype),
        "rho": args.rho, "fisher_on": args.mode, "order": "ABBA", "rounds": args.rounds,
        "mask_receipt_and_weights_exact": True, "report": report_b,
        "transplant": abba(lambda: transplant(base), lambda: transplant(catalyst_merge), args.rounds),
    }, indent=2))


if __name__ == "__main__":
    main()
