#!/usr/bin/env python3
"""Matched ABBA benchmark for CRT-lattice vectorized RCO knapsack and Newton retraction."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import platform
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rco as rco_new

GGUF_MENU_BITS = [33, 37, 41, 42, 49, 55]


def load_baseline(path: Path):
    spec = importlib.util.spec_from_file_location("rco_before", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def abba(before, after, rounds: int) -> dict:
    calls, samples = (before, after), [[], []]
    for call in calls:
        call()
    for _ in range(rounds):
        for idx in (0, 1, 1, 0):
            start = perf_counter_ns()
            calls[idx]()
            samples[idx].append((perf_counter_ns() - start) / 1e6)
    b_med, a_med = map(statistics.median, samples)
    return {
        "before_ms": b_med,
        "after_ms": a_med,
        "speedup": b_med / a_med,
        "before_samples_ms": samples[0],
        "after_samples_ms": samples[1],
    }


def _snap_budget(sizes: list[int], bits: list[int], bpw: float) -> int:
    total = sum(sizes)
    g = math.gcd(*sizes)
    return int(round(bpw * 16 * total / g)) * g


def _make_gqa_sizes(n_layers: int) -> list[int]:
    # 7 matrix projections per layer: q, k, v, o, gate, up, down (unit = 1M elems).
    unit = 1 << 20
    pattern = [4, 1, 1, 4, 11, 11, 11]
    return [m * unit for _ in range(n_layers) for m in pattern]


def _make_dory_sizes(n_layers: int = 52) -> list[int]:
    # Same 52-layer looped-model manifest topology as tests/test_loop_quant.py.
    return [256 * rows for _ in range(n_layers) for rows in (16, 16, 128)]


def _make_scores(n: int, k: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(n, k, dtype=torch.float64, generator=gen)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True, help="Base SHA scripts/rco.py")
    ap.add_argument("--rounds", type=int, default=5, help="Matched ABBA rounds (2*rounds samples/arm)")
    ap.add_argument("--threads", type=int, default=2, help="Torch CPU threads")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    rco_base = load_baseline(args.baseline)

    # 1. 52-layer Dory looped LLM plan (156 tensors, 6-type 2/3-bit GGUF menu): init + assignment.
    dory_sizes = _make_dory_sizes(52)
    dory_budget = _snap_budget(dory_sizes, GGUF_MENU_BITS, 3.0)
    dory_scores = _make_scores(len(dory_sizes), len(GGUF_MENU_BITS), seed=20261226)

    def dory_plan(mod):
        opt = mod.RCO(dory_sizes, GGUF_MENU_BITS, dory_budget)
        with torch.no_grad():
            opt.logits.copy_(dory_scores)
        return opt.assignment()

    dory_ref = dory_plan(rco_base)
    dory_got = dory_plan(rco_new)
    assert dory_ref == dory_got, "dory_52l_plan parity failed"
    assert sum(s * b for s, b in zip(dory_sizes, dory_got)) == dory_budget

    # 2. 16-layer GQA LLM plan (112 tensors, 6-type GGUF menu): init + assignment.
    gqa16_sizes = _make_gqa_sizes(16)
    gqa16_budget = _snap_budget(gqa16_sizes, GGUF_MENU_BITS, 2.75)
    gqa16_scores = _make_scores(len(gqa16_sizes), len(GGUF_MENU_BITS), seed=20261227)

    def gqa16_plan(mod):
        opt = mod.RCO(gqa16_sizes, GGUF_MENU_BITS, gqa16_budget)
        with torch.no_grad():
            opt.logits.copy_(gqa16_scores)
        return opt.assignment()

    gqa16_ref = gqa16_plan(rco_base)
    gqa16_got = gqa16_plan(rco_new)
    assert gqa16_ref == gqa16_got, "gqa_16l_plan parity failed"
    assert sum(s * b for s, b in zip(gqa16_sizes, gqa16_got)) == gqa16_budget

    # 3. 16-layer GQA LLM steady-state _indices() solve (called every compress() step).
    opt16_base = rco_base.RCO(gqa16_sizes, GGUF_MENU_BITS, gqa16_budget)
    opt16_new = rco_new.RCO(gqa16_sizes, GGUF_MENU_BITS, gqa16_budget)
    assert opt16_base._indices(gqa16_scores) == opt16_new._indices(gqa16_scores)

    # 4. Uniform-size binary pruning (512 groups, [0, 1], budget=256, 10 compress draws).
    bin_sizes = [1] * 512
    bin_bits = [0, 1]
    bin_budget = 256
    bin_scores = [_make_scores(512, 2, seed=3000 + i) for i in range(10)]
    bin_base = rco_base.RCO(bin_sizes, bin_bits, bin_budget)
    bin_new = rco_new.RCO(bin_sizes, bin_bits, bin_budget)
    for sc in bin_scores:
        assert bin_base._indices(sc) == bin_new._indices(sc)

    def bin_run(opt):
        return [opt._indices(sc) for sc in bin_scores]

    # 5. 16-layer GQA LLM retraction (112 x 6 logits, 100 _retract() calls).
    retract_base = rco_base.RCO(gqa16_sizes, GGUF_MENU_BITS, gqa16_budget)
    retract_new = rco_new.RCO(gqa16_sizes, GGUF_MENU_BITS, gqa16_budget)
    with torch.no_grad():
        retract_base.logits.copy_(gqa16_scores)
        retract_base._retract()
        retract_new.logits.copy_(gqa16_scores)
        retract_new._retract()
    retract_max_diff = float((retract_base.logits.detach() - retract_new.logits.detach()).abs().max())
    assert retract_max_diff < 1e-11, f"_retract parity failed: {retract_max_diff}"

    def retract_100(opt):
        with torch.no_grad():
            for _ in range(100):
                opt.logits.copy_(gqa16_scores)
                opt._retract()

    results = {
        "env": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "torch_threads": torch.get_num_threads(),
            "omp_threads": os.environ.get("OMP_NUM_THREADS"),
            "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            "rounds": args.rounds,
        },
        "dory_52l_plan": {
            "tensors": len(dory_sizes),
            "bits": GGUF_MENU_BITS,
            "exact_assignment_match": True,
            **abba(lambda: dory_plan(rco_base), lambda: dory_plan(rco_new), args.rounds),
        },
        "gqa_16l_plan": {
            "tensors": len(gqa16_sizes),
            "bits": GGUF_MENU_BITS,
            "exact_assignment_match": True,
            **abba(lambda: gqa16_plan(rco_base), lambda: gqa16_plan(rco_new), args.rounds),
        },
        "gqa_16l_indices": {
            "tensors": len(gqa16_sizes),
            "bits": GGUF_MENU_BITS,
            "exact_assignment_match": True,
            **abba(lambda: opt16_base._indices(gqa16_scores), lambda: opt16_new._indices(gqa16_scores), args.rounds),
        },
        "binary_pruning_512_x10": {
            "groups": 512,
            "bits": bin_bits,
            "draws": 10,
            "exact_assignment_match": True,
            **abba(lambda: bin_run(bin_base), lambda: bin_run(bin_new), args.rounds),
        },
        "retract_16l_x100": {
            "tensors": len(gqa16_sizes),
            "bits": GGUF_MENU_BITS,
            "calls": 100,
            "logits_max_abs_diff": retract_max_diff,
            **abba(lambda: retract_100(retract_base), lambda: retract_100(retract_new), args.rounds),
        },
    }
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
