#!/usr/bin/env python3
"""ABBA benchmark for CPU zero-SVD rank concatenation on in-memory LoRA factors."""

import argparse
import importlib.util
import json
import platform
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns

import torch

import adapter_soup_lab


def run_case(before, after, ranks, rounds, scoped):
    rng = torch.Generator().manual_seed(3184)
    parents = [{} for _ in ranks]
    for layer in (2, 3, 6, 7):
        for proj, out_dim in (("q", 4096), ("k", 1024), ("v", 1024), ("o", 4096)):
            prefix = f"model.layers.{layer}.self_attn.{proj}_proj"
            for sd, rank in zip(parents, ranks):
                sd[f"{prefix}.lora_A.weight"] = torch.randn(rank, 4096, dtype=torch.bfloat16, generator=rng)
                sd[f"{prefix}.lora_B.weight"] = torch.randn(out_dim, rank, dtype=torch.bfloat16, generator=rng)
    kwargs = {"w_sft": 0.817, "parent_alphas": [2 * ranks[0], *ranks[1:]],
              "extra_rl_sds": parents[2:], "layer_indices": frozenset({3, 7}) if scoped else None}
    expected, actual = (fn(*parents[:2], **kwargs) for fn in (before, after))
    assert expected.keys() == actual.keys()
    for k in expected:
        a, b = expected[k], actual[k]
        assert (a.shape, a.dtype, a.stride()) == (b.shape, b.dtype, b.stride()), k
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), k
    del expected, actual

    samples = [[], []]
    for _ in range(rounds):
        for i in (0, 1, 1, 0):
            start = perf_counter_ns()
            (before, after)[i](*parents[:2], **kwargs)
            samples[i].append((perf_counter_ns() - start) / 1e6)
    a, b = map(statistics.median, samples)
    return {"ranks": ranks, "scope": "full-attention layers 3,7" if scoped else "all 4 layers",
            "before_ms": a, "after_ms": b, "speedup": a / b, "before_samples_ms": samples[0],
            "after_samples_ms": samples[1], "bit_exact": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Base SHA's adapter_soup_lab.py")
    parser.add_argument("--rounds", type=int, default=9)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location("rank_concat_baseline", args.baseline)
    baseline = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = baseline
    spec.loader.exec_module(baseline)
    before, after = baseline.concat_lora_soup, adapter_soup_lab.concat_lora_soup
    print(json.dumps({"torch": torch.__version__, "platform": platform.platform(), "threads": 1,
                      "dtype": "bfloat16", "rounds": args.rounds, "order": "ABBA",
                      "cases": [run_case(before, after, ranks, args.rounds, scoped)
                                for ranks in ((32, 32), (16, 32, 48)) for scoped in (False, True)]}, indent=2))


if __name__ == "__main__":
    main()
