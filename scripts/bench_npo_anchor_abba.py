#!/usr/bin/env python3
"""ABBA benchmark of LoRA-NPO anchor swaps, excluding forward and optimizer."""

import argparse
import json
import platform
from pathlib import Path

import torch
from torch import nn

import npo_rlvr
from bench_npo_active_rows import abba, load_baseline, same_bits


def run_case(baseline, dtype, rounds):
    rng = torch.Generator().manual_seed(3613)
    model = nn.ModuleList([nn.ParameterDict({
        f"lora_{side}_{p}": nn.Parameter(torch.randn(shape, generator=rng, dtype=dtype))
        for p in "qkvo" for side, shape in (("a", (32, 4096)), ("b", (4096, 32)))
    }) for _ in range(10)])
    before, after = (module.LoRANesterovAnchor(model) for module in (baseline, npo_rlvr))
    params = dict(model.named_parameters())
    policy_ptrs = {name: p.data_ptr() for name, p in params.items()}
    with before.apply_anchor(model):
        expected = {name: p.detach() for name, p in params.items()}
    with after.apply_anchor(model):
        for name, p in params.items():
            assert same_bits(expected[name], p), name
            assert p.data_ptr() not in (policy_ptrs[name], after.anchor[name].data_ptr()), name
    assert all(p.data_ptr() == policy_ptrs[name] for name, p in params.items())
    del expected

    def swap(anchor):
        with anchor.apply_anchor(model):
            pass

    return {"policy_dtype": str(dtype), "state_dtype": "torch.float32", "tensors": len(params),
            "rank": 32, "hidden": 4096, "bit_exact": True,
            **abba(lambda: swap(before), lambda: swap(after), lambda: None, rounds)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Base SHA's npo_rlvr.py")
    parser.add_argument("--rounds", type=int, default=9)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    torch.set_num_threads(1)
    baseline = load_baseline(args.baseline)
    print(json.dumps({"torch": torch.__version__, "platform": platform.platform(), "threads": 1,
                      "order": "ABBA", "rounds": args.rounds,
                      "cases": [run_case(baseline, dtype, args.rounds)
                                for dtype in (torch.bfloat16, torch.float32)]}, indent=2))


if __name__ == "__main__":
    main()
