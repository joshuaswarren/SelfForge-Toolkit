#!/usr/bin/env python3
"""Compare exact surgical target matching against a pre-change lora_target_scope.py."""

import argparse
import re
import runpy
import statistics
import timeit
from pathlib import Path
from types import SimpleNamespace

from lora_target_scope import peft_targets


def model_names(experts):
    module = SimpleNamespace(weight=SimpleNamespace(ndim=2))
    config = {"layer_types": ["linear_attention"] * 3 + ["full_attention"]}
    config["layer_types"] *= 10
    modules = []
    expected = set()
    for i, kind in enumerate(config["layer_types"]):
        layer = f"model.language_model.layers.{i}"
        for p in "qkvo":
            name = f"{layer}.self_attn.{p}_proj"
            modules.append((name, module))
            if kind == "full_attention":
                expected.add(name)
        for e in range(experts):
            for p in ("up_proj", "gate_proj", "down_proj"):
                modules.append((f"{layer}.mlp.experts.{e}.{p}", module))
    return SimpleNamespace(config=config, named_modules=lambda: iter(modules)), tuple(n for n, _ in modules), expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--blocks", type=int, default=9)
    args = parser.parse_args()
    if args.blocks < 1:
        parser.error("--blocks must be positive")
    baseline = runpy.run_path(str(args.baseline))["peft_targets"]
    for experts in (1, 256):
        model, names, expected = model_names(experts)
        timers = []
        for resolve in (baseline, peft_targets):
            match = re.compile(resolve(model, "auto", "legacy")).fullmatch
            assert {name for name in names if match(name)} == expected
            timers.append(timeit.Timer(lambda match=match: sum(bool(match(name)) for name in names)))
        samples = [[], []]
        repeats = max(1, 30_000 // len(names))
        for _ in range(args.blocks):
            for arm in (0, 1, 1, 0):
                samples[arm].append(timers[arm].timeit(repeats) * 1000 / repeats)
        before, after = map(statistics.median, samples)
        print(f"{len(names):,} names / {len(expected)} targets: {before:.3f} -> {after:.3f} ms ({before / after:.2f}x)")


if __name__ == "__main__":
    main()
