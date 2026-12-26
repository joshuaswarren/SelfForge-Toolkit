#!/usr/bin/env python3
"""Matched ABBA of estimate() on a safetensors projection with calibration activations."""
from __future__ import annotations

import argparse
import importlib.util
import statistics
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import graft_sensitivity as candidate
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]


def _baseline(ref, directory):
    sha = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"], cwd=ROOT, text=True, timeout=10,
    ).strip()
    path = directory / "graft_sensitivity_baseline.py"
    path.write_bytes(subprocess.check_output(["git", "show", f"{sha}:scripts/graft_sensitivity.py"], cwd=ROOT, timeout=10))
    spec = importlib.util.spec_from_file_location("graft_sensitivity_baseline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def measure(args, baseline, directory):
    rng = torch.Generator().manual_seed(args.seed)
    shape = (args.rows, args.cols)
    name = "blk.0.ffn_down.weight"
    w = torch.randn(shape, generator=rng)
    x = torch.randn((args.tokens, args.cols), generator=rng) if args.tokens else None
    manifest = [{"name": name, "shape": list(shape), "numel": w.numel()}]
    if not candidate.rco.quantizable(name, list(shape), w.numel()):
        raise ValueError("fixture must meet the production estimator's quantizable-size cutoff")
    weights_path = directory / "expert.safetensors"
    save_file({name: w}, str(weights_path))
    acts = {name: x} if x is not None else None

    old_scores = baseline.measure_tensor(w, args.bits, args.group, x)
    new_scores = candidate.measure_tensor(w, args.bits, args.group, x)
    for bits in args.bits:
        if struct.pack("<d", old_scores[bits]) != struct.pack("<d", new_scores[bits]):
            raise RuntimeError(f"unrounded {bits}-bit sensitivity differs: {old_scores[bits]} vs {new_scores[bits]}")

    def run(module):
        start = time.perf_counter()
        result = module.estimate(manifest, module.load_weights(weights_path), args.bits, group=args.group, activations=acts)
        return time.perf_counter() - start, result

    _, expected = run(baseline)
    _, warmup = run(candidate)
    if warmup != expected or name not in expected["measured"]:
        raise RuntimeError("warmup estimator reports differ or are empty")
    old, new, matched = [], [], []
    for _ in range(args.rounds):
        series = []
        for module in (baseline, candidate, candidate, baseline):
            seconds, report = run(module)
            if report != expected:
                raise RuntimeError("timed estimator report differs")
            series.append(seconds)
        a, b, c, d = series
        old.extend((a, d))
        new.extend((b, c))
        matched.append((a + d) / (b + c))
    print(f"{args.rows}x{args.cols} FP32 safetensors; {args.tokens} activation rows; {args.bits} bits; "
          f"{1000 * statistics.median(old):.2f} -> {1000 * statistics.median(new):.2f} ms; "
          f"{statistics.median(matched):.2f}x matched median ({args.rounds} ABBA blocks); "
          "exact reports and unrounded sensitivity bits", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, help="trusted ref containing the original estimator")
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--cols", type=int, default=4096)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--bits", type=int, nargs="+", default=[2, 3, 4, 6, 8])
    parser.add_argument("--group", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=28)
    args = parser.parse_args()
    if min(args.rows, args.cols, args.rounds, args.threads) < 1 or args.tokens < 0:
        parser.error("positive dimensions, rounds and threads and nonnegative activation rows required")
    torch.set_num_threads(args.threads)
    with tempfile.TemporaryDirectory(prefix="graft-sensitivity-bench-") as temp:
        directory = Path(temp)
        measure(args, _baseline(args.baseline, directory), directory)


if __name__ == "__main__":
    main()
