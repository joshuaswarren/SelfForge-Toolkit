#!/usr/bin/env python3
"""Matched ABBA for native FP8 weight encoding; compares public codec outputs byte for byte."""
from __future__ import annotations

import argparse
import importlib.util
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import quant_bilateral_codecs as qc

ROOT = Path(__file__).resolve().parents[1]


def load_baseline(ref, directory):
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"], cwd=ROOT, text=True, timeout=10,
    ).strip()
    path = directory / "fp8_baseline.py"
    path.write_bytes(subprocess.check_output(
        ["git", "show", f"{commit}:scripts/quant_bilateral_codecs.py"], cwd=ROOT, timeout=10,
    ))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return commit, module


def assert_same(expected, actual):
    if expected.shape != actual.shape or any(
        a.shape != b.shape or a.dtype != b.dtype or a.tobytes() != b.tobytes()
        for a, b in ((expected.codes, actual.codes), (expected.scales, actual.scales))
    ):
        raise AssertionError("FP8 shape, code or scale bytes differ")


def measure(baseline, shape, rounds, negative_control):
    calls = max(1, 131072 // (shape[0] * shape[1]))
    rng = np.random.default_rng(19)
    original_weights = rng.standard_normal(shape, dtype=np.float32)
    weights = original_weights + np.float32(0.07) * rng.standard_normal(shape, dtype=np.float32)
    for name in ("mxfp8_encode", "block_fp8_encode"):
        old, new = getattr(baseline, name), getattr(qc, name)
        original = old(original_weights)
        for mode, payload in (("fresh", None), ("re-encode", original)):
            expected = old(weights, original=payload)
            candidate = new(weights, original=payload)
            assert_same(expected, candidate)
            label = f"{name} {mode} {shape[0]}x{shape[1]}"
            if payload is not None and np.array_equal(expected.codes, payload.codes):
                raise RuntimeError(f"{label}: fixture did not exercise a code change")
            if negative_control:
                corrupt = candidate.codes.copy()
                corrupt.flat[0] ^= 1
                try:
                    assert_same(expected, replace(candidate, codes=corrupt))
                except AssertionError:
                    print(f"{label}: gate_caught: true (unmodified output passed)", flush=True)
                    continue
                raise RuntimeError(f"{label}: gate_caught: false")

            a_samples, b_samples, ratios = [], [], []
            for _ in range(rounds):
                elapsed = []
                for encode in (old, new, new, old):
                    start = time.process_time_ns()
                    results = [encode(weights, original=payload) for _ in range(calls)]
                    elapsed.append((time.process_time_ns() - start) / calls)
                    for result in results:
                        assert_same(expected, result)
                    del results
                a, b, c, d = elapsed
                a_samples.extend((a, d))
                b_samples.extend((b, c))
                ratios.append((a + d) / (b + c))
            print(f"{label}: {statistics.median(a_samples) / 1e6:.4f} -> "
                  f"{statistics.median(b_samples) / 1e6:.4f} ms CPU/call; {statistics.median(ratios):.2f}x "
                  f"matched median ({rounds} ABBA blocks, {calls} calls/sample, "
                  f"{min(ratios):.2f}–{max(ratios):.2f}x); "
                  "exact codes/scales", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, help="trusted git commit/ref with the previous codec")
    parser.add_argument("--shape", type=int, nargs=2, action="append", metavar=("ROWS", "COLS"))
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--negative-control", action="store_true", help="demand that a changed code byte fails parity")
    args = parser.parse_args()
    shapes = args.shape or [(32, 32), (512, 2048)]
    if args.rounds < 1 or any(size < 32 or size % 32 for shape in shapes for size in shape):
        parser.error("rounds must be positive and dimensions must be positive multiples of 32")
    with tempfile.TemporaryDirectory(prefix="fp8-rounding-bench-") as tmp:
        sha, baseline = load_baseline(args.baseline, Path(tmp))
        print(f"baseline {sha}; NumPy {np.__version__}", flush=True)
        for shape in shapes:
            measure(baseline, shape, args.rounds, args.negative_control)


if __name__ == "__main__":
    main()
