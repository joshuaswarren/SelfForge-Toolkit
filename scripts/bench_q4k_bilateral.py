#!/usr/bin/env python3
"""Matched ABBA for native packed Q4_K bilateral re-encoding, not a full model run.

Example: OPENBLAS_NUM_THREADS=1 python scripts/bench_q4k_bilateral.py \
    --baseline <trusted-commit> --rows 2048 --cols 512 --rounds 3
"""
from __future__ import annotations

import argparse
import importlib.util
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import quant_bilateral_codecs as qc

ROOT = Path(__file__).resolve().parents[1]


def load_baseline(ref, directory):
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"], cwd=ROOT, text=True, timeout=10,
    ).strip()
    source = subprocess.check_output(
        ["git", "show", f"{commit}:scripts/quant_bilateral_codecs.py"], cwd=ROOT, timeout=10,
    )
    path = directory / "quant_bilateral_baseline.py"
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location("quant_bilateral_baseline", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # needed by dataclass annotation lookup
    spec.loader.exec_module(module)
    return module


def measure(args, baseline):
    rng = np.random.default_rng(args.seed)
    shape = (args.rows, args.cols)
    original = qc.q4_k_encode(rng.standard_normal(shape))
    target = qc.q4_k_decode(original).reshape(shape) + 0.12 * rng.standard_normal(shape)
    u = rng.standard_normal((args.rows, args.rank)) / np.sqrt(args.rows)
    v = rng.standard_normal((args.cols, args.rank)) / np.sqrt(args.cols)

    def run(codec):
        start = time.perf_counter()
        result = codec.q4_k_reencode(target, original, u=u, v=v, penalty=args.penalty)
        return time.perf_counter() - start, result

    _, expected = run(baseline)
    expected_bits = baseline.q4_k_decode(expected).tobytes()
    _, candidate = run(qc)
    if candidate != expected or qc.q4_k_decode(candidate).tobytes() != expected_bits:
        raise RuntimeError("warmup: packed Q4_K or decoded FP64 bits differ")
    nearest = qc.q4_k_reencode(target, original)
    if nearest == expected:
        raise RuntimeError("fixture did not exercise a bilateral coordinate flip")

    old, new, ratios = [], [], []
    for _ in range(args.rounds):
        elapsed = []
        for codec in (baseline, qc, qc, baseline):
            secs, packed = run(codec)
            if packed != expected or qc.q4_k_decode(packed).tobytes() != expected_bits:
                raise RuntimeError("timed sample: packed Q4_K or decoded FP64 bits differ")
            elapsed.append(secs)
        a, b, c, d = elapsed
        old.extend((a, d))
        new.extend((b, c))
        ratios.append((a + d) / (b + c))
    print(f"Q4_K {args.rows}x{args.cols}, rank {args.rank}/{args.rank}, {len(expected)} packed bytes: "
          f"{1000 * statistics.median(old):.2f} -> {1000 * statistics.median(new):.2f} ms; "
          f"{statistics.median(ratios):.2f}x matched median ({args.rounds} ABBA blocks), exact packed/FP64 bits",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, help="trusted git commit/ref containing the scalar codec")
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--cols", type=int, default=512)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--penalty", type=float, default=40)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if min(args.rows, args.cols, args.rank, args.rounds) < 1 or args.cols % 256:
        parser.error("positive dimensions/rank/rounds and a column count divisible by 256 are required")
    with tempfile.TemporaryDirectory(prefix="q4k-bilateral-bench-") as tmp:
        measure(args, load_baseline(args.baseline, Path(tmp)))


if __name__ == "__main__":
    main()
