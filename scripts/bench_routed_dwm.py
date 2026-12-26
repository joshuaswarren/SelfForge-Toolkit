#!/usr/bin/env python3
"""Matched ABBA of routed diagonal DWM on seeded expert down projections."""

import argparse
import importlib.util
import json
import statistics
from pathlib import Path
from time import perf_counter_ns

import numpy as np

import dwm_curvature_lib


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("dwm_before", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Base SHA's dwm_curvature_lib.py")
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--cols", type=int, default=1536)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--dtype", choices=("float16", "float32", "float64"), default="float32")
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    rng = np.random.default_rng(199)
    w = rng.standard_normal((args.rows, args.cols), dtype=np.float32).astype(args.dtype, copy=False)
    q = np.linalg.qr(rng.normal(size=(args.rows, args.rank)))[0]
    h = rng.lognormal(size=args.cols)
    calls = (load_baseline(args.baseline).routed_diagonal_curvature_update,
             dwm_curvature_lib.routed_diagonal_curvature_update)
    inputs = (w, q, h, 256)
    options = {"cap_rel_fro": 0.02}
    (a, a_report), (b, b_report) = [call(*inputs, **options) for call in calls]
    assert a.dtype == b.dtype
    max_abs_diff = float(np.max(np.abs(a - b)))
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7)
    assert a_report["capped"] == b_report["capped"]
    for key in a_report.keys() - {"capped"}:
        np.testing.assert_allclose(a_report[key], b_report[key], rtol=1e-10, atol=1e-12)
    del a, b

    samples = ([], [])
    for _ in range(args.rounds):
        for arm in (0, 1, 1, 0):
            start = perf_counter_ns()
            calls[arm](*inputs, **options)
            samples[arm].append((perf_counter_ns() - start) / 1e6)
    before, after = map(statistics.median, samples)
    print(json.dumps({
        "scope": "CPU routed diagonal DWM, in-memory expert weights, no checkpoint I/O",
        "shape": list(w.shape), "rank": args.rank, "dtype": args.dtype, "numpy": np.__version__,
        "order": "ABBA", "rounds": args.rounds, "max_abs_diff": max_abs_diff,
        "before_ms": before, "after_ms": after, "speedup": before / after, "samples_ms": samples,
    }))


if __name__ == "__main__":
    main()
