#!/usr/bin/env python3
"""Matched ABBA CPU benchmark for selfforge.tensor_xray_diff spectral primitives.

Compares:
1. Thin-QR LoRA SVD (``exact_factored_svd_metrics``) vs dense ``svd(scale * B @ A)``.
2. Smaller-dimension Gram SVD (``svd_spectrum_summary``) vs full ``np.linalg.svd``.

For one-thread timings, set ``OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
MKL_NUM_THREADS=1`` before invocation.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfforge import tensor_xray_diff as txd


def _abba(fn_a, fn_b, rounds: int) -> tuple[float, float, float]:
    fn_a()
    fn_b()
    ta, tb, ratios = [], [], []
    for _ in range(rounds):
        q = []
        for fn, bucket in ((fn_a, ta), (fn_b, tb), (fn_b, tb), (fn_a, ta)):
            t0 = time.perf_counter()
            fn()
            dt = time.perf_counter() - t0
            bucket.append(dt)
            q.append(dt)
        ratios.append((q[0] + q[3]) / (q[1] + q[2]))
    return statistics.median(ta) * 1000.0, statistics.median(tb) * 1000.0, statistics.median(ratios)


def bench_lora_svd(rounds: int) -> list[tuple[str, float, float, float, float]]:
    rng = np.random.default_rng(7)
    rows = []
    for out_d, in_d, r in ((512, 512, 16), (1024, 1024, 16), (1024, 2048, 16)):
        B = rng.normal(0.0, 0.02, size=(out_d, r))
        A = rng.normal(0.0, 0.02, size=(r, in_d))
        scale = 2.0

        ref = np.linalg.svd(scale * (B @ A), compute_uv=False)
        got = txd.exact_factored_svd_metrics(B, A, scale=scale)
        max_diff = float(np.max(np.abs(np.array(got["top_singular_values"]) - ref[:8])))
        assert max_diff < 1e-5, f"LoRA SVD parity failed: {max_diff}"

        dense_ms, qr_ms, speedup = _abba(
            lambda: np.linalg.svd(scale * (B @ A), compute_uv=False),
            lambda: txd.exact_factored_svd_metrics(B, A, scale=scale),
            rounds,
        )
        rows.append((f"{out_d}x{in_d} r={r}", dense_ms, qr_ms, speedup, max_diff))
    return rows


def bench_gram_svd(rounds: int) -> list[tuple[str, float, float, float, float]]:
    rng = np.random.default_rng(13)
    rows = []
    for m, n in ((256, 1024), (256, 2048), (512, 2048)):
        dw = rng.normal(0.0, 0.01, size=(m, n))
        ref_s = np.linalg.svd(dw, compute_uv=False)
        got = txd.svd_spectrum_summary(dw, n_top=8, return_left_k=0)
        max_diff = float(np.max(np.abs(np.array(got["top_svals"]) - ref_s[:8])))
        assert max_diff < 1e-5, f"Gram SVD parity failed: {max_diff}"

        full_ms, gram_ms, speedup = _abba(
            lambda: np.linalg.svd(dw, compute_uv=False),
            lambda: txd.svd_spectrum_summary(dw, n_top=8, return_left_k=0),
            rounds,
        )
        rows.append((f"{m}x{n}", full_ms, gram_ms, speedup, max_diff))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rounds", type=int, default=5)
    args = ap.parse_args(argv)

    print(f"NumPy {np.__version__}; {args.rounds} matched ABBA quartets per workload.\n")
    print("### Thin-QR PEFT LoRA SVD vs Dense `svd(scale * B @ A)`\n")
    print("| Shape | Dense SVD ms | Thin-QR ms | Paired speedup | Max top-8 diff |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for label, a, b, sp, err in bench_lora_svd(args.rounds):
        print(f"| {label} | {a:.2f} | {b:.2f} | {sp:.1f}x | {err:.2e} |", flush=True)

    print("\n### Smaller-Dimension Gram SVD vs Full `np.linalg.svd`\n", flush=True)
    print("| Shape | Full SVD ms | Gram eigh ms | Paired speedup | Max top-8 diff |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for label, a, b, sp, err in bench_gram_svd(args.rounds):
        print(f"| {label} | {a:.2f} | {b:.2f} | {sp:.1f}x | {err:.2e} |", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
