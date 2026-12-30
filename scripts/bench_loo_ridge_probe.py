#!/usr/bin/env python3
"""Matched ABBA benchmark for centered dual/spectral exact LOO ridge probe."""

import argparse
import importlib.util
import json
import os
import platform
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loo_ridge_probe as loo_new


def load_baseline(path: Path):
    spec = importlib.util.spec_from_file_location("loo_ridge_probe_before", path)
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


def _make_data(n: int, d: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, d))
    w = rng.standard_normal(d) / np.sqrt(d)
    y = x @ w + rng.standard_normal(n) * 0.25 + 3.5
    return x, y


def _check_parity(res_b: list[dict], res_n: list[dict], tol: float = 1e-8) -> dict:
    assert len(res_b) == len(res_n)
    max_pred = max(float(np.max(np.abs(a["loo_pred"] - b["loo_pred"])))
                   for a, b in zip(res_b, res_n))
    max_resid = max(float(np.max(np.abs(a["loo_resid"] - b["loo_resid"])))
                    for a, b in zip(res_b, res_n))
    max_mse = max(abs(a["loo_mse"] - b["loo_mse"]) for a, b in zip(res_b, res_n))
    max_r2 = max(abs(a["loo_r2"] - b["loo_r2"]) for a, b in zip(res_b, res_n))
    max_h = max(abs(a["hat_diag_max"] - b["hat_diag_max"]) for a, b in zip(res_b, res_n))
    assert max_pred < tol, f"loo_pred parity failed: {max_pred}"
    assert max_resid < tol, f"loo_resid parity failed: {max_resid}"
    assert max_mse < tol, f"loo_mse parity failed: {max_mse}"
    assert max_r2 < tol, f"loo_r2 parity failed: {max_r2}"
    assert max_h < tol, f"hat_diag_max parity failed: {max_h}"
    return {
        "loo_pred_max_abs_diff": max_pred,
        "loo_resid_max_abs_diff": max_resid,
        "loo_mse_max_abs_diff": max_mse,
        "loo_r2_max_abs_diff": max_r2,
        "hat_diag_max_abs_diff": max_h,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True,
                    help="Base SHA scripts/loo_ridge_probe.py")
    ap.add_argument("--wide-n", type=int, default=256)
    ap.add_argument("--wide-d", type=int, default=1536)
    ap.add_argument("--tall-n", type=int, default=2048)
    ap.add_argument("--tall-d", type=int, default=256)
    ap.add_argument("--lams", default="0.01,0.1,1.0,10.0,100.0,1000.0,10000.0")
    ap.add_argument("--rounds", type=int, default=5)
    args = ap.parse_args()

    lams = [float(t) for t in args.lams.split(",") if t.strip()]
    loo_base = load_baseline(args.baseline)

    x_wide, y_wide = _make_data(args.wide_n, args.wide_d, seed=20261226)
    x_tall, y_tall = _make_data(args.tall_n, args.tall_d, seed=20261227)

    wide_grid_parity = _check_parity(
        [loo_base.loo_stats(x_wide, y_wide, lam) for lam in lams],
        loo_new.loo_stats_grid(x_wide, y_wide, lams),
    )
    wide_single_parity = _check_parity(
        [loo_base.loo_stats(x_wide, y_wide, 1.0)],
        [loo_new.loo_stats(x_wide, y_wide, 1.0)],
    )
    tall_grid_parity = _check_parity(
        [loo_base.loo_stats(x_tall, y_tall, lam) for lam in lams],
        loo_new.loo_stats_grid(x_tall, y_tall, lams),
    )
    tall_single_parity = _check_parity(
        [loo_base.loo_stats(x_tall, y_tall, 1.0)],
        [loo_new.loo_stats(x_tall, y_tall, 1.0)],
    )

    results = {
        "scope": "Exact leave-one-out ridge probe (wide dual + spectral lambda grid, pure NumPy)",
        "platform": platform.platform(),
        "numpy": np.__version__,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "lams": lams,
        "order": "ABBA",
        "rounds": args.rounds,
        "cases": {
            "wide_llm_probe_grid": {
                "shape": [args.wide_n, args.wide_d],
                "n_lams": len(lams),
                "parity": wide_grid_parity,
                "timing": abba(
                    lambda: [loo_base.loo_stats(x_wide, y_wide, lam) for lam in lams],
                    lambda: loo_new.loo_stats_grid(x_wide, y_wide, lams),
                    args.rounds,
                ),
            },
            "wide_llm_probe_single": {
                "shape": [args.wide_n, args.wide_d],
                "lam": 1.0,
                "parity": wide_single_parity,
                "timing": abba(
                    lambda: loo_base.loo_stats(x_wide, y_wide, 1.0),
                    lambda: loo_new.loo_stats(x_wide, y_wide, 1.0),
                    args.rounds,
                ),
            },
            "tall_probe_grid": {
                "shape": [args.tall_n, args.tall_d],
                "n_lams": len(lams),
                "parity": tall_grid_parity,
                "timing": abba(
                    lambda: [loo_base.loo_stats(x_tall, y_tall, lam) for lam in lams],
                    lambda: loo_new.loo_stats_grid(x_tall, y_tall, lams),
                    args.rounds,
                ),
            },
            "tall_probe_single": {
                "shape": [args.tall_n, args.tall_d],
                "lam": 1.0,
                "parity": tall_single_parity,
                "timing": abba(
                    lambda: loo_base.loo_stats(x_tall, y_tall, 1.0),
                    lambda: loo_new.loo_stats(x_tall, y_tall, 1.0),
                    args.rounds,
                ),
            },
        },
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
