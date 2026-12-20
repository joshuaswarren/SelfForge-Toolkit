#!/usr/bin/env python3
"""loo_ridge_probe.py -- #14865 exact leave-one-out ridge probe.

Fits a ridge probe w = (X^T X + lam I)^-1 X^T y (X,y centered, so the
intercept is absorbed) and reports *exact* leave-one-out generalization
without n refits. With the hat matrix H = X (X^T X + lam I)^-1 X^T, the
LOO residual of sample i is r_i / (1 - h_ii) and its LOO prediction is
y_i - r_i/(1 - h_ii) — the same numbers brute-force refits produce, to
float precision.

The probe answer: LOO MSE / R^2 over a lambda grid, the winning lambda,
and optionally the per-sample LOO residuals (which samples a linear probe
cannot decode). numpy only.

Usage:
    python3 scripts/loo_ridge_probe.py --npz acts.npz --lams 0.1,1,10
    python3 scripts/loo_ridge_probe.py --jsonl rows.jsonl \
        --x-key acts --y-key label --lams 0.01,0.1,1 --residuals-out r.npy

Inputs: --npz with arrays X [n,d], y [n]; or --jsonl rows each holding a
feature vector under --x-key and a scalar under --y-key.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

PROBE_SCHEMA = "loo-ridge-probe-report/1"


def load_xy(args) -> tuple[np.ndarray, np.ndarray, str]:
    if args.npz is not None:
        data = np.load(args.npz)
        x, y = data[args.x_key], data[args.y_key]
        src = str(args.npz)
    else:
        xs, ys = [], []
        for ln in args.jsonl.read_text().splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            xs.append(row[args.x_key])
            ys.append(row[args.y_key])
        x, y = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
        src = str(args.jsonl)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    if x.ndim != 2 or y.ndim != 1 or x.shape[0] != y.shape[0]:
        raise SystemExit(
            f"bad shapes: X {x.shape}, y {y.shape} (need [n,d] and [n])")
    return x, y, src


def loo_stats(x: np.ndarray, y: np.ndarray, lam: float) -> dict:
    """Exact LOO for ridge at `lam`. Returns predictions, residuals, and
    aggregate metrics.

    The model has an unpenalized intercept, so the hat matrix is built on
    the full design Z = [1, X] with penalty diag(0, lam, ..., lam): a
    dropped row also drops its share of the mean, and only the augmented
    hat diagonal accounts for that."""
    if lam <= 0:
        raise ValueError("ridge lambda must be > 0 (h_ii < 1 not "
                         "guaranteed otherwise)")
    n = x.shape[0]
    z = np.column_stack([np.ones(n), x])
    gram = z.T @ z
    pen = np.full(z.shape[1], lam)
    pen[0] = 0.0  # never penalize the intercept
    gram[np.diag_indices_from(gram)] += pen
    # h_ii = z_i^T A^-1 z_i via solving A W = Z^T once: O(d^3 + nd^2)
    w_inv = np.linalg.solve(gram, z.T)
    h = np.einsum("ij,ji->i", z, w_inv)
    w = w_inv @ y
    resid = y - z @ w
    loo_resid = resid / (1.0 - h)
    loo_pred = y - loo_resid
    loo_mse = float(np.mean(loo_resid ** 2))
    tss = float(np.sum((y - y.mean()) ** 2))
    return {
        "lam": lam,
        "loo_mse": loo_mse,
        "loo_r2": 1.0 - np.sum(loo_resid ** 2) / tss if tss else float("nan"),
        "loo_pred": loo_pred,
        "loo_resid": loo_resid,
        "hat_diag_max": float(h.max()),
        "n": n,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--npz", type=Path, help="npz holding X and y arrays")
    src.add_argument("--jsonl", type=Path,
                     help="jsonl rows with feature vector + scalar label")
    ap.add_argument("--x-key", default="X",
                    help="array/row key for features (default: X)")
    ap.add_argument("--y-key", default="y",
                    help="array/row key for targets (default: y)")
    ap.add_argument("--lams", default="0.1,1.0,10.0")
    ap.add_argument("--out", type=Path, help="write report JSON here")
    ap.add_argument("--residuals-out", type=Path,
                    help="save per-sample LOO residuals of the best lam")
    args = ap.parse_args()

    x, y, src = load_xy(args)
    lams = [float(t) for t in args.lams.split(",") if t.strip()]
    if not lams:
        raise SystemExit("empty --lams")

    results = [loo_stats(x, y, lam) for lam in lams]
    best = min(results, key=lambda r: r["loo_mse"])

    report = {
        "schema": PROBE_SCHEMA,
        "input": src,
        "input_sha256": hashlib.sha256(
            Path(src).read_bytes()).hexdigest(),
        "n": x.shape[0],
        "d": x.shape[1],
        "best_lam": best["lam"],
        "best_loo_mse": best["loo_mse"],
        "best_loo_r2": best["loo_r2"],
        "grid": [{"lam": r["lam"], "loo_mse": r["loo_mse"],
                  "loo_r2": r["loo_r2"], "hat_diag_max": r["hat_diag_max"]}
                 for r in results],
    }
    if args.residuals_out is not None:
        np.save(args.residuals_out, best["loo_resid"])
        report["residuals_out"] = str(args.residuals_out)
    text = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
