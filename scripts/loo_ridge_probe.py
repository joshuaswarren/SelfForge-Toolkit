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


def _pack_loo_result(
    y: np.ndarray,
    loo_resid: np.ndarray,
    h: np.ndarray,
    lam: float,
    tss: float,
) -> dict:
    loo_pred = y - loo_resid
    sse = float(np.sum(loo_resid * loo_resid))
    n = y.shape[0]
    return {
        "lam": lam,
        "loo_mse": sse / n,
        "loo_r2": 1.0 - sse / tss if tss else float("nan"),
        "loo_pred": loo_pred,
        "loo_resid": loo_resid,
        "hat_diag_max": float(h.max()),
        "n": n,
    }


def _validate_lam(lam: float) -> float:
    if lam <= 0:
        raise ValueError("ridge lambda must be > 0 (h_ii < 1 not "
                         "guaranteed otherwise)")
    return float(lam)


def loo_stats(x: np.ndarray, y: np.ndarray, lam: float) -> dict:
    """Exact LOO for ridge at `lam`. Returns predictions, residuals, and
    aggregate metrics.

    The model has an unpenalized intercept, so the hat matrix on the augmented
    design Z = [1, X] with penalty diag(0, lam, ..., lam) block-diagonalizes
    identically under centering:
        H = (1/n) 1 1^T + X_c (X_c^T X_c + lam I)^-1 X_c^T.
    When n <= d, the Woodbury dual reduces the solve from O(d^3 + n d^2) to
    O(n^2 d + n^3) on the n x n kernel matrix X_c X_c^T + lam I."""
    lam = _validate_lam(lam)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n, d = x.shape
    x_c = x - x.mean(axis=0)
    y_c = y - y.mean()
    tss = float(np.sum(y_c * y_c))
    inv_n = 1.0 / n

    if n <= d:
        # Dual form: M_mu = X_c X_c^T + lam I_n + (mu/n) 1 1^T lifts the
        # constant eigenvector 1/sqrt(n) from eigenvalue lam to lam + mu while
        # leaving 1^perp exact, avoiding cancellation in 1 - h as lam -> 0.
        m = x_c @ x_c.T
        mu = max(1.0, float(np.trace(m)))
        m += mu * inv_n
        m.flat[::n + 1] += lam
        m_inv = np.linalg.inv(m)
        one_minus_h = lam * np.diag(m_inv) - (lam / (lam + mu)) * inv_n
        h = 1.0 - one_minus_h
        resid = lam * (m_inv @ y_c)
        loo_resid = resid / one_minus_h
    else:
        a = x_c.T @ x_c
        a.flat[::d + 1] += lam
        a_inv = np.linalg.inv(a)
        xa = x_c @ a_inv
        h = inv_n + np.einsum("ij,ij->i", xa, x_c)
        w = a_inv @ (x_c.T @ y_c)
        resid = y_c - x_c @ w
        loo_resid = resid / (1.0 - h)

    return _pack_loo_result(y, loo_resid, h, lam, tss)


def loo_stats_grid(x: np.ndarray, y: np.ndarray, lams) -> list[dict]:
    """Exact LOO across a grid of lambdas via one centered eigendecomposition.

    Factors the smaller min(n, d) x min(n, d) centered Gram matrix once in
    O(min(n, d)^3 + n d min(n, d)), then evaluates all lambdas simultaneously
    via BLAS-3 products in O(n min(n, d) |lams|)."""
    lam_list = [_validate_lam(lam) for lam in lams]
    if not lam_list:
        return []
    if len(lam_list) == 1:
        return [loo_stats(x, y, lam_list[0])]

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n, d = x.shape
    x_c = x - x.mean(axis=0)
    y_c = y - y.mean()
    tss = float(np.sum(y_c * y_c))
    inv_n = 1.0 / n
    lam_arr = np.asarray(lam_list, dtype=np.float64)  # [L]

    if n <= d:
        k = x_c @ x_c.T
        # K 1 = 0, so subtracting (shift/n) 1 1^T places the constant vector
        # 1/sqrt(n) uniquely at eigenvalue -shift < 0 while leaving every
        # orthogonal eigenspace exact. Then 1 - h = sum_{k>=1} U_ik^2 lam/(s_k^2+lam)
        # is a sum of non-negative terms with zero cancellation as lam -> 0.
        shift = max(1.0, float(np.trace(k)) / n)
        evals, evecs = np.linalg.eigh(k - (shift * inv_n))
        s2 = np.maximum(evals[1:], 0.0)          # [n - 1]
        u = evecs[:, 1:]                         # [n, n - 1]
        u2 = u * u
        alpha = u.T @ y_c                        # [n - 1]
        denom = s2[:, None] + lam_arr[None, :]   # [n - 1, L]
        f_mat = s2[:, None] / denom
        g_mat = lam_arr[None, :] / denom
        h_mat = inv_n + u2 @ f_mat               # [n, L]
        one_minus_h_mat = u2 @ g_mat             # [n, L]
        resid_mat = u @ (g_mat * alpha[:, None])
        loo_resid_mat = resid_mat / one_minus_h_mat
    else:
        gram = x_c.T @ x_c
        evals, evecs = np.linalg.eigh(gram)
        s2 = np.maximum(evals, 0.0)              # [d]
        w = x_c @ evecs                          # [n, d]
        w2 = w * w
        beta = w.T @ y_c                         # [d]
        inv_s = 1.0 / (s2[:, None] + lam_arr[None, :])  # [d, L]
        h_mat = inv_n + w2 @ inv_s               # [n, L]
        resid_mat = y_c[:, None] - w @ (inv_s * beta[:, None])
        loo_resid_mat = resid_mat / (1.0 - h_mat)

    return [
        _pack_loo_result(y, loo_resid_mat[:, idx].copy(), h_mat[:, idx], lam, tss)
        for idx, lam in enumerate(lam_list)
    ]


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

    results = loo_stats_grid(x, y, lams)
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
