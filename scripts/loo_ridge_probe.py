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
_EPS = float(np.finfo(np.float64).eps)
# Switch from Gram-matrix solves/eigendecompositions (which square kappa ->
# kappa^2) to Householder-centered thin SVD whenever O(eps * ||X_c||_F^2 /
# lam_min) could corrupt the ridge regularizer or nullspace eigenvalues.
_GRAM_COND_TOL = 1e-7
_GRAM_MIN_SCALE = 1e-120
_GRAM_MAX_SCALE = 1e120
_GRAM_MIN_LAM = 1e-250
_GRAM_MAX_LAM = 1e250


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
    lam = float(lam)
    if not np.isfinite(lam) or lam <= 0.0:
        raise ValueError("ridge lambda must be > 0 (h_ii < 1 not "
                         "guaranteed otherwise)")
    return lam


def _max_abs(x_c: np.ndarray) -> float:
    if x_c.size == 0:
        return 0.0
    return max(abs(float(x_c.min())), abs(float(x_c.max())))


def _use_gram_path(
    x_c: np.ndarray,
    x_scale: float,
    lam_min: float,
    lam_max: float,
) -> tuple[bool, float]:
    """Return (safe, frob2) deciding whether Gram-matrix solves are accurate.

    Forming X_c X_c^T or X_c^T X_c squares the condition number and introduces
    O(eps * ||X_c||_F^2) roundoff in null directions. Stay on the fast Gram
    path only when that roundoff is negligible relative to lam_min and all
    squared intermediates stay well within normal float64 range."""
    if not (
        _GRAM_MIN_SCALE <= x_scale <= _GRAM_MAX_SCALE
        and _GRAM_MIN_LAM <= lam_min
        and lam_max <= _GRAM_MAX_LAM
    ):
        return False, float("nan")
    flat = x_c.ravel(order="K")
    frob2 = float(np.dot(flat, flat))
    if not np.isfinite(frob2) or frob2 * _EPS > _GRAM_COND_TOL * lam_min:
        return False, frob2
    return True, frob2


def _loo_zero_features(
    y: np.ndarray,
    y_c: np.ndarray,
    lam_list: list[float],
    tss: float,
) -> list[dict]:
    n = y.shape[0]
    inv_n = 1.0 / n
    h = np.full(n, inv_n, dtype=np.float64)
    loo_resid = y_c / (1.0 - inv_n)
    return [
        _pack_loo_result(y, loo_resid.copy(), h, lam, tss)
        for lam in lam_list
    ]


def _loo_stats_svd(
    x_c: np.ndarray,
    y_c: np.ndarray,
    y: np.ndarray,
    lam_list: list[float],
    tss: float,
    x_scale: float,
) -> list[dict]:
    """Numerically stable exact LOO via Householder projection onto 1^perp and
    thin SVD of the scaled centered design.

    Operates directly on X_c without forming X_c X_c^T or X_c^T X_c (avoiding
    kappa -> kappa^2), stays O(n d min(n, d)), and evaluates 1 - h and
    residuals without cancellation across extreme scales and rank deficiency."""
    n, d = x_c.shape
    inv_n = 1.0 / n
    lam_arr = np.asarray(lam_list, dtype=np.float64)

    # Householder reflection P = I - beta v v^T mapping 1/sqrt(n) -> -e_0.
    # Rows 1..n-1 of P X_c and P y_c give exact orthonormal coordinates on
    # 1^perp, isolating the intercept mode even when X_c is rank-deficient.
    inv_sqrt_n = 1.0 / np.sqrt(n)
    v = np.full(n, inv_sqrt_n, dtype=np.float64)
    v[0] += 1.0
    beta = 1.0 / (1.0 + inv_sqrt_n)

    x_scaled = x_c / x_scale
    bx = (x_scaled - np.outer(beta * v, v @ x_scaled))[1:]
    by = (y_c - (beta * float(v @ y_c)) * v)[1:]

    u_tilde, s_scaled, _ = np.linalg.svd(bx, full_matrices=False)
    # Lift U = P [0; u_tilde] in R^{n x k}, where k = min(n - 1, d).
    dot = v[1:] @ u_tilde
    u = -np.outer(beta * v, dot)
    u[1:] += u_tilde
    u2 = u * u

    # Overflow/underflow-safe spectral filters f = s^2/(s^2+lam) and
    # g = lam/(s^2+lam) where s = s_scaled * x_scale.
    sqrt_lam = np.sqrt(lam_arr)
    scale_j = np.maximum(x_scale, sqrt_lam)
    a = s_scaled[:, None] * (x_scale / scale_j)[None, :]
    b = (sqrt_lam / scale_j)[None, :]
    m = np.maximum(a, b)
    an = a / m
    bn = b / m
    an2 = an * an
    bn2 = bn * bn
    denom = an2 + bn2
    f_mat = an2 / denom
    g_mat = bn2 / denom

    alpha = u_tilde.T @ by
    if n - 1 <= d:
        # U spans all of 1^perp: 1 - h and residuals are cancellation-free.
        one_minus_h_mat = u2 @ g_mat
        h_mat = np.where(
            one_minus_h_mat < 0.5, 1.0 - one_minus_h_mat, inv_n + u2 @ f_mat
        )
        resid_mat = u @ (g_mat * alpha[:, None])
    else:
        # d < n - 1: decompose 1^perp = col(U) (+) col(U)^perp.
        p_null = (1.0 - inv_n) - np.sum(u2, axis=1)
        r_null = y_c - u @ alpha
        r_null -= u @ (u.T @ r_null)
        r_null -= r_null.mean()
        near_zero = np.flatnonzero(p_null < 1e-6)
        if near_zero.size:
            # Recompute P_null e_i directly so p_null = ||P_null e_i||_2^2
            # avoids cancellation when sum(U_i^2) approaches 1 - 1/n.
            w_sub = np.full((n, near_zero.size), -inv_n, dtype=np.float64)
            w_sub[near_zero, np.arange(near_zero.size)] += 1.0
            w_sub -= u @ u[near_zero].T
            w_sub -= u @ (u.T @ w_sub)
            w_sub -= w_sub.mean(axis=0)
            p_null[near_zero] = np.einsum("ij,ij->j", w_sub, w_sub)
            r_null[near_zero] = w_sub.T @ r_null
        p_null = np.maximum(p_null, 0.0)
        one_minus_h_mat = p_null[:, None] + u2 @ g_mat
        h_mat = np.where(
            one_minus_h_mat < 0.5, 1.0 - one_minus_h_mat, inv_n + u2 @ f_mat
        )
        resid_mat = r_null[:, None] + u @ (g_mat * alpha[:, None])

    loo_resid_mat = resid_mat / one_minus_h_mat
    return [
        _pack_loo_result(y, loo_resid_mat[:, idx].copy(), h_mat[:, idx], lam, tss)
        for idx, lam in enumerate(lam_list)
    ]


def loo_stats(x: np.ndarray, y: np.ndarray, lam: float) -> dict:
    """Exact LOO for ridge at `lam`. Returns predictions, residuals, and
    aggregate metrics.

    The model has an unpenalized intercept, so the hat matrix on the augmented
    design Z = [1, X] with penalty diag(0, lam, ..., lam) block-diagonalizes
    identically under centering:
        H = (1/n) 1 1^T + X_c (X_c^T X_c + lam I)^-1 X_c^T.
    When n <= d, the Woodbury dual reduces the solve from O(d^3 + n d^2) to
    O(n^2 d + n^3) on the n x n kernel matrix X_c X_c^T + lam I. Ill-conditioned
    or extreme-scale designs fall back to Householder-centered thin SVD so
    squaring kappa -> kappa^2 cannot obscure the ridge regularizer."""
    lam = _validate_lam(lam)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n, d = x.shape
    x_c = x - x.mean(axis=0)
    y_c = y - y.mean()
    tss = float(np.sum(y_c * y_c))
    inv_n = 1.0 / n

    x_scale = _max_abs(x_c)
    if x_scale == 0.0:
        return _loo_zero_features(y, y_c, [lam], tss)[0]

    use_gram, frob2 = _use_gram_path(x_c, x_scale, lam, lam)
    if not use_gram:
        return _loo_stats_svd(x_c, y_c, y, [lam], tss, x_scale)[0]

    if n <= d:
        # Dual form: M_mu = X_c X_c^T + lam I_n + (mu/n) 1 1^T lifts the
        # constant eigenvector 1/sqrt(n) from eigenvalue lam to lam + mu while
        # leaving 1^perp exact, avoiding cancellation in 1 - h as lam -> 0.
        try:
            m = x_c @ x_c.T
            mu = max(lam, frob2)
            m += mu * inv_n
            m.flat[::n + 1] += lam
            m_inv = np.linalg.inv(m)
            one_minus_h = lam * np.diag(m_inv) - (lam / (lam + mu)) * inv_n
            if not (np.all(np.isfinite(one_minus_h)) and np.all(one_minus_h > 0.0)):
                return _loo_stats_svd(x_c, y_c, y, [lam], tss, x_scale)[0]
            h = 1.0 - one_minus_h
            resid = lam * (m_inv @ y_c)
            loo_resid = resid / one_minus_h
        except np.linalg.LinAlgError:
            return _loo_stats_svd(x_c, y_c, y, [lam], tss, x_scale)[0]
    else:
        try:
            a = x_c.T @ x_c
            a.flat[::d + 1] += lam
            a_inv = np.linalg.inv(a)
            xa = x_c @ a_inv
            h = inv_n + np.einsum("ij,ij->i", xa, x_c)
            one_minus_h = 1.0 - h
            if not (np.all(np.isfinite(one_minus_h)) and np.all(one_minus_h > 0.0)):
                return _loo_stats_svd(x_c, y_c, y, [lam], tss, x_scale)[0]
            w = a_inv @ (x_c.T @ y_c)
            resid = y_c - x_c @ w
            loo_resid = resid / one_minus_h
        except np.linalg.LinAlgError:
            return _loo_stats_svd(x_c, y_c, y, [lam], tss, x_scale)[0]

    return _pack_loo_result(y, loo_resid, h, lam, tss)


def loo_stats_grid(x: np.ndarray, y: np.ndarray, lams) -> list[dict]:
    """Exact LOO across a grid of lambdas via one centered spectral factorization.

    Factors the smaller min(n, d) x min(n, d) centered Gram matrix once in
    O(min(n, d)^3 + n d min(n, d)) when well-conditioned, or falls back to
    Householder-centered thin SVD when ||X_c||_F^2 * eps is not negligible
    relative to min(lams), then evaluates all lambdas simultaneously via
    BLAS-3 products in O(n min(n, d) |lams|)."""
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

    x_scale = _max_abs(x_c)
    if x_scale == 0.0:
        return _loo_zero_features(y, y_c, lam_list, tss)

    lam_min = float(lam_arr.min())
    lam_max = float(lam_arr.max())
    use_gram, frob2 = _use_gram_path(x_c, x_scale, lam_min, lam_max)
    if not use_gram:
        return _loo_stats_svd(x_c, y_c, y, lam_list, tss, x_scale)

    if n <= d:
        try:
            k = x_c @ x_c.T
            # K 1 = 0, so subtracting (shift/n) 1 1^T places the constant vector
            # 1/sqrt(n) uniquely at eigenvalue -shift < 0 while leaving every
            # orthogonal eigenspace exact. Then 1 - h = sum_{k>=1} U_ik^2 lam/(s_k^2+lam)
            # is a sum of non-negative terms with zero cancellation as lam -> 0.
            shift = max(lam_min, frob2 * inv_n)
            evals, evecs = np.linalg.eigh(k - (shift * inv_n))
        except np.linalg.LinAlgError:
            return _loo_stats_svd(x_c, y_c, y, lam_list, tss, x_scale)
        if not (
            np.isfinite(evals[0])
            and evals[0] < -0.5 * shift
            and evals[1] >= -_GRAM_COND_TOL * lam_min
        ):
            return _loo_stats_svd(x_c, y_c, y, lam_list, tss, x_scale)
        s2 = np.maximum(evals[1:], 0.0)          # [n - 1]
        u = evecs[:, 1:]                         # [n, n - 1]
        u2 = u * u
        alpha = u.T @ y_c                        # [n - 1]
        denom = s2[:, None] + lam_arr[None, :]   # [n - 1, L]
        f_mat = s2[:, None] / denom
        g_mat = lam_arr[None, :] / denom
        h_mat = inv_n + u2 @ f_mat               # [n, L]
        one_minus_h_mat = u2 @ g_mat             # [n, L]
        if not (np.all(np.isfinite(one_minus_h_mat)) and np.all(one_minus_h_mat > 0.0)):
            return _loo_stats_svd(x_c, y_c, y, lam_list, tss, x_scale)
        resid_mat = u @ (g_mat * alpha[:, None])
        loo_resid_mat = resid_mat / one_minus_h_mat
    else:
        try:
            gram = x_c.T @ x_c
            evals, evecs = np.linalg.eigh(gram)
        except np.linalg.LinAlgError:
            return _loo_stats_svd(x_c, y_c, y, lam_list, tss, x_scale)
        if not (np.isfinite(evals[0]) and evals[0] >= -_GRAM_COND_TOL * lam_min):
            return _loo_stats_svd(x_c, y_c, y, lam_list, tss, x_scale)
        s2 = np.maximum(evals, 0.0)              # [d]
        w = x_c @ evecs                          # [n, d]
        w2 = w * w
        beta = w.T @ y_c                         # [d]
        inv_s = 1.0 / (s2[:, None] + lam_arr[None, :])  # [d, L]
        h_mat = inv_n + w2 @ inv_s               # [n, L]
        one_minus_h_mat = 1.0 - h_mat
        if not (np.all(np.isfinite(one_minus_h_mat)) and np.all(one_minus_h_mat > 0.0)):
            return _loo_stats_svd(x_c, y_c, y, lam_list, tss, x_scale)
        resid_mat = y_c[:, None] - w @ (inv_s * beta[:, None])
        loo_resid_mat = resid_mat / one_minus_h_mat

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
