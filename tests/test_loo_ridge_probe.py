"""Tests for scripts/loo_ridge_probe.py (#14865)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import loo_ridge_probe as loo

ROOT = Path(__file__).resolve().parent.parent


def _data(seed=0, n=40, d=12):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, d))
    w = rng.standard_normal(d)
    y = x @ w + rng.standard_normal(n) * 0.1 + 3.0
    return x, y


def _brute_loo_pred(x, y, lam):
    """Drop each row, refit ridge (with intercept via centering), predict."""
    n = x.shape[0]
    preds = np.empty(n)
    for i in range(n):
        mask = np.arange(n) != i
        xi, yi = x[mask], y[mask]
        xc = xi - xi.mean(0)
        yc = yi - yi.mean()
        a = xc.T @ xc + lam * np.eye(x.shape[1])
        w = np.linalg.solve(a, xc.T @ yc)
        preds[i] = (x[i] - xi.mean(0)) @ w + yi.mean()
    return preds


def test_exact_loo_matches_brute_force_refits():
    """The hat-matrix shortcut must equal dropping each row and refitting —
    this is the claim 'exact LOO' makes."""
    x, y = _data()
    for lam in (0.01, 1.0, 100.0):
        stats = loo.loo_stats(x, y, lam)
        brute = _brute_loo_pred(x, y, lam)
        np.testing.assert_allclose(stats["loo_pred"], brute, atol=1e-8)


def test_loo_residual_prediction_identity():
    x, y = _data()
    s = loo.loo_stats(x, y, 1.0)
    np.testing.assert_allclose(s["loo_pred"] + s["loo_resid"], y, atol=1e-8)


def test_lambda_rejected_at_zero_and_negative():
    x, y = _data(n=10, d=4)
    import pytest
    with pytest.raises(ValueError):
        loo.loo_stats(x, y, 0.0)
    with pytest.raises(ValueError):
        loo.loo_stats(x, y, -1.0)


def test_predictable_signal_beats_mean():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((60, 8))
    y = x @ np.arange(1.0, 9.0)  # noiseless linear signal
    s = loo.loo_stats(x, y, 0.1)
    assert s["loo_r2"] > 0.999
    assert s["loo_mse"] < np.var(y - y.mean()) * 0.01


def test_wide_matrix_still_exact():
    x, y = _data(n=15, d=40)  # p > n, regularized
    s = loo.loo_stats(x, y, 1.0)
    np.testing.assert_allclose(s["loo_pred"], _brute_loo_pred(x, y, 1.0),
                               atol=1e-7)


def test_cli_jsonl_end_to_end(tmp_path):
    x, y = _data(n=25, d=6)
    rows = [{"acts": x[i].tolist(), "label": float(y[i])}
            for i in range(x.shape[0])]
    f = tmp_path / "rows.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "report.json"
    res = tmp_path / "resid.npy"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "loo_ridge_probe.py"),
         "--jsonl", str(f), "--x-key", "acts", "--y-key", "label",
         "--lams", "0.1,1,10", "--out", str(out),
         "--residuals-out", str(res)],
        check=True, capture_output=True)
    rep = json.loads(out.read_text())
    assert rep["schema"] == "loo-ridge-probe-report/1"
    assert rep["n"] == 25 and rep["d"] == 6
    assert rep["best_lam"] in (0.1, 1.0, 10.0)
    grid_mses = {g["lam"]: g["loo_mse"] for g in rep["grid"]}
    assert grid_mses[rep["best_lam"]] == rep["best_loo_mse"]
    assert rep["input_sha256"] == __import__("hashlib").sha256(
        f.read_bytes()).hexdigest()
    assert np.load(res).shape == (25,)


def test_cli_npz(tmp_path):
    x, y = _data(n=20, d=5)
    f = tmp_path / "a.npz"
    np.savez(f, X=x, y=y)
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "loo_ridge_probe.py"),
         "--npz", str(f), "--lams", "1"],
        check=True, capture_output=True, text=True)
    rep = json.loads(r.stdout)
    assert rep["n"] == 20 and rep["grid"][0]["lam"] == 1.0


def test_loo_stats_grid_matches_brute_force_across_wide_square_and_tall():
    lams = [1e-4, 0.01, 1.0, 100.0, 1e4]
    for seed, n, d in ((10, 16, 48), (11, 20, 20), (12, 36, 10)):
        x, y = _data(seed=seed, n=n, d=d)
        grid = loo.loo_stats_grid(x, y, lams)
        assert len(grid) == len(lams)
        for res, lam in zip(grid, lams):
            single = loo.loo_stats(x, y, lam)
            brute = _brute_loo_pred(x, y, lam)
            np.testing.assert_allclose(res["loo_pred"], brute, atol=1e-7, rtol=1e-7)
            np.testing.assert_allclose(single["loo_pred"], brute, atol=1e-7, rtol=1e-7)
            np.testing.assert_allclose(res["loo_resid"], single["loo_resid"], atol=1e-8)
            assert res["loo_mse"] == single["loo_mse"] or abs(res["loo_mse"] - single["loo_mse"]) < 1e-10
            assert abs(res["loo_r2"] - single["loo_r2"]) < 1e-10
            assert abs(res["hat_diag_max"] - single["hat_diag_max"]) < 1e-10


def test_rank_deficient_and_zero_feature_matrices_match_brute_force():
    rng = np.random.default_rng(42)
    y = rng.standard_normal(18) + 2.0
    # Zero features, constant columns, and rank-1 wide features all test
    # constant-eigenvector isolation in the shifted dual eigendecomposition.
    v = rng.standard_normal((18, 1))
    u = rng.standard_normal((1, 40))
    matrices = [
        np.zeros((18, 32)),
        np.full((18, 24), 7.5),
        v @ u,
        np.column_stack([rng.standard_normal((18, 3)), np.ones((18, 5)), rng.standard_normal((18, 3)) * 0]),
    ]
    lams = [0.01, 1.0, 50.0]
    for x in matrices:
        grid = loo.loo_stats_grid(x, y, lams)
        for res, lam in zip(grid, lams):
            brute = _brute_loo_pred(x, y, lam)
            single = loo.loo_stats(x, y, lam)
            np.testing.assert_allclose(res["loo_pred"], brute, atol=1e-8)
            np.testing.assert_allclose(single["loo_pred"], brute, atol=1e-8)


def test_tiny_lambda_wide_matrix_is_cancellation_free():
    x, y = _data(seed=77, n=20, d=60)
    lams = [1e-6, 1e-4]
    grid = loo.loo_stats_grid(x, y, lams)
    for res, lam in zip(grid, lams):
        brute = _brute_loo_pred(x, y, lam)
        single = loo.loo_stats(x, y, lam)
        np.testing.assert_allclose(res["loo_pred"], brute, atol=1e-7, rtol=1e-7)
        np.testing.assert_allclose(single["loo_pred"], brute, atol=1e-7, rtol=1e-7)
        assert res["hat_diag_max"] < 1.0 and single["hat_diag_max"] < 1.0


def _brute_loo_pred_svd(x, y, lam):
    """Drop each row, refit ridge via direct SVD (no normal equations), predict."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n = x.shape[0]
    preds = np.empty(n)
    sqrt_lam = np.sqrt(lam)
    for i in range(n):
        mask = np.arange(n) != i
        xi, yi = x[mask], y[mask]
        x_mean = xi.mean(0)
        y_mean = yi.mean()
        xc = xi - x_mean
        yc = yi - y_mean
        x_scale = float(np.max(np.abs(xc))) if xc.size else 0.0
        if x_scale == 0.0:
            preds[i] = y_mean
            continue
        u, s_scaled, vt = np.linalg.svd(xc / x_scale, full_matrices=False)
        scale = max(x_scale, sqrt_lam)
        a = s_scaled * (x_scale / scale)
        b = sqrt_lam / scale
        m = np.maximum(a, b)
        an = a / m
        bn = b / m
        # w = V diag(s / (s^2 + lam)) U^T y_c = V diag((a / (a^2 + b^2)) / scale) U^T y_c
        coeff = (an / (an * an + bn * bn)) / (m * scale)
        w = vt.T @ (coeff * (u.T @ yc))
        preds[i] = (x[i] - x_mean) @ w + y_mean
    return preds


def test_loo_stats_grid_edge_cases_and_validation():
    import pytest

    x, y = _data(seed=5, n=12, d=4)
    assert loo.loo_stats_grid(x, y, []) == []
    one = loo.loo_stats_grid(x, y, [2.5])
    assert len(one) == 1
    np.testing.assert_allclose(one[0]["loo_pred"], loo.loo_stats(x, y, 2.5)["loo_pred"], atol=1e-12)
    with pytest.raises(ValueError):
        loo.loo_stats_grid(x, y, [1.0, 0.0])
    with pytest.raises(ValueError):
        loo.loo_stats(x, y, float("nan"))
    with pytest.raises(ValueError):
        loo.loo_stats_grid(x, y, [1.0, float("inf")])
    # Constant target yields NaN R^2 without failing.
    y_const = np.full(12, 4.0)
    const_grid = loo.loo_stats_grid(x, y_const, [0.1, 1.0])
    assert all(np.isnan(r["loo_r2"]) and r["loo_mse"] == 0.0 for r in const_grid)


def test_scaled_rank_deficient_repro_matches_brute_force():
    """Exact reviewer repro: 1e8 rank-deficient wide input must not raise
    LinAlgError or suffer nullspace roundoff in either loo_stats or loo_stats_grid."""
    x = np.zeros((4, 8))
    x[:, 0] = [-1e8, -1e8, 1e8, 1e8]
    y = np.array([1.0, 8.0, 5.0, 9.0])
    expected = np.array([8.0, 1.0, 9.0, 5.0])

    single = loo.loo_stats(x, y, 1.0)
    brute1 = _brute_loo_pred(x, y, 1.0)
    np.testing.assert_allclose(single["loo_pred"], brute1, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(single["loo_pred"], expected, atol=1e-12, rtol=1e-12)

    grid = loo.loo_stats_grid(x, y, [1.0, 2.0])
    for res, lam in zip(grid, (1.0, 2.0)):
        brute = _brute_loo_pred(x, y, lam)
        s = loo.loo_stats(x, y, lam)
        np.testing.assert_allclose(res["loo_pred"], brute, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(res["loo_pred"], expected, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(res["loo_pred"], s["loo_pred"], atol=1e-12)
        assert abs(res["hat_diag_max"] - 0.5) < 1e-12

    # Rotated rank-deficient wide and tall designs (where normal equations fail).
    rng = np.random.default_rng(123)
    q8, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    x_rot_wide = x @ q8
    for res, lam in zip(loo.loo_stats_grid(x_rot_wide, y, [1e-6, 1.0, 1e6]), (1e-6, 1.0, 1e6)):
        brute = _brute_loo_pred_svd(x_rot_wide, y, lam)
        s = loo.loo_stats(x_rot_wide, y, lam)
        np.testing.assert_allclose(res["loo_pred"], brute, atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(s["loo_pred"], brute, atol=1e-9, rtol=1e-9)

    q4, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    x_tall = np.zeros((8, 4))
    x_tall[:, 0] = [-1e8] * 4 + [1e8] * 4
    x_tall[:, 1] = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
    x_rot_tall = x_tall @ q4
    y_tall = np.arange(1.0, 9.0)
    for res, lam in zip(loo.loo_stats_grid(x_rot_tall, y_tall, [1.0, 2.0]), (1.0, 2.0)):
        # Unrotated x_tall is orthogonal so direct refit is exact to machine precision;
        # after orthogonal rotation Q4, kappa(X_c) = 1e8 sets the float64 SVD floor at O(eps * 1e8).
        exact = _brute_loo_pred(x_tall, y_tall, lam)
        brute = _brute_loo_pred_svd(x_rot_tall, y_tall, lam)
        s = loo.loo_stats(x_rot_tall, y_tall, lam)
        np.testing.assert_allclose(res["loo_pred"], exact, atol=1e-7, rtol=1e-7)
        np.testing.assert_allclose(res["loo_pred"], brute, atol=1e-7, rtol=1e-7)
        np.testing.assert_allclose(s["loo_pred"], brute, atol=1e-7, rtol=1e-7)
        np.testing.assert_allclose(res["loo_pred"], s["loo_pred"], atol=1e-12)


def test_extreme_dynamic_range_matches_brute_force():
    """Singular values spanning 1e-8..1e8 across wide, square, n=d+1, and tall."""
    rng = np.random.default_rng(2026)
    lams = [1e-6, 1.0, 1e6]
    for n, d in ((6, 12), (6, 6), (7, 6), (12, 6)):
        k = min(n - 1, d)
        u_r, _ = np.linalg.qr(rng.standard_normal((n, k)))
        v_r, _ = np.linalg.qr(rng.standard_normal((d, k)))
        sv = np.geomspace(1e8, 1e-8, k)
        x = u_r @ np.diag(sv) @ v_r.T
        y = rng.standard_normal(n) * 10.0 + 5.0
        grid = loo.loo_stats_grid(x, y, lams)
        for res, lam in zip(grid, lams):
            brute = _brute_loo_pred_svd(x, y, lam)
            single = loo.loo_stats(x, y, lam)
            np.testing.assert_allclose(res["loo_pred"], brute, atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(single["loo_pred"], brute, atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(res["loo_pred"], single["loo_pred"], atol=1e-12)


def test_extreme_scales_and_near_zero_lambda_match_brute_force():
    """Tiny-scale inputs with tiny lambda, near-zero lambda, and 1e+-200 scales."""
    rng = np.random.default_rng(99)

    # Small X (1e-8) with matched tiny lam (1e-16): shift/mu must not be
    # clamped at 1.0 (which would swamp lam=1e-16).
    x_tiny = rng.standard_normal((10, 20)) * 1e-8
    y_tiny = rng.standard_normal(10) + 3.0
    lams_tiny = [1e-16, 1e-14, 1e-12]
    grid_tiny = loo.loo_stats_grid(x_tiny, y_tiny, lams_tiny)
    for res, lam in zip(grid_tiny, lams_tiny):
        brute = _brute_loo_pred_svd(x_tiny, y_tiny, lam)
        single = loo.loo_stats(x_tiny, y_tiny, lam)
        np.testing.assert_allclose(res["loo_pred"], brute, atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(single["loo_pred"], brute, atol=1e-9, rtol=1e-9)

    # Near-zero lambda on standard-scale wide and tall matrices.
    for n, d in ((10, 24), (24, 10)):
        x, y = _data(seed=n + d, n=n, d=d)
        for res, lam in zip(loo.loo_stats_grid(x, y, [1e-12, 1e-9]), (1e-12, 1e-9)):
            brute = _brute_loo_pred_svd(x, y, lam)
            single = loo.loo_stats(x, y, lam)
            np.testing.assert_allclose(res["loo_pred"], brute, atol=1e-7, rtol=1e-7)
            np.testing.assert_allclose(single["loo_pred"], brute, atol=1e-7, rtol=1e-7)
            assert res["hat_diag_max"] <= 1.0 and single["hat_diag_max"] <= 1.0

    # Overflow/underflow-guard extreme scales: must match brute force cleanly
    # without RuntimeWarnings.
    y4 = np.array([1.0, 8.0, 5.0, 9.0])
    for scale in (1e-200, 1e200):
        x_ext = np.zeros((4, 8))
        x_ext[:, 0] = [-scale, -scale, scale, scale]
        with np.errstate(divide="raise", over="raise", invalid="raise"):
            grid_ext = loo.loo_stats_grid(x_ext, y4, [1.0, 2.0])
            single_ext = loo.loo_stats(x_ext, y4, 1.0)
        brute = _brute_loo_pred_svd(x_ext, y4, 1.0)
        np.testing.assert_allclose(single_ext["loo_pred"], brute, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(grid_ext[0]["loo_pred"], brute, atol=1e-12, rtol=1e-12)


def test_well_conditioned_stays_on_fast_path_and_linalg_error_falls_back(monkeypatch):
    """Normal probe shapes use the fast Gram path, and unexpected LinAlgError
    in inv/eigh still falls back to exact SVD without failing."""
    rng = np.random.default_rng(20261226)
    for n, d in ((256, 1536), (2048, 256)):
        x = rng.standard_normal((n, d))
        x_c = x - x.mean(axis=0)
        use_gram, _ = loo._use_gram_path(x_c, loo._max_abs(x_c), 0.01, 10000.0)
        assert use_gram

    # Force LinAlgError on fast-path inv and eigh for both wide and tall.
    def _boom(*_args, **_kwargs):
        raise np.linalg.LinAlgError("injected failure")

    for n, d in ((10, 24), (24, 10)):
        x, y = _data(seed=30 + n, n=n, d=d)
        expected_1 = _brute_loo_pred(x, y, 1.0)
        expected_2 = _brute_loo_pred(x, y, 10.0)
        with monkeypatch.context() as mp:
            mp.setattr(np.linalg, "inv", _boom)
            mp.setattr(np.linalg, "eigh", _boom)
            single = loo.loo_stats(x, y, 1.0)
            grid = loo.loo_stats_grid(x, y, [1.0, 10.0])
        np.testing.assert_allclose(single["loo_pred"], expected_1, atol=1e-10)
        np.testing.assert_allclose(grid[0]["loo_pred"], expected_1, atol=1e-10)
        np.testing.assert_allclose(grid[1]["loo_pred"], expected_2, atol=1e-10)
