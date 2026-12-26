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


def test_loo_stats_grid_edge_cases_and_validation():
    import pytest

    x, y = _data(seed=5, n=12, d=4)
    assert loo.loo_stats_grid(x, y, []) == []
    one = loo.loo_stats_grid(x, y, [2.5])
    assert len(one) == 1
    np.testing.assert_allclose(one[0]["loo_pred"], loo.loo_stats(x, y, 2.5)["loo_pred"], atol=1e-12)
    with pytest.raises(ValueError):
        loo.loo_stats_grid(x, y, [1.0, 0.0])
    # Constant target yields NaN R^2 without failing.
    y_const = np.full(12, 4.0)
    const_grid = loo.loo_stats_grid(x, y_const, [0.1, 1.0])
    assert all(np.isnan(r["loo_r2"]) and r["loo_mse"] == 0.0 for r in const_grid)
