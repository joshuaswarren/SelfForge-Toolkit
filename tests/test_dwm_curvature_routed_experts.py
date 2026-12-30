"""Offline diagonal routed-writer tests against dense DWM and Euclidean limits."""
import numpy as np
import pytest
import torch

from scripts import dwm_curvature_lib as dwm


def fixture():
    rng = np.random.default_rng(1)
    w = rng.normal(size=(8, 24))
    q = np.linalg.qr(rng.normal(size=(8, 3)))[0]
    return w, q, np.abs(rng.normal(size=24)) + .5


def test_expert_updates_stream_without_mixing_tokens():
    x = np.random.default_rng(0).normal(size=(500, 16))
    acc = dwm.RoutedExpertDiagonalCurvature(16, [0, 1, 2])
    acc.update(0, x[:300])
    acc.update(1, x[:10])
    acc.update(0, x[300:])
    for expert, rows in [(0, x), (1, x[:10])]:
        diag, count = acc.finalize(expert)
        assert count == len(rows)
        np.testing.assert_allclose(diag, np.diag(rows.T @ rows) / len(rows), atol=1e-12)
    diag, count = acc.finalize(2)
    assert count == 0 and not np.any(diag)


def test_bad_batch_does_not_poison_accumulator():
    acc = dwm.RoutedExpertDiagonalCurvature(4, [0])
    acc.update(0, np.ones((3, 4)))
    with pytest.raises(ValueError, match="dimension"):
        acc.update(0, np.ones((4, 3)))
    with pytest.raises(ValueError, match="non-finite"):
        acc.update(0, np.full((1, 4), np.inf))
    with pytest.raises(KeyError):
        acc.update(1, np.zeros((1, 4)))
    diag, n = acc.finalize(0)
    np.testing.assert_equal(diag, np.ones(4))
    assert n == 3


@pytest.mark.parametrize("tokens", [0, 1, 15, 16, 50])
def test_routed_diagonal_matches_explicit_dense_shrunk_hessian(tokens):
    w, q, diag = fixture()
    weight = min(tokens / 16, 1)
    h = np.ones_like(diag) if tokens == 0 else weight * diag + (1 - weight) * diag.mean()
    out, report = dwm.routed_diagonal_curvature_update(w, q, diag, tokens)
    dense, _ = dwm.apply_curvature_dwm_matrix(
        torch.from_numpy(w), q, torch.from_numpy(np.diag(h)), rho=10, cap_pct=0, device="cpu"
    )
    assert report["empirical_weight"] == weight
    np.testing.assert_allclose(out, dense.numpy(), atol=1e-12)
    if tokens == 0:
        np.testing.assert_allclose(out, w - 2 * q @ (q.T @ w), atol=1e-12)
    np.testing.assert_allclose((np.eye(8) - q @ q.T) @ (out - w), 0, atol=1e-12)


def test_cap_and_byte_exact_noop():
    w, q, diag = fixture()
    w = w.astype(np.float32)
    w[0, 0] = -0.
    for options in ({"alpha": 0}, {"cap_rel_fro": 0}):
        noop, _ = dwm.routed_diagonal_curvature_update(w, q, diag, 16, **options)
        assert noop.dtype == w.dtype and noop.tobytes() == w.tobytes() and noop is not w
    capped, report = dwm.routed_diagonal_curvature_update(w, q, diag, 16, cap_rel_fro=.01)
    assert capped.dtype == w.dtype and report["capped"] and report["rel_fro"] == pytest.approx(.01, abs=1e-7)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("cap", [None, .003])
def test_tiled_deployment_matches_dense_math_and_post_cast_telemetry(dtype, cap):
    rng = np.random.default_rng(7)
    # A noncontiguous weight crossing several tiles, with a short tail tile.
    w = rng.uniform(-2, 2, (319, 514)).astype(dtype)[:, ::2]
    original = w.copy()
    q = np.linalg.qr(rng.normal(size=(len(w), 3)))[0]
    q[:, 0] *= 1.0000004  # Valid, but the cap must use Q's measured Gram.
    wf64 = w.astype(np.float64)
    step = q @ (q.T @ wf64)
    magnitude = np.linalg.norm(step) / np.linalg.norm(wf64)
    effective = 2. if cap is None else cap / magnitude
    expected = (wf64 - effective * step).astype(dtype)

    out, report = dwm.routed_diagonal_curvature_update(
        w, q, np.ones(w.shape[1]), 16, cap_rel_fro=cap,
    )
    np.testing.assert_equal(w, original)
    assert out.dtype == w.dtype
    np.testing.assert_allclose(out, expected, rtol=0, atol=2e-15)
    assert report["capped"] is (cap is not None)
    assert report["alpha_eff"] == pytest.approx(effective, rel=1e-12)
    assert report["rel_fro"] == pytest.approx(
        np.linalg.norm(out - wf64) / np.linalg.norm(wf64), rel=1e-12,
    )


def test_unrepresentable_deployment_in_tail_tile():
    w = np.full((319, 257), 60_000, dtype=np.float16)
    q = np.zeros((len(w), 1))
    q[-1] = 1
    with pytest.raises(ValueError, match="not representable"):
        dwm.routed_diagonal_curvature_update(w, q, np.ones(w.shape[1]), 16, alpha=3)
    np.testing.assert_equal(w, np.float16(60_000))


def test_degenerate_curvature_is_well_conditioned():
    w, q, diag = fixture()
    # This W has rank one in a three-column projected basis.
    w = w[:, :1] @ np.ones((1, w.shape[1]))
    out, _ = dwm.routed_diagonal_curvature_update(w, q, np.zeros_like(diag), 16)
    np.testing.assert_allclose(out, w - 2 * q @ (q.T @ w), atol=1e-12)


@pytest.mark.parametrize("options", [{"alpha": -1}, {"rho": np.nan}, {"min_tokens": 0}, {"cap_rel_fro": -1}])
def test_rejects_invalid_policy(options):
    w, q, diag = fixture()
    with pytest.raises(ValueError):
        dwm.routed_diagonal_curvature_update(w, q, diag, 16, **options)
