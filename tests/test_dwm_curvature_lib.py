"""Tests for scripts/dwm_curvature_lib.py — Apache-2.0 port of Blackfrost DWM (workbook #199).

Run: python3 -m pytest tests/test_dwm_curvature_lib.py   (needs torch + numpy)
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import dwm_curvature_lib as dwm


def _seeded(seed=0):
    torch.manual_seed(seed)
    return np.random.default_rng(seed)


def test_layer_window_and_exclusions():
    layers = dwm.select_dwm_layers(52)
    assert layers == list(range(13, 48))  # upstream bake window: 35 layers, 70 matrices
    for banned in (48, 49, 50, 51):
        assert not dwm.dwm_layer_allowed(banned)  # head tail + DFlash-2 tap at L49
    # a wider caller window still cannot edit the drafter tap or head tail
    for banned in (48, 49, 50, 51):
        assert not dwm.dwm_layer_allowed(banned, window=(0, 51))
    # taps outside the tail are also refused independently of the tail rule
    assert not dwm.dwm_layer_allowed(30, window=(0, 51), drafter_taps=frozenset({30}))
    assert dwm.dwm_layer_allowed(30, window=(0, 51), drafter_taps=frozenset({31}))


def test_protected_basis_orthonormal_over_lang_and_ctrl():
    rng = _seeded()
    u_lang = rng.standard_normal((3, 64))
    u_ctrl = rng.standard_normal((2, 64))
    Q = dwm.protected_basis(u_lang, u_ctrl)
    assert Q.shape == (64, 5)
    assert np.allclose(Q.T @ Q, np.eye(5), atol=1e-12)
    # every protected direction is exactly in the basis span
    for v in list(u_lang) + list(u_ctrl):
        v = v / np.linalg.norm(v)
        assert np.allclose(Q @ (Q.T @ v), v, atol=1e-12)


def test_protected_basis_rank_deficient_drops_duplicates():
    rng = _seeded()
    u_lang = rng.standard_normal(64)
    u_ctrl = np.stack([u_lang, rng.standard_normal(64)])
    Q = dwm.protected_basis(u_lang, u_ctrl)
    assert Q.shape == (64, 2)  # the duplicated u_lang column collapses
    with pytest.raises(ValueError):
        dwm.protected_basis(np.zeros(8), np.zeros(8))


def test_orth_basis_orthogonal_to_protected_span():
    rng = _seeded()
    u_lang = rng.standard_normal(64)
    u_ctrl = rng.standard_normal(64)
    Q_prot = dwm.protected_basis(u_lang, u_ctrl)
    Q = dwm.orth_basis([rng.standard_normal(64), rng.standard_normal(64)], Q_prot)
    assert float(np.max(np.abs(Q.T @ u_lang))) < 1e-14
    assert float(np.max(np.abs(Q.T @ u_ctrl))) < 1e-14
    assert np.allclose(Q.T @ Q, np.eye(Q.shape[1]), atol=1e-12)


def test_safe_dinv_dir_refuses_degenerate_residuals():
    rng = _seeded()
    Q_prot = dwm.protected_basis(rng.standard_normal(64), rng.standard_normal(64))
    D = np.abs(rng.standard_normal(64)) + 0.5
    # a zero residual has no direction to restore
    with pytest.raises(ValueError):
        dwm.safe_dinv_dir(np.zeros(64), D, Q_prot)
    # a residual whose D-mapped direction lies in the protected span projects to nothing
    absD = np.abs(D)
    scale = np.sign(D) * np.maximum(absD, max(float(np.quantile(absD, 0.05)), 1e-4))
    inside = scale * (Q_prot @ rng.standard_normal(Q_prot.shape[1]))
    with pytest.raises(ValueError):
        dwm.safe_dinv_dir(inside, D, Q_prot)
    # a dead D channel divides by zero and poisons every component
    dead = D.copy()
    dead[3] = 0.0
    with pytest.raises(ValueError):
        dwm.safe_dinv_dir(rng.standard_normal(64), dead, Q_prot)
    # a real residual still normalizes to a unit direction
    out = dwm.safe_dinv_dir(rng.standard_normal(64), D, Q_prot)
    assert np.isfinite(out).all() and abs(np.linalg.norm(out) - 1.0) < 1e-12


def test_alpha_zero_bit_identity():
    W = torch.randn(16, 32, dtype=torch.bfloat16)
    Q = np.eye(16, 1, dtype=np.float64)  # [d_out=16, 1] direction
    H = torch.eye(32, dtype=torch.float64)
    W0, st = dwm.apply_curvature_dwm_matrix(W, Q, H, alpha=0.0, device="cpu")
    assert torch.equal(W, W0)
    assert st["alpha_eff"] == 0.0 and st["benign_energy_ratio"] == 1.0


def test_dense_tensor_helper_leaves_null_projection_unchanged():
    W = torch.tensor([[0., 0.], [0., 0.], [1., 2.]], dtype=torch.float64)
    Q = np.eye(3)[:, :2]
    result, stats = dwm.apply_curvature_dwm_matrix(W, Q, torch.eye(2), device="cpu")
    assert torch.equal(result, W)
    assert stats["uncapped_fro_pct"] == stats["deployed_fro_pct"] == 0


def test_isotropic_limit_matches_euclidean_dwm():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    W = torch.randn(16, 32, dtype=torch.bfloat16)
    q = rng.standard_normal(16)
    Q = q[:, None] / np.linalg.norm(q)
    H = torch.eye(32, dtype=torch.float64)
    W_iso, st = dwm.apply_curvature_dwm_matrix(W, Q, H, alpha=2.0, rho=10.0, cap_pct=0.0, device="cpu")
    Qt = torch.from_numpy(Q)
    W_euc = (W.double() - 2.0 * (Qt @ (Qt.T @ W.double()))).to(torch.bfloat16)
    assert torch.equal(W_iso, W_euc)
    assert abs(st["benign_energy_ratio"] - 1.0) < 1e-4


def test_anisotropic_hessian_slashes_benign_energy():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    d_out, d_in = 64, 128
    W = torch.randn(d_out, d_in, dtype=torch.bfloat16)
    V_orth, _ = torch.linalg.qr(torch.randn(d_in, d_in, dtype=torch.float64))
    eigs = torch.ones(d_in, dtype=torch.float64) * 0.1
    eigs[:8] = 500.0
    H = V_orth @ torch.diag(eigs) @ V_orth.T
    u_lang = rng.standard_normal(d_out)
    u_lang /= np.linalg.norm(u_lang)
    Q_prot = dwm.protected_basis(u_lang, rng.standard_normal(d_out))
    q = dwm.safe_dinv_dir(rng.standard_normal(d_out), np.ones(d_out), Q_prot)
    Q = dwm.orth_basis([q], Q_prot)
    W_curv, st = dwm.apply_curvature_dwm_matrix(W, Q, H, alpha=2.0, rho=10.0, cap_pct=0.0, device="cpu")
    assert st["benign_energy_ratio"] < 0.25
    assert abs(st["signed_ret_q0"] - (-1.0)) < 0.05
    assert torch.isfinite(W_curv.float()).all()


def test_hessian_accumulator_finalize_symmetric():
    acc = dwm.BenignHessianAccumulator(8, device="cpu")
    x = torch.randn(4, 7, 8)  # [B, T, in] flattening works
    acc.update(x)
    H = acc.finalize(out_dtype=torch.float64)
    assert H.shape == (8, 8) and torch.allclose(H, H.T)
    assert acc.n_tokens == 28
    empty = dwm.BenignHessianAccumulator(4, device="cpu")
    with pytest.raises(RuntimeError):
        empty.finalize()


def test_cap_and_norm_restore_rejection():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    W = torch.randn(8, 16)
    q = rng.standard_normal(8)
    Q = q[:, None] / np.linalg.norm(q)
    H = torch.eye(16, dtype=torch.float64) * 0.01
    _, st = dwm.apply_curvature_dwm_matrix(W, Q, H, alpha=1000.0, cap_pct=7.0, device="cpu")
    assert st["capped"] and st["alpha_eff"] < 1000.0
    with pytest.raises(ValueError):
        dwm.apply_curvature_dwm_matrix(W, Q, H, alpha=1.0, norm_restore="bogus", device="cpu")
