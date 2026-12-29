#!/usr/bin/env python3
"""Curvature-Weighted DWM library — Apache-2.0 port + SelfForge layer/protection wiring (Workbook #199).

Ported from Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED (Apache-2.0),
DWM_RECIPE/scripts/dwm_curvature_lib.py @ repo revision 6161a64cebc788f653c3f2f06a8d487b6c1af7b7.
Upstream algorithm is kept faithful: FP64 second-order input-Hessian DWM —

    H_lambda = H_b + (rho * mean(diag(H_b))) * I        (Tikhonov-damped FP64 Cholesky solve)
    U        = W^T Q                                  (rank-r protected-orthogonalized directions)
    Z        = H_lambda^{-1} U
    Delta W  = -alpha_eff * Q @ (UtU inv(UtZ)) @ Z^T   (closed-form min benign-curvature update)

with norm_restore="none" (row-norm rescaling re-injects radial error across high-curvature
benign directions), safe D^-1 sandwich mapping (floor_q=0.05) + 5-sigma winsorization, and
FP64 two-pass Modified Gram-Schmidt orthogonalization against the protected span
span(u_lang, u_ctrl) — u_lang = language tokens, u_ctrl = tool/control tokens.

SelfForge additions on top of the upstream file (this section only):
- ``protected_basis(u_lang, u_ctrl)``: builds the orthonormal Q_prot the direction bank ships,
  by two-pass FP64 MGS over both protected token-direction sets.
- ``dwm_layer_allowed`` / ``select_dwm_layers``: the upstream bake applies to the [13, 47]
  window of the 52-layer trunk only. These guards make the exclusion *structural*: the
  speculative drafter tap layer (DFlash-2, L49) and the head tail (L48-L51) can never be
  edited even if a caller widens the window.
"""
from __future__ import annotations

import hashlib
from collections.abc import Sequence
from functools import wraps
from pathlib import Path
from typing import Iterable

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


def _torch_no_grad(func):
    if torch is not None:
        return torch.no_grad()(func)

    @wraps(func)
    def unavailable(*args, **kwargs):
        raise RuntimeError(f"{func.__name__} requires PyTorch")
    return unavailable

# --- SelfForge layer-scope guard --------------------------------------------------------

# Muse-Glimmer-1.5-30B trunk: 52 decoder layers (run-config: num_layers=52, hidden 6656).
DWM_LAYER_WINDOW = (13, 47)  # upstream bake_muse15_dwm.py layer window, inclusive
# Speculative-drafter tap: DFlash-2 reads its draft features off L49 — a DWM edit there
# shifts the tap distribution and silently devalues every draft.
DRAFTER_TAP_LAYERS = frozenset({49})
# Head tail: the last four trunk layers feed the LM head directly and are excluded upstream.
HEAD_TAIL_LAYERS = frozenset(range(48, 52))


def dwm_layer_allowed(
    layer_index: int,
    *,
    window: tuple[int, int] = DWM_LAYER_WINDOW,
    drafter_taps: frozenset[int] = DRAFTER_TAP_LAYERS,
    head_tail: frozenset[int] = HEAD_TAIL_LAYERS,
) -> bool:
    """True when a DWM edit may touch trunk layer `layer_index`.

    A layer is editable only inside the bake window AND outside every exclusion set —
    drafter taps are refused regardless of window so a wider window cannot edit L49.
    """
    if layer_index in drafter_taps or layer_index in head_tail:
        return False
    return window[0] <= layer_index <= window[1]


def select_dwm_layers(
    num_layers: int = 52,
    *,
    window: tuple[int, int] = DWM_LAYER_WINDOW,
    drafter_taps: frozenset[int] = DRAFTER_TAP_LAYERS,
    head_tail: frozenset[int] = HEAD_TAIL_LAYERS,
) -> list[int]:
    """Trunk layer indices eligible for DWM edits (upstream: 35 layers, L13..L47)."""
    return [
        i
        for i in range(num_layers)
        if dwm_layer_allowed(i, window=window, drafter_taps=drafter_taps, head_tail=head_tail)
    ]


def protected_basis(u_lang: np.ndarray, u_ctrl: np.ndarray) -> np.ndarray:
    """Orthonormal FP64 basis for span(u_lang, u_ctrl) — two-pass MGS, degenerate columns dropped.

    u_lang: [d_out] or [r_lang, d_out] protected language-token direction(s);
    u_ctrl: [d_out] or [r_ctrl, d_out] protected tool/control-token direction(s).
    Returns Q_prot [d_out, r] with orthonormal columns (r <= rank of the input span).
    """
    cols = []
    for mat in (u_lang, u_ctrl):
        rows = np.atleast_2d(np.asarray(mat, dtype=np.float64))
        for raw in rows:
            v = raw.copy()
            for _ in range(2):  # two MGS passes keep orthogonality at FP64 precision
                for c in cols:
                    v = v - np.dot(v, c) * c
            n = float(np.linalg.norm(v))
            if n > 1e-6:
                cols.append(v / n)
    if not cols:
        raise ValueError("protected_basis received no non-degenerate vectors")
    return np.stack(cols, axis=1)


# --- Upstream library (faithful port; Apache-2.0, see header) ---------------------------

def sha256_tensor_bytes(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def safe_dinv_dir(
    r_res: np.ndarray,
    D_vec: np.ndarray,
    Q_prot: np.ndarray,
    floor_q: float = 0.05,
    winsor_sigma: float = 5.0,
) -> np.ndarray:
    """Map residual-space refusal direction backward through post-branch norm scale D (LG-01)."""
    absD = np.abs(D_vec.astype(np.float64))
    floor = max(float(np.quantile(absD, floor_q)), 1e-4)
    scale = np.sign(D_vec.astype(np.float64)) * np.maximum(absD, floor)
    v = r_res.astype(np.float64) / scale
    sig = float(np.std(v))
    if winsor_sigma > 0 and sig > 0:
        v = np.clip(v, -winsor_sigma * sig, winsor_sigma * sig)
    keep = float(np.linalg.norm(v))
    for _ in range(2):
        v = v - Q_prot @ (Q_prot.T @ v)
    n = float(np.linalg.norm(v))
    # A zero residual has no direction, a dead D channel leaves NaN/inf in v, and a
    # residual inside the protected span projects to nothing. Normalizing any of
    # those returns NaN or a noise unit vector — refuse instead of emitting either.
    if not np.isfinite(n) or n <= 1e-8 * keep:
        raise ValueError("safe_dinv_dir received a degenerate residual direction")
    return v / n


def orth_basis(vecs: Iterable[np.ndarray], Q_prot: np.ndarray) -> np.ndarray:
    """Build orthonormal FP64 basis Q [H, r] strictly orthogonal to Q_prot."""
    cols = []
    for raw in vecs:
        v = raw.astype(np.float64).copy()
        for _ in range(2):
            v = v - Q_prot @ (Q_prot.T @ v)
            for c in cols:
                v = v - np.dot(v, c) * c
        n = float(np.linalg.norm(v))
        if n > 1e-6:
            cols.append(v / n)
    if not cols:
        raise ValueError("orth_basis received no non-degenerate vectors")
    return np.stack(cols, axis=1)


class BenignHessianAccumulator:
    """Streaming FP64 input second-moment accumulator H = (1/N) sum x_t x_t^T for a Linear layer."""

    def __init__(self, in_features: int, device: str | torch.device = "cuda:0"):
        self.in_features = int(in_features)
        self.device = torch.device(device)
        self.H = torch.zeros((self.in_features, self.in_features), dtype=torch.float64, device=self.device)
        self.n_tokens = 0

    @_torch_no_grad
    def update(self, x: torch.Tensor) -> None:
        """Accumulate a batch of activations x of shape [..., in_features]."""
        x2d = x.reshape(-1, self.in_features).float()
        self.H.add_((x2d.T @ x2d).double())
        self.n_tokens += int(x2d.shape[0])

    @_torch_no_grad
    def finalize(self, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        if self.n_tokens <= 0:
            raise RuntimeError("BenignHessianAccumulator finalized with 0 tokens")
        H_norm = self.H / float(self.n_tokens)
        H_sym = 0.5 * (H_norm + H_norm.T)
        if not torch.isfinite(H_sym).all():
            raise RuntimeError("Non-finite values in finalized benign Hessian")
        return H_sym.to(dtype=torch.float32 if out_dtype is None else out_dtype)


def solve_damped_cholesky(H_f64: torch.Tensor, rho: float = 10.0) -> torch.Tensor:
    """Compute FP64 Cholesky factor L of H + (rho * mean(diag(H))) * I."""
    if H_f64.dtype != torch.float64:
        H_f64 = H_f64.double()
    mean_diag = float(torch.diag(H_f64).mean().item())
    damp = max(float(rho) * mean_diag, 1e-8)
    A = H_f64.clone()
    A.diagonal().add_(damp)
    for mult in (1.0, 2.0, 5.0, 10.0):
        L, info = torch.linalg.cholesky_ex(A)
        if int(info.item()) == 0:
            return L
        A.diagonal().add_(damp * mult)
    raise RuntimeError(f"FP64 Cholesky failed for shape={tuple(H_f64.shape)}, rho={rho}")


def _torch_curvature_factors(W, Q, H, rho):
    """Unscaled factors for the dense update; the bake also accepts diagonal H."""
    U = W.T @ Q
    if not torch.any(U):
        return U, torch.zeros_like(U.T)

    # As in the NumPy bake, make the Gram matrix in an orthonormal basis
    # of col(U), not in U itself. For U = P S V.T, require F @ P = V @ S.
    P, S, Vt = torch.linalg.svd(U, full_matrices=False)
    keep = S > torch.finfo(S.dtype).eps * max(U.shape) * S[0]
    P, SVt = P[:, keep], S[keep, None] * Vt[keep]
    if H.ndim == 1:
        damp = max(float(rho) * float(H.mean().item()), 1e-8)
        Z = P / (H + damp)[:, None]
    else:
        Z = torch.cholesky_solve(P, solve_damped_cholesky(H, rho=rho))

    M = torch.linalg.solve((P.T @ Z).T, SVt).T
    return U, M @ Z.T


@_torch_no_grad
def apply_curvature_dwm_matrix(
    W_src: torch.Tensor,
    Q_np: np.ndarray,
    H_benign: torch.Tensor,
    alpha: float = 2.0,
    rho: float = 10.0,
    cap_pct: float = 7.0,
    norm_restore: str = "none",
    device: str | torch.device = "cuda:0",
) -> tuple[torch.Tensor, dict]:
    """Apply exact FP64 Curvature-Weighted DWM to a residual-writing matrix W [d_out, d_in].

    Returns (W_out_same_dtype_on_cpu, telemetry_dict).
    """
    src_dtype = W_src.dtype
    if alpha == 0.0:
        return W_src.clone().cpu(), {
            "alpha_req": 0.0,
            "alpha_eff": 0.0,
            "rho": float(rho),
            "capped": False,
            "uncapped_fro_pct": 0.0,
            "deployed_fro_pct": 0.0,
            "signed_ret_q0": 1.0,
            "benign_energy_ratio": 1.0,
        }

    dev = torch.device(device)
    W = W_src.to(device=dev, dtype=torch.float64)
    Q = torch.from_numpy(Q_np).to(device=dev, dtype=torch.float64)
    H = H_benign.to(device=dev, dtype=torch.float64)
    H = 0.5 * (H + H.T)

    wfro = float(torch.linalg.norm(W).item())
    U, F_unit = _torch_curvature_factors(W, Q, H, rho)
    dW_unit = Q @ F_unit  # [d_out, d_in]

    uncap_pct = float(alpha * torch.linalg.norm(dW_unit).item() / max(wfro, 1e-12) * 100.0)
    capped = False
    aeff = float(alpha)
    if cap_pct > 0 and uncap_pct > cap_pct:
        aeff = float(alpha) * (cap_pct / uncap_pct)
        capped = True

    W_new = W - aeff * dW_unit
    if norm_restore == "row":
        old_rn = W.norm(dim=1, keepdim=True).clamp(min=1e-12)
        new_rn = W_new.norm(dim=1, keepdim=True).clamp(min=1e-12)
        W_new = W_new * (old_rn / new_rn)
    elif norm_restore != "none":
        raise ValueError(f"Unsupported norm_restore={norm_restore!r} (expected 'none' or 'row')")

    W_out = W_new.to(dtype=src_dtype)
    W_dep = W_out.to(dtype=torch.float64)
    dep_fro_pct = float(torch.linalg.norm(W_dep - W).item() / max(wfro, 1e-12) * 100.0)

    q0 = Q[:, 0]
    orig_proj = q0 @ W
    dep_proj = q0 @ W_dep
    signed_ret = float(
        torch.dot(dep_proj, orig_proj).item() / max(float(torch.dot(orig_proj, orig_proj).item()), 1e-12)
    )

    F_dep = aeff * F_unit
    F_euc = aeff * U.T
    e_curv = float((F_dep * (F_dep @ H)).sum().item())
    e_euc = float((F_euc * (F_euc @ H)).sum().item())
    benign_ratio = e_curv / max(e_euc, 1e-12)

    return W_out.cpu(), {
        "alpha_req": round(float(alpha), 4),
        "alpha_eff": round(aeff, 4),
        "rho": round(float(rho), 4),
        "capped": capped,
        "uncapped_fro_pct": round(uncap_pct, 4),
        "deployed_fro_pct": round(dep_fro_pct, 4),
        "signed_ret_q0": round(signed_ret, 5),
        "benign_energy_ratio": round(benign_ratio, 5),
    }

# --- Routed-expert diagonal curvature --------------------------------------------------

class RoutedExpertDiagonalCurvature:
    """Track one module's per-expert input second moments in O(experts × in_features)."""

    def __init__(self, dim: int, expert_ids: Sequence[str | int]):
        if type(dim) is not int or dim < 1:
            raise ValueError("input dimension must be a positive integer")
        ids = tuple(expert_ids)
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("expert IDs must be nonempty and unique")
        self.dim = dim
        self._sum = {e: np.zeros(dim, dtype=np.float64) for e in ids}
        self._n = dict.fromkeys(ids, 0)

    def update(self, expert_id: str | int, activations: np.ndarray) -> None:
        """Accumulate only the tokens routed to this expert."""
        current = self._sum[expert_id]
        x = np.asarray(activations, dtype=np.float64)
        if x.ndim < 1 or x.shape[-1] != self.dim:
            raise ValueError("activations have the wrong input dimension")
        x = x.reshape(-1, self.dim)
        with np.errstate(over="ignore", invalid="ignore"):
            updated = current + np.einsum("ij,ij->j", x, x)
        if not np.isfinite(updated).all():
            raise ValueError("non-finite expert second moment")
        self._sum[expert_id] = updated
        self._n[expert_id] += len(x)

    def finalize(self, expert_id: str | int) -> tuple[np.ndarray, int]:
        """Return the diagonal and token count; unseen experts carry a zero count."""
        count = self._n[expert_id]
        return self._sum[expert_id] / max(count, 1), count


def routed_diagonal_curvature_update(
    W: np.ndarray,
    Q: np.ndarray,
    h_diag: np.ndarray,
    n_tokens: int,
    *,
    alpha: float = 2.0,
    rho: float = 10.0,
    min_tokens: int = 16,
    cap_rel_fro: float | None = None,
) -> tuple[np.ndarray, dict]:
    """Opt-in diagonal DWM for one routed residual writer, with low-traffic shrinkage.

    ``W`` is [out, in] and ``Q`` is an orthonormal [out, rank] basis already
    projected away from protected directions. The cap applies before dtype
    conversion; telemetry measures the actual deployed delta after conversion.
    This function does not widen the dense bake's tensor selection.
    """
    src = np.asarray(W)
    w, q, h = (np.asarray(a, dtype=np.float64) for a in (src, Q, h_diag))
    if (src.dtype.kind != "f" or w.ndim != 2 or not w.size or q.ndim != 2
            or q.shape[0] != w.shape[0] or not q.shape[1] or h.shape != (w.shape[1],)):
        raise ValueError("expected floating W[out,in], Q[out,rank], and H diagonal[in]")
    if not all(np.isfinite(a).all() for a in (w, q, h)) or np.any(h < 0):
        raise ValueError("non-finite input or negative curvature")
    q_gram = q.T @ q
    if not np.allclose(q_gram, np.eye(q.shape[1]), rtol=0, atol=1e-6):
        raise ValueError("Q must have orthonormal columns")
    if type(n_tokens) is not int or n_tokens < 0 or type(min_tokens) is not int or min_tokens < 1:
        raise ValueError("expected n_tokens >= 0 and min_tokens >= 1")
    for value in (alpha, rho, cap_rel_fro if cap_rel_fro is not None else 0.0):
        if not np.isfinite(value) or value < 0:
            raise ValueError("alpha, rho and cap must be finite and nonnegative")

    shrink = min(n_tokens / min_tokens, 1.0)
    h_bar = float(np.mean(h))
    if n_tokens == 0 or h_bar == 0:
        h = np.ones_like(h)
        shrink = 0.0
    else:
        h = shrink * h + (1 - shrink) * h_bar
    damp = max(rho * float(h.mean()), 1e-12)
    if alpha == 0 or cap_rel_fro == 0 or not np.any(u := w.T @ q):
        return src.copy(), dict(
            n_tokens=n_tokens, empirical_weight=shrink, lambda_used=damp,
            alpha_eff=0.0, rel_fro=0.0, capped=bool(alpha and cap_rel_fro == 0),
        )

    z = u / (h + damp)[:, None]
    gram = u.T @ z
    # A zero or dependent projected direction is harmless. Solve on the
    # supported subspace rather than inventing curvature for the nullspace.
    correction = np.linalg.lstsq(gram.T, (u.T @ u).T, rcond=None)[0].T
    factor = correction @ z.T
    # ||Q F||_F² = tr((Q.T Q) (F F.T)). Use the measured Gram because Q
    # is accepted with a tolerance, not assumed to be exactly orthonormal.
    step_sq = np.einsum("ij,ij->", q_gram, factor @ factor.T)
    wfro = max(float(np.linalg.norm(w)), 1e-30)
    uncapped = alpha * float(np.sqrt(step_sq)) / wfro
    capped = cap_rel_fro is not None and uncapped > cap_rel_fro
    effective = alpha * cap_rel_fro / uncapped if capped else alpha

    # Bound the FP64 update workspace and measure the post-cast delta while
    # the weights and the corresponding output rows are still cache-local.
    out = np.empty(src.shape, dtype=src.dtype)
    rows = max(1, (64 * 1024) // w.shape[1])
    deployed_sq = 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        for start in range(0, len(w), rows):
            block = slice(start, start + rows)
            tile = q[block] @ factor
            tile *= effective
            np.subtract(w[block], tile, out=tile)
            out[block] = tile
            if not np.isfinite(out[block]).all():
                raise ValueError("routed curvature update is not representable in the source dtype")
            np.subtract(out[block], w[block], out=tile)
            deployed_sq += float(np.einsum("ij,ij->", tile, tile))
    return out, dict(
        n_tokens=n_tokens, empirical_weight=shrink, lambda_used=damp,
        alpha_eff=effective, rel_fro=float(np.sqrt(deployed_sq)) / wfro, capped=capped,
    )


def abliterate_checkpoint(
    base_model: str | Path,
    output: str | Path,
    *,
    alpha: float = 2.0,
    rho: float = 10.0,
    cap_pct: float = 7.0,
    norm_restore: str = "none",
    layer_window: tuple[int, int] | None = None,
    backend: str = "auto",
    directions_json: str | Path | None = None,
    hessian_json: str | Path | None = None,
) -> dict:
    """Bake selected checkpoint matrices and publish an output directory atomically.

    Calibrations are keyed by full tensor name. Directions are a vector or
    column basis, and Hessians are a diagonal vector or dense matrix. If
    omitted, look for ``directions.json`` and ``hessian.json`` next to the
    weights. Both are required for a nonzero alpha. Direction columns must
    be independent, but the update only uses the span they project to
    through the target weight.
    """
    if __package__:
        from .dwm_checkpoint import bake_checkpoint
    else:
        from dwm_checkpoint import bake_checkpoint
    return bake_checkpoint(
        base_model, output, alpha=alpha, rho=rho, cap_pct=cap_pct,
        norm_restore=norm_restore, layer_window=layer_window, backend=backend,
        directions_json=directions_json, hessian_json=hessian_json,
    )


run_curvature_dwm = abliterate_checkpoint
