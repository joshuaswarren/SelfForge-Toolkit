"""Checkpoint souping: DARE, TIES, SLERP and their stability bounds.

All functions operate on *task vectors* (fine-tuned weights minus base
weights), given as NumPy arrays of any shape. For LoRA adapters the task
vector of a module is the product ``B @ A``; see :func:`factor_average_bias`
for what goes wrong when the factors are averaged instead.

References: DARE (Yu et al. 2024, "Language Models are Super Mario"),
TIES (Yadav et al. 2023), model soups (Wortsman et al. 2022).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


# --------------------------------------------------------------------------
# DARE: drop and rescale
# --------------------------------------------------------------------------
def dare(
    delta: np.ndarray,
    drop_rate: float,
    rng: np.random.Generator,
    rescale: bool = True,
) -> np.ndarray:
    """Zero each entry with probability ``drop_rate`` and rescale the rest by ``1/(1-p)``.

    The result is unbiased: ``E[dare(delta)] = delta``.
    """
    if not 0.0 <= drop_rate < 1.0:
        raise ValueError("drop_rate must be in [0, 1)")
    keep = rng.random(delta.shape) >= drop_rate
    return delta * keep / (1.0 - drop_rate) if rescale else delta * keep


def dare_relative_error(drop_rate: float) -> float:
    """Exact root-mean-square Frobenius error: ``||dare(d)-d||_F / ||d||_F = sqrt(p/(1-p))``.

    Each entry's error has variance ``d_ij^2 p/(1-p)``, whatever the matrix.
    """
    return float(np.sqrt(drop_rate / (1.0 - drop_rate)))


def dare_spectral_noise_uniform(
    fro_norm: float,
    d_out: int,
    d_in: int,
    drop_rate: float,
) -> float:
    """Spectral norm of the DARE perturbation if ``delta``'s energy were spread evenly.

    With every entry of equal magnitude the perturbation has entry variance
    ``p/(1-p) * ||delta||_F^2/(d_out d_in)`` and spectral norm about
    ``sigma (sqrt(d_out) + sqrt(d_in))``. Real low-rank task vectors have
    uneven rows and columns, so this is a *lower* estimate: in simulation the
    measured norm was 1.03x to 1.75x larger, most at small rank. Use
    :func:`dare_spectral_noise_bound` for a safe value.
    """
    sigma = dare_relative_error(drop_rate) * fro_norm / np.sqrt(d_out * d_in)
    return float(sigma * (np.sqrt(d_out) + np.sqrt(d_in)))


def dare_spectral_noise_bound(delta: np.ndarray, drop_rate: float) -> float:
    """Leading-order bound on the spectral norm of the DARE perturbation.

    The perturbation has independent zero-mean entries with standard deviation
    ``sqrt(p/(1-p)) |delta_ij|``. For such matrices the spectral norm is, to
    leading order, at most the largest row norm plus the largest column norm
    of the standard-deviation profile (Bandeira & van Handel 2016):

        ||dare(delta) - delta||_2  <~  sqrt(p/(1-p)) * (max_i ||delta_i.||_2 + max_j ||delta_.j||_2)
    """
    rows = np.linalg.norm(delta, axis=1).max()
    cols = np.linalg.norm(delta, axis=0).max()
    return float(dare_relative_error(drop_rate) * (rows + cols))


def row_col_coherence(delta: np.ndarray) -> float:
    """``kappa >= 1``: ratio of :func:`dare_spectral_noise_bound` to the even-spread value."""
    d_out, d_in = delta.shape
    fro = np.linalg.norm(delta)
    even = fro * (np.sqrt(d_out) + np.sqrt(d_in)) / np.sqrt(d_out * d_in)
    return float((np.linalg.norm(delta, axis=1).max() + np.linalg.norm(delta, axis=0).max()) / even)


def dare_max_drop_rate(
    rank: int,
    d_out: int,
    d_in: int,
    tolerance: float = 0.25,
    coherence: float = 1.0,
) -> float:
    """Largest drop rate keeping the DARE noise below ``tolerance`` times the signal.

    A rank-``r`` task vector has top singular value at least ``||delta||_F/sqrt(r)``.
    Requiring the noise bound to stay below ``tolerance`` times that gives

        p/(1-p) <= tolerance^2 * d_out * d_in / (r * kappa^2 * (sqrt(d_out) + sqrt(d_in))^2)

    ``coherence`` is ``kappa`` from :func:`row_col_coherence`; 1 is the
    even-spread ideal and overstates the safe rate (measured ``kappa`` for
    random rank-8 factors was about 1.8). For a concrete task vector prefer
    :func:`dare_max_drop_rate_for`.
    """
    t = tolerance ** 2 * d_out * d_in / (rank * coherence ** 2 * (np.sqrt(d_out) + np.sqrt(d_in)) ** 2)
    return float(t / (1.0 + t))


def dare_max_drop_rate_for(
    delta: np.ndarray,
    tolerance: float = 0.25,
    signal_rank: int = 1,
) -> float:
    """Largest drop rate whose noise bound stays below ``tolerance`` times a singular value of ``delta``.

    ``signal_rank = 1`` protects the top singular direction; ``signal_rank = r``
    protects the weakest of the top ``r`` directions (stricter).
    """
    sv = np.linalg.svd(delta, compute_uv=False)[signal_rank - 1]
    rows = np.linalg.norm(delta, axis=1).max()
    cols = np.linalg.norm(delta, axis=0).max()
    t = (tolerance * sv / (rows + cols)) ** 2
    return float(t / (1.0 + t))


# --------------------------------------------------------------------------
# TIES: trim, elect sign, disjoint merge
# --------------------------------------------------------------------------
def trim(delta: np.ndarray, density: float) -> np.ndarray:
    """Keep the ``density`` fraction of entries with largest magnitude."""
    if density >= 1.0:
        return delta.copy()
    k = int(np.ceil(density * delta.size))
    if k <= 0:
        return np.zeros_like(delta)
    thresh = np.partition(np.abs(delta).ravel(), delta.size - k)[delta.size - k]
    return np.where(np.abs(delta) >= thresh, delta, 0.0)


def ties_merge(
    deltas: Sequence[np.ndarray],
    density: float = 0.2,
    weights: Sequence[float] | None = None,
    scale: float = 1.0,
) -> np.ndarray:
    """TIES-merging of task vectors.

    1. trim each task vector to its top ``density`` entries by magnitude;
    2. elect a sign per entry from the sign of the weighted sum;
    3. average, per entry, only the task vectors that agree with the elected sign.
    """
    w = np.ones(len(deltas)) if weights is None else np.asarray(weights, dtype=np.float64)
    stack = np.stack([wi * trim(d, density) for wi, d in zip(w, deltas)])
    elected = np.sign(stack.sum(0))
    agree = (np.sign(stack) == elected) & (stack != 0)
    denom = (agree * w.reshape(-1, *[1] * (stack.ndim - 1))).sum(0)
    merged = np.where(denom > 0, (stack * agree).sum(0) / np.maximum(denom, 1e-12), 0.0)
    return scale * merged


def dare_ties(
    deltas: Sequence[np.ndarray],
    drop_rate: float,
    rng: np.random.Generator,
    weights: Sequence[float] | None = None,
    scale: float = 1.0,
) -> np.ndarray:
    """DARE sparsification followed by TIES sign election and disjoint merge (no magnitude trim)."""
    return ties_merge([dare(d, drop_rate, rng) for d in deltas], density=1.0, weights=weights, scale=scale)


def sign_agreement_probability(cosine_val: float) -> float:
    """Chance two jointly Gaussian task-vector entries share a sign: ``1 - arccos(rho)/pi``."""
    return float(1.0 - np.arccos(np.clip(cosine_val, -1.0, 1.0)) / np.pi)


def sign_conflict_rate(deltas: Sequence[np.ndarray]) -> float:
    """Share of entries (non-zero in at least two task vectors) whose signs disagree."""
    signs = np.sign(np.stack(deltas))
    active = (signs != 0).sum(0) >= 2
    conflict = (signs.max(0) > 0) & (signs.min(0) < 0)
    return float(conflict[active].mean()) if active.any() else 0.0


# --------------------------------------------------------------------------
# SLERP
# --------------------------------------------------------------------------
def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.vdot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300))


def slerp(a: np.ndarray, b: np.ndarray, t: float, eps: float = 1e-6) -> np.ndarray:
    """Spherical interpolation of directions with linear interpolation of norms.

    Falls back to linear interpolation when the angle is below ``eps`` (the
    ``1/sin`` factor loses precision) and raises for antipodal inputs, where
    the great circle is not unique.
    """
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return (1 - t) * a + t * b
    omega = float(np.arccos(np.clip(np.vdot(a, b) / (na * nb), -1.0, 1.0)))
    if omega < eps:
        return (1 - t) * a + t * b
    if np.pi - omega < eps:
        raise ValueError("antipodal inputs: SLERP is undefined")
    direction = (np.sin((1 - t) * omega) * a / na + np.sin(t * omega) * b / nb) / np.sin(omega)
    return ((1 - t) * na + t * nb) * direction


def lerp_norm_factor(cos_omega: float, t: float = 0.5) -> float:
    """Norm of a linear interpolant of two unit vectors; ``cos(omega/2)`` at the midpoint.

    SLERP keeps this at 1. The factor is the amount by which plain averaging
    shrinks the merged task vector.
    """
    return float(np.sqrt((1 - t) ** 2 + t ** 2 + 2 * t * (1 - t) * cos_omega))


def mean_norm_factor(k: int, cos_omega: float) -> float:
    """Norm of the mean of ``k`` unit vectors with common pairwise cosine: ``sqrt((1+(k-1)c)/k)``."""
    return float(np.sqrt((1.0 + (k - 1) * cos_omega) / k))


def slerp_condition_number(omega: float) -> float:
    """Amplification ``1/sin(omega)`` of input rounding error in SLERP."""
    return float(1.0 / np.sin(omega))


def sequential_slerp(
    vectors: Sequence[np.ndarray],
    weights: Sequence[float] | None = None,
) -> np.ndarray:
    """Fold SLERP over the checkpoints in the given order (running weighted merge).

    This is how multi-checkpoint SLERP is usually implemented. It depends on
    the order; :func:`spherical_mean` does not.
    """
    w = np.ones(len(vectors)) if weights is None else np.asarray(weights, dtype=np.float64)
    acc, acc_w = vectors[0], w[0]
    for v, wi in zip(vectors[1:], w[1:]):
        acc = slerp(acc, v, wi / (acc_w + wi))
        acc_w += wi
    return acc


def spherical_mean(
    vectors: Sequence[np.ndarray],
    weights: Sequence[float] | None = None,
    iters: int = 50,
    eps: float = 1e-6,
) -> np.ndarray:
    """Order-independent merge: Karcher mean of directions, weighted mean of norms.

    Zero-norm inputs are omitted from the direction mean while still entering
    the weighted norm mean (matching :func:`slerp`); if every weighted input
    has zero norm, a zero array is returned. Raises ``ValueError`` when the
    non-zero directions cancel or are antipodal.
    """
    if not vectors:
        raise ValueError("vectors must be non-empty")
    w = np.ones(len(vectors), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (len(vectors),) or np.any(w < 0.0) or float(w.sum()) <= 0.0:
        raise ValueError("weights must be non-negative with a positive sum")
    w = w / w.sum()
    shape = vectors[0].shape
    norms = np.array([float(np.linalg.norm(v)) for v in vectors], dtype=np.float64)
    target_norm = float(w @ norms)
    nz_mask = (norms > 0.0) & (w > 0.0)
    if not np.any(nz_mask):
        return np.zeros(shape, dtype=np.float64)

    w_nz = w[nz_mask]
    w_nz = w_nz / w_nz.sum()
    units = np.stack([np.asarray(vectors[i], dtype=np.float64).ravel() / norms[i] for i in np.flatnonzero(nz_mask)])
    if len(units) == 1:
        return (target_norm * units[0]).reshape(shape)
    if len(units) == 2:
        omega = float(np.arccos(np.clip(units[0] @ units[1], -1.0, 1.0)))
        if np.pi - omega < eps:
            raise ValueError("antipodal inputs: spherical mean is undefined")

    mu = (w_nz[:, None] * units).sum(0)
    mu_norm = float(np.linalg.norm(mu))
    if mu_norm < 1e-12:
        raise ValueError("antipodal or cancelling inputs: spherical mean is undefined")
    mu /= mu_norm
    for _ in range(iters):
        cosines = np.clip(units @ mu, -1.0, 1.0)
        if np.any(cosines <= -1.0 + 1e-12):
            raise ValueError("antipodal inputs: spherical mean is undefined")
        theta = np.arccos(cosines)
        perp = units - cosines[:, None] * mu
        perp_norm = np.linalg.norm(perp, axis=1)
        logs = np.where(
            perp_norm[:, None] > 1e-15,
            perp * (theta / np.maximum(perp_norm, 1e-15))[:, None],
            0.0,
        )
        step = (w_nz[:, None] * logs).sum(0)
        size = float(np.linalg.norm(step))
        if size < 1e-14:
            break
        mu = np.cos(size) * mu + np.sin(size) * step / size
    return (target_norm * mu).reshape(shape)


# --------------------------------------------------------------------------
# Soup stability
# --------------------------------------------------------------------------
def soup_gain_quadratic(thetas: Sequence[np.ndarray], hessian: np.ndarray) -> float:
    """Exact loss advantage of the uniform soup over the average member in a quadratic basin.

    For ``L(theta) = L* + (theta-theta*)^T H (theta-theta*) / 2`` and any
    checkpoints ``theta_k`` with mean ``theta_bar``:

        mean_k L(theta_k) - L(theta_bar) = (1/2K) sum_k (theta_k-theta_bar)^T H (theta_k-theta_bar) >= 0
    """
    stack = np.stack([t.ravel() for t in thetas])
    centred = stack - stack.mean(0)
    return float(0.5 * np.einsum("ki,ij,kj->", centred, hessian, centred) / len(thetas))


def effective_checkpoints(k: int, error_correlation: float) -> float:
    """``K_eff = K / (1 + (K-1) rho)`` independent checkpoints' worth of averaging.

    Checkpoints from one training run share most of their error, so ``rho`` is
    close to 1 and extra checkpoints add little.
    """
    return float(k / (1.0 + (k - 1) * error_correlation))


def expected_soup_gain(k: int, error_correlation: float, noise_loss: float) -> float:
    """Expected loss removed by souping ``K`` checkpoints.

    ``noise_loss = tr(H Sigma)/2`` is the part of one checkpoint's excess loss
    that comes from its zero-mean error (covariance ``Sigma``); a bias shared
    by all checkpoints is untouched. Gain = ``noise_loss * (1 - 1/K_eff)``.
    """
    return float(noise_loss * (1.0 - 1.0 / effective_checkpoints(k, error_correlation)))


def loss_barrier(member_losses: Sequence[float], soup_loss: float) -> float:
    """Soup loss minus the mean member loss. Positive means the soup left the basin.

    Convexity along the segments between members guarantees a non-positive
    barrier (Jensen), so a positive value is a direct stability violation.
    """
    return float(soup_loss - np.mean(member_losses))


def cubic_safe_radius(dispersion_gain: float, third_derivative_bound: float) -> float:
    """Ball radius ``R`` around ``theta*`` within which soup gain survives cubic curvature.

    With ``|D^3 L| <= M3`` and every checkpoint inside ``||theta_k - theta*|| <= R``
    (which also implies ``||theta_bar - theta*|| <= R``), both the mean member
    cubic remainder and the soup-mean cubic remainder are bounded by ``M3 R^3 / 6``,
    so the total cubic perturbation to ``mean_k L(theta_k) - L(theta_bar)`` is at
    most ``M3 R^3 / 3``. Non-negative gain is guaranteed while
    ``max_k ||theta_k - theta*|| <= (3 * dispersion_gain / M3)^(1/3)``.
    """
    if dispersion_gain < 0.0:
        raise ValueError("dispersion_gain must be non-negative")
    if third_derivative_bound <= 0.0:
        raise ValueError("third_derivative_bound must be positive")
    return float((3.0 * dispersion_gain / third_derivative_bound) ** (1.0 / 3.0))


def factor_average_bias(
    b_list: Sequence[np.ndarray],
    a_list: Sequence[np.ndarray],
) -> np.ndarray:
    """Error of averaging LoRA factors instead of products.

        mean_k(B_k A_k) - mean(B) mean(A) = (1/K) sum_k (B_k - B_bar)(A_k - A_bar)

    The right-hand side is returned. It vanishes only when the factor
    deviations are uncorrelated, and is unbounded across runs whose factors
    differ by a gauge transform ``B G``, ``G^-1 A``.
    """
    b_bar, a_bar = np.mean(b_list, axis=0), np.mean(a_list, axis=0)
    return sum((b - b_bar) @ (a - a_bar) for b, a in zip(b_list, a_list)) / len(b_list)
