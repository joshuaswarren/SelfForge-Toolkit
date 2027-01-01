"""Information-theoretic LoRA rank sizing and layer selection.

Model (stated assumptions, all testable on real gradients)
----------------------------------------------------------
For one adapted weight matrix ``W`` of shape ``(d_out, d_in)`` write the
held-out code length per token, in nats, as a local quadratic in the update,
expressed in Fisher-whitened (K-FAC) coordinates ``Theta``:

    dL(Theta) = -<M, Theta> + 0.5 * ||Theta||_F^2

``M`` is the whitened population mean-score matrix: the natural-gradient step
that the infinite-data limit would take. Its singular values ``sigma_i`` are
the learnable directions; direction ``i`` is worth ``sigma_i^2 / 2`` nats per
token. With ``n_eff`` effectively independent tokens the empirical matrix is

    M_hat = M + Z / sqrt(n_eff),      Z_ij iid, unit variance.

This is the spiked random-matrix model. With ``q = max(d_out, d_in)``,
``beta = min/max`` and normalised spike ``x_i = sigma_i * sqrt(n_eff / q)``
(Benaych-Georges & Nadakuditi 2012; Gavish & Donoho 2014):

* direction ``i`` is detectable iff ``x_i > beta**0.25``, i.e. iff the dataset
  holds more than ``sqrt(d_out*d_in) / (2 ln 2)`` bits along it;
* its empirical singular value is ``y_i = sqrt((x_i+1/x_i)(x_i+beta/x_i))``;
* the aligned signal is ``a_i = x_i*y_i*cos_i = x_i^2 - beta/x_i^2``.

A trained adapter is modelled as a spectral filter: it keeps the top ``r``
empirical directions of each selected layer and shrinks them by one shared
factor ``c`` (the effect of learning rate, epochs and early stopping, tuned
once for the whole adapter). Its held-out gain is

    G(S, r, c) = c * A - 0.5 * c^2 * E,
    A = sum of a_i over kept directions,  E = sum of y_i^2 over kept directions

so ``c* = A/E`` and ``G* = A^2 / (2E)``. Maximising over the layer set gives
an exact threshold rule: keep layer ``l`` iff ``A_l / E_l > c*/2``.

Units: gains are returned in bits over a held-out set the size of the training
set ("train-set-equivalent bits"); divide by ``n_eff`` for bits per token.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

LN2 = float(np.log(2.0))
DEFAULT_BITS_PER_PARAM = 3.6  # Morris et al. 2025 (arXiv:2505.24832), GPT-style models


# --------------------------------------------------------------------------
# LoRA bookkeeping and the capacity lower bound
# --------------------------------------------------------------------------
def lora_param_count(d_out: int, d_in: int, r: int) -> int:
    """Stored parameters of one rank-``r`` adapter ``B @ A``."""
    return r * (d_out + d_in)


def lora_degrees_of_freedom(d_out: int, d_in: int, r: int) -> int:
    """Dimension of the set of rank-``r`` matrices: ``r(d_out+d_in-r)``.

    ``B @ A`` is unchanged by ``B -> B G``, ``A -> G^-1 A``, which removes
    ``r^2`` of the stored parameters.
    """
    r = min(r, d_out, d_in)
    return r * (d_out + d_in - r)


def capacity_min_rank(
    reducible_bits: float,
    module_shapes: Sequence[tuple[int, int]],
    n_layers: int,
    bits_per_param: float = DEFAULT_BITS_PER_PARAM,
) -> int:
    """Smallest uniform rank whose storage capacity covers ``reducible_bits``.

    ``module_shapes`` lists ``(d_out, d_in)`` for the adapted modules of one
    layer. This is a necessary condition only: it says the adapter *could*
    store the information, not that training will find it.
    """
    if not module_shapes:
        raise ValueError("module_shapes must be non-empty")
    if reducible_bits <= 0:
        return 0
    r_max = max(min(do, di) for do, di in module_shapes)
    for r in range(1, r_max + 1):
        dof = n_layers * sum(lora_degrees_of_freedom(do, di, r) for do, di in module_shapes)
        if dof * bits_per_param >= reducible_bits:
            return r
    raise ValueError("even full-rank adapters cannot store the requested bits")


def detectability_threshold_bits(d_out: int, d_in: int) -> float:
    """Bits a dataset must hold along one singular direction to detect it.

    ``I_i = n_eff * sigma_i^2 / (2 ln 2) > sqrt(d_out * d_in) / (2 ln 2)``.
    """
    return float(np.sqrt(d_out * d_in) / (2.0 * LN2))


def hard_threshold_break_even_bits(d_out: int, d_in: int) -> float:
    """Bits along a direction above which fitting it *without shrinkage* helps.

    From ``x^4 - (1+beta) x^2 - 3 beta = 0``; for square matrices ``x^2 = 3``
    (empirical singular value ``4/sqrt(3)``, Gavish & Donoho 2014).
    """
    q, m = max(d_out, d_in), min(d_out, d_in)
    beta = m / q
    x2 = 0.5 * ((1 + beta) + np.sqrt((1 + beta) ** 2 + 12 * beta))
    return float(x2 * q / (2.0 * LN2))


def rank_budget(effective_reducible_bits: float, d_out: int, d_in: int) -> int:
    """Upper bound on the total number of detectable directions.

    ``effective_reducible_bits`` is the dataset's reducible code length
    rescaled to independent tokens (``n_eff / n_tokens`` times the raw value).
    Each detectable direction needs at least the threshold, so no allocation
    of that information can exceed this count.
    """
    return int(effective_reducible_bits // detectability_threshold_bits(d_out, d_in))


# --------------------------------------------------------------------------
# Spiked-model formulas (Gavish-Donoho normalisation: noise entries 1/q)
# --------------------------------------------------------------------------
def bulk_edge(beta: float) -> float:
    return 1.0 + np.sqrt(beta)


def spike_forward(x, beta: float):
    """Empirical singular value ``y`` and aligned signal ``a = x*y*cos``.

    Below the detection threshold ``y`` is the bulk edge and ``a = 0``.
    """
    x = np.asarray(x, dtype=np.float64)
    det = x > beta ** 0.25
    xs = np.where(det, x, 1.0)
    y = np.where(det, np.sqrt((xs + 1.0 / xs) * (xs + beta / xs)), bulk_edge(beta))
    a = np.where(det, xs ** 2 - beta / xs ** 2, 0.0)
    return y, a


def spike_inverse(y, beta: float):
    """Population spike ``x`` from an empirical singular value (0 inside the bulk)."""
    y = np.asarray(y, dtype=np.float64)
    t = y ** 2 - beta - 1.0
    disc = t ** 2 - 4.0 * beta
    ok = (y > bulk_edge(beta)) & (disc > 0)
    x2 = np.where(ok, 0.5 * (t + np.sqrt(np.where(ok, disc, 0.0))), 0.0)
    return np.sqrt(x2)


@lru_cache(maxsize=512)
def _mp_cdf_grid(beta_key: int) -> tuple[np.ndarray, np.ndarray]:
    beta = beta_key / 1e6
    lo, hi = (1 - np.sqrt(beta)) ** 2, (1 + np.sqrt(beta)) ** 2
    # cosine-spaced cell edges resolve the square-root behaviour at both ends
    edges = lo + (hi - lo) * 0.5 * (1 - np.cos(np.linspace(0.0, np.pi, 200_001)))
    mid = 0.5 * (edges[1:] + edges[:-1])
    dens = np.sqrt(np.maximum((hi - mid) * (mid - lo), 0.0)) / (2 * np.pi * beta * mid)
    cdf = np.concatenate([[0.0], np.cumsum(dens * np.diff(edges))])
    return edges, cdf / cdf[-1]


def mp_quantile_sv(prob, beta: float) -> np.ndarray:
    """Quantile of the Marchenko-Pastur singular-value law (noise entries 1/q)."""
    edges, cdf = _mp_cdf_grid(int(round(beta * 1e6)))
    return np.sqrt(np.interp(np.asarray(prob, dtype=np.float64), cdf, edges))


def mp_top_singular_values(beta: float, m: int, k: int) -> np.ndarray:
    """Typical ``k`` largest of ``m`` pure-noise singular values."""
    if k <= 0:
        return np.zeros(0)
    k = min(k, m)
    j = np.arange(1, k + 1)
    return mp_quantile_sv(1.0 - (j - 0.5) / m, beta)


# --------------------------------------------------------------------------
# Layers, gains, selection
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class LayerSpectrum:
    """Learnable spectrum of one adapted matrix.

    signal_sv : singular values of the whitened population mean-score matrix
        ``M`` (square root of nats per token), any order.
    token_share : fraction of tokens that pass through this matrix. 1 for
        dense modules; the routing share for a mixture-of-experts expert.
    """

    name: str
    d_out: int
    d_in: int
    signal_sv: tuple[float, ...]
    token_share: float = 1.0

    @property
    def q(self) -> int:
        return max(self.d_out, self.d_in)

    @property
    def m(self) -> int:
        return min(self.d_out, self.d_in)

    @property
    def beta(self) -> float:
        return self.m / self.q

    def normalised_spikes(self, n_eff: float) -> np.ndarray:
        sv = np.sort(np.asarray(self.signal_sv, dtype=np.float64))[::-1]
        return sv * np.sqrt(n_eff * self.token_share / self.q)

    def information_bits(self, n_eff: float) -> np.ndarray:
        """Bits the dataset holds along each direction, ``n sigma^2/(2 ln 2)``."""
        sv = np.sort(np.asarray(self.signal_sv, dtype=np.float64))[::-1]
        return n_eff * self.token_share * sv ** 2 / (2 * LN2)


@dataclass(frozen=True)
class LayerTerms:
    name: str
    aligned_bits: float     # A_l
    energy_bits: float      # E_l
    n_detectable: int
    rho: float              # A_l / E_l, the layer's own optimal shrinkage


def kept_directions(layer: LayerSpectrum, r: int, n_eff: float) -> tuple[np.ndarray, np.ndarray]:
    """``(y, a)`` in normalised units for the top ``r`` empirical directions."""
    x = layer.normalised_spikes(n_eff)
    y_sp, a_sp = spike_forward(x, layer.beta)
    det = a_sp > 0
    y_sp, a_sp = y_sp[det], a_sp[det]
    r = min(r, layer.m)
    n_sp = min(int(det.sum()), r)
    y_noise = mp_top_singular_values(layer.beta, layer.m - int(det.sum()), r - n_sp)
    y = np.concatenate([y_sp[:n_sp], y_noise])
    a = np.concatenate([a_sp[:n_sp], np.zeros(y_noise.size)])
    return y, a


def layer_terms(
    layer: LayerSpectrum,
    r: int,
    n_eff: float,
    regime: str = "spectral",
) -> LayerTerms:
    """Aligned signal ``A_l`` and fitted energy ``E_l`` of one layer.

    regime = "spectral": the adapter has aligned with the top ``r`` empirical
        singular directions (training long enough for the factors to rotate).
    regime = "lazy": the adapter is still in its first-order phase, where
        ``B @ A ~ t * G @ A^T A`` is the gradient seen through a random
        rank-``r`` projection of the input space. Every direction, signal or
        noise, is captured with the same fraction ``r / d_in``.
    """
    scale = layer.q / LN2
    x = layer.normalised_spikes(n_eff)
    if regime == "spectral":
        y, a = kept_directions(layer, r, n_eff)
        aligned, energy = scale * float(a.sum()), scale * float((y ** 2).sum())
        n_det = int((a > 0).sum())
    elif regime == "lazy":
        frac = min(r, layer.d_in) / layer.d_in
        signal = float((x ** 2).sum())
        aligned, energy = scale * frac * signal, scale * frac * (signal + layer.m)
        n_det = int((x > layer.beta ** 0.25).sum())
    else:
        raise ValueError(f"unknown regime {regime!r}")
    return LayerTerms(layer.name, aligned, energy, n_det, aligned / energy if energy > 0 else 0.0)


def subset_gain_bits(terms: Sequence[LayerTerms], shrink: str = "shared") -> float:
    """Held-out gain of adapting the given layers.

    shrink = "shared": one tuned shrinkage for the adapter, ``A^2 / (2E)``.
    shrink = "none":   fit every kept direction fully, ``A - E/2``.
    """
    a = sum(t.aligned_bits for t in terms)
    e = sum(t.energy_bits for t in terms)
    if not terms or e <= 0:
        return 0.0
    if shrink == "shared":
        return a * a / (2.0 * e)
    if shrink == "none":
        return a - 0.5 * e
    raise ValueError(f"unknown shrink mode {shrink!r}")


@dataclass(frozen=True)
class LayerSelection:
    order: tuple[str, ...]              # layers by decreasing rho
    selected: tuple[str, ...]
    shrinkage: float                    # c* = A/E of the selected set
    gain_bits: float                    # train-set-equivalent held-out bits
    prefix_gain_bits: tuple[float, ...]  # gain of the best k layers, k = 1..L
    terms: tuple[LayerTerms, ...] = field(repr=False, default=())


def select_layers(
    layers: Sequence[LayerSpectrum],
    r: int,
    n_eff: float,
    regime: str = "spectral",
) -> LayerSelection:
    """Optimal layer set at uniform rank ``r`` under shared shrinkage.

    The optimum is a prefix of the layers sorted by ``rho_l = A_l/E_l``: for
    any fixed ``c`` the gain is a sum of per-layer terms ``c A_l - c^2 E_l/2``,
    positive exactly when ``rho_l > c/2``. The rule holds in both regimes of
    :func:`layer_terms`; only ``A_l`` and ``E_l`` change.
    """
    terms = sorted(
        (layer_terms(layer, r, n_eff, regime) for layer in layers),
        key=lambda t: -t.rho,
    )
    prefix = [subset_gain_bits(terms[:k]) for k in range(1, len(terms) + 1)]
    k_best = int(np.argmax(prefix)) + 1 if prefix and max(prefix) > 0 else 0
    chosen = terms[:k_best]
    a = sum(t.aligned_bits for t in chosen)
    e = sum(t.energy_bits for t in chosen)
    return LayerSelection(
        order=tuple(t.name for t in terms),
        selected=tuple(t.name for t in chosen),
        shrinkage=a / e if e > 0 else 0.0,
        gain_bits=prefix[k_best - 1] if k_best else 0.0,
        prefix_gain_bits=tuple(prefix),
        terms=tuple(terms),
    )


def optimal_rank(layer: LayerSpectrum, n_eff: float, shrinkage: float) -> int:
    """Directions of one layer worth keeping at a given shared shrinkage.

    Direction ``i`` helps iff its own optimal shrinkage ``a_i / y_i^2``
    exceeds ``shrinkage / 2``. With ``shrinkage -> 0`` this is the number of
    detectable directions.
    """
    x = layer.normalised_spikes(n_eff)
    y, a = spike_forward(x, layer.beta)
    return int(np.sum((a > 0) & (a / y ** 2 > shrinkage / 2.0)))


def detectable_rank(layer: LayerSpectrum, n_eff: float) -> int:
    return optimal_rank(layer, n_eff, 0.0)


# --------------------------------------------------------------------------
# Measuring a layer from real gradients
# --------------------------------------------------------------------------
def estimate_layer_spectrum(
    mean_score: np.ndarray,
    n_eff: float,
    name: str = "layer",
    noise_sigma: float | None = None,
    edge_margin: float = 0.05,
    token_share: float = 1.0,
) -> LayerSpectrum:
    """Estimate a :class:`LayerSpectrum` from an empirical mean-score matrix.

    ``mean_score`` is the per-token average of the whitened score
    ``S^-1/2 g h^T A^-1/2`` (``h`` layer input, ``g`` gradient at the layer
    output, ``A``/``S`` their second-moment matrices), or the raw average
    gradient if whitening is unavailable. ``noise_sigma`` is the standard
    deviation of one entry of a single-token score; when omitted it is
    estimated from the median singular value against the Marchenko-Pastur
    median, which assumes most singular values are noise.

    Singular values above ``(1 + edge_margin)`` times the bulk edge are
    inverted through the spike equation to remove the noise inflation.
    """
    mean_score = np.asarray(mean_score, dtype=np.float64)
    d_out, d_in = mean_score.shape
    q, m = max(d_out, d_in), min(d_out, d_in)
    beta = m / q
    n_l = n_eff * token_share
    sv = np.linalg.svd(mean_score, compute_uv=False)
    y = sv * np.sqrt(n_l / q)
    if noise_sigma is None:
        noise_sigma = float(np.median(y) / mp_quantile_sv(0.5, beta))
    y = y / noise_sigma
    keep = y > bulk_edge(beta) * (1.0 + edge_margin)
    x = spike_inverse(y[keep], beta)
    signal = x * np.sqrt(q / n_l)  # in units of the single-token noise sd
    return LayerSpectrum(name, d_out, d_in, tuple(float(s) for s in signal), token_share)
