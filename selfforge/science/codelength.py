"""Exact dataset code length in bits under an autoregressive base model.

The code length of a token sequence ``y_1..y_T`` under a model ``p`` is

    L(y) = -sum_t log2 p(y_t | y_<t)            [bits]

This is not an approximation: an arithmetic coder driven by the same
conditional distributions emits at most ``L(y) + 2`` bits (see
:func:`arithmetic_encode`, which is tested against this bound).

Everything here is NumPy/SciPy only. Feed it logits from any framework.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

LN2 = float(np.log(2.0))


# --------------------------------------------------------------------------
# Negative log2-likelihood
# --------------------------------------------------------------------------
def token_bits(
    logits: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Per-token code length in bits.

    Parameters
    ----------
    logits : (T, V) array of unnormalised next-token scores; row ``t`` is the
        model's prediction for ``targets[t]``.
    targets : (T,) integer token ids.
    mask : optional (T,) boolean array. Tokens with ``mask == False`` (for
        example prompt tokens that the adapter is not trained on) get 0 bits.
    """
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets)
    if logits.ndim != 2 or targets.shape != (logits.shape[0],):
        raise ValueError("logits must be (T, V) and targets (T,)")
    if np.any(targets < 0) or np.any(targets >= logits.shape[1]):
        raise ValueError("target id outside the vocabulary")
    log_z = logsumexp(logits, axis=1)
    nats = log_z - logits[np.arange(logits.shape[0]), targets]
    bits = nats / LN2
    if mask is not None:
        bits = np.where(np.asarray(mask, dtype=bool), bits, 0.0)
    return bits


def bits_from_logprobs(logprobs_nats: np.ndarray) -> np.ndarray:
    """Convert natural-log token probabilities (as returned by most APIs) to bits."""
    return -np.asarray(logprobs_nats, dtype=np.float64) / LN2


@dataclass(frozen=True)
class CodeLengthReport:
    """Code length of a dataset of sequences (trajectories)."""

    total_bits: float
    n_tokens: int
    per_sequence_bits: np.ndarray
    per_sequence_tokens: np.ndarray

    @property
    def bits_per_token(self) -> float:
        return self.total_bits / max(self.n_tokens, 1)


def dataset_code_length(
    per_sequence_token_bits: Iterable[np.ndarray],
    masks: Iterable[np.ndarray] | None = None,
) -> CodeLengthReport:
    """Aggregate per-token bits of many sequences into a dataset code length.

    ``per_sequence_token_bits`` holds one 1-D array per sequence, e.g. the
    output of :func:`token_bits`. ``masks`` optionally selects the scored
    tokens of each sequence.
    """
    bits_list = list(per_sequence_token_bits)
    masks_list: list[np.ndarray] | None = None
    if masks is not None:
        masks_list = list(masks)
        if len(bits_list) != len(masks_list):
            raise ValueError(
                f"per_sequence_token_bits length ({len(bits_list)}) "
                f"does not match masks length ({len(masks_list)})"
            )
    seq_bits: list[float] = []
    seq_tok: list[int] = []
    for idx, bits in enumerate(bits_list):
        bits = np.asarray(bits, dtype=np.float64)
        if masks_list is not None:
            m = np.asarray(masks_list[idx], dtype=bool)
            if bits.shape != m.shape:
                raise ValueError(
                    f"sequence {idx}: bits shape {bits.shape} does not match mask shape {m.shape}"
                )
            bits = bits[m]
        seq_bits.append(float(bits.sum()))
        seq_tok.append(int(bits.size))
    seq_bits_arr = np.asarray(seq_bits)
    seq_tok_arr = np.asarray(seq_tok, dtype=np.int64)
    return CodeLengthReport(
        float(seq_bits_arr.sum()),
        int(seq_tok_arr.sum()),
        seq_bits_arr,
        seq_tok_arr,
    )


def reducible_bits(base_bits: float, floor_bits: float) -> float:
    """Bits an adapter can hope to remove: base code length minus a floor.

    The floor is the code length under the best available reference (a
    frontier teacher, or a held-out plateau). It is an estimate, so the
    result is an estimate too; it is clipped at zero.
    """
    return max(float(base_bits) - float(floor_bits), 0.0)


# --------------------------------------------------------------------------
# Effective sample size for clustered tokens
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class DesignEffect:
    deff: float          # variance inflation relative to independent tokens
    n_tokens: int
    n_eff: float         # n_tokens / deff
    mean: float
    se_mean: float       # cluster-robust standard error of the per-token mean


def design_effect(per_sequence_values: Sequence[np.ndarray]) -> DesignEffect:
    """Cluster design effect of a per-token statistic.

    Tokens inside one trajectory are correlated, so ``N`` tokens carry less
    information than ``N`` independent draws. With clusters ``c`` (the
    trajectories), token values ``v_ct`` and grand mean ``m``:

        Var_cluster(mean) = C/(C-1) * sum_c (sum_t (v_ct - m))^2 / N^2
        Var_iid(mean)     = s^2 / N
        deff              = Var_cluster / Var_iid,   n_eff = N / deff

    Apply it to per-token bits for a quick proxy, or to per-token gradient
    projections for the ``n_eff`` that enters the rank formulas.
    """
    arrays = [
        np.asarray(v, dtype=np.float64).ravel()
        for v in per_sequence_values
        if np.size(v) > 0
    ]
    if len(arrays) < 2:
        raise ValueError("need at least two non-empty sequences")
    flat = np.concatenate(arrays)
    n = flat.size
    mean = float(flat.mean())
    s2 = float(flat.var(ddof=1))
    resid_sums = np.array([float((a - mean).sum()) for a in arrays])
    c = len(arrays)
    var_cluster = c / (c - 1) * float((resid_sums ** 2).sum()) / n ** 2
    var_iid = s2 / n
    deff = var_cluster / var_iid if var_iid > 0 else 1.0
    n_eff = float(n / deff) if deff > 0 else float(n)
    return DesignEffect(
        deff=deff,
        n_tokens=n,
        n_eff=n_eff,
        mean=mean,
        se_mean=float(np.sqrt(var_cluster)),
    )


# --------------------------------------------------------------------------
# Arithmetic coding: makes "code length" literal
# --------------------------------------------------------------------------
def quantize_probs(probs: np.ndarray, total: int = 1 << 16) -> np.ndarray:
    """Integer frequencies (each >= 1) summing exactly to ``total``."""
    probs = np.asarray(probs, dtype=np.float64)
    v = probs.size
    if total <= v:
        raise ValueError("total must exceed the vocabulary size")
    freqs = np.floor(probs / probs.sum() * (total - v)).astype(np.int64) + 1
    freqs[int(np.argmax(probs))] += total - int(freqs.sum())
    return freqs


def _cumulative(freqs: np.ndarray) -> list[int]:
    return [0] + [int(c) for c in np.cumsum(freqs)]


def arithmetic_encode(
    symbols: Sequence[int],
    freq_rows: Sequence[np.ndarray],
    precision: int = 32,
) -> list[int]:
    """Encode ``symbols`` with one integer frequency row per position.

    Returns the list of emitted bits. Its length is at most
    ``-sum_t log2(freq_t[s_t] / total_t) + 2`` plus a rounding term below
    ``1e-3`` bits per symbol at the default precision.
    """
    if len(symbols) != len(freq_rows):
        raise ValueError(
            f"symbols length ({len(symbols)}) does not match freq_rows length ({len(freq_rows)})"
        )
    full = 1 << precision
    half, quarter, top = full >> 1, full >> 2, full - 1
    low, high, pending = 0, top, 0
    out: list[int] = []

    def emit(bit: int) -> None:
        nonlocal pending
        out.append(bit)
        out.extend([1 - bit] * pending)
        pending = 0

    for s, freqs in zip(symbols, freq_rows):
        cum = _cumulative(freqs)
        total = cum[-1]
        if total > quarter:
            raise ValueError("frequency total too large for the coder precision")
        span = high - low + 1
        high = low + span * cum[s + 1] // total - 1
        low = low + span * cum[s] // total
        while True:
            if high < half:
                emit(0)
            elif low >= half:
                emit(1)
                low -= half
                high -= half
            elif low >= quarter and high < 3 * quarter:
                pending += 1
                low -= quarter
                high -= quarter
            else:
                break
            low <<= 1
            high = (high << 1) | 1
    pending += 1
    emit(0 if low < quarter else 1)
    return out


def arithmetic_decode(
    bits: Sequence[int],
    freq_rows: Sequence[np.ndarray],
    precision: int = 32,
) -> list[int]:
    """Inverse of :func:`arithmetic_encode` given the same frequency rows."""
    full = 1 << precision
    half, quarter, top = full >> 1, full >> 2, full - 1
    low, high = 0, top
    pos = 0

    def next_bit() -> int:
        nonlocal pos
        b = bits[pos] if pos < len(bits) else 0
        pos += 1
        return b

    value = 0
    for _ in range(precision):
        value = (value << 1) | next_bit()
    decoded: list[int] = []
    for freqs in freq_rows:
        cum = _cumulative(freqs)
        total = cum[-1]
        span = high - low + 1
        scaled = ((value - low + 1) * total - 1) // span
        s = int(np.searchsorted(np.asarray(cum), scaled, side="right") - 1)
        decoded.append(s)
        high = low + span * cum[s + 1] // total - 1
        low = low + span * cum[s] // total
        while True:
            if high < half:
                pass
            elif low >= half:
                low -= half
                high -= half
                value -= half
            elif low >= quarter and high < 3 * quarter:
                low -= quarter
                high -= quarter
                value -= quarter
            else:
                break
            low <<= 1
            high = (high << 1) | 1
            value = (value << 1) | next_bit()
    return decoded
