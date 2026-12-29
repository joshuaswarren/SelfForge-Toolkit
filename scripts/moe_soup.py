"""Dual-branch WSD model soup with a held-out BPB gate.

A WSD (warmup-stable-decay) run can end in two cooldown branches from the same
stable-phase checkpoint: Stage-2A on the high-quality mix and Stage-2B on a
broad mix. PreTrainBench's ApexLM-5.4B-A1B run (MIT harness; the weights and
traces carry no license, so nothing here is copied from them) reports that a
``0.80 * HQ + 0.20 * Broad`` linear interpolation of the two final checkpoints
beat both branches on all 8 held-out BPB domains (0.7495 -> 0.7472) at zero
inference cost. This module is a clean-room statement of that recipe from its
description:

* ``soup_state_dicts``: the interpolation, with the checks a bad soup needs
  (same keys, shapes and dtypes; finite weights; no averaging of integer
  buffers). The arithmetic runs in float32 (float64 stays float64) and is cast
  back to the branch dtype once, so a bf16 soup is not a chain of bf16 roundings.
* ``beats_all``: the gate. A candidate passes only if its held-out BPB is
  strictly lower than every reference on every domain; a NaN or inf anywhere
  fails closed (``max(0.0, nan)`` is ``0.0`` in Python, so a max-based check
  would read a NaN as a pass; see the invariant audit fix this repo already
  carries).
* ``soup_and_gate``: evaluate both branches and the soup with a caller-supplied
  ``eval_fn`` and report the verdict. It never picks a winner for the caller.

Honest scope: the 0.80/0.20 ratio and the held-out result belong to the
reference run, not to this repo; ``DEFAULT_W_HQ`` is the starting point and the
gate, run on your own held-out data, is what decides whether a soup ships.
Linear interpolation only helps when the two branches sit in one basin, which
branches from a shared stable-phase checkpoint do and unrelated runs do not.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch

DEFAULT_W_HQ = 0.80

BpbByDomain = Mapping[str, float]


def _check_weight(w_hq: float) -> float:
    # a bool is not a weight: float(True) is 1.0, so a config that wrote
    # w_hq: true would silently mean "ignore the HQ model entirely"
    try:
        judged = isinstance(w_hq, (int, float)) and not isinstance(w_hq, bool) \
            and math.isfinite(w_hq) and 0.0 <= w_hq <= 1.0
    except OverflowError:
        judged = False  # a whole number past the float range is not a weight in [0, 1]
    if not judged:
        raise ValueError(f"w_hq must be a finite number in [0, 1], got {w_hq!r}")
    return float(w_hq)


def soup_state_dicts(hq: Mapping[str, torch.Tensor], broad: Mapping[str, torch.Tensor],
                     w_hq: float = DEFAULT_W_HQ) -> dict[str, torch.Tensor]:
    """``w_hq * hq + (1 - w_hq) * broad`` for every floating tensor.

    Returns new tensors in the key order of ``hq``; neither input is modified
    or aliased. Non-floating tensors (step counters, index buffers) must be
    identical in both branches and are copied through.
    """
    w = _check_weight(w_hq)
    if set(hq) != set(broad):
        only_hq, only_broad = sorted(set(hq) - set(broad)), sorted(set(broad) - set(hq))
        raise ValueError(f"state dict keys differ: only in hq {only_hq[:5]}, only in broad {only_broad[:5]}")
    out: dict[str, torch.Tensor] = {}
    for key, a in hq.items():
        b = broad[key]
        if a.shape != b.shape:
            raise ValueError(f"{key}: shape {tuple(a.shape)} vs {tuple(b.shape)}")
        if a.dtype != b.dtype:
            raise ValueError(f"{key}: dtype {a.dtype} vs {b.dtype}")
        if not a.is_floating_point():
            if not torch.equal(a, b):
                raise ValueError(f"{key}: non-float tensors differ between branches; refusing to average")
            out[key] = a.clone()
            continue
        if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
            raise ValueError(f"{key}: non-finite values in a branch")
        wide = torch.promote_types(a.dtype, torch.float32)
        out[key] = (a.to(wide) * w + b.to(wide) * (1.0 - w)).to(a.dtype)
    return out


def bits_per_byte(nll_nats: float, n_bytes: int) -> float:
    """Total negative log-likelihood in nats over ``n_bytes`` of text -> BPB."""
    if n_bytes <= 0:
        raise ValueError(f"n_bytes must be positive, got {n_bytes}")
    if not math.isfinite(nll_nats):
        raise ValueError(f"nll_nats must be finite, got {nll_nats}")
    return nll_nats / (n_bytes * math.log(2.0))


def beats_all(candidate: BpbByDomain, references: Mapping[str, BpbByDomain],
              min_margin: float = 0.0) -> dict:
    """Gate: ``candidate`` must beat every reference on every domain by > ``min_margin``.

    ``margins[ref][domain] = reference_bpb - candidate_bpb`` (positive is better).
    ``failing`` lists ``(reference, domain)`` pairs that did not clear the bar,
    including any pair involving a non-finite value; ``nonfinite`` lists those
    values as ``("candidate" | reference, domain)``.
    """
    if not references:
        raise ValueError("beats_all needs at least one reference")
    if not candidate:
        raise ValueError("candidate BPB is empty")
    if not (isinstance(min_margin, (int, float)) and math.isfinite(min_margin) and min_margin >= 0):
        raise ValueError(f"min_margin must be a finite number >= 0, got {min_margin!r}")
    domains = list(candidate)
    for name, ref in references.items():
        if set(ref) != set(domains):
            raise ValueError(f"domain sets differ for {name!r}: {sorted(set(ref) ^ set(domains))}")
    # an evaluator that wrote "n/a" or a bool would otherwise raise a bare
    # TypeError here, with no domain named
    for owner, bpb in [("candidate", candidate), *references.items()]:
        for d in bpb:
            v = bpb[d]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(
                    f"{owner} BPB for {d!r} must be a number, got {v!r}")
    def _num(v):
        # a whole number past the float range overflows float(); treat it as
        # signed infinity so the pair lands in the nonfinite report as the
        # docstring promises, instead of crashing the check
        try:
            return float(v)
        except OverflowError:
            return math.inf if v > 0 else -math.inf

    margins: dict[str, dict[str, float]] = {name: {} for name in references}
    failing: list[tuple[str, str]] = []
    nonfinite: list[tuple[str, str]] = []
    for d in domains:
        cand = _num(candidate[d])
        if not math.isfinite(cand):
            nonfinite.append(("candidate", d))
        for name, ref in references.items():
            rv = _num(ref[d])
            if not math.isfinite(rv):
                nonfinite.append((name, d))
            margin = rv - cand
            margins[name][d] = margin
            if not (math.isfinite(margin) and margin > min_margin):
                failing.append((name, d))
    return {"ok": not failing, "failing": failing, "nonfinite": nonfinite,
            "margins": margins, "min_margin": float(min_margin)}


@dataclass(frozen=True)
class SoupResult:
    state_dict: dict[str, torch.Tensor]
    ok: bool
    bpb: dict[str, dict[str, float]]
    report: dict


def soup_and_gate(hq: Mapping[str, torch.Tensor], broad: Mapping[str, torch.Tensor],
                  eval_fn: Callable[[Mapping[str, torch.Tensor]], BpbByDomain],
                  w_hq: float = DEFAULT_W_HQ, min_margin: float = 0.0) -> SoupResult:
    """Build the soup, score ``hq``, ``broad`` and the soup, and run the gate.

    ``eval_fn(state_dict) -> {domain: held-out BPB}`` is the caller's evaluator
    (load the weights, score the held-out split). ``ok`` is the gate verdict;
    the caller decides what to ship.
    """
    soup = soup_state_dicts(hq, broad, w_hq)
    bpb = {"hq": dict(eval_fn(hq)), "broad": dict(eval_fn(broad)), "soup": dict(eval_fn(soup))}
    report = beats_all(bpb["soup"], {"hq": bpb["hq"], "broad": bpb["broad"]}, min_margin)
    return SoupResult(state_dict=soup, ok=report["ok"], bpb=bpb, report=report)
