#!/usr/bin/env python3
"""Deterministic per-(row, sample, request) seed pinning + multi-seed eval
pin checker (HALO T2-05/T2-06).

A single global seed cannot tell you whether a win is real: re-running the
same eval with a different global seed reshuffles every row's draw at once, so
a change in score is confounded with a change in the data the model saw. The
fix used here is the standard one: derive the seed for every draw from a
stable key ``(row_id, sample_index, request_id)`` hashed with SHA-256, so the
same row always gets the same draw regardless of evaluation order, batching,
or global seed state. Two runs that pin the same key therefore see identical
inputs, and any remaining difference is the model/kernel, not the draw.

The module provides:

- ``pin_seed`` / ``pinned_rng``: deterministic seed derivation and a
  ``random.Random`` seeded from the key.
- ``cross_seed_variance``: run a deterministic draw over several seeds and
  report the spread across seeds at a fixed (row, sample, request) separately
  from the pooled range, so a "win" that only holds on one seed is flagged.
- ``mcnemar``: the paired verifier. Given per-row correctness for two
  conditions (e.g. kernel A vs kernel B, or seed set 1 vs seed set 2), it
  computes the discordant-pair counts and the exact two-sided McNemar p-value
  (binomial) plus a continuity-corrected chi-square statistic. ``ok`` is
  False when the better condition wins fewer discordant pairs than chance
  would suggest (p >= 0.05) or when the discordant count is too small to
  decide.
- ``equivalence_gate``: headless shader/kernel equivalence — run a reference
  callable and a candidate callable on identical pinned inputs, require
  bit-identical outputs (or within a tolerance for floats), and report the
  first mismatch. No GPU, no model: the callables are supplied by the caller.

Everything is stdlib-only and deterministic: same inputs, same seeds, same
outputs. Schema: ``selfforge/seed-pin/v1``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import struct

SEED_PIN_SCHEMA = "selfforge/seed-pin/v1"
# 32-bit seeds keep the derivation independent of platform word size.
_SEED_SPACE = 2**32


def _stable_key(row_id, sample_index, request_id):
    """The canonical key string for one draw, independent of types.

    Pipes and backslashes inside a component are backslash-escaped, so distinct
    triples never share a key; ids without them keep the plain ``a|b|c`` form.
    """
    return "|".join(str(part).replace("\\", "\\\\").replace("|", "\\|")
                    for part in (row_id, sample_index, request_id))


def pin_seed(row_id, sample_index, request_id) -> int:
    """Deterministic 32-bit seed for one (row, sample, request) triple.

    SHA-256 of the canonical key, truncated to the first 8 hex digits. The
    same triple always yields the same seed; changing any component yields an
    independent-looking seed. Non-string inputs are coerced with ``str()`` so
    integer row ids and string row ids are both stable.
    """
    digest = hashlib.sha256(
        _stable_key(row_id, sample_index, request_id).encode("utf-8")
    ).hexdigest()
    return int(digest[:8], 16)


def pinned_rng(row_id, sample_index, request_id) -> random.Random:
    """A fresh ``random.Random`` seeded from the pinned (row, sample, request)."""
    return random.Random(pin_seed(row_id, sample_index, request_id))


def draw_for(row_id, sample_index, request_id, *, kind="uniform"):
    """One deterministic draw for a pinned triple.

    ``kind`` is ``"uniform"`` (a float in [0, 1)), ``"int"`` (an int in
    [0, 2**31)), or ``"choice"`` (an index in [0, n) when ``n`` is given).
    The draw is a pure function of the triple, never of call order.
    """
    rng = pinned_rng(row_id, sample_index, request_id)
    if kind == "uniform":
        return rng.random()
    if kind == "int":
        return rng.randrange(2**31)
    raise ValueError(f"unknown draw kind {kind!r} (use draw_choice for indices)")


def draw_choice(row_id, sample_index, request_id, n):
    """Deterministic index in ``[0, n)`` for a pinned triple."""
    if n <= 0:
        raise ValueError("n must be positive")
    return pinned_rng(row_id, sample_index, request_id).randrange(n)


def cross_seed_variance(draw_fn, *, rows, samples, requests, seeds):
    """Run ``draw_fn(row_id, sample_index, request_id, seed)`` over several
    seeds and report per-row spread and the overall range.

    ``draw_fn`` receives the pinned triple plus the outer seed. ``rows`` is an
    iterable of row ids, ``samples`` and ``requests`` are the indices to
    sweep. Returns a dict with ``per_row`` (mean/min/max per row id),
    ``global_min``/``global_max``, the pooled ``spread`` (max - min over
    everything) and ``seed_spread``: the largest max - min across seeds at any
    one (row, sample, request). Only a non-zero ``seed_spread`` means the draw
    is seed-sensitive; ``spread`` also includes sample and request variation.
    """
    rows, samples, requests, seeds = map(list, (rows, samples, requests, seeds))
    if not seeds:
        raise ValueError("seeds must be non-empty")
    per_row = {}
    all_values = []
    for row_id in rows:
        values = []
        seed_spread = 0.0
        for sample_index in samples:
            for request_id in requests:
                first = len(values)
                for seed in seeds:
                    value = draw_fn(row_id, sample_index, request_id, seed)
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        raise ValueError("draw_fn must return a finite number")
                    if not math.isfinite(value):
                        raise ValueError("draw_fn returned a non-finite value")
                    values.append(value)
                seed_spread = max(seed_spread, max(values[first:]) - min(values[first:]))
        if values:
            per_row[row_id] = {
                "n": len(values),
                "mean": round(sum(values) / len(values), 6),
                "min": min(values),
                "max": max(values),
                "spread": round(max(values) - min(values), 6),
                "seed_spread": seed_spread,
            }
            all_values.extend(values)
    return {
        "schema": SEED_PIN_SCHEMA,
        "seeds": seeds,
        "per_row": per_row,
        "global_min": min(all_values) if all_values else None,
        "global_max": max(all_values) if all_values else None,
        "spread": round(max(all_values) - min(all_values), 6) if all_values else None,
        "seed_spread": max((r["seed_spread"] for r in per_row.values()), default=None),
    }


def _binom_p_two_sided(n, k):
    """Exact two-sided binomial p-value for k successes out of n at p=0.5.

    Doubles the smaller tail and clamps to 1.0. ``n == 0`` returns 1.0 (no
    evidence either way).
    """
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def mcnemar(pairs, *, alpha=0.05):
    """Paired McNemar verifier over per-row correctness.

    ``pairs`` is an iterable of ``(condition_a_correct, condition_b_correct)``
    booleans, one per row, aligned by row id. Discordant pairs are rows where
    exactly one condition is correct: ``b`` = a right and b wrong, ``c`` =
    b right and a wrong. Returns the counts, the exact two-sided p-value, the
    continuity-corrected chi-square statistic, and ``ok`` — True only when
    there are at least 5 discordant pairs and the better condition wins
    significantly (``p < alpha``). A tie or a tiny discordant count is not
    evidence of a difference. Raises ``ValueError`` for a non-``bool`` outcome
    or an ``alpha`` outside (0, 1).
    """
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0 < alpha < 1:
        raise ValueError(f"alpha must be a number in (0, 1), got {alpha!r}")
    rows = [(a, b) for a, b in pairs]
    if not all(isinstance(a, bool) and isinstance(b, bool) for a, b in rows):
        raise ValueError("pairs must contain only booleans")
    b_count = sum(1 for a, _ in rows if a and _ is False)
    c_count = sum(1 for a, b in rows if not a and b)
    n_disc = b_count + c_count
    chi2 = ((abs(b_count - c_count) - 1) ** 2 / n_disc) if n_disc else 0.0
    p_value = _binom_p_two_sided(n_disc, min(b_count, c_count))
    ok = n_disc >= 5 and p_value < alpha
    return {
        "schema": SEED_PIN_SCHEMA,
        "n_rows": len(rows),
        "discordant": n_disc,
        "b_a_only": b_count,
        "c_b_only": c_count,
        "chi2": round(chi2, 4),
        "p_value": p_value,
        "alpha": alpha,
        "ok": ok,
        "better": "a" if b_count > c_count else ("b" if c_count > b_count else "tie"),
    }


def _outputs_equal(a, b, *, tolerance):
    """Same type and bit-identical; floats may instead be within tolerance."""
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        return (struct.pack("<d", a) == struct.pack("<d", b)
                or (tolerance > 0 and abs(a - b) <= tolerance))
    if isinstance(a, complex):
        return (_outputs_equal(a.real, b.real, tolerance=tolerance)
                and _outputs_equal(a.imag, b.imag, tolerance=tolerance))
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_outputs_equal(x, y, tolerance=tolerance)
                                        for x, y in zip(a, b))
    # repr tells True from 1 and 0.0 from -0.0, which == and hashing do not
    if isinstance(a, dict):
        return (a.keys() == b.keys() and sorted(map(repr, a)) == sorted(map(repr, b))
                and all(_outputs_equal(a[k], b[k], tolerance=tolerance) for k in a))
    if isinstance(a, (set, frozenset)):
        return a == b and sorted(map(repr, a)) == sorted(map(repr, b))
    try:
        va, vb = memoryview(a), memoryview(b)
    except TypeError:
        return bool(a == b)
    return (va.format, va.shape, va.tobytes()) == (vb.format, vb.shape, vb.tobytes())


def equivalence_gate(reference, candidate, inputs, *, tolerance=0.0):
    """Headless shader/kernel equivalence check.

    ``reference`` and ``candidate`` are callables mapping an input to an
    output. ``inputs`` is an iterable of ``(row_id, sample_index, request_id,
    payload)`` tuples; each payload is first pinned (the pin seed is recorded,
    not used to alter the payload), then each callable runs on its own deep
    copy, so an in-place kernel cannot change the other's input or output.
    Returns a dict with ``ok`` (at least one input, all outputs equal), the
    number of inputs checked, the first mismatch (if any), and the seed pins
    used.

    With ``tolerance > 0``, float outputs may differ by at most ``tolerance``
    (absolute, finite). Types must always match, and any other value must be
    exactly equal.
    """
    if (isinstance(tolerance, bool) or not isinstance(tolerance, (int, float))
            or not math.isfinite(tolerance) or tolerance < 0):
        raise ValueError(f"tolerance must be a finite non-negative number, got {tolerance!r}")
    checked = 0
    first_mismatch = None
    pins = {}
    for row_id, sample_index, request_id, payload in inputs:
        checked += 1
        pin = pin_seed(row_id, sample_index, request_id)
        pins[_stable_key(row_id, sample_index, request_id)] = pin
        ref_out = copy.deepcopy(reference(copy.deepcopy(payload)))
        cand_out = candidate(copy.deepcopy(payload))
        if not _outputs_equal(ref_out, cand_out, tolerance=tolerance):
            first_mismatch = {
                "row_id": row_id,
                "sample_index": sample_index,
                "request_id": request_id,
                "seed": pin,
                "reference": ref_out,
                "candidate": cand_out,
            }
            break
    return {
        "schema": SEED_PIN_SCHEMA,
        "ok": checked > 0 and first_mismatch is None,
        "checked": checked,
        "tolerance": tolerance,
        "first_mismatch": first_mismatch,
        "pins": pins,
    }


def _cli():
    parser = argparse.ArgumentParser(description="Seed-pin determinism + McNemar verifier.")
    parser.add_argument("--selftest", action="store_true",
                        help="run a pinned-draw determinism self-check and print it")
    args = parser.parse_args()
    if args.selftest:
        pins = {_stable_key(r, s, q): pin_seed(r, s, q) for r in ("row-a", "row-b") for s in (0, 1) for q in (0,)}
        verdict = mcnemar([(True, False)] * 6 + [(False, True)] * 1 + [(True, True)] * 2)
        print(json.dumps({"pins": pins, "mcnemar": verdict}, indent=2, sort_keys=True))
    else:
        parser.error("pass --selftest (library module; import for programmatic use)")


if __name__ == "__main__":
    _cli()
