"""Kernel v4 reward inside an isolated worker, not a sandbox for generated code.

Adapted from Sudhendra/infer-climb 3f61162, benchmarks/kernel_bench.py
(Copyright 2026 infer-climb contributors, Apache-2.0, data/apache-2.0.txt).
Toolkit changes: callable interface, exact non-floating comparisons and
None for infrastructure errors. Supply fresh, versioned inputs for each candidate.
"""

from __future__ import annotations

import torch


def _signature(x):
    # O(1) per tensor: the version catches even restored writes through views.
    # shortcut: sentinels can miss raw device writes; use full reductions for untrusted CUDA.
    points = ()
    if x.numel():
        points = tuple(x[tuple(int((n - 1) * p) for n in x.shape)].item() for p in (0, 0.5, 1))
    return x._version, x.data_ptr(), x.shape, x.stride(), x.dtype, points


def _outputs(value):
    return tuple(value) if isinstance(value, (tuple, list)) else (value,)


def _matches(actual, expected, atol, rtol):
    if not isinstance(actual, torch.Tensor) or actual.dtype != expected.dtype:
        return False
    if actual.shape != expected.shape or actual.device != expected.device:
        return False
    if not (actual.is_floating_point() or actual.is_complex()):
        return torch.equal(actual, expected)
    if actual.dtype in (torch.float16, torch.bfloat16):
        actual, expected = actual.float(), expected.float()
    return torch.allclose(actual, expected, atol=atol, rtol=rtol)


def _trial(reference, candidate, inputs, atol, rtol, *, probe=False):
    try:
        expected = _outputs(reference(*inputs))
        valid = expected and all(
            isinstance(y, torch.Tensor) and torch.isfinite(y).all() for y in expected
        )
    except torch.OutOfMemoryError:
        return None
    except Exception:
        valid = False
    if not valid:
        return 1 if probe else None
    return _check_candidate(candidate, inputs, expected, atol, rtol)


def _check_candidate(candidate, inputs, expected, atol, rtol):
    before = tuple(map(_signature, inputs))
    try:
        actual = _outputs(candidate(*inputs))
        if before != tuple(map(_signature, inputs)) or len(actual) != len(expected):
            return -1
        return 1 if all(_matches(a, e, atol, rtol) for a, e in zip(actual, expected)) else -1
    except torch.OutOfMemoryError:
        return None
    except Exception:
        return -1


def center_batch_scores(scores) -> list[float]:
    """Zero-mean batch centering over one rollout group (WB #276).

    ``scores`` mixes +1/-1/None grades; the batch mean over SCORABLE turns
    is subtracted so the group's rewards are relative, not absolute — a
    group where everything passed carries no gradient and a group where
    everything failed likewise. Unscorable turns (None) are excluded from
    the mean and map to 0.0: an infrastructure error contributes no credit
    signal in either direction.
    """
    vals = [float(s) for s in scores if s is not None]
    if not vals:
        return [0.0 for _ in scores]
    mean = sum(vals) / len(vals)
    return [float(s) - mean if s is not None else 0.0 for s in scores]


@torch.no_grad()
def grade(reference, candidate, inputs, *, atol=1e-5, rtol=1e-5):
    """Return +1 on parity, -1 for a candidate failure, None for an unscorable turn."""
    if not inputs or not all(isinstance(x, torch.Tensor) and not x.is_inference() for x in inputs):
        raise ValueError("expected versioned tensor inputs")
    score = _trial(reference, candidate, inputs, atol, rtol)
    if score != 1 or not any(x.is_floating_point() for x in inputs):
        return score
    if sum(x.nbytes for x in inputs) > 256 * 1024**2:
        return score
    try:
        negative = tuple(-x if x.is_floating_point() else x for x in inputs)
    except torch.OutOfMemoryError:
        return None
    return _trial(reference, candidate, negative, atol, rtol, probe=True)
