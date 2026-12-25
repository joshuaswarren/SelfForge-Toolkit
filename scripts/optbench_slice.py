#!/usr/bin/env python3
"""OptBench train/validation slice router -- deterministic, zero-GPU (WB #219).

Ported from facebookresearch/ArtRL backbone/torchtitan/tmax/data.py's held-out
split (BSD 3-Clause, data/bsd-3-clause-artrl.txt). The LAST ``holdout_n`` rows
in file order form the validation slice, disjoint from training, so periodic
validation measures generalization rather than training-set recall. The split
is deterministic and must run BEFORE any ID filtering, so the train/val
boundary is stable regardless of which tasks are later selected or skipped.
Pure stdlib -- no torch import, so a CPU-only driver can route OptBench-v5
rows before any GPU work exists.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def serve_slice(rows: Sequence[T], holdout_n: int, split: str) -> list[T]:
    # Anything but an exact "validation" routes to the training side, so a
    # misspelled or differently-cased split ("val", "TEST", "") silently
    # hands the caller the training rows as if they were held out. Refuse
    # unknown split names before any boundary math.
    if split not in ("validation", "train"):
        raise ValueError(f"split={split!r} must be 'validation' or 'train'")
    if holdout_n < 0:
        # A negative holdout would silently move the boundary into the head
        # of the file (rows[-holdout_n:] is the FIRST |n| rows), so the
        # train/val split must refuse it like an oversized holdout does.
        raise ValueError(f"holdout_n={holdout_n} must be non-negative")
    if not holdout_n:
        return list(rows)
    if holdout_n >= len(rows):
        raise ValueError(f"holdout_n={holdout_n} >= rows {len(rows)}")
    return list(rows[-holdout_n:]) if split == "validation" else list(rows[:-holdout_n])
