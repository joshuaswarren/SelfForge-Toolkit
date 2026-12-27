#!/usr/bin/env python3
"""Gen-8.2 fixed-budget SFT ablation (Joshua #16167).

--dry-run runs a CPU toy, or validates and slices a scored --pool without training.
--model ID --pool FILE trains a fresh LoRA per cell and grades the OptBench holdouts.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Sequence

from sample_efficiency_ablation import BUDGETS, Trace


def stratified_plan(
    pool: Sequence[Trace], budgets: Sequence[int] = BUDGETS, seed: int = 0,
) -> dict[int, list[Trace]]:
    """Merge seeded strata at evenly spaced quantiles; every budget is a prefix."""
    if not budgets or min(budgets) <= 0 or max(budgets) > len(pool):
        raise ValueError(f"pool of {len(pool)} traces cannot fill budgets {list(budgets)}")
    if len({t.trace_id for t in pool}) != len(pool):
        raise ValueError("duplicate trace IDs in training pool")
    strata = defaultdict(list)
    for trace in pool:
        key = hashlib.sha256(f"{seed}:{trace.trace_id}".encode()).digest()
        strata[trace.solved, len(trace.steps) > 1].append((key, trace))
    # Midpoints keep rare strata spread across the order, not all at its head.
    order = sorted(
        ((i + 0.5) / len(group), key, trace)
        for group in strata.values()
        for i, (key, trace) in enumerate(sorted(group))
    )
    return {n: [t for _, _, t in order[:n]] for n in sorted(set(budgets))}
