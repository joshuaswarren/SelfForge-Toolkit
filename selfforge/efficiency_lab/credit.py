"""Coreglass-diff causal credit (arm b).

The baseline SFT treats every verified win as one sample. The compiler knows
better: a fix's causal contribution is the register spills it removed - the
counter delta Coreglass measures between the compiled baseline and the
candidate - and among the fixes of one task the *minimal* diff that removes
the spills is the one worth imitating.

    credit = 1 + 2 * spill_fraction * minimality

``spill_fraction`` is the share of the reference kernel's spills the fix
removed (0 when there is no counter evidence, so an evidence-free trace keeps
weight 1); ``minimality`` is ``minimal_diff_lines / diff_lines`` within the
group of fixes of the same task that remove spills - 1 for the smallest such
diff, smaller for a bigger change that removed the same spills.
"""
from __future__ import annotations

from collections.abc import Sequence

from .traces import VerifiedTrace

SPILL_WEIGHT = 2.0
MIN_CREDIT, MAX_CREDIT = 0.25, 3.0


def spill_credit(coreglass, minimality: float = 1.0) -> float:
    """Credit for one fix from its counters (1.0 without counter evidence)."""
    if coreglass is None:
        return 1.0
    if coreglass.n_spills_ref <= 0:
        return 1.0
    fraction = coreglass.spills_removed / coreglass.n_spills_ref
    credit = 1.0 + SPILL_WEIGHT * fraction * max(0.0, min(1.0, minimality))
    return max(MIN_CREDIT, min(MAX_CREDIT, credit))


def minimal_diffs(traces: Sequence[VerifiedTrace]) -> dict[tuple[str, str], int]:
    """Smallest diff that removes spills, per task group."""
    out: dict[tuple[str, str], int] = {}
    for t in traces:
        cg = t.coreglass
        if cg is None or cg.spills_removed <= 0:
            continue
        cur = out.get(t.group)
        out[t.group] = cg.diff_lines if cur is None else min(cur, cg.diff_lines)
    return out


def assign_coreglass_credit(traces: Sequence[VerifiedTrace]) -> list[float]:
    """Per-trace loss weights (same order as ``traces``)."""
    minimal = minimal_diffs(traces)
    credits: list[float] = []
    for t in traces:
        cg = t.coreglass
        if cg is None or cg.spills_removed <= 0:
            credits.append(1.0)
            continue
        floor = minimal[t.group]
        minimality = 1.0 if cg.diff_lines <= floor else floor / cg.diff_lines
        credits.append(spill_credit(cg, minimality))
    return credits
