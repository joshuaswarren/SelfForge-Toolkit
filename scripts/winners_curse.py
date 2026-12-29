#!/usr/bin/env python3
"""Winner's-curse statistics shared by the SelfForge gates (workbook #203).

Pure stdlib — no scipy. One place for:

- exact two-sided McNemar p-values on paired pass/fail outcomes
- Sidak / Holm-Bonferroni adjusted alpha over a cumulative candidate count N
- A/A identical-seed null sigma and the promotion noise floor
- paired pass/fail extraction from held-out result rows

Policy (assembling these into accept/reject decisions) lives with the callers;
this module only carries the statistics so both gates test the same math.
"""

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence


def mcnemar_exact_two_sided(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value for b win/lose discordant pairs.

    Under H0 each discordant pair is a fair coin flip: X ~ Binomial(b+c, 0.5),
    p = 2 * P(X <= min(b, c)), capped at 1. (Same math as the sixcat gate's
    copy — that one is frozen in merged #91, this is the shared going-forward
    implementation.)
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # The sum stays a big int and 1 << n is the exact denominator; float() runs
    # once at the end, so n past the float range (n >= 1024, where 2.0**n raises
    # OverflowError) still yields a p-value.
    p = float(Fraction(2 * sum(math.comb(n, i) for i in range(k + 1)), 1 << n))
    return min(p, 1.0)


def sidak_alpha(alpha: float, trials: int) -> float:
    """Sidak-adjusted per-comparison alpha for `trials` cumulative candidates."""
    if trials < 1:
        raise ValueError("trials must be >= 1")
    return 1.0 - (1.0 - alpha) ** (1.0 / trials)


def holm_alpha(alpha: float, trials: int, rank: int = 1) -> float:
    """Holm-Bonferroni step-down threshold for the `rank`-smallest observed p.

    With a single observed comparison among `trials` cumulative candidates the
    relevant step is rank 1: alpha / trials (identical to plain Bonferroni,
    strictly more conservative than Sidak).
    """
    if trials < 1:
        raise ValueError("trials must be >= 1")
    if not 1 <= rank <= trials:
        raise ValueError("rank must be in [1, trials]")
    return alpha / (trials - rank + 1)


def adjusted_alpha(alpha: float, trials: int, method: str = "holm") -> float:
    """Dispatch on method: 'holm' (default) or 'sidak'."""
    if method == "holm":
        return holm_alpha(alpha, trials)
    if method == "sidak":
        return sidak_alpha(alpha, trials)
    raise ValueError(f"unknown adjustment method: {method!r}")


def sigma_null(samples: Sequence[float]) -> float:
    """Sample stdev of identical-seed A/A repeats (the null noise scale).

    Fewer than 2 samples carry no spread information -> 0.0, which makes the
    noise floor degenerate to zero: callers must treat that as "floor not
    measured", never as "floor is zero".
    """
    if len(samples) < 2:
        return 0.0
    mean = sum(samples) / len(samples)
    return math.sqrt(sum((s - mean) ** 2 for s in samples) / (len(samples) - 1))


def aa_jitter_ratios(pairs: Sequence[tuple[float, float]]) -> list[float]:
    """Ratios a/b from identical-config A/A timing pairs (null distribution ~ 1.0)."""
    out = []
    for a, b in pairs:
        if a <= 0 or b <= 0:
            raise ValueError("A/A timings must be positive")
        out.append(a / b)
    return out


def aa_noise_floor(sigma: float, k: float = 2.0) -> float:
    """Promotion noise floor: an observed effect must exceed k * sigma_null."""
    if k <= 0:
        raise ValueError("k must be > 0")
    return k * sigma


def paired_pass_fail(
    cand_rows: Sequence[Mapping[str, Any]],
    base_rows: Sequence[Mapping[str, Any]],
    key: str = "eval_id",
    *,
    require_complete: bool = False,
) -> tuple[int, int]:
    """(b, c) over rows pairable by `key`: b = cand pass & base fail, c = the reverse.

    Exploratory comparisons may skip unpaired rows. Promotion gates require
    nonempty, identical cohorts with unique IDs and actual boolean outcomes.
    """

    def okmap(rows: Sequence[Mapping[str, Any]], side: str) -> dict[Any, bool]:
        out: dict[Any, bool] = {}
        for n, row in enumerate(rows, 1):
            if require_complete and not isinstance(row, Mapping):
                raise ValueError(f"{side} row {n}: expected an object")
            k, passed = row.get(key), row.get("pass")
            if require_complete:
                if not (type(k) is int or isinstance(k, str) and k.strip()):
                    raise ValueError(f"{side} row {n}: expected a nonempty {key}")
                if k in out:
                    raise ValueError(f"{side} row {n}: duplicate {key} {k!r}")
                if type(passed) is not bool:
                    raise ValueError(f"{side} row {n}: pass must be a boolean")
            if k is not None:
                out[k] = bool(passed)
        if require_complete and not out:
            raise ValueError(f"{side} has no eval results")
        return out

    cand, base = okmap(cand_rows, "candidate"), okmap(base_rows, "baseline")
    if require_complete and cand.keys() != base.keys():
        raise ValueError(
            "candidate and baseline must cover the same eval IDs "
            f"({len(cand.keys() - base.keys())} candidate-only, "
            f"{len(base.keys() - cand.keys())} baseline-only)"
        )
    shared = cand.keys() & base.keys()
    b = sum(1 for k in shared if cand[k] and not base[k])
    c = sum(1 for k in shared if base[k] and not cand[k])
    return b, c


def load_result_rows(path: str | Path) -> list[dict[str, Any]]:
    """Result rows from an eval_heldout output jsonl ({eval_id, pass, ...})."""
    rows: list[dict[str, Any]] = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows
