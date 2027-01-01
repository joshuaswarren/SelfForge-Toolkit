"""Small statistical helpers shared by the science modules."""

from __future__ import annotations

import numpy as np
from scipy.stats import binomtest, norm


def wilson_interval(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if trials <= 0:
        return 0.0, 1.0
    z = float(norm.ppf(0.5 + confidence / 2.0))
    p = successes / trials
    denom = 1.0 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denom
    half = z * np.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denom
    return max(centre - half, 0.0), min(centre + half, 1.0)


def two_proportion_mde(
    n_per_arm: int,
    p_base: float,
    alpha: float = 0.05,
    power: float = 0.8,
) -> float:
    """Smallest pass-rate gap two independent arms of ``n_per_arm`` can detect.

    Normal approximation with the base-rate variance in both arms (two-sided
    test). Use it to check whether a ranking of adapter configurations on a
    small evaluation set is distinguishable from noise.
    """
    z = float(norm.ppf(1 - alpha / 2) + norm.ppf(power))
    return z * float(np.sqrt(2.0 * p_base * (1 - p_base) / n_per_arm))


def paired_sign_test_pvalue(wins: int, losses: int) -> float:
    """Exact two-sided sign test on discordant pairs (McNemar exact)."""
    n = wins + losses
    if n == 0:
        return 1.0
    return float(binomtest(wins, n, 0.5, alternative="two-sided").pvalue)
