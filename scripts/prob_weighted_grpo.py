#!/usr/bin/env python3
"""Self-damping prob-weighted offline GRPO (HALO T1-06, reasoning compression).

Offline advantage shaping for GRPO groups harvested at rollout time: each
sibling rollout carries ``reward`` (verifier outcome), ``n_tokens``
(completion length) and ``mean_log_prob`` (the rollout policy's own mean
log-prob over generated tokens — its confidence in the trajectory). This
module reshapes the plain group-relative advantages to compress reasoning
length WITHOUT touching correctness pressure:

  * ``adv_i = (r_i - mean r) / (std r + eps)`` — the GRPO baseline.
  * Compression only fires when the group is already easy:
    ``gate = clamp((acc - accuracy_floor) / (1 - accuracy_floor), 0, 1)`` —
    zero pressure at or below ``accuracy_floor`` (hard problems keep every
    reasoning token), ramping linearly to full pressure on all-correct
    groups. This is the *self-damping*: the model's own accuracy decides
    how hard it may squeeze.
  * The pressure on a correct rollout is further weighted by the policy's
    OWN probability of that trajectory:
    ``conf_i = clamp(exp(mean_logp_i), exp(min_log_prob), 1)`` — a lucky
    low-probability pass is not evidence the reasoning was wasteful, so it
    gets at most ``exp(min_log_prob)`` of the length boost.
  * Only CORRECT rollouts earn the length boost; a wrong answer can never
    gain advantage by being short. The boost favors the shortest confident
    correct sibling: ``adv_i += gate * length_coef * conf_i * (1 - rel_len_i)``
    where ``rel_len_i`` is the rollout's length relative to the group's
    longest correct completion.

Stdlib only — the shaping runs on rollout metadata, no model needed.
``python3 prob_weighted_grpo.py --selftest`` runs a smoke check.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, Iterable, Mapping

SCHEMA = "prob-weighted-grpo/1"

MIN_LOG_PROB = -1.0        # trajectories less likely than this get floor weight
ACCURACY_FLOOR = 0.20      # no compression pressure below this group accuracy
LENGTH_COEF = 0.5          # max advantage boost for the shortest confident win
_EPS = 1e-8


def _float(x: Any, name: str) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {x!r}") from None
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {x!r}")
    return v


def _rollout(row: Mapping[str, Any], i: int) -> tuple[float, int, float]:
    if "reward" not in row:
        raise ValueError(f"rollout {i}: missing 'reward'")
    r = _float(row["reward"], f"rollout {i} reward")
    n = row.get("n_tokens")
    if type(n) is not int or n < 0:     # a guessed 0 would earn the full boost
        raise ValueError(f"rollout {i}: n_tokens must be an explicit "
                         f"non-negative integer, got {n!r}")
    lp = _float(row.get("mean_log_prob", -math.inf),
                f"rollout {i} mean_log_prob")
    if lp > 0:
        raise ValueError(f"rollout {i}: mean_log_prob {lp} > 0")
    return r, n, lp


def group_accuracy(rewards: Iterable[float]) -> float:
    """Fraction of rollouts the verifier passed (reward > 0)."""
    rs = list(rewards)
    if not rs:
        raise ValueError("empty group")
    return sum(1 for r in rs if r > 0) / len(rs)


def compression_gate(accuracy: float, *,
                     accuracy_floor: float = ACCURACY_FLOOR) -> float:
    """0 below the floor -> 1 at perfect accuracy; linear ramp between."""
    if not 0.0 <= accuracy_floor < 1.0:
        raise ValueError(f"accuracy_floor must lie in [0, 1), got {accuracy_floor}")
    if not math.isfinite(accuracy):
        raise ValueError(f"accuracy must be finite, got {accuracy}")
    return min(1.0, max(0.0, (accuracy - accuracy_floor) / (1.0 - accuracy_floor)))


def confidence_weight(mean_log_prob: float, *,
                      min_log_prob: float = MIN_LOG_PROB) -> float:
    """The trajectory's own probability, floored at exp(min_log_prob).

    A rollout the policy barely produced (logp << min_log_prob) carries at
    most ``exp(min_log_prob)`` of the compression weight — self-damping by
    the policy's own assignment of probability.
    """
    if not -math.inf < min_log_prob < 0:
        raise ValueError("min_log_prob must be finite and negative, "
                         f"got {min_log_prob}")
    if not math.isfinite(mean_log_prob):
        return math.exp(min_log_prob)
    return min(1.0, max(math.exp(min_log_prob), math.exp(mean_log_prob)))


def grpo_advantages(rewards: list[float], *, eps: float = _EPS) -> list[float]:
    """Plain group-relative advantages: zero-mean, unit-std."""
    if not rewards:
        raise ValueError("empty group")
    if not 0 < eps < math.inf:
        raise ValueError(f"eps must be finite and positive, got {eps}")
    rewards = [_float(r, f"reward {i}") for i, r in enumerate(rewards)]
    try:
        mean = sum(rewards) / len(rewards)
        std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / len(rewards))
        adv = [(r - mean) / (std + eps) for r in rewards]
    except OverflowError:
        std, adv = math.inf, []
    # Finite rewards near the float limit overflow the sum or the square. An infinite
    # std turns every advantage into 0: finite, but the group trains nothing.
    if not all(map(math.isfinite, (std, *adv))):
        raise ValueError("rewards are too large to normalize")
    return adv


def prob_weighted_advantages(
    group: Iterable[Mapping[str, Any]],
    *,
    min_log_prob: float = MIN_LOG_PROB,
    accuracy_floor: float = ACCURACY_FLOOR,
    length_coef: float = LENGTH_COEF,
    eps: float = _EPS,
) -> tuple[list[float], dict[str, Any]]:
    """GRPO advantages with self-damped length compression on correct rows.

    ``group`` — sibling rollouts of ONE prompt, each a mapping with
    ``reward`` (>0 = verified correct), ``n_tokens``, ``mean_log_prob``.
    Returns ``(advantages, receipt)``; the receipt is a
    ``prob-weighted-grpo/1`` record of the gating for the run log.
    """
    if not 0.0 <= length_coef < math.inf:
        raise ValueError("length_coef must be finite and non-negative, "
                         f"got {length_coef}")
    rows = [_rollout(r, i) for i, r in enumerate(group)]
    if not rows:
        raise ValueError("empty group")
    rewards = [r for r, _, _ in rows]
    adv = grpo_advantages(rewards, eps=eps)
    acc = group_accuracy(rewards)
    gate = compression_gate(acc, accuracy_floor=accuracy_floor)

    confs = [confidence_weight(lp, min_log_prob=min_log_prob)
             for _, _, lp in rows]
    correct = [(i, n) for i, (r, n, _) in enumerate(rows) if r > 0]
    max_len = max((n for _, n in correct), default=1) or 1
    boosted = 0
    for i, n in correct:
        rel_len = min(1.0, n / max_len)
        boost = gate * length_coef * confs[i] * (1.0 - rel_len)
        adv[i] += boost
        boosted += boost > 0

    receipt = {
        "schema": SCHEMA,
        "group_size": len(rows),
        "accuracy": acc,
        "gate": gate,
        "min_log_prob": min_log_prob,
        "accuracy_floor": accuracy_floor,
        "length_coef": length_coef,
        "n_boosted": boosted,
        "adv_mean": sum(adv) / len(adv),
    }
    return adv, receipt


# --------------------------------------------------------------------- CLI

def _selftest() -> int:
    easy = [{"reward": 1, "n_tokens": n, "mean_log_prob": lp}
            for n, lp in ((100, -0.05), (400, -0.2), (900, -3.0), (0, -0.1))]
    easy[3]["reward"] = 0  # one failure: accuracy 0.75
    adv, rec = prob_weighted_advantages(easy)
    assert rec["gate"] > 0 and adv[0] > adv[1], (adv, rec)
    hard = [{"reward": 0, "n_tokens": n, "mean_log_prob": -0.1}
            for n in (50, 500, 300, 800, 120)] + [
                {"reward": 1, "n_tokens": 200, "mean_log_prob": -0.1}]
    adv2, rec2 = prob_weighted_advantages(hard)  # acc = 1/6 < floor -> gate 0
    base = grpo_advantages([0, 0, 0, 0, 0, 1])
    assert rec2["gate"] == 0.0
    assert adv2 == base, (adv2, base)
    print("prob_weighted_grpo selftest: pass")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--group", type=str, default=None,
                    help="JSON list of {reward, n_tokens, mean_log_prob} "
                         "to reshape; prints advantages + receipt")
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()
    if args.group is None:
        ap.error("--group or --selftest required")
    group = json.loads(args.group)
    adv, receipt = prob_weighted_advantages(group)
    print(json.dumps({"advantages": adv, "receipt": receipt}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
