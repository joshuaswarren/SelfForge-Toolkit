#!/usr/bin/env python3
"""Efficiency GRPO shaping for the MemoraX writer (WB #355).

Third pipeline stage (SFT -> Quality GRPO -> Efficiency GRPO). Quality
pressure is already installed by the previous stage; this stage buys
cheapness without selling correctness. Each harvested rollout carries:

  * ``contract_valid`` — 5-field contract + verbatim quote check
  * ``judge_score``    — cross-family quality in [0, 1]
  * ``n_tokens``       — completion token count (including JSON overhead)
  * ``abstained`` / ``gold_abstain`` / ``judge_family`` / ``writer_family``
    — as in the quality stage, with the same admission rules (families
    required and must differ, ``judge_score`` in [0, 1], valid writes must
    carry one). ``gold_abstain`` labels the case: the one label a group
    carries is the label of every sibling, and a group with both ``true``
    and ``false`` is refused.

Reward:

  * invalid contract          -> 0.0 — no length reward can rescue drift.
    Checked before abstention shaping: an invalid-contract abstention
    earns nothing.
  * correct abstention        -> ABSTAIN_REWARD (cheap AND correct).
  * wrong abstention          -> 0.0.
    Any abstention reward is capped at the group's mean judge score of
    correct writes, as in the quality stage — a policy cannot win the
    group by refusing to write.
  * valid write on a case where abstaining was correct -> 0.0 — the
    mirror of a wrong abstention.
  * valid write               -> judge_score * length_factor, where
    length_factor = 1 / (1 + LENGTH_COEF * rel_len) with rel_len the
    write's token count relative to the group's SHORTEST valid write.
    The shortest valid sibling keeps ~full quality credit; longer ones
    decay smoothly. Unlabeled abstentions get ABSTAIN_NEUTRAL. A write
    never loses more than QUALITY_TIE of reward to length — cheapness is
    bought only where it cannot flip a real quality gap.

Advantages are group-relative GRPO, same as the quality stage.

Stdlib only. ``python3 efficiency_grpo.py --selftest`` runs a smoke check.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, Iterable, Mapping, Sequence

SCHEMA = "efficiency-grpo/1"

_EPS = 1e-8
LENGTH_COEF = 2.0          # decay rate vs the group's shortest valid write
ABSTAIN_REWARD = 0.7       # correct abstention: cheap and right
ABSTAIN_NEUTRAL = 0.3      # unlabeled abstention
QUALITY_TIE = 0.15         # max reward a write may lose to length
MAX_TOKEN_COUNT = (1 << 63) - 1


def _num(x: Any, name: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError(f"{name} must be a number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {x!r}")
    return v


def admit_rollout(row: Mapping[str, Any], i: int) -> dict[str, Any]:
    if not isinstance(row, Mapping):
        raise ValueError(f"rollout {i}: not an object")
    if not isinstance(row.get("contract_valid"), bool):
        raise ValueError(f"rollout {i}: missing bool 'contract_valid'")
    if not isinstance(row.get("abstained"), bool):
        raise ValueError(f"rollout {i}: missing bool 'abstained'")
    n_tokens = row.get("n_tokens")
    if type(n_tokens) is not int or not 0 <= n_tokens <= MAX_TOKEN_COUNT:
        raise ValueError(f"rollout {i}: n_tokens must be a non-negative integer through {MAX_TOKEN_COUNT}")
    gold = row.get("gold_abstain")
    if gold is not None and not isinstance(gold, bool):
        raise ValueError(f"rollout {i}: 'gold_abstain' must be bool or absent")
    judge_family = row.get("judge_family")
    writer_family = row.get("writer_family")
    if not isinstance(judge_family, str) or not judge_family.strip():
        raise ValueError(
            f"rollout {i}: missing 'judge_family' — a harvest without the "
            f"columns is exactly what the cross-family gate must refuse"
        )
    if not isinstance(writer_family, str) or not writer_family.strip():
        raise ValueError(
            f"rollout {i}: missing 'writer_family' — a harvest without the "
            f"columns is exactly what the cross-family gate must refuse"
        )
    if judge_family.strip().lower() == writer_family.strip().lower():
        raise ValueError(
            f"rollout {i}: judge_family {judge_family!r} equals "
            f"writer_family — cross-family judging required"
        )
    score = row.get("judge_score")
    if row["contract_valid"] and not row["abstained"] and score is None:
        raise ValueError(f"rollout {i}: valid write has no 'judge_score'")
    judge_score = _num(score if score is not None else 0.0, f"rollout {i}: judge_score")
    if not 0.0 <= judge_score <= 1.0:
        raise ValueError(f"rollout {i}: judge_score {judge_score!r} outside [0, 1]")
    return {
        "contract_valid": row["contract_valid"],
        "abstained": row["abstained"],
        "n_tokens": n_tokens,
        "gold_abstain": gold,
        "judge_score": judge_score,
    }


def case_label(rows: Sequence[Mapping[str, Any]]) -> bool | None:
    """The ``gold_abstain`` of the case: the one label its rollouts carry, or None when none carries one."""
    labels = {r.get("gold_abstain") for r in rows} - {None}
    if len(labels) > 1:
        raise ValueError(
            "'gold_abstain' is true on one rollout of the group and false on "
            "another — it labels the case, so its rollouts cannot disagree"
        )
    return labels.pop() if labels else None


def efficiency_rewards(rows: Sequence[Mapping[str, Any]]) -> list[float]:
    """Rewards for one admitted group (length factor is group-relative)."""
    # One label for the case. Read per rollout, a write without the column
    # beside a labelled correct abstention kept its judge score and won.
    gold = case_label(rows)
    shortest = min(
        (r["n_tokens"] for r in rows if not r["abstained"] and r["contract_valid"]),
        default=None,
    )
    judged = [
        r["judge_score"] for r in rows
        if r["contract_valid"] and not r["abstained"]
        and gold is not True
    ]
    ceiling = sum(judged) / len(judged) if judged else None
    rewards: list[float] = []
    for r in rows:
        if not r["contract_valid"]:
            rewards.append(0.0)
            continue
        if r["abstained"]:
            if gold is None:
                base = ABSTAIN_NEUTRAL
            else:
                base = ABSTAIN_REWARD if gold else 0.0
            rewards.append(min(base, ceiling) if ceiling is not None else base)
            continue
        if gold is True:
            rewards.append(0.0)  # wrote where abstaining was correct
            continue
        # `is not None`, not truthiness: a shortest of 0 tokens (a valid write
        # that tokenizes to nothing) still carries a length factor — it keeps
        # its own full credit and decays every longer sibling.
        # Treating 0 as "no valid write" made the stage a silent no-op for any
        # group that contained one.
        rel = (r["n_tokens"] - shortest) / (shortest + _EPS) if shortest is not None else 0.0
        penalized = r["judge_score"] / (1.0 + LENGTH_COEF * rel)
        rewards.append(max(penalized, r["judge_score"] - QUALITY_TIE))
    return rewards


def group_advantages(rewards: Sequence[float]) -> list[float]:
    n = len(rewards)
    if n == 0:
        return []
    mean = sum(rewards) / n
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / n)
    return [(r - mean) / (std + _EPS) for r in rewards]


def shape_groups(
    groups: Iterable[Sequence[Mapping[str, Any]]],
) -> list[list[dict[str, float]]]:
    out: list[list[dict[str, float]]] = []
    for g, group in enumerate(groups):
        if not isinstance(group, (list, tuple)):
            raise ValueError(f"group {g}: not a list of rollouts")
        if not group:
            raise ValueError(f"group {g}: no rollouts")
        rows = [admit_rollout(r, f"{g}.{i}") for i, r in enumerate(group)]
        try:
            rewards = efficiency_rewards(rows)
        except ValueError as e:
            raise ValueError(f"group {g}: {e}") from None
        out.append(
            [{"advantage": a, "reward": r} for a, r in zip(group_advantages(rewards), rewards)]
        )
    return out


def _selftest() -> None:
    fam = {"judge_family": "glm", "writer_family": "qwen"}
    groups = [
        [  # equal judge scores: the shorter valid write wins
            {"contract_valid": True, "abstained": False, "judge_score": 0.9,
             "n_tokens": 20, **fam},
            {"contract_valid": True, "abstained": False, "judge_score": 0.9,
             "n_tokens": 60, **fam},
            {"contract_valid": True, "abstained": True, "gold_abstain": False,
             "judge_score": 0.0, "n_tokens": 15, **fam},
        ],
    ]
    shaped = shape_groups(groups)
    advs = [r["advantage"] for r in shaped[0]]
    assert advs[0] > advs[1], "shorter valid write must beat longer at equal quality"
    assert advs[1] > advs[2], "any valid write beats wrong abstention"
    print("selftest ok")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="inp", help="groups JSONL: {group: [rollouts]}")
    ap.add_argument("--out", dest="out", help="shaped advantages JSONL")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        _selftest()
        return 0
    if not args.inp or not args.out:
        ap.error("--in and --out are required")
    with open(args.inp, encoding="utf-8") as fh:
        groups = [json.loads(line)["group"] for line in fh if line.strip()]
    shaped = shape_groups(groups)
    if shaped:
        with open(args.out, "w", encoding="utf-8") as fh:
            for advs in shaped:
                fh.write(json.dumps({"schema": SCHEMA, "group": advs}) + "\n")
    print(json.dumps({"schema": SCHEMA, "groups": len(shaped)}))
    return 0 if shaped else 1  # an empty harvest is not a shaped batch


if __name__ == "__main__":
    sys.exit(main())
