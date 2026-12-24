#!/usr/bin/env python3
"""Cross-family-judge quality GRPO shaping for the MemoraX writer (WB #355).

Quality stage of the memory-writer pipeline (SFT -> Quality GRPO ->
Efficiency GRPO). Rollouts are harvested per prompt group; each sibling
carries:

  * ``contract_valid``  — did the output satisfy the 5-field grounded write
    contract (schema AND verbatim quote grounding)? Computed offline by the
    contract parser, never by the rollout itself.
  * ``judge_score``     — quality in [0, 1] from a DIFFERENT model family
    than the writer policy (the cross-family judge), recorded with
    ``judge_family`` / ``writer_family`` so same-family judging is rejected
    at harvest-admission time.
  * ``abstained``       — rollout emitted ``{"memories": []}``.
  * ``gold_abstain``    — case label: abstention was the correct decision.

Reward composition per rollout:

  * contract invalid  -> reward 0.0 (judge opinion is irrelevant on
    non-conforming output; this is what keeps the contract load-bearing).
    Checked before abstention shaping — an invalid-contract abstention
    earns nothing.
  * contract valid    -> reward = judge_score.
  * abstained         -> reward = ABSTAIN_CORRECT / ABSTAIN_WRONG depending
    on ``gold_abstain``; unlabeled abstentions get ABSTAIN_UNLABELED.
    Abstention reward never exceeds the mean judge score of correct writes,
    so a policy cannot win the group by refusing to write.
  * valid write on a case where abstaining was correct -> ABSTAIN_WRONG —
    the mirror of a wrong abstention, below ABSTAIN_CORRECT.

Admission refuses rows missing ``judge_family``/``writer_family`` (a
harvest without the columns is exactly what the gate is for; a column of
spaces is a missing one), rows whose judge family equals the writer
family, ``judge_score`` outside [0, 1], and valid writes with no
``judge_score`` at all.

``gold_abstain`` labels the case, not the rollout. A harvest may put it on
some siblings only (the abstaining ones, say): the one label the group
carries is then the label of every sibling. Read per rollout, a write
without the column beside a labelled correct abstention got its judge
score and won the group. A group with both ``true`` and ``false`` is
refused.

Advantages are plain group-relative GRPO: ``adv = (r - mean r) / (std r +
eps)`` over siblings of the same prompt group.

Stdlib only — shaping runs on harvested rollout metadata, no model needed.
``python3 cross_judge_quality_grpo.py --selftest`` runs a smoke check.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, Iterable, Mapping, Sequence

SCHEMA = "cross-judge-quality-grpo/1"

_EPS = 1e-8
# Reward for a correctly- or incorrectly-chosen abstention, and for an
# abstention on an unlabeled case. Tuned so abstaining on an emit-gold case
# is strictly worse than a mediocre valid write (judge ~0.4).
ABSTAIN_CORRECT = 0.6
ABSTAIN_WRONG = 0.1
ABSTAIN_UNLABELED = 0.3


def _num(x: Any, name: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError(f"{name} must be a number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {x!r}")
    return v


def admit_rollout(row: Mapping[str, Any], i: int) -> dict[str, Any]:
    """Validate one harvested rollout row; refuses same-family judging."""
    if not isinstance(row, Mapping):
        raise ValueError(f"rollout {i}: not an object")
    if not isinstance(row.get("contract_valid"), bool):
        raise ValueError(f"rollout {i}: missing bool 'contract_valid'")
    if not isinstance(row.get("abstained"), bool):
        raise ValueError(f"rollout {i}: missing bool 'abstained'")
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
        "gold_abstain": gold,
        "judge_score": judge_score,
    }


def quality_reward(row: Mapping[str, Any]) -> float:
    """Reward for one admitted rollout."""
    if not row["contract_valid"]:
        return 0.0  # contract is load-bearing — checked before abstention shaping
    gold = row.get("gold_abstain")
    if row["abstained"]:
        if gold is None:
            return ABSTAIN_UNLABELED
        return ABSTAIN_CORRECT if gold else ABSTAIN_WRONG
    if gold is True:
        return ABSTAIN_WRONG  # wrote where abstaining was correct — mirror of wrong abstention
    return row["judge_score"]


def case_label(rows: Sequence[Mapping[str, Any]], g: Any) -> bool | None:
    """The ``gold_abstain`` of the case: the one label its rollouts carry, or None when none carries one."""
    labels = {r["gold_abstain"] for r in rows if r["gold_abstain"] is not None}
    if len(labels) > 1:
        raise ValueError(
            f"group {g}: 'gold_abstain' is true on one rollout and false on "
            f"another — it labels the case, so its rollouts cannot disagree"
        )
    return labels.pop() if labels else None


def group_advantages(rewards: Sequence[float]) -> list[float]:
    """Plain group-relative GRPO advantages."""
    n = len(rewards)
    if n == 0:
        return []
    mean = sum(rewards) / n
    var = sum((r - mean) ** 2 for r in rewards) / n
    std = math.sqrt(var)
    return [(r - mean) / (std + _EPS) for r in rewards]


def shape_groups(
    groups: Iterable[Sequence[Mapping[str, Any]]],
) -> list[list[dict[str, float]]]:
    """Admit rows, compute rewards, return per-group advantages."""
    out: list[list[dict[str, float]]] = []
    for g, group in enumerate(groups):
        if not isinstance(group, (list, tuple)):
            raise ValueError(f"group {g}: not a list of rollouts")
        if not group:
            raise ValueError(f"group {g}: no rollouts")
        rows = [admit_rollout(r, f"{g}.{i}") for i, r in enumerate(group)]
        label = case_label(rows, g)
        rows = [{**r, "gold_abstain": label} for r in rows]
        rewards = [quality_reward(r) for r in rows]
        judged = [
            r["judge_score"] for r in rows
            if r["contract_valid"] and not r["abstained"]
            and r["gold_abstain"] is not True
        ]
        if judged:
            ceiling = sum(judged) / len(judged)
            rewards = [
                min(r, ceiling) if row["abstained"] else r
                for row, r in zip(rows, rewards)
            ]
        advs = group_advantages(rewards)
        out.append([{"advantage": a, "reward": r} for a, r in zip(advs, rewards)])
    return out


def _selftest() -> None:
    groups = [
        [  # emit-gold: a good grounded write should beat a bad one and an abstain
            {"contract_valid": True, "abstained": False, "judge_score": 0.9,
             "judge_family": "glm", "writer_family": "qwen"},
            {"contract_valid": False, "abstained": False, "judge_score": 0.9,
             "judge_family": "glm", "writer_family": "qwen"},
            {"contract_valid": True, "abstained": True, "gold_abstain": False,
             "judge_family": "glm", "writer_family": "qwen"},
        ],
    ]
    shaped = shape_groups(groups)
    advs = [r["advantage"] for r in shaped[0]]
    assert advs[0] > advs[1], "valid+judge-0.9 must beat contract-invalid"
    assert advs[1] < 0 < advs[0]
    assert advs[0] > advs[2], "abstaining on emit-gold loses to a good write"
    # same-family judge rejected at admission
    try:
        admit_rollout({"contract_valid": True, "abstained": False,
                       "judge_score": 0.5, "judge_family": "qwen",
                       "writer_family": "qwen"}, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("same-family judge was not rejected")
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
