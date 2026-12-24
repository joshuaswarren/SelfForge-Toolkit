#!/usr/bin/env python3
"""Directional DPO pair construction for the MemoraX writer (WB #355).

Preference-pair mining applied BETWEEN the quality and efficiency GRPO
rounds (or standalone). For each harvested case we pick a ``chosen`` and a
``rejected`` rollout along ONE named direction — mixing directions inside a
pair teaches nothing:

  * ``abstention`` — chosen abstains on gold-abstain cases (or emits a
    valid write on emit cases); rejected does the wrong thing.
  * ``grounding``  — chosen's quote is verbatim in the turn; rejected's is
    fabricated or drawn from prior turns.
  * ``brevity``    — both valid; chosen is the shortest valid sibling,
    rejected the longest (quality held within QUALITY_TIE of each other).

Input JSONL: one case per line, ``{id, direction, rollouts: [...]}`` where
each rollout carries ``text`` (raw completion), ``contract_valid``,
``quote_grounded``, ``judge_score``, ``n_tokens``, ``abstained`` and
``gold_abstain`` as available.

Output JSONL: ``{id, direction, chosen, rejected}``.

Stdlib only. ``python3 directional_dpo.py --selftest`` runs a smoke check.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, Iterable, Mapping, Optional

SCHEMA = "directional-dpo/1"

DIRECTIONS = ("abstention", "grounding", "brevity")
# Judge scores within this band count as a quality tie for brevity pairs.
QUALITY_TIE = 0.15


def _rollout(row: Mapping[str, Any], i: int) -> dict[str, Any]:
    """Validate one harvested rollout row — same admission as the GRPO stages."""
    text = row.get("text")
    if not isinstance(text, str):
        raise ValueError(f"rollout {i}: missing 'text'")
    contract_valid = row.get("contract_valid")
    if not isinstance(contract_valid, bool):
        raise ValueError(f"rollout {i}: missing bool 'contract_valid'")
    quote_grounded = row.get("quote_grounded")
    if not isinstance(quote_grounded, bool):
        raise ValueError(f"rollout {i}: missing bool 'quote_grounded'")
    abstained = row.get("abstained")
    if not isinstance(abstained, bool):
        raise ValueError(f"rollout {i}: missing bool 'abstained'")
    gold = row.get("gold_abstain")
    if gold is not None and not isinstance(gold, bool):
        raise ValueError(f"rollout {i}: 'gold_abstain' must be bool or absent")
    score = row.get("judge_score")
    if contract_valid and not abstained and score is None:
        raise ValueError(f"rollout {i}: valid write has no 'judge_score'")
    if score is None:
        score = 0.0
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        raise ValueError(f"rollout {i}: judge_score must be a finite number")
    judge_score = float(score)
    if not 0.0 <= judge_score <= 1.0:
        raise ValueError(f"rollout {i}: judge_score {judge_score!r} outside [0, 1]")
    n_tokens = row.get("n_tokens")
    if isinstance(n_tokens, bool) or not isinstance(n_tokens, (int, float)) or not math.isfinite(n_tokens):
        raise ValueError(f"rollout {i}: missing number 'n_tokens'")
    if n_tokens < 0:
        raise ValueError(f"rollout {i}: n_tokens must be >= 0")
    return {
        "text": text,
        "contract_valid": contract_valid,
        "quote_grounded": quote_grounded,
        "abstained": abstained,
        "gold_abstain": gold,
        "judge_score": judge_score,
        "n_tokens": int(n_tokens),
    }


def _pair_abstention(rows: list[dict[str, Any]]) -> Optional[tuple[str, str]]:
    chosen = [
        r for r in rows
        if (r["abstained"] and r["gold_abstain"] is True)
        or (not r["abstained"] and r["contract_valid"] and r["gold_abstain"] is False)
    ]
    rejected = [
        r for r in rows
        if (r["abstained"] and r["gold_abstain"] is False)
        or (not r["abstained"] and r["gold_abstain"] is True)
    ]
    if not chosen or not rejected:
        return None
    return max(chosen, key=lambda r: r["judge_score"])["text"], rejected[0]["text"]


def _pair_grounding(rows: list[dict[str, Any]]) -> Optional[tuple[str, str]]:
    chosen = [
        r for r in rows
        if r["contract_valid"] and r["quote_grounded"] and not r["abstained"]
    ]
    rejected = [
        r for r in rows if not r["abstained"] and (not r["contract_valid"] or not r["quote_grounded"])
    ]
    if not chosen or not rejected:
        return None
    return max(chosen, key=lambda r: r["judge_score"])["text"], rejected[0]["text"]


def _pair_brevity(rows: list[dict[str, Any]]) -> Optional[tuple[str, str]]:
    valid = [r for r in rows if r["contract_valid"] and not r["abstained"]]
    if len(valid) < 2:
        return None
    valid.sort(key=lambda r: r["n_tokens"])
    shortest, longest = valid[0], valid[-1]
    if shortest["n_tokens"] == longest["n_tokens"]:
        return None
    if abs(shortest["judge_score"] - longest["judge_score"]) > QUALITY_TIE:
        return None  # brevity pairs only on quality ties — never trade quality for length
    return shortest["text"], longest["text"]


_PAIRERS = {
    "abstention": _pair_abstention,
    "grounding": _pair_grounding,
    "brevity": _pair_brevity,
}


def build_pairs(
    cases: Iterable[Mapping[str, Any]],
) -> tuple[list[dict[str, str]], dict[str, int]]:
    pairs: list[dict[str, str]] = []
    stats = {"seen": 0, "emitted": 0, "skipped": 0}
    for i, case in enumerate(cases):
        stats["seen"] += 1
        direction = case.get("direction")
        pairer = _PAIRERS.get(direction) if isinstance(direction, str) else None
        if pairer is None:
            raise ValueError(f"case {i}: direction must be one of {DIRECTIONS}")
        rows = [_rollout(r, f"{i}.{j}") for j, r in enumerate(case.get("rollouts") or [])]
        pair = pairer(rows)
        if pair is None:
            stats["skipped"] += 1
            continue
        pairs.append(
            {
                "id": str(case.get("id", i)),
                "direction": direction,
                "chosen": pair[0],
                "rejected": pair[1],
            }
        )
        stats["emitted"] += 1
    return pairs, stats


def _selftest() -> None:
    cases = [
        {
            "id": "a",
            "direction": "abstention",
            "rollouts": [
                {"text": '{"memories": []}', "abstained": True, "gold_abstain": True,
                 "contract_valid": False, "quote_grounded": False, "n_tokens": 6},
                {"text": '{"memories": [{"category":"fact","content":"x","entityRef":"","confidence":0.5,"quote":"hi"}]}',
                 "abstained": False, "gold_abstain": True, "contract_valid": True,
                 "quote_grounded": True, "judge_score": 0.8, "n_tokens": 60},
            ],
        },
        {
            "id": "b",
            "direction": "brevity",
            "rollouts": [
                {"text": "short", "contract_valid": True, "quote_grounded": True,
                 "abstained": False, "judge_score": 0.9, "n_tokens": 20},
                {"text": "long", "contract_valid": True, "quote_grounded": True,
                 "abstained": False, "judge_score": 0.85, "n_tokens": 80},
            ],
        },
    ]
    pairs, stats = build_pairs(cases)
    assert stats == {"seen": 2, "emitted": 2, "skipped": 0}, stats
    assert pairs[0]["chosen"] == '{"memories": []}'
    assert pairs[1]["chosen"] == "short" and pairs[1]["rejected"] == "long"
    print("selftest ok", stats)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="inp", help="cases JSONL")
    ap.add_argument("--out", dest="out", help="DPO pairs JSONL")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        _selftest()
        return 0
    if not args.inp or not args.out:
        ap.error("--in and --out are required")
    with open(args.inp, encoding="utf-8") as fh:
        cases = [json.loads(line) for line in fh if line.strip()]
    pairs, stats = build_pairs(cases)
    with open(args.out, "w", encoding="utf-8") as fh:
        for p in pairs:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(json.dumps({"schema": SCHEMA, "stats": stats}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
