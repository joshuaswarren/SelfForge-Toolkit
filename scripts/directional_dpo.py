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

What may be ``chosen``, in every direction, is what the GRPO stages pay:

  * a write is ``chosen`` only when it is contract-valid AND its quote is
    grounded, and never on a case whose gold label says abstain. The GRPO
    stages give that write ABSTAIN_WRONG / 0.0; a ``grounding`` or
    ``brevity`` pair that preferred it pushed the other way.
  * an abstention is ``chosen`` only when it is contract-valid. An output
    that starts as ``{"memories": []}`` and goes on in prose earns nothing
    in the GRPO stages and is no target here.
  * ``rejected`` differs from ``chosen`` in the named direction: a
    ``grounding`` reject has an ungrounded quote (a grounded write with an
    extra field fails another rule), and an ``abstention`` reject is a
    clean abstention or a clean write, the wrong one for the case.
  * a pair whose two texts are the same is no pair.

Input JSONL: one case per line, ``{id, direction, rollouts: [...]}`` where
each rollout carries ``text`` (raw completion), ``contract_valid``,
``quote_grounded``, ``judge_score``, ``n_tokens``, ``abstained``,
``judge_family`` and ``writer_family``, and ``gold_abstain`` as available.
The judge score picks ``chosen`` and holds the brevity tie, so the families
are required and must differ, as in the GRPO stages. ``gold_abstain``
labels the case: the one label its rollouts carry is the label of each, and
a case with both ``true`` and ``false`` is refused.

Output JSONL: ``{id, direction, chosen, rejected}``.

Stdlib only. ``python3 directional_dpo.py --selftest`` runs a smoke check.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from fractions import Fraction
from typing import Any, Iterable, Mapping, Optional

import memorax_cli
from eval_artifacts import atomic_text

SCHEMA = "directional-dpo/1"

DIRECTIONS = ("abstention", "grounding", "brevity")
# Judge scores within this band count as a quality tie for brevity pairs.
QUALITY_TIE = 0.15


def _rollout(row: Mapping[str, Any], i: int) -> dict[str, Any]:
    """Validate one harvested rollout row — same admission as the GRPO stages."""
    if not isinstance(row, Mapping):
        raise ValueError(f"rollout {i}: not an object")
    for column in ("judge_family", "writer_family"):
        if not isinstance(row.get(column), str) or not row[column].strip():
            raise ValueError(
                f"rollout {i}: missing '{column}' — a harvest without the "
                f"columns is exactly what the cross-family gate must refuse"
            )
    if row["judge_family"].strip().lower() == row["writer_family"].strip().lower():
        raise ValueError(
            f"rollout {i}: judge_family {row['judge_family']!r} equals "
            f"writer_family — cross-family judging required"
        )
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


def _good_write(r: Mapping[str, Any]) -> bool:
    return not r["abstained"] and r["contract_valid"] and r["quote_grounded"]


def _clean_abstention(r: Mapping[str, Any]) -> bool:
    return r["abstained"] and r["contract_valid"]


def _case_label(rows: list[dict[str, Any]], i: Any) -> Optional[bool]:
    """The ``gold_abstain`` of the case: the one label its rollouts carry, or None when none carries one."""
    labels = {r["gold_abstain"] for r in rows if r["gold_abstain"] is not None}
    if len(labels) > 1:
        raise ValueError(
            f"case {i}: 'gold_abstain' is true on one rollout and false on "
            f"another — it labels the case, so its rollouts cannot disagree"
        )
    return labels.pop() if labels else None


def _pair_abstention(rows: list[dict[str, Any]], gold: Optional[bool]) -> Optional[tuple[str, str]]:
    if gold is None:
        return None  # no label, no right decision to prefer
    writes, abstentions = [r for r in rows if _good_write(r)], [r for r in rows if _clean_abstention(r)]
    chosen, rejected = (abstentions, writes) if gold else (writes, abstentions)
    if not chosen or not rejected:
        return None
    return max(chosen, key=lambda r: r["judge_score"])["text"], rejected[0]["text"]


def _pair_grounding(rows: list[dict[str, Any]], gold: Optional[bool]) -> Optional[tuple[str, str]]:
    if gold is True:
        return None  # no write is the answer where abstaining was correct
    chosen = [r for r in rows if _good_write(r)]
    rejected = [r for r in rows if not r["abstained"] and not r["quote_grounded"]]
    if not chosen or not rejected:
        return None
    return max(chosen, key=lambda r: r["judge_score"])["text"], rejected[0]["text"]


def _pair_brevity(rows: list[dict[str, Any]], gold: Optional[bool]) -> Optional[tuple[str, str]]:
    if gold is True:
        return None  # the shortest write is still a wrong write there
    valid = [r for r in rows if _good_write(r)]
    if len(valid) < 2:
        return None
    valid.sort(key=lambda r: r["n_tokens"])
    shortest, longest = valid[0], valid[-1]
    if shortest["n_tokens"] == longest["n_tokens"]:
        return None
    # Compare the decimal scores: binary subtraction can put an exact tie above the band.
    score_gap = abs(Fraction(str(shortest["judge_score"])) - Fraction(str(longest["judge_score"])))
    if score_gap > Fraction(str(QUALITY_TIE)):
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
        if not isinstance(case, Mapping):
            raise ValueError(f"case {i}: not an object")
        direction = case.get("direction")
        pairer = _PAIRERS.get(direction) if isinstance(direction, str) else None
        if pairer is None:
            raise ValueError(f"case {i}: direction must be one of {DIRECTIONS}")
        # A case with nothing to mine is skipped. A case with no list of
        # rollouts is a broken harvest, and counted as skipped it looked the same.
        if not isinstance(case.get("rollouts"), list):
            raise ValueError(f"case {i}: 'rollouts' must be a list")
        rows = [_rollout(r, f"{i}.{j}") for j, r in enumerate(case["rollouts"])]
        pair = pairer(rows, _case_label(rows, i))
        if pair is not None and pair[0] == pair[1]:
            pair = None  # the same text on both sides prefers nothing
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
    fam = {"judge_family": "glm", "writer_family": "qwen"}
    cases = [
        {
            "id": "a",
            "direction": "abstention",
            "rollouts": [
                {"text": '{"memories": []}', "abstained": True, "gold_abstain": True,
                 "contract_valid": True, "quote_grounded": False, "n_tokens": 6, **fam},
                {"text": '{"memories": [{"category":"fact","content":"x","entityRef":"","confidence":0.5,"quote":"hi"}]}',
                 "abstained": False, "gold_abstain": True, "contract_valid": True,
                 "quote_grounded": True, "judge_score": 0.8, "n_tokens": 60, **fam},
            ],
        },
        {
            "id": "b",
            "direction": "brevity",
            "rollouts": [
                {"text": "short", "contract_valid": True, "quote_grounded": True,
                 "abstained": False, "judge_score": 0.9, "n_tokens": 20, **fam},
                {"text": "long", "contract_valid": True, "quote_grounded": True,
                 "abstained": False, "judge_score": 0.85, "n_tokens": 80, **fam},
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
    cases = memorax_cli.read_jsonl(args.inp)
    pairs, stats = build_pairs(cases)
    if pairs:
        if not Path(args.out).parent.is_dir():
            # atomic_text would create the parent; an absent parent is the
            # documented unwritable-output error, not a mkdir
            raise FileNotFoundError(f"{args.out}: parent directory does not exist")
        with atomic_text(args.out) as fh:
            for p in pairs:
                fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(json.dumps({"schema": SCHEMA, "stats": stats}))
    return 0 if stats["emitted"] > 0 else 1  # as the SFT builder: an empty corpus is not a result


if __name__ == "__main__":
    sys.exit(memorax_cli.run(main))
