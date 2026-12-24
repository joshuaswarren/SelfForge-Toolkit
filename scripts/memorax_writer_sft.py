#!/usr/bin/env python3
"""SFT pair builder for the MemoraX memory-writer (Workbook #355, remnic #4096).

Builds SFT `{prompt, completion}` pairs for the 0.8B/4B local memory-writer
from teacher-labeled transcript segments. Every pair is validated against the
remnic 5-field grounded write contract BEFORE it enters the corpus — a pair
whose memory fails the contract teaches the small model to drift.

Input JSONL (one segment per line):

    {"id": "...", "current_turn": "<turn text>",
     "prior_turns": ["<turn>", ...],          # optional, context only
     "memories": [{                           # teacher labels; [] = abstain
        "category": "...", "content": "...",
        "entityRef": "...", "confidence": 0.0,
        "quote": "<verbatim span of current_turn>"}]}

Validation rules (mirror remnic `grounded-write-contract.ts`):

  * exactly the five contract fields — missing or extra keys reject the pair
  * `quote` must be a verbatim contiguous span of `current_turn`
  * `confidence` finite in [0, 1]; `entityRef` a string ("" allowed)
  * `memories: []` is the canonical abstention target

Output JSONL (one pair per line):

    {"id": "...", "prompt": "<fenced transcript>",
     "completion": "<canonical contract JSON>"}

Usage:
    python3 memorax_writer_sft.py --in segments.jsonl --out pairs.jsonl
    python3 memorax_writer_sft.py --selftest
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, Iterable, Mapping

SCHEMA = "memorax-writer-sft/1"

CONTRACT_FIELDS = ("category", "content", "entityRef", "confidence", "quote")
ABSTENTION = '{"memories": []}'

# Must stay in sync with remnic write-envelope MEMORY_CATEGORY_TABLE; the
# writer only sees the subset it is allowed to emit.
ALLOWED_CATEGORIES = frozenset(
    "commitment correction decision entity fact moment preference "
    "principle procedure reasoning_trace relationship rule skill".split()
)


def validate_memory(raw: Any, current_turn: str) -> list[str]:
    """Contract-check one teacher memory; returns rejection reasons."""
    reasons: list[str] = []
    if not isinstance(raw, dict):
        return ["memory is not an object"]
    extra = set(raw) - set(CONTRACT_FIELDS)
    missing = [f for f in CONTRACT_FIELDS if f not in raw]
    reasons += [f'unexpected field "{k}"' for k in sorted(extra)]
    reasons += [f'missing field "{f}"' for f in missing]
    if reasons:
        return reasons
    if not isinstance(raw["category"], str) or raw["category"] not in ALLOWED_CATEGORIES:
        reasons.append(f"category {raw['category']!r} is not allowed")
    if not isinstance(raw["content"], str) or not raw["content"].strip():
        reasons.append("content must be a non-empty string")
    if not isinstance(raw["entityRef"], str):
        reasons.append("entityRef must be a string (empty allowed)")
    conf = raw["confidence"]
    if not isinstance(conf, (int, float)) or isinstance(conf, bool) or not math.isfinite(conf) or not 0 <= conf <= 1:
        reasons.append("confidence must be a finite number in [0, 1]")
    quote = raw["quote"]
    if not isinstance(quote, str) or not quote:
        reasons.append("quote must be a non-empty verbatim span")
    elif quote not in current_turn:
        reasons.append("quote is not a verbatim span of the current turn")
    return reasons


def render_prompt(current_turn: str, prior_turns: Iterable[str]) -> str:
    """Fenced transcript input — mirrors remnic renderCurrentTurnWriteInput."""
    prior = list(prior_turns)
    prior_section = (
        "<PRIOR_TURNS>\n(none)\n</PRIOR_TURNS>\n\n"
        if not prior
        else "<PRIOR_TURNS>\n" + "\n---\n".join(prior) + "\n</PRIOR_TURNS>\n\n"
    )
    return f"{prior_section}<CURRENT_TURN>\n{current_turn}\n</CURRENT_TURN>"


def canonical_completion(memories: list[Mapping[str, Any]]) -> str:
    """Canonical contract JSON — field order fixed, no drift for SFT."""
    return json.dumps(
        {
            "memories": [
                {f: m[f] for f in CONTRACT_FIELDS} for m in memories
            ]
        },
        ensure_ascii=False,
    )


MAX_MEMORIES_PER_SEGMENT = 4  # remnic caps the writer at maxWrites=4 per turn


def build_pairs(
    segments: Iterable[Mapping[str, Any]],
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Validate segments and emit SFT pairs plus a stats receipt."""
    pairs: list[dict[str, str]] = []
    stats: dict[str, Any] = {
        "seen": 0, "accepted": 0, "rejected": 0, "abstentions": 0,
        "reject_reasons": {},
    }
    for i, seg in enumerate(segments):
        stats["seen"] += 1
        seg_id = str(seg.get("id", i)) if isinstance(seg, Mapping) else str(i)
        reasons: list[str] = []
        if not isinstance(seg, Mapping):
            reasons.append("segment is not an object")
        else:
            turn = seg.get("current_turn")
            memories = seg.get("memories")
            prior = seg.get("prior_turns") or []
            if not isinstance(turn, str) or not turn.strip():
                reasons.append("current_turn must be a non-empty string")
            if not isinstance(memories, list):
                reasons.append("memories must be a list")
            elif len(memories) > MAX_MEMORIES_PER_SEGMENT:
                reasons.append(
                    f"{len(memories)} memories exceeds remnic maxWrites "
                    f"{MAX_MEMORIES_PER_SEGMENT}"
                )
            if not isinstance(prior, list) or any(
                not isinstance(t, str) for t in prior
            ):
                reasons.append("prior_turns must be a list of strings")
            if not reasons:
                for m in memories:
                    if not isinstance(m, Mapping):
                        reasons.append("memory entry is not an object")
                    else:
                        reasons += validate_memory(m, turn)
        if reasons:
            stats["rejected"] += 1
            stats["reject_reasons"][seg_id] = reasons
            continue
        if not memories:
            stats["abstentions"] += 1
        completion = ABSTENTION if not memories else canonical_completion(memories)
        pairs.append(
            {
                "id": seg_id,
                "prompt": render_prompt(turn, prior),
                "completion": completion,
            }
        )
        stats["accepted"] += 1
    return pairs, stats


def _read_jsonl(path: str) -> list[Any]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _selftest() -> None:
    turn = "User: I prefer dark mode in every editor. Assistant: Noted."
    segments = [
        {
            "id": "a",
            "current_turn": turn,
            "prior_turns": ["earlier context"],
            "memories": [
                {
                    "category": "preference",
                    "content": "User prefers dark mode in editors",
                    "entityRef": "",
                    "confidence": 0.9,
                    "quote": "I prefer dark mode in every editor",
                }
            ],
        },
        {"id": "b", "current_turn": "User: lol. Assistant: :)", "memories": []},
        {
            "id": "c",
            "current_turn": turn,
            # ungrounded quote -> rejected pair
            "memories": [
                {
                    "category": "preference",
                    "content": "x",
                    "entityRef": "",
                    "confidence": 0.9,
                    "quote": "invented quote",
                }
            ],
        },
    ]
    pairs, stats = build_pairs(segments)
    assert stats["seen"] == 3 and stats["accepted"] == 2, stats
    assert stats["rejected"] == 1 and stats["abstentions"] == 1, stats
    assert stats["reject_reasons"]["c"], stats
    assert pairs[0]["completion"].startswith('{"memories": [{')
    assert pairs[1]["completion"] == ABSTENTION
    assert "<CURRENT_TURN>" in pairs[0]["prompt"] and "<PRIOR_TURNS>" in pairs[0]["prompt"]
    print("selftest ok", stats)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="inp", help="teacher-labeled segments JSONL")
    ap.add_argument("--out", dest="out", help="SFT pairs JSONL")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        _selftest()
        return 0
    if not args.inp or not args.out:
        ap.error("--in and --out are required")
    pairs, stats = build_pairs(_read_jsonl(args.inp))
    with open(args.out, "w", encoding="utf-8") as fh:
        for p in pairs:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(json.dumps({"schema": SCHEMA, "stats": stats}))
    return 0 if stats["accepted"] > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
