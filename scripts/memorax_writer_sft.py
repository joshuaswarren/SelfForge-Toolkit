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

Validation rules (mirror remnic `grounded-write-contract.ts` and
`grounded-write-prompt.ts` at remnic #4097 `6922e875e`):

  * exactly the five contract fields — missing or extra keys reject the pair
  * `quote` must be a verbatim contiguous span of `current_turn`, as it was
    said or as the prompt shows it (see the tags below)
  * `quote` must carry evidence: 3 or more characters that are no whitespace,
    one of them a letter or a digit of any script (remnic
    `quoteCarriesEvidence`). A space or one letter is a span of almost every
    turn and grounds nothing.
  * `quote` has at most 1024 characters: remnic's envelope drops a longer one
  * `confidence` finite in [0, 1]; `entityRef` a string ("" allowed)
  * `memories: []` is the canonical abstention target
  * the prompt shows `<PRIOR_TURNS>` / `<CURRENT_TURN>` tags inside a turn as
    `[PRIOR_TURNS]` / `[CURRENT_TURN]`, as remnic renders them at inference
  * the completion carries `content` and `entityRef` trimmed, as the remnic
    parser returns them
  * a segment whose `id` an earlier segment has is rejected: two pairs with
    one id cannot be told apart, and one's reject reasons replaced the other's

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
import re
import sys
import unicodedata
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


MIN_QUOTE_EVIDENCE_CHARS = 3  # remnic MIN_QUOTE_EVIDENCE_CHARS
MAX_QUOTE_CHARS = 1024  # remnic STRUCTURED_ATTRIBUTE_LIMITS.maxValueLength
# What JavaScript's String.prototype.trim and `\s` match. Python's str.strip()
# removes U+001C to U+001F as well and leaves U+FEFF, so it is not the same test.
_JS_WHITESPACE = "\t\n\v\f\r \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
_FENCE = re.compile(r"</?(PRIOR_TURNS|CURRENT_TURN)>")
_SURROGATE = re.compile(r"[\ud800-\udfff]")


def js_trim(text: str) -> str:
    return text.strip(_JS_WHITESPACE)


def js_length(text: str) -> int:
    """JavaScript's `length`: UTF-16 units. JSON can carry half a surrogate pair, which is one unit."""
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


def quote_carries_evidence(quote: str) -> bool:
    """remnic `quoteCarriesEvidence`: without `\\s`, `length >= 3 && /[\\p{L}\\p{N}]/u`."""
    non_space = "".join(c for c in quote if c not in _JS_WHITESPACE)
    return js_length(non_space) >= MIN_QUOTE_EVIDENCE_CHARS and any(unicodedata.category(c)[0] in "LN" for c in non_space)


def neutralize_fences(text: str) -> str:
    """remnic `neutralizeFences`: a fence tag inside a turn cannot close the fence around it."""
    return _FENCE.sub(r"[\1]", text)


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
    if not isinstance(raw["content"], str) or not js_trim(raw["content"]):
        reasons.append("content must be a non-empty string")
    if not isinstance(raw["entityRef"], str):
        reasons.append("entityRef must be a string (empty allowed)")
    conf = raw["confidence"]
    if not isinstance(conf, (int, float)) or isinstance(conf, bool) or not math.isfinite(conf) or not 0 <= conf <= 1:
        reasons.append("confidence must be a finite number in [0, 1]")
    quote = raw["quote"]
    if not isinstance(quote, str) or not quote:
        reasons.append("quote must be a non-empty verbatim span")
    elif not quote_carries_evidence(quote):
        reasons.append(
            f"quote carries no grounding evidence — needs >= {MIN_QUOTE_EVIDENCE_CHARS} "
            f"non-space chars including a letter or digit"
        )
    elif js_length(quote) > MAX_QUOTE_CHARS:
        reasons.append(
            f"quote exceeds the structured-attributes limit of {MAX_QUOTE_CHARS} chars "
            f"— it would be dropped by the sealed envelope"
        )
    elif quote not in current_turn and quote not in neutralize_fences(current_turn):
        reasons.append("quote is not a verbatim span of the current turn")
    return reasons


def render_prompt(current_turn: str, prior_turns: Iterable[str]) -> str:
    """Fenced transcript input — mirrors remnic renderCurrentTurnWriteInput."""
    prior = [neutralize_fences(t) for t in prior_turns]
    prior_section = (
        "<PRIOR_TURNS>\n(none)\n</PRIOR_TURNS>\n\n"
        if not prior
        else "<PRIOR_TURNS>\n" + "\n---\n".join(prior) + "\n</PRIOR_TURNS>\n\n"
    )
    return f"{prior_section}<CURRENT_TURN>\n{neutralize_fences(current_turn)}\n</CURRENT_TURN>"


def canonical_completion(memories: list[Mapping[str, Any]]) -> str:
    """Canonical contract JSON — field order fixed, no drift for SFT.

    `content` and `entityRef` are trimmed: the remnic parser stores them so."""
    return json.dumps(
        {
            "memories": [
                {f: js_trim(m[f]) if f in ("content", "entityRef") else m[f] for f in CONTRACT_FIELDS}
                for m in memories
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
    seen_ids: set[str] = set()
    for i, seg in enumerate(segments):
        stats["seen"] += 1
        seg_id = str(seg.get("id", i)) if isinstance(seg, Mapping) else str(i)
        reasons: list[str] = []
        repeated = seg_id in seen_ids
        seen_ids.add(seg_id)
        if repeated:
            reasons.append(f'id "{seg_id}" is the id of an earlier segment')
        if not isinstance(seg, Mapping):
            reasons.append("segment is not an object")
        else:
            turn = seg.get("current_turn")
            memories = seg.get("memories")
            # Only a missing list is "no prior turns", as remnic's `priorTurns ?? []`.
            # `or []` took "", 0, {} and false for it too.
            prior = seg.get("prior_turns")
            if prior is None:
                prior = []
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
            if not reasons or (repeated and len(reasons) == 1):
                for m in memories:
                    if not isinstance(m, Mapping):
                        reasons.append("memory entry is not an object")
                    else:
                        reasons += validate_memory(m, turn)
        if not reasons:
            pair = {
                "id": seg_id,
                "prompt": render_prompt(turn, prior),
                "completion": canonical_completion(memories) if memories else ABSTENTION,
            }
            # JSON decoding allows escaped lone surrogates, but UTF-8 output cannot encode them.
            if not any(_SURROGATE.search(value) for value in pair.values()):
                pairs.append(pair)
                stats["accepted"] += 1
                stats["abstentions"] += not memories
                continue
            reasons.append("SFT pair contains an unpaired Unicode surrogate")
        stats["rejected"] += 1
        stats["reject_reasons"][f"{seg_id}#{i}" if repeated else seg_id] = reasons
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
