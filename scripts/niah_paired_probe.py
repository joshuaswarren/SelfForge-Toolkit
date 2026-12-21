#!/usr/bin/env python3
"""Meta BCA paired value-before-key NIAH diagnostic probe (Workbook #239).

For every case, the SAME haystack document is rendered twice, differing
only in the target needle's clause order:

    forward   "The verification code for <KEY> is <VALUE>."
    reversed  "<VALUE> is the verification code for <KEY>."   (value first)

The question is identical in both orientations, so the only difference a
model can react to is whether the key precedes or follows the value in
context — the paired Forward-vs-Reversed design isolates the
value-before-key retrieval deficit the Meta BCA diagnostic targets.

Distractor needles are identical across the pair (same keys, values,
positions, ordering) so the comparison is a true paired measurement, and
``summarize`` reports the discordant-pair split (forward-only vs
reversed-only) plus the reversal gap.

Drives any OpenAI-compatible endpoint through
``optbench_v5_eval.chat_with_usage`` — or ``--emit-prompts`` writes the
grid JSONL for offline inspection with no endpoint at all.

Usage:
    python3 scripts/niah_paired_probe.py --emit-prompts grid.jsonl \
        --cases 24 --fillers 40
    python3 scripts/niah_paired_probe.py \
        --endpoint http://127.0.0.1:8220/v1 --model gen8-candidate \
        --cases 24 --fillers 40 --depths 0.1,0.5,0.9 \
        --out receipts/niah_paired.jsonl --report receipts/niah_paired.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optbench_v5_eval as ev  # noqa: E402

SCHEMA = "niah-paired-bca/1"
ORDERINGS = ("forward", "reversed")


def needle_sentence(key: str, value: str, ordering: str) -> str:
    """The target needle. ``reversed`` puts the value before its key."""
    if ordering == "forward":
        return f"The verification code for {key} is {value}."
    if ordering == "reversed":
        return f"{value} is the verification code for {key}."
    raise ValueError(f"ordering must be one of {ORDERINGS}")


def _filler(key: str, value: str, ordering: str) -> str:
    """A distractor fact. Distractors alternate both shapes so the needle's
    clause order is never the only reversed sentence in the haystack."""
    if ordering == "forward":
        return f"The archive reference for {key} is {value}."
    return f"{value} is the archive reference for {key}."


def build_case(case_id: str, *, n_fillers: int, depth: float,
               seed: int) -> dict[str, Any]:
    """One NIAH case: target key/value + the shared distractor list and
    insertion index. Pair members differ only in needle ordering."""
    rng = random.Random(f"{seed}:{case_id}")
    key = f"agent-{case_id.upper()}"
    value = f"{rng.randrange(10**6):06d}"
    distractors = [
        (f"worker-{chr(65 + i % 26)}{i:02d}", f"{rng.randrange(10**6):06d}",
         ORDERINGS[i % 2])
        for i in range(n_fillers)
    ]
    if not 0.0 <= depth <= 1.0:
        raise ValueError("depth must be in [0, 1]")
    index = min(n_fillers, int(round(depth * n_fillers)))
    question = f"What is the verification code for {key}? Answer with the code only."
    return {"case_id": case_id, "key": key, "value": value,
            "distractors": distractors, "index": index,
            "depth": depth, "n_fillers": n_fillers,
            "question": question}


def render_document(case: dict[str, Any], ordering: str) -> str:
    """The haystack with the target needle spliced in at ``case['index']``."""
    sentences = [_filler(k, v, o) for k, v, o in case["distractors"]]
    sentences.insert(case["index"],
                     needle_sentence(case["key"], case["value"], ordering))
    return "\n".join(sentences)


def build_grid(cases: int, n_fillers: int, depths: list[float],
               seed: int) -> list[dict[str, Any]]:
    """The full paired grid: every case x every depth x both orderings."""
    out = []
    for i in range(cases):
        case = build_case(f"n{i:04d}", n_fillers=n_fillers,
                          depth=depths[i % len(depths)], seed=seed)
        for ordering in ORDERINGS:
            out.append({**{k: case[k] for k in
                           ("case_id", "key", "value", "depth", "n_fillers",
                            "question")},
                        "ordering": ordering,
                        "document": render_document(case, ordering)})
    return out


def score_response(text: str, value: str) -> bool:
    """Exact-match retrieval: the value must appear as a whole token."""
    return re.search(rf"\b{re.escape(value)}\b", text) is not None


def run_prompt(row: dict[str, Any], chat_fn, *,
               max_tokens: int = 64) -> dict[str, Any]:
    """One probe call: document + question -> scored receipt row."""
    messages = [{"role": "user",
                 "content": f"{row['document']}\n\n{row['question']}"}]
    text, sample, gen_s = chat_fn(messages, max_tokens)
    correct = score_response(text, row["value"])
    return {"schema": SCHEMA, "case_id": row["case_id"],
            "ordering": row["ordering"], "depth": row["depth"],
            "n_fillers": row["n_fillers"], "key": row["key"],
            "correct": correct, "response_chars": len(text),
            "gen_s": round(gen_s, 3),
            "prompt_tokens": sample.prompt_tokens,
            "completion_tokens": sample.completion_tokens,
            "total_tokens": sample.total_tokens}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Paired analysis: per-orientation accuracy plus the discordant-pair
    split (forward-only vs reversed-only) and the reversal gap."""
    per_case: dict[str, dict[str, bool]] = {}
    for r in rows:
        per_case.setdefault(r["case_id"], {})[r["ordering"]] = bool(r["correct"])
    both = fwd_only = rev_only = neither = 0
    for c in per_case.values():
        f, rv = c.get("forward", False), c.get("reversed", False)
        if f and rv:
            both += 1
        elif f:
            fwd_only += 1
        elif rv:
            rev_only += 1
        else:
            neither += 1
    acc = {o: (sum(1 for r in rows if r["ordering"] == o and r["correct"])
               / max(1, sum(1 for r in rows if r["ordering"] == o)))
           for o in ORDERINGS}
    return {"pairs": len(per_case),
            "accuracy": acc,
            "reversal_gap": round(acc["forward"] - acc["reversed"], 4),
            "paired": {"both_correct": both, "forward_only": fwd_only,
                       "reversed_only": rev_only, "neither": neither,
                       "discordant": fwd_only + rev_only}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Paired forward-vs-reversed value-before-key NIAH probe")
    ap.add_argument("--endpoint", help="OpenAI-compatible base URL")
    ap.add_argument("--model")
    ap.add_argument("--cases", type=int, default=24)
    ap.add_argument("--fillers", type=int, default=40)
    ap.add_argument("--depths", default="0.1,0.5,0.9",
                    help="comma-separated needle depths in [0,1]")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--emit-prompts", type=Path,
                    help="write the prompt grid JSONL and exit (no endpoint)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--max-tokens", type=int, default=64)
    a = ap.parse_args(argv)

    depths = [float(d) for d in a.depths.split(",")]
    grid = build_grid(a.cases, a.fillers, depths, a.seed)
    if a.emit_prompts:
        with a.emit_prompts.open("w") as fh:
            for row in grid:
                fh.write(json.dumps(row) + "\n")
        print(f"emitted {len(grid)} prompts -> {a.emit_prompts}")
        return 0

    if not (a.endpoint and a.model):
        ap.error("--endpoint and --model are required unless --emit-prompts")

    def chat_fn(messages, max_tokens):
        return ev.chat_with_usage(a.endpoint, a.model, messages, max_tokens)

    rows = [run_prompt(row, chat_fn, max_tokens=a.max_tokens) for row in grid]
    summary = summarize(rows)
    if a.out:
        with a.out.open("w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    report = {"schema": SCHEMA, "summary": summary, "rows": len(rows),
              "grid": {"cases": a.cases, "fillers": a.fillers,
                       "depths": depths, "seed": a.seed}}
    if a.report:
        a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
