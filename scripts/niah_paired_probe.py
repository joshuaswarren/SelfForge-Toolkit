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
reversed-only) plus the reversal gap, and the accuracy at each depth.

An answer counts when it has the target's code and no other code of the
document: a reply that lists every code has retrieved nothing. A summary
needs both members of every pair, once each; half a pair would be counted
as a miss of the other ordering.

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
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optbench_v5_eval as ev  # noqa: E402

SCHEMA = "niah-paired-bca/1"
ORDERINGS = ("forward", "reversed")
REFUSE = 44
CODE = re.compile(r"\b\d{6}\b")  # every value in a document, the target's and the distractors'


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
    if n_fillers < 1:
        raise ValueError("n_fillers must be >= 1: a needle alone is not in a haystack")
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
    """The full paired grid: both orderings of every case. Case ``i`` sits at
    depth ``i % len(depths)``; with fewer cases than depths the last depths
    get none, and ``summarize`` lists only the depths that were asked."""
    if cases < 1 or not depths:
        raise ValueError(f"{cases} case(s) at {len(depths)} depth(s) is no grid")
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


def score_response(text: str, value: str, others: Iterable[str] = ()) -> bool:
    """Exact-match retrieval: the value must appear as a whole token, and no
    code from ``others`` (the rest of the document's codes) may appear with
    it. Echoing the document would otherwise retrieve every needle."""
    found = set(CODE.findall(text))
    return (re.search(rf"\b{re.escape(value)}\b", text) is not None
            and not found & (set(others) - {value}))


def run_prompt(row: dict[str, Any], chat_fn, *,
               max_tokens: int = 64) -> dict[str, Any]:
    """One probe call: document + question -> scored receipt row."""
    messages = [{"role": "user",
                 "content": f"{row['document']}\n\n{row['question']}"}]
    text, sample, gen_s = chat_fn(messages, max_tokens)
    others = set(CODE.findall(row["document"])) - {row["value"]}
    correct = score_response(text, row["value"], others)
    return {"schema": SCHEMA, "case_id": row["case_id"],
            "ordering": row["ordering"], "depth": row["depth"],
            "n_fillers": row["n_fillers"], "key": row["key"],
            "correct": correct, "response_chars": len(text),
            "other_codes": len(set(CODE.findall(text)) & others),
            "gen_s": round(gen_s, 3),
            "prompt_tokens": sample.prompt_tokens,
            "completion_tokens": sample.completion_tokens,
            "total_tokens": sample.total_tokens}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Paired analysis: per-orientation accuracy plus the discordant-pair
    split (forward-only vs reversed-only) and the reversal gap, over all
    pairs and at each depth. Refuses rows that are not whole pairs: no rows
    at all would read as "no gap", and half a pair as a miss."""
    per_case: dict[str, dict[str, bool]] = {}
    depth_of: dict[str, set] = {}
    for r in rows:
        if r["ordering"] not in ORDERINGS:
            raise ValueError(f"case {r['case_id']!r} has ordering {r['ordering']!r}")
        if r["ordering"] in per_case.setdefault(r["case_id"], {}):
            raise ValueError(f"case {r['case_id']!r} has two {r['ordering']} rows")
        per_case[r["case_id"]][r["ordering"]] = bool(r["correct"])
        depth_of.setdefault(r["case_id"], set()).add(r.get("depth"))
    if not per_case:
        raise ValueError("no rows to summarize: nothing was measured")
    halves = sorted(case_id for case_id, c in per_case.items() if len(c) != len(ORDERINGS))
    if halves:
        raise ValueError(f"{len(halves)} case(s) lack one ordering, so they are not pairs: "
                         f"{', '.join(halves[:5])}")
    split = sorted(case_id for case_id, depths in depth_of.items() if len(depths) != 1)
    if split:
        raise ValueError(f"the two rows of {', '.join(split[:5])} give different depths")
    by_depth: dict[float, dict[str, int]] = {}
    for case_id, c in per_case.items():
        (depth,) = depth_of[case_id]
        if depth is not None:
            cell = by_depth.setdefault(depth, {"pairs": 0, "forward": 0, "reversed": 0})
            cell["pairs"] += 1
            for o in ORDERINGS:
                cell[o] += c[o]
    both = fwd_only = rev_only = neither = 0
    for c in per_case.values():
        f, rv = c["forward"], c["reversed"]
        if f and rv:
            both += 1
        elif f:
            fwd_only += 1
        elif rv:
            rev_only += 1
        else:
            neither += 1
    acc = {o: sum(c[o] for c in per_case.values()) / len(per_case) for o in ORDERINGS}
    return {"pairs": len(per_case),
            "accuracy": acc,
            "reversal_gap": round(acc["forward"] - acc["reversed"], 4),
            "by_depth": [{"depth": depth, "pairs": cell["pairs"],
                          **{o: cell[o] / cell["pairs"] for o in ORDERINGS}}
                         for depth, cell in sorted(by_depth.items())],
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

    try:
        depths = [float(d) for d in a.depths.split(",")]
        grid = build_grid(a.cases, a.fillers, depths, a.seed)
    except ValueError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return REFUSE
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
    prompts = json.dumps([[row["document"], row["question"]] for row in grid]).encode()
    report = {"schema": SCHEMA, "model": a.model, "endpoint": a.endpoint,
              "max_tokens": a.max_tokens, "summary": summary, "rows": len(rows),
              "grid": {"cases": a.cases, "fillers": a.fillers,
                       "depths": depths, "seed": a.seed,
                       "sha256": hashlib.sha256(prompts).hexdigest()}}
    if a.report:
        a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
