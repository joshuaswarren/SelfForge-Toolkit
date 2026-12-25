#!/usr/bin/env python3
"""OptBench-Apple trace harvester -> Gen-8 training JSONL (WB #296).

Reads ``optbench_apple_eval.py --trace-out`` receipt JSONLs (one per model
run) and emits Gen-8-format training rows:

* ``unique_winner`` — SFT rows ``{"messages": [...prompt turns..., assistant
  winner]}`` for tasks exactly one run solved (the oa-pub-040/055/056
  pattern: a trace only one model could produce is the highest-value
  distillation signal).
* ``failure_contrast`` — paired rows ``{"messages": [first prompt only],
  "chosen": [winning assistant turn], "rejected": [failing assistant
  turn]}`` for tasks where runs disagree (the 30B router_topk shape-bug
  pattern: same prompt, one kernel passes verification, one fails).

Each input file is one run; ``--names`` labels them (default: file stem).
Rows without a ``trace`` object (plain ``--out`` receipts) are skipped with
a warning count. Output rows carry ``meta`` provenance: task_id, run
labels, verdicts, speedups.

Usage::

    python3 scripts/optbench_trace_harvest.py \
        --traces run_35b.jsonl run_30b.jsonl run_7b.jsonl \
        --names 35b 30b 7b --out gen8_apple_traces.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optbench_apple_eval as ev  # noqa: E402 — extract_candidate_source

SCHEMA = "gen8-optbench-apple-trace/1"


def load_trace_rows(path: Path, name: str) -> tuple[list[dict[str, Any]], int]:
    """Return (trace rows, count of rows dropped for lacking a trace)."""
    rows = []
    skipped = 0
    with path.open() as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                # A stopped run leaves a truncated final line; refuse the
                # whole file with its location, like the other JSONL gates.
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{lineno}: trace row must be a JSON object")
            if not isinstance(row.get("trace"), dict):
                skipped += 1  # plain receipt row, no trace payload
                continue
            row["_run"] = name
            row["_src_line"] = lineno
            rows.append(row)
    return rows, skipped


def _turn_source(turn: dict[str, Any]) -> str:
    body = str(turn.get("response") or "")
    src = ev.extract_candidate_source(body)
    return src if src.strip() else body


def _final_turn(trace: dict[str, Any], want_pass: bool) -> dict[str, Any] | None:
    detail = trace.get("turns_detail") or []
    for t in reversed(detail):
        if bool(t.get("verdict") == "pass") == want_pass:
            return t
    # Fall back to the last turn regardless of verdict.
    return detail[-1] if detail else None


def _assistant_msg(content: str) -> dict[str, str]:
    return {"role": "assistant", "content": content}


def harvest(rows: list[dict[str, Any]],
            run_names: list[str] | None = None
            ) -> tuple[list[dict[str, Any]], dict[str, int]]:
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    skipped_no_trace = 0
    for r in rows:
        if not isinstance(r.get("trace"), dict):
            skipped_no_trace += 1
            continue
        by_task[str(r["trace"].get("task_id") or r.get("task_id"))].append(r)

    # A unique win requires every named run to have attempted the task —
    # trace files flush per task, so a stopped run leaves partial input.
    expected_runs = set(run_names) if run_names else None

    out: list[dict[str, Any]] = []
    counts = {"unique_winner": 0, "contrast_pairs": 0,
              "skipped_no_trace": skipped_no_trace,
              "tasks_seen": len(by_task), "all_solved": 0, "all_failed": 0}

    for task_id in sorted(by_task):
        runs = by_task[task_id]
        winners = [r for r in runs if r.get("solved")]
        losers = [r for r in runs if not r.get("solved")]
        if not winners:
            counts["all_failed"] += 1
            continue
        if not losers:
            counts["all_solved"] += 1

        win_turn = _final_turn(winners[0]["trace"], want_pass=True)
        if win_turn is None:
            continue
        win_src = _turn_source(win_turn)
        prompt = list(winners[0]["trace"].get("prompt_messages") or [])
        if not prompt:
            continue
        # Contrast pairs share only the first prompt: the winner's full
        # conversation includes its own failed tries and the feedback on
        # them, which the losing run never saw.
        first_prompt = []
        for m in prompt:
            if m.get("role") == "assistant":
                break
            first_prompt.append(m)
        if not first_prompt:
            continue
        attempted = {r.get("_run") for r in runs}
        all_attempted = (expected_runs is None
                         or attempted == expected_runs)
        win_meta = {
            "task_id": task_id,
            "winner_run": winners[0].get("_run"),
            "winner_verdict": winners[0]["trace"].get("verdict"),
            "winner_speedup": winners[0].get("speedup"),
            "n_runs": len(runs),
            "n_winners": len(winners),
            "n_losers": len(losers),
        }

        if len(winners) == 1 and all_attempted:
            counts["unique_winner"] += 1
            out.append({
                "schema": SCHEMA,
                "kind": "unique_winner",
                "messages": prompt + [_assistant_msg(win_src)],
                "meta": win_meta,
            })
        if losers:
            # Paired failure-contrast rows: same prompt, winning vs losing
            # assistant completion. Emitted once per (winner, loser) pair,
            # capped at the first winner to bound corpus size.
            for loser in losers:
                lose_turn = _final_turn(loser["trace"], want_pass=False)
                if lose_turn is None:
                    continue
                lose_src = _turn_source(lose_turn)
                pair_id = f"{task_id}:{winners[0].get('_run')}:{loser.get('_run')}"
                counts["contrast_pairs"] += 1
                out.append({
                    "schema": SCHEMA,
                    "kind": "failure_contrast",
                    "messages": first_prompt,
                    "chosen": [_assistant_msg(win_src)],
                    "rejected": [_assistant_msg(lose_src)],
                    "meta": {
                        **win_meta,
                        "pair_id": pair_id,
                        "loser_run": loser.get("_run"),
                        "loser_verdict": loser["trace"].get("verdict"),
                        "loser_reason": loser["trace"].get("reason"),
                        "loser_speedup": loser.get("speedup"),
                    },
                })
    return out, counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--traces", type=Path, nargs="+", required=True,
                    help="--trace-out JSONLs, one per model run")
    ap.add_argument("--names", nargs="*", default=None,
                    help="run labels matching --traces order "
                    "(default: file stems)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    if args.names and len(args.names) != len(args.traces):
        raise SystemExit("--names must match --traces count")
    names = args.names or [p.stem for p in args.traces]
    if len(set(names)) != len(names):
        raise SystemExit("run names must be unique; pass --names")

    rows: list[dict[str, Any]] = []
    skipped_no_trace = 0
    for path, name in zip(args.traces, names):
        part, skipped = load_trace_rows(path, name)
        rows.extend(part)
        skipped_no_trace += skipped

    emitted, counts = harvest(rows, run_names=names)
    counts["skipped_no_trace"] += skipped_no_trace
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as fh:
        for row in emitted:
            fh.write(json.dumps(row) + "\n")
    counts["rows_emitted"] = len(emitted)
    print(json.dumps(counts, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
