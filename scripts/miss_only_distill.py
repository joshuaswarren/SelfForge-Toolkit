#!/usr/bin/env python3
"""Miss-only multi-teacher execution-verified distillation filter (T1-06).

A distillation example earns its place only when BOTH hold:

  1. **Miss-only** — the student's own answer fails execution verification
     (raises, or produces an output other than the teacher consensus).
     Distilling what the student already solves teaches nothing and
     imports teacher style drift for free.
  2. **Multi-teacher execution-verified consensus** — at least ``quorum``
     (default 2) DISTINCT teachers (counted by teacher id, so the same
     teacher listed twice is one vote) each produce a trace that EXECUTES
     successfully, and their outputs agree (the modal verified output).
     A single confident teacher error never enters the corpus; when an
     ``expected`` output is pinned in the row, the consensus must match it.

``execute`` contract: ``execute(program, inputs) -> output`` — return the
program's final output for the given input cases, or raise/return the
``FAIL`` sentinel on any failure (exception, non-finite, timeout). The
filter never runs code itself; execution is injected.

Row shape::

    {"task_id": str,
     "student": <program>,
     "teachers": [{"teacher": <id>, "program": <program>}, ...],
     "inputs": <opaque, passed through to execute>,
     "expected": <output, optional>}

Returns ``distill_verdict(...)``:
    {"keep": bool, "reason": ..., "teacher": id|None, "program": str|None,
     "output": ..., "receipt": {...counts...}}

``filter_rows`` batches the verdict over a JSONL-ish iterable.
``python3 miss_only_distill.py --selftest``.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from typing import Any, Callable, Iterable, Mapping

SCHEMA = "miss-only-distill/1"
QUORUM = 2
FAIL = object()        # sentinel: execute() signals failure with this


def _canon(output: Any) -> Any:
    """Hashable canonical form for agreement comparisons."""
    if isinstance(output, (list, tuple)):
        return json.dumps(output)
    if isinstance(output, dict):
        return json.dumps(output, sort_keys=True)
    return output


def _run(execute: Callable, program: Any, inputs: Any) -> tuple[bool, Any]:
    try:
        out = execute(program, inputs)
    except Exception:
        return False, None
    if out is FAIL or out is None:
        return False, None
    return True, out


def distill_verdict(
    row: Mapping[str, Any],
    execute: Callable[[Any, Any], Any],
    *,
    quorum: int = QUORUM,
) -> dict[str, Any]:
    """Keep/drop decision for one candidate distillation row."""
    if not 1 <= quorum:
        raise ValueError(f"quorum must be >= 1, got {quorum}")
    task_id = row.get("task_id")
    teachers = row.get("teachers") or []
    if not isinstance(teachers, list) or not teachers:
        raise ValueError("row needs a non-empty 'teachers' list")
    inputs = row.get("inputs")
    expected = row.get("expected", None)
    has_expected = "expected" in row

    # -- teachers: execution-verified, then consensus ------------------
    verified: list[tuple[str, Any, Any]] = []   # (teacher, program, output)
    failed = 0
    for t in teachers:
        tid = t.get("teacher")
        ok, out = _run(execute, t.get("program"), inputs)
        if ok:
            verified.append((tid, t.get("program"), out))
        else:
            failed += 1
    # Quorum is over DISTINCT teachers (one teacher sampled twice is one
    # vote), so count unique teacher ids per output, never rows.
    voters: dict[Any, set] = {}
    for tid, _, o in verified:
        voters.setdefault(_canon(o), set()).add(tid)
    counts = Counter({k: len(v) for k, v in voters.items()})
    if not counts or counts.most_common(1)[0][1] < quorum:
        return {"keep": False, "reason": "no_teacher_consensus",
                "teacher": None, "program": None, "output": None,
                "receipt": {"task_id": task_id, "teachers": len(teachers),
                            "verified": len(verified), "failed": failed,
                            "quorum": quorum}}
    winner_key = counts.most_common(1)[0][0]
    winners = [(tid, prog, o) for tid, prog, o in verified
               if _canon(o) == winner_key]
    # One trace per distinct teacher, so a duplicate row cannot be the
    # "shortest agreeing trace" twice or inflate the agreeing count.
    seen_ids: set = set()
    winners = [w for w in winners if not (w[0] in seen_ids or seen_ids.add(w[0]))]
    output = winners[0][2]
    if has_expected and _canon(output) != _canon(expected):
        return {"keep": False, "reason": "consensus_neq_expected",
                "teacher": None, "program": None, "output": output,
                "receipt": {"task_id": task_id, "teachers": len(teachers),
                            "verified": len(verified), "failed": failed,
                            "quorum": quorum,
                            "agreeing": len(winners)}}

    # -- student: miss-only --------------------------------------------
    s_ok, s_out = _run(execute, row.get("student"), inputs)
    if s_ok and _canon(s_out) == winner_key:
        return {"keep": False, "reason": "student_hit",
                "teacher": None, "program": None, "output": output,
                "receipt": {"task_id": task_id, "teachers": len(teachers),
                            "verified": len(verified), "failed": failed,
                            "quorum": quorum,
                            "agreeing": len(winners)}}

    # keep: pick the shortest agreeing trace (compression-aligned)
    tid, prog, _ = min(winners, key=lambda w: len(str(w[1])))
    return {"keep": True, "reason": "student_miss_teacher_consensus",
            "teacher": tid, "program": prog, "output": output,
            "receipt": {"task_id": task_id, "teachers": len(teachers),
                        "verified": len(verified), "failed": failed,
                        "quorum": quorum, "agreeing": len(winners),
                        "student_executed": s_ok}}


def filter_rows(rows: Iterable[Mapping[str, Any]], execute: Callable,
                *, quorum: int = QUORUM) -> dict[str, Any]:
    """Batch verdicts over rows; kept rows carry teacher/program/output."""
    kept, detail = [], []
    reasons: Counter[str] = Counter()
    for row in rows:
        v = distill_verdict(row, execute, quorum=quorum)
        reasons[v["reason"]] += 1
        if v["keep"]:
            kept.append({"task_id": row.get("task_id"),
                         "teacher": v["teacher"], "program": v["program"],
                         "output": v["output"]})
        detail.append({"task_id": row.get("task_id"), "keep": v["keep"],
                       "reason": v["reason"]})
    return {"schema": SCHEMA, "rows": len(detail), "kept": len(kept),
            "reasons": dict(sorted(reasons.items())),
            "kept_rows": kept, "detail": detail}


# --------------------------------------------------------------------- CLI

def _selftest() -> int:
    # executor: "program" is a python expr evaluated against inputs["x"]
    def execute(program, inputs):
        return eval(program, {}, dict(inputs))  # noqa: S307 — selftest only

    row = {"task_id": "t1", "student": "x - 1",     # student misses
           "teachers": [{"teacher": "a", "program": "x * 2"},
                        {"teacher": "b", "program": "x + x"},
                        {"teacher": "c", "program": "x * 3"}],
           "inputs": {"x": 5}, "expected": 10}
    v = distill_verdict(row, execute)
    assert v["keep"] and v["teacher"] in ("a", "b") and v["output"] == 10, v
    hit = dict(row, student="x * 2")                # student already solves it
    assert distill_verdict(hit, execute)["reason"] == "student_hit"
    solo = dict(row, teachers=[{"teacher": "a", "program": "x * 2"}])
    assert distill_verdict(solo, execute)["reason"] == "no_teacher_consensus"
    wrong = dict(row, expected=99)
    assert distill_verdict(wrong, execute)["reason"] == "consensus_neq_expected"
    print("miss_only_distill selftest: pass")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()
    ap.error("--selftest required (filter API is import-only)")


if __name__ == "__main__":
    sys.exit(main())
