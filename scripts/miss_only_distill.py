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
     "inputs": <opaque; every execution gets its own deep copy>,
     "expected": <output, optional>}

Returns ``distill_verdict(...)``:
    {"keep": bool, "reason": ..., "teacher": id|None, "program": str|None,
     "output": ..., "receipt": {...counts...}}

``filter_rows`` batches the verdict over a JSONL-ish iterable.
``python3 miss_only_distill.py --selftest``.
"""
from __future__ import annotations

import argparse
import copy
import sys
from collections import Counter
from typing import Any, Callable, Iterable, Mapping

SCHEMA = "miss-only-distill/1"
QUORUM = 2
FAIL = object()        # sentinel: execute() signals failure with this


def _canon(output: Any) -> Any:
    """Hashable, type-preserving key: ``[1]`` != ``"[1]"`` and ``1`` != ``True``."""
    kind = type(output)
    if isinstance(output, (list, tuple)):
        return kind, tuple(_canon(v) for v in output)
    if isinstance(output, dict):
        return kind, frozenset((_canon(k), _canon(v)) for k, v in output.items())
    if isinstance(output, (set, frozenset)):
        return kind, frozenset(_canon(v) for v in output)
    return kind, output


def _blank(value: Any) -> bool:
    return value is None or isinstance(value, str) and not value.strip()


def _run(execute: Callable, program: Any, inputs: Any) -> tuple[bool, Any]:
    inputs = copy.deepcopy(inputs)  # a program may mutate its inputs in place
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

    receipt: dict[str, Any] = {
        "task_id": task_id, "teachers": len(teachers), "verified": 0,
        "failed": 0, "unidentified": 0, "quorum": quorum}

    def drop(reason: str, output: Any = None) -> dict[str, Any]:
        return {"keep": False, "reason": reason, "teacher": None,
                "program": None, "output": output, "receipt": receipt}

    if _blank(row.get("student")):      # no attempt is not a miss
        return drop("missing_student")

    # -- teachers: execution-verified, then consensus ------------------
    verified: dict[str, list[tuple[Any, Any]]] = {}  # id -> [(program, output)]
    for t in teachers:
        tid = t.get("teacher")
        if not isinstance(tid, str) or _blank(tid):
            receipt["unidentified"] += 1
            continue
        ok, out = _run(execute, t.get("program"), inputs)
        receipt["verified" if ok else "failed"] += 1
        if ok:
            verified.setdefault(tid, []).append((t.get("program"), out))
    # Quorum is over DISTINCT teachers: each id casts one vote however often
    # it is listed, and none when its own verified outputs disagree.
    votes = {tid: _canon(runs[0][1]) for tid, runs in verified.items()
             if len({_canon(out) for _, out in runs}) == 1}
    modal = Counter(votes.values()).most_common(1)
    if not modal or modal[0][1] < quorum:
        return drop("no_teacher_consensus")
    winner_key, receipt["agreeing"] = modal[0]
    winners = [(tid, prog, out) for tid, key in votes.items()
               if key == winner_key for prog, out in verified[tid]]
    output = winners[0][2]
    if has_expected and winner_key != _canon(expected):
        return drop("consensus_neq_expected", output)

    # -- student: miss-only --------------------------------------------
    s_ok, s_out = _run(execute, row.get("student"), inputs)
    if s_ok and _canon(s_out) == winner_key:
        return drop("student_hit", output)

    # keep: pick the shortest agreeing trace (compression-aligned)
    tid, prog, output = min(winners, key=lambda w: len(str(w[1])))
    return {"keep": True, "reason": "student_miss_teacher_consensus",
            "teacher": tid, "program": prog, "output": output,
            "receipt": {**receipt, "student_executed": s_ok}}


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
