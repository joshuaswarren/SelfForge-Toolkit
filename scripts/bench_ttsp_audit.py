#!/usr/bin/env python3
"""Matched before/after benchmark for ``ttsp.audit_isolation``.

Generates one deterministic synthetic doc corpus and held-out task id set,
runs the audit twice per arm in ABBA order (old = the verbatim pre-change
nested scan, new = the shipped single-pass version), asserts the two arms
return identical (doc_id, task_id) lists every round, and reports the
measured speedup.

Usage:
    python3 scripts/bench_ttsp_audit.py --docs 10000 --ids 1500 --rounds 4
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ttsp  # noqa: E402
from ttsp import Doc  # noqa: E402


def _ref_audit_isolation(docs, held_out_task_ids):
    """Pre-change implementation, verbatim."""
    ids = sorted({str(t) for t in held_out_task_ids if str(t)})
    return [(d.doc_id, t) for d in docs for t in ids if t in d.text]


def _corpus(n_docs: int, n_ids: int, seed: int):
    rng = random.Random(seed)
    # The ids share no common prefix on purpose: re only factors a prefix
    # common to ALL alternatives, so a shared stem would measure the best
    # case and hide the heterogeneous-id shape reviewers timed as a
    # regression (mixed suites, issue keys, raw hex).
    shapes = (
        lambda i: f"gsm8k-{i:05d}",
        lambda i: f"django__django-{i}",
        lambda i: f"{i:06x}",
        lambda i: f"mbpp/sanitize/{i}",
        lambda i: f" HumanEval/{i:03d}",
    )
    held = [shapes[rng.randrange(len(shapes))](i) for i in range(n_ids)]
    filler = ("The trace shows the solver converged after three passes. "
              "Reward stayed flat while entropy fell. ")
    docs = []
    for i in range(n_docs):
        text = filler * rng.randint(30, 60)
        if rng.random() < 0.04:
            pos = rng.randint(0, len(text))
            text = text[:pos] + rng.choice(held) + text[pos:]
        docs.append(Doc(doc_id=f"doc/{i:05d}.md", text=text))
    return docs, held


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=10000)
    ap.add_argument("--ids", type=int, default=1500)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args(argv)

    docs, held = _corpus(a.docs, a.ids, a.seed)
    expected = _ref_audit_isolation(docs, held)
    times = {"old": [], "new": []}
    for rnd in range(a.rounds):
        order = (("old", "new"), ("new", "old"))[rnd % 2]  # ABBA
        for arm in order:
            fn = _ref_audit_isolation if arm == "old" else ttsp.audit_isolation
            t0 = time.perf_counter()
            pairs = fn(docs, held)
            times[arm].append(time.perf_counter() - t0)
            assert pairs == expected, f"parity break in round {rnd}"
        print(f"round {rnd}: old {times['old'][-1]*1000:.0f} ms  "
              f"new {times['new'][-1]*1000:.0f} ms")
    old_s = sum(times["old"]) / len(times["old"])
    new_s = sum(times["new"]) / len(times["new"])
    print(f"docs={a.docs} ids={a.ids}: old {old_s*1000:.0f} ms  "
          f"new {new_s*1000:.0f} ms  speedup {old_s/new_s:.2f}x")


if __name__ == "__main__":
    main()
