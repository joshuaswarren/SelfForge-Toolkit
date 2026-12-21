#!/usr/bin/env python3
"""Graft OptBench-v5 failure states into SFT recovery records (Workbook #238).

Reads ``negative-kernel-trace/1`` records (the output of
``negative_kernel_traces.py`` over OptBench-v5 solver receipts) — or raw
``optbench-v5-eval/1`` receipt rows — and synthesizes one SFT recovery
example per failure:

    user      task prompt (task_prompt_v5)
    assistant the failed attempt
    user      verifier feedback, agent-visible form (capped/redacted —
              see optbench_v5.agent_visible_reason)
    assistant the gold implementation (bench_impl)

so SFT learns recovery from a real verifier failure state, not only
first-shot gold answers.

Split firewall: ``v5-hld-*`` (held-out expansion) identities are REFUSED,
never grafted — serializing a held-out gold implementation into training
data would contaminate the benchmark. The refusal is counted in the
report.

The failed assistant turn uses the real submitted source when the receipt
carries one (``source``/``candidate`` field, provenance ``receipt``).
Otherwise it uses a canonical shape-overfit stub — a class of submission
the verifier provably rejects — marked ``synthesized-stub`` so consumers
can distinguish recorded failures from stand-ins.

Usage:
    python3 scripts/rte_failure_graft.py --traces neg.jsonl --out grafted.jsonl
    python3 scripts/rte_failure_graft.py --traces a.jsonl b.jsonl \
        --out out.jsonl --report report.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optbench_v5 as v5  # noqa: E402
import optbench_v5_eval as ev  # noqa: E402

SCHEMA = "gen8-rte-graft/1"
_TRACE_SCHEMA = "negative-kernel-trace/1"
_EVAL_SCHEMA = "optbench-v5-eval/1"


def _task_table() -> dict[str, Any]:
    """Public task_id -> TaskV5. Held-out tasks are deliberately absent —
    the graft path must not be able to serialize their gold impls."""
    return {t.task_id: t for t in v5.load_tasks_v5()}


def _stub_source(task: Any) -> str:
    """Canonical provably-failing submission standing in for an unrecorded
    failed attempt (the same shape-overfit shell the adversarial suite
    exercises)."""
    return (f"def forward({', '.join(task.inputs)}):\n"
            f"    return torch.zeros_like({task.inputs[0]})")


def _normalize(row: dict) -> dict | None:
    """(task_id, family, tier, variant, reason, failed_src, src_ref) from a
    negative-kernel-trace record or an optbench-v5-eval receipt row.
    Returns None for rows that carry no failure."""
    if row.get("schema") == _TRACE_SCHEMA:
        if row.get("outcome") != "failed":
            return None
        ident = row.get("identity") or {}
        ev = row.get("evidence") or {}
        return {
            "task_id": ident.get("task_id"), "family": ident.get("family"),
            "tier": ident.get("tier"), "variant": ident.get("variant"),
            "reason": ev.get("reason"),
            "failed_src": ev.get("source") or ev.get("candidate"),
            "ref": {"source": row.get("source"), "license": row.get("license"),
                    "row": row.get("row")},
        }
    if row.get("schema") == _EVAL_SCHEMA or ("task_id" in row and "verdict" in row):
        if row.get("verdict") != "fail":
            return None
        return {
            "task_id": row.get("task_id"), "family": row.get("family"),
            "tier": row.get("tier"), "variant": row.get("variant"),
            "reason": row.get("reason"),
            "failed_src": row.get("source") or row.get("candidate"),
            "ref": {"source": row.get("dataset"), "license": row.get("license")},
        }
    raise ValueError(f"unsupported row schema: {row.get('schema')!r}")


def graft_record(f: dict, task: Any) -> dict:
    """One normalized failure + its public task -> a recovery SFT record."""
    provenance = "receipt" if f.get("failed_src") else "synthesized-stub"
    failed_src = f.get("failed_src") or _stub_source(task)
    # The synthesized feedback is always the capped agent-visible form —
    # SELFFORGE_VERIFIER_DEBUG must not un-redact text going into training
    # data, so environ is pinned empty here.
    verdict = {"verdict": "fail", "reason": f.get("reason")}
    agent_reason = v5.agent_visible_reason(verdict, environ={})
    feedback = ev.feedback_msg_v5(verdict, environ={})
    return {
        "schema": SCHEMA,
        "task_id": task.task_id, "family": task.family, "tier": task.tier,
        "variant": f.get("variant"),
        "messages": [
            {"role": "user", "content": v5.task_prompt_v5(task)},
            {"role": "assistant", "content": failed_src},
            {"role": "user", "content": feedback},
            {"role": "assistant", "content": task.bench_impl},
        ],
        "graft": {
            "failed_provenance": provenance,
            "failure_reason": f.get("reason"),
            "agent_reason": agent_reason,
            "trace": f.get("ref") or {},
        },
    }


def graft(traces: list[dict], tasks: dict[str, Any]) -> tuple[list[dict], dict]:
    """Graft every normalized failure against the public task table."""
    out, counts = [], {"grafted": 0, "skipped_non_failure": 0,
                       "skipped_heldout": 0, "skipped_unknown_task": 0,
                       "receipt_provenance": 0, "synthesized_provenance": 0}
    for row in traces:
        f = _normalize(row)
        if f is None:
            counts["skipped_non_failure"] += 1
            continue
        tid = f.get("task_id") or ""
        if tid.startswith("v5-hld-"):
            counts["skipped_heldout"] += 1
            continue
        task = tasks.get(tid)
        if task is None:
            counts["skipped_unknown_task"] += 1
            continue
        rec = graft_record(f, task)
        counts["grafted"] += 1
        counts[f"{rec['graft']['failed_provenance'].split('-')[0]}_provenance"] += 1
        out.append(rec)
    return out, counts


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()
            if line.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Graft OptBench-v5 failure states into SFT recovery records")
    ap.add_argument("--traces", nargs="+", type=Path, required=True,
                    help="negative-kernel-trace/1 or optbench-v5-eval/1 JSONL")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path)
    a = ap.parse_args(argv)

    tasks = _task_table()
    rows = [r for p in a.traces for r in _read_jsonl(p)]
    records, counts = graft(rows, tasks)
    with a.out.open("w") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    report = {"schema": SCHEMA, "out": str(a.out), "counts": counts,
              "traces": len(rows)}
    if a.report:
        a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
