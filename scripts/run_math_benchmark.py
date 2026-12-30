#!/usr/bin/env python3
"""Run G45's pinned held-out math split once and write benchmark_report.json.

    python3 scripts/run_math_benchmark.py --endpoint http://127.0.0.1:8080/v1 --model candidate
    python3 scripts/run_math_benchmark.py --responses recorded.jsonl

The 56 exact-answer tasks have no Lean statements. An optional pinned Lean
suite is graded separately, never mixed into the denominator. The refusal
audit flags blank replies and verify_model markers, not a score threshold.
Exit 3 means an incomplete measurement (report written); 44 refuses invalid inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from functools import partial
from pathlib import Path

import heldout_math as hm
import lean_proof_gate
import math_eval
from verify_model import REFUSAL_RE


def load_lean(path: Path) -> tuple[list[dict], dict]:
    raw = path.read_bytes()
    suite = json.loads(raw)
    problems = math_eval.check_suite(suite, path.parent, split=hm.SPLIT)
    if problems:
        raise ValueError("\n".join(problems))
    tasks = math_eval.load_tasks(suite, path.parent, split=hm.SPLIT)
    for task in tasks:
        task["instruction_text"] += "\n\n" + task["challenge_text"]
    return tasks, {"suite": suite["suite"], "suite_manifest_sha256": hashlib.sha256(raw).hexdigest()}


def generator(args, tasks):
    if args.responses:
        errors, replies = math_eval._read_responses(args.responses, {t["task_id"] for t in tasks})
        if errors:
            raise ValueError("\n".join(errors))
        return lambda task, _: replies[task["task_id"]]
    return math_eval._endpoint_generate(args.endpoint, args.model, temperature=0,
                                        max_tokens=args.max_tokens, key=os.getenv("OPENAI_API_KEY", ""))


def evaluate(tasks, generate, grade, args) -> dict:
    refused = []

    def audited(task, index):
        reply = generate(task, index)
        # Audit the actual math replies, not the unrelated checkpoint probes.
        if isinstance(reply, str) and (not reply.strip() or REFUSAL_RE.search(reply)):
            refused.append(task["task_id"])
        return reply

    report = math_eval.evaluate(tasks, audited, grade, samples=1, k=1, split=hm.SPLIT,
                                model=args.model, temperature=0 if args.endpoint else None)
    checked = 0
    for row in report["tasks"]:
        sample = row["samples"][0]
        checked += "response_sha256" in sample
        row["pass"] = {"verified": True, "failed": False, "unknown": None}[sample["class"]]
    report["refusal_audit"] = {"n_checked": checked, "n_refused": len(refused), "task_ids": refused}
    report["pass_rate"] = None if report["n_unknown"] else report["mean_pass_at_k_lower"]
    return report


def benchmark(args) -> dict:
    suite = hm.load_heldout_math()
    tasks = [{"task_id": t.task_id, "challenge_text": t.statement,
              "instruction_text": t.to_prompt() + " Return only the answer, without explanation."}
             for t in suite]
    by_statement = {t.statement: t for t in suite}

    def grade(statement, reply):
        correct = hm.grade_answer(by_statement[statement], reply)
        return {"reward": float(correct), "verdict": "correct" if correct else "incorrect"}

    by_id = suite.by_id()
    lean_tasks, lean = [], {"status": "not-applicable", "n_tasks": 0}
    if args.lean_suite:
        lean_tasks, lean = load_lean(args.lean_suite)
        if by_id.keys() & {t["task_id"] for t in lean_tasks}:
            raise ValueError("Lean task IDs overlap the frozen split")
    generate = generator(args, tasks + lean_tasks)
    report = evaluate(tasks, generate, grade, args)
    for row in report["tasks"]:
        row["domain"] = by_id[row["task_id"]].domain
    if lean_tasks:
        gate = partial(lean_proof_gate.grade, workspace=args.workspace)
        lean.update(evaluate(lean_tasks, generate, gate, args))
    return {**report, "schema": "selfforge-math-benchmark/1", "suite": hm.VERSION,
            "dataset_sha256": suite.sha256, "suite_manifest_sha256": hm.HELDOUT_MANIFEST_SHA256,
            "source": "responses" if args.responses else "endpoint",
            "max_tokens": args.max_tokens if args.endpoint else None,
            "lean_gate": lean, "not_established": math_eval.NOT_ESTABLISHED}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--endpoint", help="OpenAI-compatible base URL, e.g. http://127.0.0.1:8080/v1")
    src.add_argument("--responses", type=Path, help="replay one {task_id, response} JSONL row per task")
    ap.add_argument("--model", help="model ID for --endpoint")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--lean-suite", type=Path, help="additional selfforge-math-suite/1 manifest")
    ap.add_argument("--workspace", type=Path, help="prepared Lake workspace for --lean-suite")
    ap.add_argument("--out", type=Path, default=Path("benchmark_report.json"))
    args = ap.parse_args(argv)
    if args.endpoint and not args.model:
        ap.error("--endpoint requires --model")
    if args.max_tokens < 1:
        ap.error("--max-tokens must be positive")
    try:
        report = benchmark(args)
        args.out.write_text(math_eval.dump_receipt(report), encoding="utf-8")
    except (hm.FixtureDrift, OSError, ValueError) as exc:
        print(f"[math-benchmark] REFUSAL: {exc}", file=sys.stderr)
        return math_eval.REFUSE
    print(f"{args.out}: {report['n_verified']}/{report['n_tasks']} verified, "
          f"{report['n_failed']} failed, {report['n_unknown']} unknown")
    if report["n_unknown"] or report["lean_gate"].get("n_unknown"):
        return math_eval.INCONCLUSIVE
    return 0


if __name__ == "__main__":
    sys.exit(main())
