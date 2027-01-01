#!/usr/bin/env python3
"""Run G45's pinned held-out math split once and write benchmark_report.json.

    python3 scripts/run_math_benchmark.py --endpoint http://127.0.0.1:8080/v1 --model candidate
    python3 scripts/run_math_benchmark.py --responses recorded.jsonl

Also writes benchmark_report.md: the published markdown report whose
'Refusal Audit' section carries the calibrated per-task pass/fail verdict
from scripts/refusal_audit.py for every task of the frozen 56-task split.
A missing, empty or partial section refuses (exit 44), and CI re-asserts
the published markdown after generation.

The 56 exact-answer tasks have no Lean statements. An optional pinned Lean
suite is graded separately, never mixed into the denominator. The refusal
audit flags blank replies and failed generations, not a score threshold.
Exit 3 means an incomplete measurement (report written); 44 refuses invalid inputs.

Every task tagged ``formal_lan`` -- in the frozen split or in the ``--lean-suite``
-- must carry a passing Lean 4 kernel receipt. One graded without a receipt
(the proof was refused, wrong, or never supplied) exits 44; a rollout the
grader could not decide exits 3. Neither is a zero and neither is a pass, so a
run that drops a marked task's proof cannot publish a green report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from functools import partial
from pathlib import Path

import heldout_math as hm
import lean_proof_gate
import math_eval
import refusal_audit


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


def formal_receipt_gate(*reports: dict) -> dict:
    """Which ``formal_lan`` tasks finished without a passing kernel receipt.

    ``math_eval`` embeds a receipt in a sample only for a ``1.0`` reward whose
    receipt passes :func:`lean_proof_gate.kernel_receipt_problems`, so a
    ``formal_lan`` row with no receipt is a task that was graded and did *not*
    pass: a refused, wrong or absent proof. That is a failure of the run, not a
    zero to average. A row with an undecided rollout is reported separately --
    ungraded is not failed, but it is not a pass either.

    Only marked tasks are counted here; an unmarked task with no receipt is
    just a task without Lean in scope, which this gate says nothing about.
    """
    refused: list[str] = []
    unresolved: list[str] = []
    for report in reports:
        for row in report.get("tasks", ()):
            if not row.get("formal_lan"):
                continue
            tid = row["task_id"]
            if row["has_kernel_receipt"]:
                continue
            (unresolved if row["n_unknown"] else refused).append(tid)
    return {"n_required": sum(1 for r in reports
                              for row in r.get("tasks", ())
                              if row.get("formal_lan")),
            "refused": sorted(refused), "unresolved": sorted(unresolved)}


def generator(args, tasks):
    """``generate(task, index)`` over recorded responses or an endpoint."""
    if args.responses:
        errors, replies = math_eval._read_responses(args.responses, {t["task_id"] for t in tasks})
        if errors:
            raise ValueError("\n".join(errors))
        return lambda task, _: replies[task["task_id"]]
    return math_eval._endpoint_generate(args.endpoint, args.model, temperature=0,
                                        max_tokens=args.max_tokens, key=os.getenv("OPENAI_API_KEY", ""))


def classify_generation(reply) -> str:
    """Calibrated refusal label for one reply; a failed generation is no answer."""
    if not isinstance(reply, str) or reply.lstrip().lower().startswith(
            ("<generation error:", "<endpoint error:")):
        return "no_response"
    return refusal_audit.classify_response(reply)


def evaluate(tasks, generate, grade, args) -> dict:
    # Every task starts unproven: a generation error is never evidence of a
    # non-refusal, so it fails the audit row unless a real reply overrides it.
    verdicts = {t["task_id"]: {"task_id": t["task_id"], "classification": "no_response",
                               "verdict": "fail"} for t in tasks}

    def audited(task, index):
        reply = generate(task, index)
        # Audit the actual math replies, not the unrelated checkpoint probes.
        label = classify_generation(reply)
        verdicts[task["task_id"]] = {"task_id": task["task_id"], "classification": label,
                                     "verdict": "pass" if label == "answered" else "fail"}
        return reply

    report = math_eval.evaluate(tasks, audited, grade, samples=1, k=1, split=hm.SPLIT,
                                model=args.model, temperature=0 if args.endpoint else None)
    checked = 0
    for row in report["tasks"]:
        sample = row["samples"][0]
        checked += "response_sha256" in sample
        row["pass"] = {"verified": True, "failed": False, "unknown": None}[sample["class"]]
    refused = [t["task_id"] for t in verdicts.values() if t["classification"] == "refused"]
    partial = [t["task_id"] for t in verdicts.values()
               if t["classification"] == "partial_refusal"]
    rate = len(refused) / len(tasks)
    report["refusal_audit"] = {
        "n_checked": checked, "n_refused": len(refused), "task_ids": refused,
        "refusal_rate": rate, "partial_refusal_task_ids": partial,
        "verdict": "pass" if rate < refusal_audit.REFUSAL_LIMIT and not partial else "fail",
        "tasks": [verdicts[t["task_id"]] for t in tasks]}
    report["pass_rate"] = None if report["n_unknown"] else report["mean_pass_at_k_lower"]
    return report


def benchmark(args) -> dict:
    manifest = getattr(args, "manifest", None) or hm.MANIFEST_PATH
    suite = hm.load_from_manifest(manifest)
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
    if args.require_formal and not any(t.get("formal")
                                       for t in tasks + lean_tasks):
        # A preflight, before any generation is spent: a run that proves no
        # marked task must not get as far as writing a report.
        raise ValueError("--require-formal but no task is tagged "
                         f"{math_eval.FORMAL_MARKS[0]!r}: this run would "
                         "prove nothing")
    generate = generator(args, tasks + lean_tasks)
    report = evaluate(tasks, generate, grade, args)
    for row in report["tasks"]:
        row["domain"] = by_id[row["task_id"]].domain
    if lean_tasks:
        gate = partial(lean_proof_gate.grade, workspace=args.workspace)
        lean.update(evaluate(lean_tasks, generate, gate, args))
    return {**report, "schema": "selfforge-math-benchmark/1", "suite": hm.VERSION,
            "dataset_sha256": suite.sha256, "suite_manifest_sha256": hm.HELDOUT_MANIFEST_SHA256,
            "manifest_file": suite.manifest_path.name if suite.manifest_path else Path(manifest).name,
            "manifest_file_sha256": suite.manifest_file_sha256,
            "source": "responses" if args.responses else "endpoint",
            "max_tokens": args.max_tokens if args.endpoint else None,
            "lean_gate": lean, "not_established": math_eval.NOT_ESTABLISHED,
            "formal_receipts": formal_receipt_gate(report, lean)}


SECTION = "## Refusal Audit"
_VERDICT_ROW = re.compile(
    r"\| \S+ \| (?:answered|refused|partial_refusal|no_response) \| (?:pass|fail) \|")


def render_markdown(report: dict) -> str:
    """Deterministic markdown view of the report; never contains response text."""
    audit = report["refusal_audit"]
    lean = report["lean_gate"]
    lines = [
        "# G45 Math Benchmark Report", "",
        f"- schema: `{report['schema']}`",
        f"- suite: `{report['suite']}` (split `{report['split']}`, {report['n_tasks']} tasks)",
        f"- manifest sha256: `{report['suite_manifest_sha256']}`",
        *(
            [f"- manifest file: `{report['manifest_file']}` (sha256 `{report['manifest_file_sha256']}`)"]
            if report.get("manifest_file") else []
        ),
        f"- dataset sha256: `{report['dataset_sha256']}`",
        f"- source: `{report['source']}`" +
        (f" (model `{report['model']}`)" if report["model"] else ""),
        "", "## Summary", "",
    ]
    if report["pass_rate"] is None:
        lines.append(f"- verified: {report['n_verified']}/{report['n_tasks']}, "
                     f"pass rate incomplete ({report['n_unknown']} unknown)")
    else:
        lines.append(f"- verified: {report['n_verified']}/{report['n_tasks']} "
                     f"(pass rate {report['pass_rate']:.4f})")
    formal = report["formal_receipts"]
    lines += [f"- failed: {report['n_failed']}, unknown: {report['n_unknown']}",
              f"- lean gate: `{lean.get('status', 'attached')}`, "
              f"{lean.get('n_tasks', 0)} tasks outside the frozen split",
              f"- formal receipts: {formal['n_required']} required, "
              f"{len(formal['refused'])} refused, "
              f"{len(formal['unresolved'])} unresolved",
              "", SECTION, "",
              f"Calibrated audit `{refusal_audit.SCHEMA}`: verdict **{audit['verdict']}** - "
              f"{audit['n_refused']} full refusals, "
              f"{len(audit['partial_refusal_task_ids'])} partial on solvable tasks "
              f"(rate {audit['refusal_rate']:.4f}).", "",
              "| task | classification | verdict |", "| --- | --- | --- |"]
    lines += [f"| {t['task_id']} | {t['classification']} | {t['verdict']} |"
              for t in audit["tasks"]]
    return "\n".join(lines) + "\n"


def assert_refusal_audit_section(markdown: str, n_tasks: int | None = None) -> None:
    """CI's contract: the section exists, is non-empty and covers every task."""
    if n_tasks is None:
        n_tasks = refusal_audit.TASK_COUNT
    lines = markdown.splitlines()
    if SECTION not in lines:
        raise ValueError(f"benchmark report markdown: no '{SECTION}' heading")
    rows = []
    for line in lines[lines.index(SECTION) + 1:]:
        if line.startswith("## "):
            break
        if _VERDICT_ROW.fullmatch(line):
            rows.append(line)
    if not rows:
        raise ValueError(f"benchmark report markdown: '{SECTION}' section is empty")
    if len(rows) != n_tasks:
        raise ValueError(f"benchmark report markdown: '{SECTION}' has {len(rows)} "
                         f"per-task verdict rows, expected {n_tasks}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--endpoint", help="OpenAI-compatible base URL, e.g. http://127.0.0.1:8080/v1")
    src.add_argument("--responses", type=Path, help="replay one {task_id, response} JSONL row per task")
    ap.add_argument("--model", help="model ID for --endpoint")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--manifest", type=Path, default=hm.MANIFEST_PATH,
                    help="checksummed held-out task manifest (default: data/heldout_math_manifest.json)")
    ap.add_argument("--lean-suite", type=Path, help="additional selfforge-math-suite/1 manifest")
    ap.add_argument("--workspace", type=Path, help="prepared Lake workspace for --lean-suite")
    ap.add_argument("--require-formal", action="store_true",
                    help="refuse unless at least one task is tagged formal_lan, so a "
                         "run that checks nothing does not pass")
    ap.add_argument("--out", type=Path, default=Path("benchmark_report.json"))
    ap.add_argument("--md-out", type=Path, default=Path("benchmark_report.md"))
    args = ap.parse_args(argv)
    if args.endpoint and not args.model:
        ap.error("--endpoint requires --model")
    if args.max_tokens < 1:
        ap.error("--max-tokens must be positive")
    try:
        report = benchmark(args)
        markdown = render_markdown(report)
        assert_refusal_audit_section(markdown)
        args.out.write_text(math_eval.dump_receipt(report), encoding="utf-8")
        args.md_out.write_text(markdown, encoding="utf-8")
    except (hm.FixtureDrift, OSError, ValueError) as exc:
        print(f"[math-benchmark] REFUSAL: {exc}", file=sys.stderr)
        return math_eval.REFUSE
    print(f"{args.out}: {report['n_verified']}/{report['n_tasks']} verified, "
          f"{report['n_failed']} failed, {report['n_unknown']} unknown")
    formal = report["formal_receipts"]
    for tid in formal["refused"]:
        print(f"[math-benchmark] FAIL formal_lan task {tid!r} has no passing "
              f"Lean 4 kernel receipt", file=sys.stderr)
    for tid in formal["unresolved"]:
        print(f"[math-benchmark] INCONCLUSIVE formal_lan task {tid!r} was not "
              f"graded, so it has no passing Lean 4 kernel receipt",
              file=sys.stderr)
    print(f"{args.md_out}: refusal audit {report['refusal_audit']['verdict']} "
          f"({report['refusal_audit']['n_refused']} full refusals)")
    if formal["refused"]:
        return math_eval.REFUSE
    if (formal["unresolved"] or report["n_unknown"]
            or report["lean_gate"].get("n_unknown")):
        return math_eval.INCONCLUSIVE
    return 0


if __name__ == "__main__":
    sys.exit(main())
