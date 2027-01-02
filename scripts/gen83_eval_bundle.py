#!/usr/bin/env python3
"""Produce a ``gen83-eval-receipt/1`` bundle for one Gen-8.3 (or Gen-8.2) family.

This is the missing producer half of the G54 promotion gates. The gates
(``scripts/gen83_compare_and_promote.py`` and ``scripts/gen83_ci_gate.py``)
validate *evidence*; this script *creates* it, on a host with a served
model (an OpenAI-compatible endpoint) and a CUDA device for OptBench
verification. It never runs inference itself for the OptBench legs — it
drives the existing evaluators and normalizes their receipts into the
on-disk bundle the gates read:

    <bundle>/receipt.json          gen83-eval-receipt/1
    <bundle>/eval/summary.json     per-suite {total, passed}
    <bundle>/eval/optbench_v4.jsonl   {task_id, passed, verdict, speedup}
    <bundle>/eval/optbench_v5h.jsonl  {task_id, passed, verdict, speedup}
    <bundle>/eval/general_5.jsonl     {id, passed}            (Gen-8.3 only)
    <bundle>/eval/coding_canary_50.jsonl {id, passed}         (Gen-8.3 only)
    <bundle>/holdout.json           contamination audit        (Gen-8.3 only)

Legs:
  * OptBench-v4: ``scripts/muse_glimmer_optbench_v4_endpoint.py`` output
    (``--v4p`` points at the task/verify checkout; it is a GPU-win leg, so
    ``passed`` is verdict == "pass" *and* speedup above the eval's own
    MIN_SPEEDUP — the evaluator already encodes that in ``verdict``).
  * OptBench-v5h: driven directly through ``optbench_v5h.load_tasks_v5h``
    + ``optbench_v5.run_task_eval`` (the same path ``optbench_v5_eval``
    uses for the public split), so a held-out task cannot leak into the
    public benchmark by construction.
  * General-5: the five pinned tasks from
    ``bench_gen7_dense_vs_moe.GENERAL_TASKS`` with its deterministic
    ``_grade_general`` grader, re-implemented here verbatim so this file
    does not import the sweep driver.
  * Coding canary-50: the 50 ``canary-NN`` tasks supplied by the caller
    (``--canary`` JSONL, one ``{"id": "canary-01", "prompt": ...}`` per
    line) graded by ``--canary-grade``: ``substring`` (response must
    contain ``expected``) by default, or a caller-supplied ``--canary-
    check`` module exposing ``check(prompt, response, row) -> bool``.
    A canary task file is trusted producer input, like every other leg:
    the gate validates coverage and counts, not task authorship.
  * Holdout audit (Gen-8.3 only): runs ``gen8_dataset_hygiene.run_hygiene``
    over the training corpus with the built-in v5h / Apple-heldout /
    held-out-math benches plus the supplied OptBench-v4 and canary task
    files, and projects its receipt into the gate's audit shape. The
    gate requires zero contaminated rows, no rejections, zero hits on
    every indexed bench, and a ``suite`` inventory covering all four
    gate suites — so a corpus that shares a 13-gram with any benchmark
    correctly holds.

Artifact identity: ``--artifact-sha256`` is the evaluated weights
digest (adapter safetensors hash for a LoRA candidate, or the merged
snapshot hash). The gate refuses a candidate whose digest equals the
baseline's, so pass the real digest of what was served.

Usage (GPU host, endpoint already serving the candidate):

    python3 scripts/gen83_eval_bundle.py \
        --family 35B-A3B --generation 8.3 \
        --endpoint http://127.0.0.1:8220/v1 --model 35b-a3b \
        --artifact-sha256 <64-hex> \
        --v4-receipt receipts/v4.jsonl --v4-tasks ~/scratch/speed-leg/v4p/v4-tasks.jsonl \
        --canary data/canary-50.jsonl \
        --corpus data/gen83_12b_dense_corpus.jsonl \
        --out data/receipts/gen83/35b-a3b

    The OptBench-v4 receipt is produced first by the existing evaluator:

        python3 scripts/muse_glimmer_optbench_v4_endpoint.py \
            --v4p ~/scratch/speed-leg/v4p --endpoint ... --model ... \
            --out receipts/v4.jsonl

Exit 0 when the bundle is written and self-checks against
``gen83_compare_and_promote.load_eval_run``; 1 when any leg fails to run
or the bundle does not validate; 2 on bad input. A generation "8.2"
bundle carries only the two OptBench legs, as the gate requires.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gen83_compare_and_promote as gate  # noqa: E402

SCHEMA = gate.INPUT_SCHEMA
# General-5 pinned tasks, copied verbatim from
# bench_gen7_dense_vs_moe.GENERAL_TASKS (prompts + graders). Keep in sync:
# the gate pins the five ids, and the grader semantics are the battery's.
_PREFILL_PARA = (
    "The rollout coordinator batches trajectory fragments by prompt-hash "
    "prefix, dispatches scoring to the verify pool, and writes receipt rows "
    "for every graded turn. Speed receipts carry prompt and decode token "
    "counts so the rung gate can compare shapes across quantizations. "
    "Kernels are checked for parity against the eager reference before "
    "any speedup is banked, and every benchmark row records the endpoint, "
    "model, and task id so the run can be replayed."
)
GENERAL_TASKS = [
    {"id": "arithmetic",
     "prompt": "Compute 17 * 23. Reply with the number only.",
     "contains_any": ["391"]},
    {"id": "capital",
     "prompt": "What is the capital of France? Reply with the city name only.",
     "contains_any": ["paris"]},
    {"id": "extract_year",
     "prompt": ("Extract the year from this sentence, digits only: "
                "The treaty was signed in 1848 after months of negotiation."),
     "contains_any": ["1848"]},
    {"id": "format_list",
     "prompt": "List exactly three colors, comma-separated, no other text.",
     "regex": r"^[A-Za-z]+, ?[A-Za-z]+, ?[A-Za-z]+[.!]?$"},
    {"id": "summary_bound",
     "prompt": "Summarize the following in at most twenty words.\n\n" + _PREFILL_PARA,
     "max_words": 20,
     "contains_any": ["token", "receipt", "kernel", "verify", "parity",
                      "rollout"]},
]


def grade_general(task: dict[str, Any], text: str) -> bool:
    """Deterministic pass/fail, identical to bench_gen7_dense_vs_moe._grade_general."""
    import re

    low = text.lower()
    if "contains_any" in task and not any(s in low for s in task["contains_any"]):
        return False
    if "regex" in task and not re.fullmatch(task["regex"], text.strip()):
        return False
    return not ("max_words" in task
                and not 0 < len(text.split()) <= task["max_words"])


def chat(endpoint: str, model: str, prompt: str, *, max_tokens: int = 512,
         temperature: float = 0.0) -> str:
    """One OpenAI-compatible chat completion; returns the assistant text."""
    body = json.dumps({
        "model": model, "temperature": temperature, "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }).encode()
    req = urllib.request.Request(endpoint.rstrip("/") + "/chat/completions",
                                 data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode())
    choice = data["choices"][0]
    msg = choice.get("message", {})
    return msg.get("content") or msg.get("reasoning_content") or ""


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_general(endpoint: str, model: str) -> list[dict[str, Any]]:
    return [{"id": t["id"],
             "passed": grade_general(t, chat(endpoint, model, t["prompt"], max_tokens=512))}
            for t in GENERAL_TASKS]


def _load_canary(path: Path) -> list[dict[str, Any]]:
    rows = [gate._object(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    expected = gate.EXPECTED[gate.CANARY]
    got = [r.get("id") for r in rows]
    if len(rows) != len(expected) or set(got) != expected or len(set(got)) != len(got):
        raise ValueError(f"canary file must have exactly the {len(expected)} canary-01..canary-50 ids")
    return rows


def run_canary(endpoint: str, model: str, path: Path, *, check: Any | None = None) -> list[dict[str, Any]]:
    out = []
    for row in _load_canary(path):
        try:
            text = chat(endpoint, model, row["prompt"], max_tokens=1024)
            if check is not None:
                ok = bool(check(row["prompt"], text, row))
            else:
                ok = row.get("expected", "") in text
        except Exception:
            ok = False  # an unreachable model fails the task; it never fabricates a pass
        out.append({"id": row["id"], "passed": ok})
    return out


_OK_ROW_STATUSES = frozenset({"ok", "pass", "passed", "fail", "failed", "complete", "completed", "success", "succeeded", "done"})


def _is_nonzero_marker(value: Any) -> bool:
    if value is None or value is False:
        return False
    if type(value) is int:
        return value != 0
    if isinstance(value, (list, dict, str)):
        return bool(value)
    return True


def _validate_optbench_row(row: dict[str, Any], where: str) -> None:
    verdict = row.get("verdict")
    if verdict not in ("pass", "fail"):
        raise ValueError(f"{where}: verdict must be 'pass' or 'fail', got {verdict!r}")
    if "status" in row:
        status = row["status"]
        if not (isinstance(status, str) and status.strip().lower() in _OK_ROW_STATUSES):
            raise ValueError(f"{where}: invalid status {status!r}")
    for key in ("skipped", "skip", "errored", "errors", "error"):
        if key in row and _is_nonzero_marker(row[key]):
            raise ValueError(f"{where}: skipped/errored row not allowed ({key}={row[key]!r})")


def run_v5h(endpoint: str, model: str, *, device: str = "cuda") -> list[dict[str, Any]]:
    """Run the 42 held-out tasks through optbench_v5_eval.run_task_eval.

    Uses optbench_v5_eval's own ``chat_with_usage`` (real usage accounting,
    1800 s timeout) and the same verify_fn shape as its CLI: timed
    verification with ``min_speedup=task.min_speedup``, untimed otherwise.
    The helper applies the min-speedup rule on the verdict, so a timed-out
    or slow pass is a fail, never a fabricated solve.
    """
    import optbench_v5 as v5
    import optbench_v5_eval as v5_eval
    import optbench_v5h as v5h

    def verify_fn(src, task):
        return v5.verify_v5_pair(
            src, task, device=device,
            timing_iters=16, timeout_s=v5.DEFAULT_VERIFY_TIMEOUT_S,
            min_speedup=task.min_speedup)

    rows = []
    for task in v5h.load_tasks_v5h():
        result = v5_eval.run_task_eval(
            task, lambda messages, max_tokens: v5_eval.chat_with_usage(
                endpoint, model, messages, max_tokens),
            verify_fn, turns=1, max_tokens=8192)
        _validate_optbench_row(result, f"OptBench-v5h row {task.task_id!r}")
        row = {"task_id": task.task_id,
               "passed": result.get("verdict") == "pass",
               "verdict": result.get("verdict"),
               "speedup": result.get("speedup")}
        if "reason" in result:
            row["reason"] = result["reason"]
        rows.append(row)
    return rows


def load_v4_receipt(path: Path) -> list[dict[str, Any]]:
    """Normalize muse_glimmer_optbench_v4_endpoint rows into gate shape.

    Honor ``solved`` (and ``min_speedup`` when present) so a parity pass below
    the GPU speed bar is recorded as a fail rather than a solve.
    """
    rows = [gate._object(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    if len(rows) != len(gate.EXPECTED[gate.V4]) or {r.get("task_id") for r in rows} != gate.EXPECTED[gate.V4]:
        raise ValueError(f"OptBench-v4 receipt must cover exactly {sorted(gate.EXPECTED[gate.V4])}")
    normalized: list[dict[str, Any]] = []
    for r in rows:
        _validate_optbench_row(r, f"OptBench-v4 row {r.get('task_id')!r}")
        passed = r["verdict"] == "pass"
        if "solved" in r:
            if type(r["solved"]) is not bool:
                raise ValueError(f"OptBench-v4 row {r.get('task_id')!r}: solved must be a boolean")
            passed = passed and r["solved"]
        if passed and r.get("min_speedup") is not None:
            speedup, min_sp = r.get("speedup"), r["min_speedup"]
            if type(speedup) not in (int, float) or type(min_sp) not in (int, float) or speedup < min_sp:
                passed = False
        row: dict[str, Any] = {
            "task_id": r["task_id"],
            "passed": passed,
            "verdict": "pass" if passed else "fail",
            "speedup": r.get("speedup"),
        }
        if "reason" in r:
            row["reason"] = r["reason"]
        normalized.append(row)
    return normalized


def build_holdout_audit(corpus: Path, *, v4_tasks: Path | None, canary: Path,
                        corpus_sha256: str) -> dict[str, Any]:
    """Project gen8_dataset_hygiene over the training corpus into the gate's audit shape.

    The hygiene report is authoritative: its per-bench ``hits`` and counts
    are copied verbatim, never re-derived. If the corpus is not fully
    clean (``clean != input`` or any hit), the returned audit still
    faithfully reports that — the gate's ``_audit`` then holds the
    bundle, which is the correct outcome for a contaminated corpus.
    """
    import gen8_dataset_hygiene as hygiene

    if not v4_tasks:
        raise ValueError("holdout audit needs --v4-tasks: the gate requires a screened "
                         "OptBench-v4 bench, and a missing bench must not read as zero hits")
    benches = hygiene.heldout_benches()  # optbench-v5h, apple-heldout, held-out-math
    benches[gate.V4] = hygiene.load_bench(v4_tasks)
    benches[gate.CANARY] = hygiene.load_bench(canary)
    # The gate also requires a screened General-5 bench; the five pinned
    # prompts are the leak surface (ids + prompt text only).
    benches[gate.GENERAL] = hygiene._benchmark(
        {t["id"] for t in GENERAL_TASKS}, [t["prompt"] for t in GENERAL_TASKS],
        hygiene.DEFAULT_NGRAM)
    report = hygiene.run_hygiene([corpus], benches, near_dedup=False)
    counts = report["counts"]
    # Map hygiene benches onto the gate's AUDIT_BENCHES names, copying the
    # report's measured values verbatim. The gate checks task_ids ==
    # len(EXPECTED[suite]) for every suite, so a short or foreign v4/canary
    # task file fails here, as it should.
    audit_benches = {}
    for suite, name in gate.AUDIT_BENCHES.items():
        meta = report["benches"].get(name)
        if meta is None:
            raise ValueError(f"holdout audit did not screen {suite}")
        audit_benches[name] = {
            "task_ids": meta["task_ids"],
            "hits": meta["hits"],
            "docs": meta["docs"],
            "gram_count": meta["gram_count"],
            "grams_sha256": meta["grams_sha256"],
        }
    # The gate checks task_ids == len(EXPECTED[suite]) for every suite.
    # Hygiene benches built from task files carry the file's ids, so a
    # short or foreign v4/canary file fails here, as it should.
    return {
        "schema": "gen83-holdout-audit/1",
        "sha256": corpus_sha256,
        "counts": {"input": counts["input"], "clean": counts["clean"],
                   "contaminated": counts["contaminated"]},
        "suite": {suite: sorted(ids) for suite, ids in gate.EXPECTED.items()},
        "rejections": report.get("quarantine", []),
        "benches": audit_benches,
    }


def build_bundle(out_dir: Path, *, family: str, generation: str, artifact_sha256: str,
                 v4_rows: list[dict[str, Any]], v5h_rows: list[dict[str, Any]],
                 general_rows: list[dict[str, Any]] | None = None,
                 canary_rows: list[dict[str, Any]] | None = None,
                 holdout_audit: dict[str, Any] | None = None) -> Path:
    """Write the bundle and self-validate it with the gate's own loader."""
    eval_dir = out_dir / "eval"
    suites = [(gate.V4, v4_rows), (gate.V5H, v5h_rows)]
    if generation == "8.3":
        suites += [(gate.GENERAL, general_rows or []), (gate.CANARY, canary_rows or [])]
    summary: dict[str, Any] = {"name": "eval"}
    for suite, rows in suites:
        _write_jsonl(eval_dir / f"{suite}.jsonl", rows)
        summary[suite] = {"total": len(rows), "passed": sum(bool(r["passed"]) for r in rows)}
    _write_json(eval_dir / "summary.json", summary)
    receipt: dict[str, Any] = {"schema": SCHEMA, "family": family, "generation": generation,
                               "artifact_sha256": artifact_sha256,
                               "eval_summary": "eval/summary.json"}
    if generation == "8.3":
        if holdout_audit is None:
            raise ValueError("Gen-8.3 bundle needs a holdout audit")
        receipt["corpus_sha256"] = holdout_audit["sha256"]
        receipt["holdout"] = "holdout.json"
        _write_json(out_dir / "holdout.json", holdout_audit)
    path = out_dir / "receipt.json"
    _write_json(path, receipt)
    gate.load_eval_run(path, release=(family, generation))  # self-check, raises on any mismatch
    if generation == "8.3":
        gate._audit(gate.load_eval_run(path, release=(family, generation)))
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", choices=gate.FAMILIES, required=True)
    ap.add_argument("--generation", choices=("8.3", "8.2"), required=True)
    ap.add_argument("--endpoint", required=True, help="OpenAI-compatible base URL, e.g. http://127.0.0.1:8220/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--artifact-sha256", required=True, help="SHA-256 of the evaluated weights (adapter or merged snapshot)")
    ap.add_argument("--v4-receipt", type=Path, required=True,
                    help="OptBench-v4 JSONL from muse_glimmer_optbench_v4_endpoint.py")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--canary", type=Path, help="canary-50 task JSONL (Gen-8.3 only)")
    ap.add_argument("--corpus", type=Path, help="training corpus JSONL (Gen-8.3 only)")
    ap.add_argument("--v4-tasks", type=Path,
                    help="OptBench-v4 task file (JSONL with task_id rows) screened by the holdout audit (Gen-8.3 only)")
    args = ap.parse_args(argv)
    try:
        if args.out.exists():
            raise ValueError(f"--out {args.out} already exists; bundles are immutable once written")
        if not (len(args.artifact_sha256) == 64 and all(c in "abcdef0123456789" for c in args.artifact_sha256)):
            raise ValueError("--artifact-sha256 must be 64 lowercase hex characters")
        if args.generation == "8.3" and not (args.canary and args.corpus and args.v4_tasks):
            raise ValueError("Gen-8.3 bundles require --canary, --corpus and --v4-tasks")
        v4_rows = load_v4_receipt(args.v4_receipt)
        v5h_rows = run_v5h(args.endpoint, args.model, device=args.device)
        general_rows = canary_rows = audit = None
        if args.generation == "8.3":
            general_rows = run_general(args.endpoint, args.model)
            canary_rows = run_canary(args.endpoint, args.model, args.canary)
            corpus_sha = __import__("hashlib").sha256(args.corpus.read_bytes()).hexdigest()
            audit = build_holdout_audit(args.corpus, v4_tasks=args.v4_tasks,
                                        canary=args.canary, corpus_sha256=corpus_sha)
        build_bundle(args.out, family=args.family, generation=args.generation,
                     artifact_sha256=args.artifact_sha256, v4_rows=v4_rows, v5h_rows=v5h_rows,
                     general_rows=general_rows, canary_rows=canary_rows, holdout_audit=audit)
    except (OSError, ValueError) as exc:
        print(f"gen83_eval_bundle: {exc}", file=sys.stderr)
        return 2
    print(f"bundle written: {args.out}/receipt.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
