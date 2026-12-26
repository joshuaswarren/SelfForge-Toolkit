#!/usr/bin/env python3
"""OptBench-v5 Gen-8 endpoint eval + trace-harvest wiring (#15595, #15615).

Drives an OpenAI-compatible endpoint through the 180-task OptBench-v5
public benchmark and records the Gen-8 accounting contract on every row:
``solved``/``verdict``, per-turn token spend, generation time, and
``wall_s`` wall-clock solve time. Run summaries carry the pinned
``total_tokens_to_solve`` block (plus per-tier pass breakdown) via
``optbench_v5.summarize_v5_run``.

Task loading is transport-agnostic:

* ``--source hf`` streams ``joshuaswarren/OptBench-v5`` from the
  Hugging Face hub via ``datasets`` (lazy import),
* ``--source <path>`` reads a local ``public_benchmark.jsonl``, a
  ``.parquet`` shard, or an export directory containing either.

Every loaded task is validated against the export schema
(``optbench_v5_hf.validate_task_row``) and cross-checked field-for-field
against the in-repo pinned manifest — a drifted or tampered hub row
fails the load, never silently evaluates.

Every emitted receipt row is stamped with ``dataset`` /
``license`` so ``negative_kernel_traces.load_traces`` can harvest failed
attempts as ``negative-kernel-trace/1`` records for Gen-8 ERL.

Usage:
    python3 scripts/optbench_v5_eval.py --source hf \
        --endpoint http://127.0.0.1:8220/v1 --model gen8-candidate \
        --out receipts/optbench_v5.jsonl
    python3 scripts/optbench_v5_eval.py --source exports/optbench-v5 \
        --endpoint ... --tasks 12 --turns 3
    python3 scripts/negative_kernel_traces.py receipts/optbench_v5.jsonl \
        --source joshuaswarren/OptBench-v5 --license Apache-2.0
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
import threading
import time
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_artifacts import atomic_texts, require_distinct_paths  # noqa: E402
import optbench_eval_pool as pool  # noqa: E402
import optbench_v5 as v5  # noqa: E402
import optbench_v5_hf as hf_export  # noqa: E402
import token_accounting as ta  # noqa: E402

SCHEMA = "optbench-v5-eval/1"
DATASET_ID = "joshuaswarren/OptBench-v5"
LICENSE_ID = "Apache-2.0"
HF_SPLIT = "public_benchmark"
PARQUET_GLOB = "data/*.parquet"


# ---------------------------------------------------------------------------
# Task loading (HF dataset or local export) with pinned-manifest cross-check
# ---------------------------------------------------------------------------

def task_from_public_row(row: Mapping[str, Any]) -> v5.TaskV5:
    """Rebuild a ``TaskV5`` from one public_benchmark row (JSONL or parquet)."""
    shapes = json.loads(row.get("shapes_json") or "null")
    if not isinstance(shapes, list):
        raise ValueError(f"{row.get('task_id')!r}: shapes_json is not a JSON list")
    input_meta = row.get("input_meta") or {}
    if isinstance(input_meta, str):
        input_meta = json.loads(input_meta)  # parquet stores it as a JSON string
    if not isinstance(input_meta, dict):
        raise ValueError(f"{row.get('task_id')!r}: input_meta is not an object")
    return v5.TaskV5(
        task_id=str(row["task_id"]),
        tier=str(row["tier"]),
        family=str(row["family"]),
        variant=int(row["variant"]),
        regime=str(row["regime"]),
        inputs=tuple(str(i) for i in row["inputs"]),
        dtypes=tuple(str(d) for d in row["dtypes"]),
        shapes=tuple(tuple(int(d) for d in s) for s in shapes),
        tolerance=float(row["tolerance"]),
        min_speedup=float(row["min_speedup"]),
        vram_mult=float(row["vram_mult"]),
        spec=str(row["spec"]),
        ref_impl=str(row["ref_impl"]),
        bench_impl=str(row["bench_impl"]),
        split=str(row.get("split") or v5.PUBLIC_SPLIT),
        input_meta=input_meta or None,
    )


def _normalized_public_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Canonical dict shape matching ``TaskV5.to_public_row()`` output.

    ``input_meta`` arrives as an object (JSONL) or as a JSON string (parquet).
    Anything else — a list, a number, a string that is not a JSON object — is
    left as it is, so ``validate_task_row`` reports it as an issue instead of
    this function raising TypeError or JSONDecodeError on the way there.
    """
    out = dict(row)
    meta = out.get("input_meta")
    if isinstance(meta, str):
        try:
            parsed = json.loads(meta)
        except json.JSONDecodeError:
            parsed = meta
        meta = parsed if isinstance(parsed, dict) else meta
    if meta is None:
        meta = {}
    out["input_meta"] = dict(meta) if isinstance(meta, dict) else meta
    return out


def load_tasks_from_rows(rows: Iterable[Mapping[str, Any]]) -> list[v5.TaskV5]:
    """Validate hub/export rows and cross-check them against the pinned table.

    Every row must pass the export schema check, and its normalized fields
    must equal the canonical task's ``to_public_row()`` — the in-repo,
    SHA-256-pinned manifest is ground truth, so a drifted or tampered
    hub copy fails here instead of silently evaluating the wrong task.
    """
    canonical = {t.task_id: t for t in v5.load_tasks_v5()}
    tasks: list[v5.TaskV5] = []
    seen: set[str] = set()
    for idx, row in enumerate(rows, 1):
        if not isinstance(row, Mapping):
            raise ValueError(f"row {idx}: expected an object")
        got = _normalized_public_row(row)
        issues = hf_export.validate_task_row(got)
        if issues:
            raise ValueError(f"row {idx} ({row.get('task_id')!r}): "
                             + "; ".join(issues))
        task = task_from_public_row(got)
        if task.task_id in seen:
            raise ValueError(f"row {idx}: duplicate task_id {task.task_id!r}")
        seen.add(task.task_id)
        ref = canonical.get(task.task_id)
        if ref is None:
            raise ValueError(
                f"row {idx}: task_id {task.task_id!r} not in the pinned "
                f"{v5.OPTBENCH_V5_VERSION} public manifest")
        want = ref.to_public_row()
        drift = [k for k in want if got.get(k) != want[k]]
        if drift:
            raise ValueError(
                f"row {idx}: {task.task_id} fields differ from the pinned "
                f"manifest: {sorted(drift)}")
        tasks.append(task)
    if not tasks:
        raise ValueError("no OptBench-v5 task rows")
    return tasks


def _iter_source_rows(path: Path) -> Iterable[Mapping[str, Any]]:
    if path.is_dir():
        for jsonl in (path / "public_benchmark.jsonl",
                      path / "data" / "public_benchmark.jsonl"):
            if jsonl.is_file():
                yield from _iter_source_rows(jsonl)
                return
        shards = sorted(path.glob(PARQUET_GLOB))
        if shards:
            for shard in shards:
                yield from _iter_source_rows(shard)
            return
        raise ValueError(f"{path}: no public_benchmark.jsonl or {PARQUET_GLOB}")
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if line.strip():
                    try:
                        yield json.loads(line)
                    except ValueError as exc:
                        raise ValueError(f"{path}:{n}: {exc}") from exc
        return
    if path.suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError(
                "pyarrow is required to read parquet shards "
                "(pip install pyarrow)") from exc
        with pq.ParquetFile(path) as f:
            for batch in f.iter_batches(batch_size=64):
                yield from batch.to_pylist()
        return
    raise ValueError(f"{path}: expected a directory, .jsonl or .parquet")


def _hf_rows() -> Iterable[Mapping[str, Any]]:
    try:
        import datasets
    except ImportError as exc:
        raise RuntimeError(
            "the 'datasets' package is required for --source hf "
            "(pip install 'datasets>=3.0'), or pass --source <path>") from exc
    return datasets.load_dataset(DATASET_ID, split=HF_SPLIT)


def load_public_tasks(source: str | Path) -> list[v5.TaskV5]:
    """Load pinned-checked OptBench-v5 tasks from ``hf`` or a local export."""
    rows = _hf_rows() if str(source) == "hf" else _iter_source_rows(Path(source))
    return load_tasks_from_rows(rows)


# ---------------------------------------------------------------------------
# Endpoint + candidate extraction
# ---------------------------------------------------------------------------

def chat_with_usage(
    endpoint: str, model: str, messages: list[dict[str, str]],
    max_tokens: int = 8192,
) -> tuple[str, ta.TokenSample, float]:
    """OpenAI chat returning (text, TokenSample, gen_s)."""
    body = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
    }).encode()
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=1800) as r:
        payload = json.loads(r.read())
    gen_s = time.monotonic() - t0
    text, reasoning = ta.completion_text(payload)
    prompt_text = "\n".join(str(m.get("content") or "") for m in messages)
    sample = ta.extract_usage_tokens(
        payload, text=text, prompt_text=prompt_text, reasoning_text=reasoning)
    return text, sample, gen_s


def extract_candidate_source(body: str) -> str:
    """Pull the candidate's forward() source out of a model reply."""
    m = re.findall(r"```(?:python)?\s*(.*?)```", body, re.S)
    src = (m[-1] if m else
           body[body.index("def forward"):] if "def forward" in body else body)
    src = re.sub(r"<\|[^|]*\|>", "", src)
    keep = [ln for ln in src.splitlines()
            if not ln.lstrip().startswith(("import ", "from "))]
    while keep:
        try:
            tree = ast.parse("\n".join(keep))
            break
        except SyntaxError:
            keep.pop()
    if not keep:
        return ""
    ends = [n.end_lineno for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                              ast.ClassDef, ast.Assign, ast.AnnAssign))]
    if ends:
        keep = keep[: max(ends)]
    return "\n".join(keep)


def feedback_msg_v5(verdict: Mapping[str, Any], *,
                    environ: Mapping[str, str] | None = None) -> str:
    """Retry-turn feedback: the verdict and a capped, expected-value-free
    reason (Workbook #237). Full detail stays on the receipt row;
    SELFFORGE_VERIFIER_DEBUG=1 restores it for human debugging."""
    reason = v5.agent_visible_reason(verdict, environ=environ)
    return ("The submitted kernel did not pass verification. "
            f"verdict={verdict.get('verdict')} reason={reason}\n"
            "Submit a corrected implementation defining forward(...) only.")


# ---------------------------------------------------------------------------
# Per-task eval with #15615 accounting (tokens + gen_s + wall_s)
# ---------------------------------------------------------------------------

def run_task_eval(
    task: v5.TaskV5,
    chat_fn,
    verify_fn,
    *,
    turns: int = 1,
    max_tokens: int = 8192,
) -> dict[str, Any]:
    """One OptBench-v5 task: prompt -> candidate -> verify, retrying on fail.

    ``chat_fn(messages, max_tokens)`` returns ``(text, TokenSample, gen_s)``;
    ``verify_fn(source, task)`` returns a ``verify_v5_pair`` verdict dict.
    The returned row satisfies ``optbench_v5_hf.validate_result_row`` and is
    directly harvestable by ``negative_kernel_traces`` under
    ``joshuaswarren/OptBench-v5``.
    """
    t0 = time.monotonic()
    messages = [{"role": "user", "content": v5.task_prompt_v5(task)}]
    verdict: dict[str, Any] = {"verdict": "fail", "reason": "no_turn"}
    p_toks = c_toks = r_toks = tot_toks = 0
    gen_s_total = 0.0
    any_est = False
    turns_used = 0
    for turn in range(max(1, turns)):
        turns_used = turn + 1
        body, sample, gen_s = chat_fn(messages, max_tokens)
        p_toks += sample.prompt_tokens
        c_toks += sample.completion_tokens
        r_toks += sample.reasoning_tokens
        tot_toks += sample.total_tokens
        gen_s_total += gen_s
        any_est = any_est or sample.estimated
        src = extract_candidate_source(body)
        verdict = dict(verify_fn(src, task))
        speedup = verdict.get("speedup")
        if verdict.get("verdict") == "pass" and speedup is not None:
            # nan/inf slip the `< min_speedup` comparison (nan < x is False)
            # and a non-number raises TypeError here — a "pass" carrying an
            # unmeasurable speedup is a fail, not a solve.
            if (isinstance(speedup, bool)
                    or not isinstance(speedup, (int, float))
                    or not math.isfinite(speedup)):
                verdict["verdict"] = "fail"
                verdict["reason"] = f"non-finite speedup {speedup!r} on a pass verdict"
            elif speedup < task.min_speedup:
                verdict["verdict"] = "fail"
                verdict["reason"] = f"speedup {speedup:.3f}x < required {task.min_speedup}x"
        if verdict.get("verdict") == "pass":
            break
        if turn + 1 < turns:
            messages += [
                {"role": "assistant", "content": body},
                {"role": "user", "content": feedback_msg_v5(verdict)},
            ]
    wall_s = time.monotonic() - t0
    solved = verdict.get("verdict") == "pass"
    row: dict[str, Any] = {
        "dataset": DATASET_ID,
        "license": LICENSE_ID,
        "task_id": task.task_id,
        "tier": task.tier,
        "family": task.family,
        "variant": task.variant,
        "regime": task.regime,
        "verdict": verdict.get("verdict"),
        "solved": solved,
        "reason": verdict.get("reason"),
        "speedup": verdict.get("speedup"),
        "max_abs_err": verdict.get("max_abs_err"),
        "cand_median_s": verdict.get("cand_median_s"),
        "ref_median_s": verdict.get("ref_median_s"),
        "min_speedup": task.min_speedup,
        "gen_s": round(gen_s_total, 3),
        "wall_s": round(wall_s, 3),
        "turns": turns_used,
        "prompt_tokens": p_toks,
        "completion_tokens": c_toks,
        "reasoning_tokens": r_toks,
        "total_tokens": tot_toks,
        "tokens_estimated": any_est,
    }
    issues = hf_export.validate_result_row(row)
    if issues:
        raise RuntimeError(
            f"internal error: emitted result row violates the #15615 "
            f"accounting contract for {task.task_id}: {'; '.join(issues)}")
    return row


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="OptBench-v5 Gen-8 endpoint eval (#15595, #15615)")
    ap.add_argument("--source", default="hf",
                    help="'hf' (joshuaswarren/OptBench-v5), a "
                    "public_benchmark.jsonl/.parquet, or an export directory")
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True,
                    help="JSONL receipt rows; <out>.summary.json gets the run summary")
    ap.add_argument("--tasks", type=int, default=0,
                    help="cap the number of tasks (0 = all 180)")
    ap.add_argument("--tier", choices=v5.TIERS)
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--turns", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--timing-iters", type=int, default=16,
                    help="ABBA timing iterations per task (0 = parity only)")
    ap.add_argument("--verify-timeout", type=v5.parse_verify_timeout, default=v5.DEFAULT_VERIFY_TIMEOUT_S,
                    help="max seconds for each verification subprocess (default: %(default)s)")
    ap.add_argument("--workers", type=int, default=1,
                    help="task-eval workers; >1 overlaps endpoint chats and "
                    "verify subprocesses across tasks")
    ap.add_argument("--verify-workers", type=int, default=0,
                    help="cap concurrent verifier subprocesses (0 = "
                    "--workers when parallel)")
    ap.add_argument("--cache-dir", type=Path, default=None,
                    help="compiled-kernel verdict cache dir: repeat "
                    "candidates replay recorded verdicts")
    args = ap.parse_args(argv)

    summary_path = args.out.with_suffix(".summary.json")
    paths = {"--out": args.out, "summary": summary_path}
    source = Path(args.source)
    if source.is_file():
        paths["--source"] = source
    try:
        require_distinct_paths(paths)
    except ValueError as exc:
        ap.error(str(exc))

    tasks = load_public_tasks(args.source)
    if args.tier:
        tasks = [t for t in tasks if t.tier == args.tier]
    if args.families:
        keep = set(args.families)
        tasks = [t for t in tasks if t.family in keep]
    if args.tasks:
        tasks = tasks[: args.tasks]
    if not tasks:
        ap.error("no OptBench-v5 tasks selected")

    def chat_fn(messages, max_tokens):
        return chat_with_usage(args.endpoint, args.model, messages, max_tokens)

    # Parallel eval (#17938): --workers threads overlap endpoint chats and
    # verifier subprocesses across tasks; --verify-workers caps concurrent
    # verifier processes (each verify already exec's in its own subprocess
    # via verify_v5_pair, #330); --cache-dir replays identical verifies.
    verify_sem = None
    if args.workers > 1 or args.verify_workers > 0:
        verify_sem = threading.BoundedSemaphore(
            args.verify_workers or args.workers)

    def verify_fn(src, task):
        if verify_sem is None:
            return v5.verify_v5_pair(
                src, task, device=args.device,
                timing_iters=args.timing_iters, timeout_s=args.verify_timeout,
                min_speedup=task.min_speedup if args.timing_iters else 0.0)
        with verify_sem:
            return v5.verify_v5_pair(
                src, task, device=args.device,
                timing_iters=args.timing_iters, timeout_s=args.verify_timeout,
                min_speedup=task.min_speedup if args.timing_iters else 0.0)

    cache = pool.VerdictCache(args.cache_dir) if args.cache_dir else None
    if cache is not None:
        verify_fn = cache.wrap(
            verify_fn, device=args.device, timing_iters=args.timing_iters,
            extra={"timeout_s": args.verify_timeout})

    t_run = time.monotonic()
    rows: list[dict[str, Any]] = []
    solved = 0
    with atomic_texts(args.out, summary_path) as (out, summary_out):
        def emit(i, row):
            nonlocal solved
            out.write(json.dumps(row) + "\n")
            out.flush()
            solved += int(row["solved"])
            print(f"[{i + 1}/{len(tasks)}] {tasks[i].task_id} "
                  f"{row['verdict']} solved={solved} "
                  f"tok={row['total_tokens']} wall_s={row['wall_s']}",
                  flush=True)

        def work(task):
            return run_task_eval(task, chat_fn, verify_fn,
                                 turns=args.turns,
                                 max_tokens=args.max_tokens)

        rows = pool.run_eval_ordered(
            tasks, work, workers=max(1, args.workers), on_row=emit)

        summary = v5.summarize_v5_run(rows)
        summary.update({
            "eval_schema": SCHEMA,
            "dataset": DATASET_ID,
            "license": LICENSE_ID,
            "endpoint": args.endpoint,
            "model": args.model,
            "device": args.device,
            "turns": args.turns,
            "timing_iters": args.timing_iters,
            "verify_timeout_s": args.verify_timeout,
            "workers": args.workers,
            "verify_workers": args.verify_workers or (
                args.workers if args.workers > 1 else 0),
            "run_wall_s": round(time.monotonic() - t_run, 3),
        })
        if cache is not None:
            summary["cache_dir"] = str(cache.dir)
            summary["cache_hits"] = cache.hits
            summary["cache_misses"] = cache.misses
        summary_out.write(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
