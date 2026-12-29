#!/usr/bin/env python3
"""OptBench-Apple Apple-Silicon endpoint eval + trace-harvest wiring (#15595, #15615).

Drives an OpenAI-compatible endpoint through the 93-task OptBench-Apple
public benchmark and records the Apple-Silicon accounting contract on every row:
``solved``/``verdict``, per-turn token spend, generation time, and
``wall_s`` wall-clock solve time. Run summaries carry the pinned
``total_tokens_to_solve`` block (plus per-tier pass breakdown) via
``optbench_apple.summarize_v5_run``.

Task loading is transport-agnostic:

* ``--source hf`` streams ``joshuaswarren/OptBench-Apple`` from the
  Hugging Face hub via ``datasets`` (lazy import),
* ``--source <path>`` reads a local ``public_benchmark.jsonl``, a
  ``.parquet`` shard, or an export directory containing either.

Every loaded task is validated against the export schema
(``optbench_apple_hf.validate_task_row``) and cross-checked field-for-field
against the in-repo pinned manifest — a drifted or tampered hub row
fails the load, never silently evaluates.

Every emitted receipt row is stamped with ``dataset`` /
``license`` so ``negative_kernel_traces.load_traces`` can harvest failed
attempts as ``negative-kernel-trace/1`` records for Apple-Silicon ERL.

Usage:
    python3 scripts/optbench_apple_eval.py --source hf \
        --endpoint http://127.0.0.1:8220/v1 --model gen8-candidate \
        --out receipts/optbench_apple.jsonl
    python3 scripts/optbench_apple_eval.py --source exports/optbench-v5 \
        --endpoint ... --tasks 12 --turns 3
    python3 scripts/negative_kernel_traces.py receipts/optbench_apple.jsonl \
        --source joshuaswarren/OptBench-Apple --license Apache-2.0
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from itertools import combinations
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_artifacts import atomic_texts, require_distinct_paths  # noqa: E402
import optbench_apple as v5  # noqa: E402
import optbench_apple_diagnostics as diag  # noqa: E402
import optbench_apple_hf as hf_export  # noqa: E402
import token_accounting as ta  # noqa: E402

SCHEMA = "optbench-apple-eval/1"
DATASET_ID = "joshuaswarren/OptBench-Apple"
LICENSE_ID = "Apache-2.0"
HF_SPLIT = "public_benchmark"
PARQUET_GLOB = "data/*.parquet"


# ---------------------------------------------------------------------------
# Task loading (HF dataset or local export) with pinned-manifest cross-check
# ---------------------------------------------------------------------------

def task_from_public_row(row: Mapping[str, Any]) -> v5.TaskApple:
    """Rebuild a ``TaskV5`` from one public_benchmark row (JSONL or parquet)."""
    shapes = json.loads(row.get("shapes_json") or "null")
    if not isinstance(shapes, list):
        raise ValueError(f"{row.get('task_id')!r}: shapes_json is not a JSON list")
    input_meta = row.get("input_meta") or {}
    if isinstance(input_meta, str):
        input_meta = json.loads(input_meta)  # parquet stores it as a JSON string
    if not isinstance(input_meta, dict):
        raise ValueError(f"{row.get('task_id')!r}: input_meta is not an object")
    return v5.TaskApple(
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
    """Canonical dict shape matching ``TaskV5.to_public_row()`` output."""
    out = dict(row)
    meta = out.get("input_meta")
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)     # parquet stores it as a JSON string
        except ValueError:
            pass                        # validate_task_row reports the non-object
    elif isinstance(meta, Mapping):
        meta = dict(meta)
    elif meta is None:
        meta = {}
    # any other value (a number, a list, unparsable JSON) passes through
    # untouched so validate_task_row reports the non-object instead of
    # crashing here
    out["input_meta"] = meta
    return out


def load_tasks_from_rows(rows: Iterable[Mapping[str, Any]]) -> list[v5.TaskApple]:
    """Validate hub/export rows and cross-check them against the pinned table.

    Every row must pass the export schema check, and its normalized fields
    must equal the canonical task's ``to_public_row()`` — the in-repo,
    SHA-256-pinned manifest is ground truth, so a drifted or tampered
    hub copy fails here instead of silently evaluating the wrong task.
    """
    canonical = {t.task_id: t for t in v5.load_tasks_apple()}
    tasks: list[v5.TaskApple] = []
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
                f"{v5.OPTBENCH_APPLE_VERSION} public manifest")
        want = ref.to_public_row()
        drift = [k for k in want if got.get(k) != want[k]]
        if drift:
            raise ValueError(
                f"row {idx}: {task.task_id} fields differ from the pinned "
                f"manifest: {sorted(drift)}")
        tasks.append(task)
    if not tasks:
        raise ValueError("no OptBench-Apple task rows")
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
        # Decode one physical line at a time so a bad byte cannot be reported
        # against an unrelated line read into the text stream's buffer.
        with path.open("rb") as f:
            for n, raw in enumerate(f, 1):
                try:
                    line = raw.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise ValueError(f"{path}:{n}: invalid UTF-8: {exc.reason}") from exc
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except (ValueError, RecursionError) as exc:
                    raise ValueError(f"{path}:{n}: not valid JSON: {exc}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{n}: expected a JSON object")
                yield row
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


def load_public_tasks(source: str | Path) -> list[v5.TaskApple]:
    """Load pinned-checked OptBench-Apple tasks from ``hf`` or a local export."""
    rows = _hf_rows() if str(source) == "hf" else _iter_source_rows(Path(source))
    return load_tasks_from_rows(rows)


# ---------------------------------------------------------------------------
# Endpoint + candidate extraction
# ---------------------------------------------------------------------------

class ChatReplyError(ValueError):
    """The provider did not return a usable completion envelope."""


class ProviderAbort(RuntimeError):
    """The provider stopped returning usable replies; the run cannot continue."""


# First try plus two retries for transient endpoint transport failures
# (timeouts, refused connections, HTTP 429/5xx); a deterministic failure
# (malformed reply, HTTP 4xx) aborts on the first attempt instead.
PROVIDER_ATTEMPTS = 3


def _retryable_transport_error(exc: Exception) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code == 429 or exc.code >= 500
    # URLError, and raw socket/OSError failures that urlopen does not wrap
    # (connection reset mid-reply, RemoteDisconnected during the body read).
    return isinstance(exc, (urllib.error.URLError, OSError))


def chat_with_usage(
    endpoint: str, model: str, messages: list[dict[str, str]],
    max_tokens: int = 8192,
    api_key: str = "",
) -> tuple[str, ta.TokenSample, float]:
    """OpenAI chat returning (text, TokenSample, gen_s)."""
    body = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
    }).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/chat/completions",
        data=body,
        headers=headers,
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=1800) as r:
        try:
            payload = json.loads(r.read())
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise ChatReplyError("chat reply is not valid JSON") from None
    gen_s = time.monotonic() - t0
    try:
        text, reasoning = ta.completion_text(payload)
    except ValueError as exc:
        raise ChatReplyError(str(exc)) from None
    prompt_text = "\n".join(str(m.get("content") or "") for m in messages)
    sample = ta.extract_usage_tokens(
        payload, text=text, prompt_text=prompt_text, reasoning_text=reasoning)
    return text, sample, gen_s


def _trim_to_definitions(src: str) -> str:
    """Strip chat artifacts, imports and trailing prose from a source slice;
    "" when nothing parseable is left."""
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


def extract_candidate_source(body: str) -> str:
    """Pull the candidate's forward() source out of a model reply."""
    m = re.findall(r"```(?:python)?\s*(.*?)```", body, re.S)
    if m:
        return _trim_to_definitions(m[-1])
    if "def forward" not in body:
        return _trim_to_definitions(body)
    # Unfenced reply: the prompt restates the signature, so prose can
    # mention `def forward` well before the code. Slice from every
    # occurrence and keep the first that parses instead of dying on the
    # first mention (which turned such replies into an empty submission).
    idx = body.find("def forward")
    while idx != -1:
        src = _trim_to_definitions(body[idx:])
        if src:
            return src
        idx = body.find("def forward", idx + 1)
    return ""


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
    task: v5.TaskApple,
    chat_fn,
    verify_fn,
    *,
    turns: int = 1,
    max_tokens: int = 8192,
    completion_cap: int = 0,
    include_trace: bool = False,
) -> dict[str, Any]:
    """One OptBench-Apple task: prompt -> candidate -> verify, retrying on fail.

    ``chat_fn(messages, max_tokens)`` returns ``(text, TokenSample, gen_s)``;
    ``verify_fn(source, task)`` returns a ``verify_v5_pair`` verdict dict.
    ``completion_cap`` (>0) clamps each single-turn request below
    ``max_tokens`` — the OptBench-Apple audit found every solve finishes in
    <=251 completion tokens while runaway failures burn the full 8192, so
    the default cap cuts failure-loop spend at zero lost solves.
    ``include_trace`` attaches a ``trace`` object (prompt messages plus each
    turn's raw response and verdict) for ``optbench_trace_harvest.py``.
    The returned row satisfies ``optbench_apple_hf.validate_result_row`` and is
    directly harvestable by ``negative_kernel_traces`` under
    ``joshuaswarren/OptBench-Apple``.
    """
    if completion_cap > 0:
        max_tokens = min(max_tokens, completion_cap)
    t0 = time.monotonic()
    messages = [{"role": "user", "content": v5.task_prompt_apple(task)}]
    verdict: dict[str, Any] = {"verdict": "fail", "reason": "no_turn"}
    p_toks = c_toks = r_toks = tot_toks = 0
    gen_s_total = 0.0
    any_est = False
    turns_used = 0
    trace_turns: list[dict[str, Any]] = []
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
        try:
            verdict = dict(verify_fn(src, task))
        except Exception as exc:  # noqa: BLE001
            # A candidate kernel can fault the device backend (e.g. corrupt
            # MPS tensor state) — that is a failed task, not a dead run.
            verdict = {"verdict": "fail",
                       "reason": f"verify error: {type(exc).__name__}: {exc}"}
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
        if include_trace:
            trace_turns.append({
                "turn": turn + 1,
                "response": body,
                "verdict": verdict.get("verdict"),
                "reason": verdict.get("reason"),
            })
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
    if include_trace:
        # Attached after contract validation so receipt rows stay clean;
        # --trace-out consumers want the raw turns, not the accounting row.
        row["trace"] = {
            "task_id": task.task_id,
            "prompt_messages": list(messages),
            "turns_detail": trace_turns,
            "verdict": verdict.get("verdict"),
            "reason": verdict.get("reason"),
            "solved": solved,
        }
    return row


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="OptBench-Apple Apple-Silicon endpoint eval (#15595, #15615)")
    ap.add_argument("--source", default="hf",
                    help="'hf' (joshuaswarren/OptBench-Apple), a "
                    "public_benchmark.jsonl/.parquet, or an export directory")
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True,
                    help="JSONL receipt rows; .summary.json replaces the suffix for the run summary")
    ap.add_argument("--tasks", type=int, default=0,
                    help="cap the number of tasks (0 = all 93)")
    ap.add_argument("--tier", choices=v5.TIERS)
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--turns", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="per-request completion budget; when given it "
                    "wins over --completion-cap (thinking models that "
                    "need longer completions should pass this or "
                    "--completion-cap 0)")
    ap.add_argument("--completion-cap", type=int, default=1024,
                    help="completion-token cap applied per request only "
                    "when --max-tokens is not given (0 disables -> 8192 "
                    "ceiling). The audit found every solve finishes <=251 "
                    "tokens while failures loop at 8192")
    ap.add_argument("--trace-out", type=Path, default=None,
                    help="also write per-task trace rows (prompt messages, "
                    "raw responses, per-turn verdicts) for "
                    "optbench_trace_harvest.py")
    ap.add_argument("--audit", type=Path, default=None,
                    help="checkpoint_contamination_audit.py report.json; "
                    "adds the solve rate over clean tasks only")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--timing-iters", type=int, default=16,
                    help="ABBA timing iterations per task (0 = parity only)")
    ap.add_argument("--api-key", default=os.environ.get("OPTBENCH_API_KEY", ""),
                    help="Bearer token for authenticated endpoints "
                    "(or set OPTBENCH_API_KEY)")
    args = ap.parse_args(argv)
    # Refuse counts that would silently change the requested task set or turn budget.
    if args.tasks < 0:
        ap.error("--tasks must be nonnegative")
    if args.turns < 1:
        ap.error("--turns must be at least 1")
    if args.completion_cap < 0:
        ap.error("--completion-cap must be nonnegative")

    summary_path = args.out.with_suffix(".summary.json")
    destinations = [args.out, summary_path]
    if args.trace_out:
        destinations.append(args.trace_out)
    for a, b in combinations(destinations, 2):
        same = a.resolve() == b.resolve()
        if not same:
            try:
                same = a.samefile(b)
            except FileNotFoundError:
                pass
        if same:
            ap.error(f"receipt, summary, and trace outputs must be distinct: {a} and {b}")

    summary_path = args.out.with_suffix(".summary.json")
    paths = {"--out": args.out, "summary": summary_path}
    if args.trace_out:
        paths["--trace-out"] = args.trace_out
    if args.audit:
        paths["--audit"] = args.audit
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
        ap.error("no Apple tasks selected")
    audit = None
    if args.audit:
        try:  # fail before any tokens are spent
            audit = diag.load_audit(args.audit)
            diag.audit_exclusions([t.task_id for t in tasks], audit)
        except (OSError, ValueError) as e:
            ap.error(str(e))

    def chat_fn(messages, max_tokens):
        """Retry transient transport failures; an unusable reply aborts the run.

        A malformed provider reply is not a failed solve and must not be
        scored, so it raises ProviderAbort: the caller stops the run and
        publishes the rows completed so far instead of destroying the staged
        receipt inside the atomic publication context.
        """
        last_exc: Exception | None = None
        for attempt in range(PROVIDER_ATTEMPTS):
            if attempt:
                time.sleep(attempt)
            try:
                return chat_with_usage(args.endpoint, args.model, messages,
                                       max_tokens, api_key=args.api_key)
            except (ChatReplyError, urllib.error.URLError, TimeoutError, OSError) as exc:
                if isinstance(exc, ChatReplyError) or not _retryable_transport_error(exc):
                    raise ProviderAbort(str(exc)) from exc
                last_exc = exc
                print(f"[eval] retrying the provider after a transport error: {exc}",
                      flush=True)
        raise ProviderAbort(
            f"provider unreachable after {PROVIDER_ATTEMPTS} attempts: {last_exc}"
        ) from last_exc

    def verify_fn(src, task):
        return v5.verify_apple_pair(
            src, task, device=args.device,
            timing_iters=args.timing_iters,
            min_speedup=task.min_speedup if args.timing_iters else 0.0)

    # An explicit --max-tokens wins over the cap; otherwise the cap
    # clamps the 8192 ceiling (cap=0 leaves it uncapped).
    cap = 0 if args.max_tokens is not None else args.completion_cap
    base = args.max_tokens if args.max_tokens is not None else 8192
    budget = min(base, cap) if cap > 0 else base
    print(f"[eval] per-request completion budget: {budget} tokens "
          f"(max_tokens={args.max_tokens}, "
          f"completion_cap={args.completion_cap})", flush=True)

    rows: list[dict[str, Any]] = []
    outputs = [args.out, args.trace_out, summary_path] if args.trace_out else [args.out, summary_path]
    abort_reason: str | None = None
    try:
        with atomic_texts(*outputs) as streams:
            out, summary_out = streams[0], streams[-1]
            trace_fh = streams[1] if args.trace_out else None
            for i, task in enumerate(tasks):
                try:
                    row = run_task_eval(
                        task, chat_fn, verify_fn,
                        turns=args.turns, max_tokens=base,
                        completion_cap=cap,
                        include_trace=bool(trace_fh))
                except ProviderAbort as exc:
                    abort_reason = (f"stopped after {len(rows)} completed "
                                    f"of {len(tasks)} tasks: {exc}")
                    break
                rows.append({k: v for k, v in row.items() if k != "trace"})
                out.write(json.dumps(rows[-1]) + "\n")
                if trace_fh:
                    trace_fh.write(json.dumps(row) + "\n")
                solved = sum(1 for r in rows if r["solved"])
                print(f"[{i + 1}/{len(tasks)}] {task.task_id} "
                      f"{row['verdict']} solved={solved} "
                      f"tok={row['total_tokens']} "
                      f"wall_s={row['wall_s']}", flush=True)

            if abort_reason and not rows:
                # Nothing completed: an empty receipt would clobber the
                # previous one, so discard the staged files by raising.
                raise ProviderAbort(f"provider failed before any task completed: {abort_reason}")
            summary = v5.summarize_apple_run(rows)
            summary.update({
                "eval_schema": SCHEMA,
                "dataset": DATASET_ID,
                "license": LICENSE_ID,
                "endpoint": args.endpoint,
                "model": args.model,
                "device": args.device,
                "turns": args.turns,
                "max_tokens": budget,
                "completion_cap": cap,
                "timing_iters": args.timing_iters,
                "diagnostics": diag.diagnose(rows, audit),
            })
            if abort_reason:
                summary["aborted"] = abort_reason
            summary_out.write(json.dumps(summary, indent=2) + "\n")
    except ProviderAbort as exc:
        print(f"[eval] ABORTED: {exc}", flush=True)
        return 1
    if abort_reason:
        print(f"[eval] ABORTED: {abort_reason}; published the completed rows",
              flush=True)
    print(json.dumps(summary, indent=2))
    return 1 if abort_reason else 0


if __name__ == "__main__":
    raise SystemExit(main())
