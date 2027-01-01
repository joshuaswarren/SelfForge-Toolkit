#!/usr/bin/env python3
"""Goal G44: 31-pair contrastive DPO dataset harvester & validator for OptBench pass@1 lift.

Harvests exactly 31 contrastive preference pairs from public OptBench rollouts
(OptBench-Apple's 31 families, OptBench-v5 public, and OptBench-v4 public) into:

  * a 31-line JSONL file directly consumable by ``scripts/preference_train.py``,
    ``scripts/prepare_corpus.py``, and ``scripts/dataset_rlvr_hygiene_gate.py``;
  * an optional JSON or YAML dataset bundle matching
    ``specs/contrastive_dpo_31.schema.json``.

Two contrastive pair sources directly target pass@1 lift:

  * ``retry_self_repair`` — within a multi-turn rollout, contrasts an earlier
    failing turn (preferring turn 1) against a later passing turn using ONLY
    the initial turn-1 prompt (never leaking retry feedback).
  * ``cross_run_contrast`` — across runs/attempts on the same public task,
    contrasts a passing rollout against a failing rollout using ONLY the
    initial turn-1 prompt.

Fail-closed guarantees:
  * Refuses (exit 44) any held-out or private-split task (``v5-hld-*``,
    ``v5-cfm-*``, ``apl-hld-*``, ``apl-knw-*``, ``canary-*``, or non-public
    ``split``).
  * Refuses (exit 44) when fewer than 31 distinct contrastive pairs can be
    harvested, writing no partial output.
  * Refuses (exit 2) malformed JSONL / UTF-8 / aliased paths with file:line
    context.

Usage::

    python3 scripts/harvest_contrastive_dpo_31.py harvest \\
        --rollouts run_a.jsonl run_b.jsonl --names 35b 12b \\
        --out data/g44_dpo_31.jsonl --dataset-out data/g44_dpo_31.json

    python3 scripts/harvest_contrastive_dpo_31.py validate --in data/g44_dpo_31.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_artifacts import atomic_texts, require_distinct_paths  # noqa: E402
import gen8_dataset_hygiene as hygiene  # noqa: E402
import optbench_apple as oa  # noqa: E402
import optbench_apple_diagnostics as diag  # noqa: E402
import optbench_apple_eval as apple_ev  # noqa: E402
import optbench_v5 as v5  # noqa: E402

PAIR_SCHEMA = "selfforge/contrastive-dpo-pair/v1"
DATASET_SCHEMA = "selfforge/contrastive-dpo-31-dataset/v1"
GOAL_ID = "G44"
OBJECTIVE = "pass@1_lift"
TARGET_PAIR_COUNT = 31
REFUSE = 44

BENCHMARKS = ("optbench_apple", "optbench_v5", "optbench_v4")
CONTRAST_SOURCES = ("retry_self_repair", "cross_run_contrast")
REJECTED_VERDICTS = frozenset({"fail", "error", "timeout", "crash", "compile_error", "incorrect"})
PUBLIC_SPLITS = frozenset({"", "public", "public_benchmark"})

_PREFIX_TO_BENCHMARK = (
    ("oa-pub-", "optbench_apple"),
    ("v5-pub-", "optbench_v5"),
    ("opt-", "optbench_v4"),
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_TIMESTAMP_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$")
_PUBLIC_TASK_ID_RE = re.compile(r"^(oa-pub-[0-9]{3}|v5-pub-[0-9]{3}|opt-[0-9]{3})$")
_PAIR_ID_RE = re.compile(r"^[A-Za-z0-9._:/-]{3,160}$")
_FAMILY_RE = re.compile(r"^[a-z][a-z0-9_]{1,80}$")
_FAILURE_SIG_RE = re.compile(
    r"^(compile_error|verify_crash(:[A-Za-z_][A-Za-z0-9_]*)?|"
    r"runtime_error(:[A-Za-z_][A-Za-z0-9_]*)?|non_tensor|non_finite|"
    r"numeric_mismatch|shape_mismatch|dtype_mismatch|below_speedup_floor|other)$"
)
_RETRY_FEEDBACK_RE = re.compile(
    r"(?:^|\n)\s*(?:\[?retry feedback\]?\s*:|(?:verifier|compiler|test) feedback\s*:|"
    r"the submitted kernel did not pass verification\b|"
    r"submit a corrected implementation defining forward\(\.\.\.\) only\b)",
    re.I,
)

_PAIR_KEYS = frozenset({
    "schema", "pair_id", "pair_index", "task_id", "benchmark", "family",
    "contrast_source", "messages", "chosen", "rejected", "meta",
})
_PAIR_META_REQUIRED = frozenset({
    "chosen_run", "chosen_turn", "chosen_verdict", "chosen_speedup", "chosen_sha256",
    "rejected_run", "rejected_turn", "rejected_verdict", "rejected_reason",
    "failure_signature", "rejected_sha256", "pass_at_1_gap",
})
_PAIR_META_ALLOWED = _PAIR_META_REQUIRED | frozenset({"tier", "variant", "regime", "dataset", "license"})
_SOURCE_KEYS = frozenset({"name", "path", "sha256", "rows_read", "rows_usable", "rows_skipped_no_trace"})
_COVERAGE_KEYS = frozenset({
    "unique_tasks", "unique_families", "pass_at_1_gap_pairs",
    "by_contrast_source", "by_benchmark", "by_failure_signature",
})
_DATASET_KEYS = frozenset({
    "schema", "goal", "objective", "target_pair_count", "pair_count",
    "created_at", "benchmarks", "sources", "coverage", "pairs", "dataset_sha256",
})


class InputError(ValueError):
    """Malformed input file or CLI argument (exit 2)."""


class RefusalError(ValueError):
    """Dataset gate refusal: contamination, underfilled pairs, or schema violation (exit 44)."""


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_positive_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value > 0
    )


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _norm_ws(text: str) -> str:
    return " ".join(text.split())


def _strict_json_loads(text: str) -> Any:
    """Parse JSON while rejecting NaN/Infinity constants and duplicate object keys."""
    def _no_dupes(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON key {k!r}")
            out[k] = v
        return out

    def _no_nonfinite(tok: str) -> Any:
        raise ValueError(f"non-finite JSON constant {tok!r}")

    return json.loads(text, object_pairs_hook=_no_dupes, parse_constant=_no_nonfinite)


def _valid_utc_timestamp(value: Any) -> bool:
    if not isinstance(value, str) or not _TIMESTAMP_RE.match(value):
        return False
    try:
        datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return False
    return True


def canonical_pairs_sha256(pairs: Sequence[Mapping[str, Any]]) -> str:
    payload = json.dumps(
        list(pairs), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return _sha256_text(payload)


@lru_cache(maxsize=1)
def _heldout_benches() -> dict[str, dict[str, Any]]:
    return hygiene.heldout_benches()


def benchmark_for_task_id(task_id: str) -> str | None:
    if not isinstance(task_id, str) or not _PUBLIC_TASK_ID_RE.match(task_id):
        return None
    for prefix, bench in _PREFIX_TO_BENCHMARK:
        if task_id.startswith(prefix):
            return bench
    return None


@lru_cache(maxsize=1)
def _canonical_apple_tasks() -> dict[str, oa.TaskApple]:
    return {t.task_id: t for t in oa.load_tasks_apple()}


@lru_cache(maxsize=1)
def _canonical_v5_tasks() -> dict[str, v5.TaskV5]:
    return {t.task_id: t for t in v5.load_tasks_v5()}


def _canonical_task_info(task_id: str) -> tuple[str | None, list[dict[str, str]] | None, dict[str, Any]]:
    """Return (family, initial_messages, optional_meta) for canonical OptBench tasks."""
    apple_task = _canonical_apple_tasks().get(task_id)
    if apple_task is not None:
        return (
            apple_task.family,
            [{"role": "user", "content": oa.task_prompt_apple(apple_task)}],
            {
                "tier": apple_task.tier,
                "variant": apple_task.variant,
                "regime": apple_task.regime,
                "dataset": "joshuaswarren/OptBench-Apple",
                "license": "Apache-2.0",
            },
        )
    v5_task = _canonical_v5_tasks().get(task_id)
    if v5_task is not None:
        return (
            v5_task.family,
            [{"role": "user", "content": v5.task_prompt_v5(v5_task)}],
            {
                "tier": v5_task.tier,
                "variant": v5_task.variant,
                "regime": v5_task.regime,
                "dataset": "joshuaswarren/OptBench-v5",
                "license": "Apache-2.0",
            },
        )
    return None, None, {}


def _extract_code(text: str) -> str:
    body = str(text or "")
    src = apple_ev.extract_candidate_source(body)
    return src.strip() if src.strip() else body.strip()


def _first_prompt_messages(raw_messages: Any) -> list[dict[str, str]] | None:
    """Keep ONLY initial [user] or [system, user] turns before any assistant reply."""
    if not isinstance(raw_messages, list):
        return None
    kept: list[dict[str, str]] = []
    for msg in raw_messages:
        if not isinstance(msg, Mapping):
            return None
        role = msg.get("role")
        if role == "assistant":
            break
        if role not in ("system", "user"):
            return None
        content = msg.get("content")
        if not isinstance(content, str) or not content.strip():
            return None
        kept.append({"role": role, "content": content})
    if len(kept) == 1 and kept[0]["role"] == "user":
        return kept
    if len(kept) == 2 and kept[0]["role"] == "system" and kept[1]["role"] == "user":
        return kept
    return None


def _prompt_has_retry_feedback(messages: Sequence[Mapping[str, Any]]) -> bool:
    return any(_RETRY_FEEDBACK_RE.search(str(m.get("content") or "")) for m in messages)


def _normalize_verdict(row: Mapping[str, Any], solved: bool | None, *, where: str = "row") -> tuple[bool | None, str]:
    raw = row.get("verdict") if row.get("verdict") is not None else row.get("outcome")
    label = str(raw).strip().lower() if isinstance(raw, str) and raw.strip() else ""
    parsed: bool | None = None
    norm_label = label or "fail"
    if label in ("pass", "passed", "success", "ok"):
        parsed, norm_label = True, "pass"
    elif label in REJECTED_VERDICTS:
        parsed, norm_label = False, label
    elif label == "failed":
        parsed, norm_label = False, "fail"

    if parsed is not None and solved is not None and parsed != solved:
        raise RefusalError(f"{where}: conflicting verdict {raw!r} and solved/passed flag {solved!r}")
    if parsed is not None:
        return parsed, norm_label
    if solved is True:
        return True, "pass"
    if solved is False:
        return False, "fail"
    return None, norm_label


def _row_solved_flag(row: Mapping[str, Any], *, where: str = "row") -> bool | None:
    flags: list[bool] = []
    for key in ("solved", "passed"):
        val = row.get(key)
        if val is not None:
            if type(val) is not bool:
                raise RefusalError(f"{where}: {key!r} must be a boolean")
            flags.append(val)
    if len(set(flags)) > 1:
        raise RefusalError(f"{where}: conflicting 'solved' and 'passed' flags")
    return flags[0] if flags else None


def _check_public_row(row: Mapping[str, Any], where: str) -> tuple[str, str]:
    """Ensure the rollout row is strictly from a public OptBench split with zero held-out leaks."""
    split = row.get("split")
    if split is not None:
        if not isinstance(split, str) or split.strip().lower() not in PUBLIC_SPLITS:
            raise RefusalError(f"{where}: non-public split {split!r} is forbidden in DPO harvest")
    trace = row.get("trace")
    top_tid = row.get("task_id")
    trace_tid = trace.get("task_id") if isinstance(trace, Mapping) else None
    tids: list[str] = []
    for label, candidate in (("task_id", top_tid), ("trace.task_id", trace_tid)):
        if candidate is not None:
            if not isinstance(candidate, str) or not candidate.strip():
                raise InputError(f"{where}: invalid {label!r}")
            tids.append(candidate.strip())
    if not tids:
        raise InputError(f"{where}: missing 'task_id'")
    if len(set(tids)) > 1:
        raise RefusalError(f"{where}: conflicting task_id {top_tid!r} vs trace.task_id {trace_tid!r}")
    task_id = tids[0]
    benchmark = benchmark_for_task_id(task_id)
    if benchmark is None:
        raise RefusalError(f"{where}: task_id {task_id!r} is not a public OptBench task id")
    hits = hygiene.contamination_hits(row, _heldout_benches())
    if hits:
        benches = ", ".join(sorted({h["bench"] for h in hits}))
        raise RefusalError(f"{where}: held-out contamination detected ({benches})")
    return task_id, benchmark


def load_rollout_file(path: Path, run_name: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load one rollout JSONL file fail-closed with file:line context."""
    if not path.is_file():
        raise InputError(f"{path}: rollout file does not exist")
    sha = _sha256_file(path)
    usable: list[dict[str, Any]] = []
    rows_read = 0
    rows_skipped = 0
    with path.open("rb") as fh:
        for lineno, raw in enumerate(fh, 1):
            try:
                line = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise InputError(f"{path}:{lineno}: invalid UTF-8: {exc.reason}") from exc
            if not line.strip():
                continue
            rows_read += 1
            try:
                row = _strict_json_loads(line)
            except (ValueError, RecursionError) as exc:
                raise InputError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise InputError(f"{path}:{lineno}: rollout row must be a JSON object")
            where = f"{path}:{lineno}"
            task_id, benchmark = _check_public_row(row, where)
            has_trace = isinstance(row.get("trace"), dict)
            has_flat_code = any(
                isinstance(row.get(k), str) and row[k].strip()
                for k in ("source", "response", "candidate_source", "code")
            )
            if not has_trace and not has_flat_code:
                rows_skipped += 1
                continue
            entry = dict(row)
            entry["_run"] = run_name
            entry["_task_id"] = task_id
            entry["_benchmark"] = benchmark
            entry["_where"] = where
            usable.append(entry)
    source_meta = {
        "name": run_name,
        "path": str(path),
        "sha256": sha,
        "rows_read": rows_read,
        "rows_usable": len(usable),
        "rows_skipped_no_trace": rows_skipped,
    }
    return usable, source_meta


def _resolve_prompt_and_meta(row: Mapping[str, Any]) -> tuple[str | None, list[dict[str, str]] | None, dict[str, Any]]:
    task_id = row["_task_id"]
    canon_family, canon_msgs, canon_meta = _canonical_task_info(task_id)
    family = str(row.get("family") or canon_family or "").strip()

    trace = row.get("trace")
    prompt_msgs: list[dict[str, str]] | None = None
    if isinstance(trace, Mapping) and trace.get("prompt_messages"):
        prompt_msgs = _first_prompt_messages(trace.get("prompt_messages"))
    elif row.get("messages"):
        prompt_msgs = _first_prompt_messages(row.get("messages"))
    elif isinstance(row.get("prompt"), str) and row["prompt"].strip():
        prompt_msgs = [{"role": "user", "content": row["prompt"]}]
    elif canon_msgs is not None:
        prompt_msgs = canon_msgs

    meta = dict(canon_meta)
    for key in ("tier", "regime", "dataset", "license"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            meta[key] = val.strip()
    if _is_int(row.get("variant")) and row["variant"] >= 0:
        meta["variant"] = row["variant"]
    return (family if _FAMILY_RE.match(family) else None), prompt_msgs, meta


def _clean_speedup(raw: Any) -> float | None:
    return float(raw) if _is_positive_number(raw) else None


def _clean_reason(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    return text[:2000] if text else None


def _build_candidate(
    *,
    task_id: str,
    benchmark: str,
    family: str,
    contrast_source: str,
    messages: list[dict[str, str]],
    chosen_text: str,
    rejected_text: str,
    chosen_run: str,
    chosen_turn: int,
    chosen_speedup: float | None,
    rejected_run: str,
    rejected_turn: int,
    rejected_verdict: str,
    rejected_reason: str | None,
    extra_meta: Mapping[str, Any],
) -> dict[str, Any] | None:
    if not chosen_text.strip() or not rejected_text.strip():
        return None
    if _norm_ws(chosen_text) == _norm_ws(rejected_text):
        return None
    if _prompt_has_retry_feedback(messages):
        return None
    if _RETRY_FEEDBACK_RE.search(chosen_text) or _RETRY_FEEDBACK_RE.search(rejected_text):
        return None

    chosen_sha = _sha256_text(chosen_text)
    rejected_sha = _sha256_text(rejected_text)
    sig = diag.failure_signature(rejected_reason)
    if not _FAILURE_SIG_RE.match(sig):
        sig = "other"
    if rejected_verdict not in REJECTED_VERDICTS:
        rejected_verdict = "fail"

    pair_id = (
        f"{task_id}:{contrast_source}:{chosen_run}:t{chosen_turn}:{chosen_sha[:8]}"
        f"_vs_{rejected_run}:t{rejected_turn}:{rejected_sha[:8]}"
    )
    if len(pair_id) > 160 or not _PAIR_ID_RE.match(pair_id):
        pair_id = f"{task_id}:{contrast_source}:{chosen_sha[:8]}:{rejected_sha[:8]}"

    meta: dict[str, Any] = {
        "chosen_run": chosen_run,
        "chosen_turn": chosen_turn,
        "chosen_verdict": "pass",
        "chosen_speedup": chosen_speedup,
        "chosen_sha256": chosen_sha,
        "rejected_run": rejected_run,
        "rejected_turn": rejected_turn,
        "rejected_verdict": rejected_verdict,
        "rejected_reason": rejected_reason,
        "failure_signature": sig,
        "rejected_sha256": rejected_sha,
        "pass_at_1_gap": rejected_turn == 1,
    }
    for key in ("tier", "variant", "regime", "dataset", "license"):
        if key in extra_meta and extra_meta[key] is not None:
            meta[key] = extra_meta[key]

    return {
        "schema": PAIR_SCHEMA,
        "pair_id": pair_id,
        "pair_index": 0,  # Assigned once the 31 pairs are selected.
        "task_id": task_id,
        "benchmark": benchmark,
        "family": family,
        "contrast_source": contrast_source,
        "messages": messages,
        "chosen": [{"role": "assistant", "content": chosen_text}],
        "rejected": [{"role": "assistant", "content": rejected_text}],
        "meta": meta,
    }


def _extract_attempts(row: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract (passes, fails) attempt dicts from one trace or flat rollout row."""
    passes: list[dict[str, Any]] = []
    fails: list[dict[str, Any]] = []
    run = row["_run"]
    where = row.get("_where", "row")
    row_speedup = _clean_speedup(row.get("speedup"))
    trace = row.get("trace")
    if isinstance(trace, Mapping) and isinstance(trace.get("turns_detail"), list):
        for idx, turn in enumerate(trace["turns_detail"], 1):
            if not isinstance(turn, Mapping):
                continue
            turn_no = turn.get("turn") if _is_int(turn.get("turn")) and turn["turn"] >= 1 else idx
            code = _extract_code(str(turn.get("response") or ""))
            if not code:
                continue
            turn_where = f"{where}.turns_detail[{idx - 1}]"
            is_pass, verdict = _normalize_verdict(
                turn, _row_solved_flag(turn, where=turn_where), where=turn_where
            )
            if is_pass is True:
                turn_speedup = _clean_speedup(turn.get("speedup"))
                passes.append({
                    "run": run, "turn": turn_no, "code": code,
                    "verdict": "pass",
                    "speedup": turn_speedup if turn_speedup is not None else row_speedup,
                    "reason": None,
                })
            elif is_pass is False:
                fails.append({
                    "run": run, "turn": turn_no, "code": code,
                    "verdict": verdict, "speedup": None, "reason": _clean_reason(turn.get("reason")),
                })
        return passes, fails

    code_raw = next(
        (row[k] for k in ("source", "response", "candidate_source", "code")
         if isinstance(row.get(k), str) and row[k].strip()),
        "",
    )
    code = _extract_code(code_raw)
    if not code:
        return passes, fails
    is_pass, verdict = _normalize_verdict(row, _row_solved_flag(row, where=where), where=where)
    turn_no = row.get("turn") if _is_int(row.get("turn")) and row["turn"] >= 1 else 1
    if is_pass is True:
        passes.append({
            "run": run, "turn": turn_no, "code": code,
            "verdict": "pass", "speedup": row_speedup, "reason": None,
        })
    elif is_pass is False:
        fails.append({
            "run": run, "turn": turn_no, "code": code,
            "verdict": verdict, "speedup": None, "reason": _clean_reason(row.get("reason")),
        })
    return passes, fails


def _candidate_sort_key(pair: Mapping[str, Any]) -> tuple[Any, ...]:
    meta = pair["meta"]
    return (
        0 if meta["pass_at_1_gap"] else 1,
        0 if pair["contrast_source"] == "retry_self_repair" else 1,
        -(meta["chosen_speedup"] if meta["chosen_speedup"] is not None else 0.0),
        meta["chosen_turn"],
        pair["task_id"],
        pair["pair_id"],
    )


def harvest_candidates(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Extract and deduplicate all valid contrastive preference candidates."""
    by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_task[row["_task_id"]].append(row)

    deduped: dict[tuple[str, str, str], dict[str, Any]] = {}

    def _keep(cand: dict[str, Any] | None) -> None:
        if cand is None:
            return
        key = (cand["task_id"], cand["meta"]["chosen_sha256"], cand["meta"]["rejected_sha256"])
        prev = deduped.get(key)
        if prev is None or _candidate_sort_key(cand) < _candidate_sort_key(prev):
            deduped[key] = cand

    for task_id in sorted(by_task):
        task_rows = by_task[task_id]
        benchmark = task_rows[0]["_benchmark"]
        all_passes: list[tuple[dict[str, Any], str, list[dict[str, str]], dict[str, Any]]] = []
        all_fails: list[tuple[dict[str, Any], str, list[dict[str, str]], dict[str, Any]]] = []

        for row in task_rows:
            family, prompt_msgs, extra_meta = _resolve_prompt_and_meta(row)
            if not family or not prompt_msgs:
                continue
            passes, fails = _extract_attempts(row)
            # 1. Within-run self-repair pairs (turn_fail < turn_pass in same rollout).
            if passes and fails:
                for p in passes:
                    earlier_fails = [f for f in fails if f["turn"] < p["turn"]]
                    for f in earlier_fails:
                        _keep(_build_candidate(
                            task_id=task_id, benchmark=benchmark, family=family,
                            contrast_source="retry_self_repair", messages=prompt_msgs,
                            chosen_text=p["code"], rejected_text=f["code"],
                            chosen_run=p["run"], chosen_turn=p["turn"], chosen_speedup=p["speedup"],
                            rejected_run=f["run"], rejected_turn=f["turn"],
                            rejected_verdict=f["verdict"], rejected_reason=f["reason"],
                            extra_meta=extra_meta,
                        ))
            for p in passes:
                all_passes.append((p, family, prompt_msgs, extra_meta))
            for f in fails:
                all_fails.append((f, family, prompt_msgs, extra_meta))

        # 2. Same-run flat-row self-repair + cross-run contrast pairs on the same task.
        if all_passes and all_fails:
            all_passes.sort(key=lambda x: (
                -(x[0]["speedup"] if x[0]["speedup"] is not None else 0.0),
                x[0]["turn"],
                x[0]["run"],
            ))
            best_p, family, prompt_msgs, extra_meta = all_passes[0]
            for f, _, _, _ in all_fails:
                same_run_repair = f["run"] == best_p["run"] and f["turn"] < best_p["turn"]
                source_kind = "retry_self_repair" if same_run_repair else "cross_run_contrast"
                _keep(_build_candidate(
                    task_id=task_id, benchmark=benchmark, family=family,
                    contrast_source=source_kind, messages=prompt_msgs,
                    chosen_text=best_p["code"], rejected_text=f["code"],
                    chosen_run=best_p["run"], chosen_turn=best_p["turn"],
                    chosen_speedup=best_p["speedup"],
                    rejected_run=f["run"], rejected_turn=f["turn"],
                    rejected_verdict=f["verdict"], rejected_reason=f["reason"],
                    extra_meta=extra_meta,
                ))

    return sorted(deduped.values(), key=_candidate_sort_key)


def select_31_pairs(candidates: Sequence[dict[str, Any]], target: int = TARGET_PAIR_COUNT) -> list[dict[str, Any]]:
    """Family-stratified round-robin selection of exactly ``target`` pairs.

    Maximizes family breadth first (e.g. 1 pair from each of the 31
    OptBench-Apple families when present), then distinct task coverage,
    and only takes multiple pairs per task after distinct tasks are exhausted.
    """
    if len(candidates) < target:
        raise RefusalError(
            f"harvested only {len(candidates)} contrastive pairs; need exactly {target}"
        )
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for cand in sorted(candidates, key=_candidate_sort_key):
        by_family[cand["family"]].append(cand)

    families = sorted(by_family)
    selected: list[dict[str, Any]] = []
    used_pair_ids: set[str] = set()
    used_tasks: set[str] = set()

    # Pass A: distinct tasks across families round-robin.
    while len(selected) < target:
        progressed = False
        for fam in families:
            if len(selected) >= target:
                break
            pool = by_family[fam]
            pick_idx = next(
                (i for i, c in enumerate(pool)
                 if c["pair_id"] not in used_pair_ids and c["task_id"] not in used_tasks),
                None,
            )
            if pick_idx is not None:
                cand = pool.pop(pick_idx)
                selected.append(cand)
                used_pair_ids.add(cand["pair_id"])
                used_tasks.add(cand["task_id"])
                progressed = True
        if not progressed:
            break

    # Pass B: remaining candidates round-robin if fewer than 31 distinct tasks exist.
    while len(selected) < target:
        progressed = False
        for fam in families:
            if len(selected) >= target:
                break
            pool = by_family[fam]
            pick_idx = next((i for i, c in enumerate(pool) if c["pair_id"] not in used_pair_ids), None)
            if pick_idx is not None:
                cand = pool.pop(pick_idx)
                selected.append(cand)
                used_pair_ids.add(cand["pair_id"])
                progressed = True
        if not progressed:
            break

    if len(selected) != target:
        raise RefusalError(f"selected {len(selected)} unique pairs; need exactly {target}")

    numbered: list[dict[str, Any]] = []
    for idx, pair in enumerate(selected):
        copy_pair = dict(pair)
        copy_pair["pair_index"] = idx
        numbered.append(copy_pair)
    return numbered


def compute_coverage(pairs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_source = {"retry_self_repair": 0, "cross_run_contrast": 0}
    by_bench: Counter[str] = Counter()
    by_sig: Counter[str] = Counter()
    for p in pairs:
        by_source[p["contrast_source"]] += 1
        by_bench[p["benchmark"]] += 1
        by_sig[p["meta"]["failure_signature"]] += 1
    return {
        "unique_tasks": len({p["task_id"] for p in pairs}),
        "unique_families": len({p["family"] for p in pairs}),
        "pass_at_1_gap_pairs": sum(1 for p in pairs if p["meta"]["pass_at_1_gap"]),
        "by_contrast_source": by_source,
        "by_benchmark": dict(sorted(by_bench.items())),
        "by_failure_signature": dict(sorted(by_sig.items())),
    }


def build_dataset(
    pairs: Sequence[dict[str, Any]],
    sources: Sequence[dict[str, Any]],
    *,
    created_at: str | None = None,
) -> dict[str, Any]:
    ts = created_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    dataset = {
        "schema": DATASET_SCHEMA,
        "goal": GOAL_ID,
        "objective": OBJECTIVE,
        "target_pair_count": TARGET_PAIR_COUNT,
        "pair_count": len(pairs),
        "created_at": ts,
        "benchmarks": sorted({p["benchmark"] for p in pairs}),
        "sources": list(sources),
        "coverage": compute_coverage(pairs),
        "pairs": list(pairs),
        "dataset_sha256": canonical_pairs_sha256(pairs),
    }
    validate_dataset(dataset)
    return dataset


# ---------------------------------------------------------------------------
# Strict stdlib validator mirroring specs/contrastive_dpo_31.schema.json
# ---------------------------------------------------------------------------

def _require_keys(obj: Mapping[str, Any], required: frozenset[str], allowed: frozenset[str], ctx: str) -> None:
    if not isinstance(obj, Mapping):
        raise RefusalError(f"{ctx}: expected an object")
    keys = set(obj.keys())
    missing = sorted(required - keys)
    extra = sorted(keys - allowed)
    if missing:
        raise RefusalError(f"{ctx}: missing required keys {missing}")
    if extra:
        raise RefusalError(f"{ctx}: unexpected keys {extra}")


def _validate_message(msg: Any, expected_role: str, ctx: str) -> str:
    _require_keys(msg, frozenset({"role", "content"}), frozenset({"role", "content"}), ctx)
    if msg["role"] != expected_role:
        raise RefusalError(f"{ctx}: expected role {expected_role!r}, got {msg['role']!r}")
    content = msg["content"]
    if not isinstance(content, str) or not content.strip():
        raise RefusalError(f"{ctx}: content must be a non-empty string")
    return content


def validate_pair(pair: Mapping[str, Any], *, ctx: str = "pair") -> None:
    _require_keys(pair, _PAIR_KEYS, _PAIR_KEYS, ctx)
    if pair["schema"] != PAIR_SCHEMA:
        raise RefusalError(f"{ctx}: schema must be {PAIR_SCHEMA!r}")
    if not isinstance(pair["pair_id"], str) or not _PAIR_ID_RE.match(pair["pair_id"]):
        raise RefusalError(f"{ctx}: invalid pair_id {pair['pair_id']!r}")
    if not _is_int(pair["pair_index"]) or not (0 <= pair["pair_index"] < TARGET_PAIR_COUNT):
        raise RefusalError(f"{ctx}: pair_index must be an integer in 0..{TARGET_PAIR_COUNT - 1}")
    task_id = pair["task_id"]
    expected_bench = benchmark_for_task_id(task_id) if isinstance(task_id, str) else None
    if expected_bench is None:
        raise RefusalError(f"{ctx}: invalid or non-public task_id {task_id!r}")
    if pair["benchmark"] != expected_bench:
        raise RefusalError(f"{ctx}: benchmark {pair['benchmark']!r} disagrees with task_id {task_id!r}")
    if not isinstance(pair["family"], str) or not _FAMILY_RE.match(pair["family"]):
        raise RefusalError(f"{ctx}: invalid family {pair['family']!r}")
    if pair["contrast_source"] not in CONTRAST_SOURCES:
        raise RefusalError(f"{ctx}: invalid contrast_source {pair['contrast_source']!r}")

    messages = pair["messages"]
    if not isinstance(messages, list) or len(messages) not in (1, 2):
        raise RefusalError(f"{ctx}: messages must be [user] or [system, user]")
    if len(messages) == 1:
        _validate_message(messages[0], "user", f"{ctx}.messages[0]")
    else:
        _validate_message(messages[0], "system", f"{ctx}.messages[0]")
        _validate_message(messages[1], "user", f"{ctx}.messages[1]")
    if _prompt_has_retry_feedback(messages):
        raise RefusalError(f"{ctx}: messages must not contain retry feedback")

    if not isinstance(pair["chosen"], list) or len(pair["chosen"]) != 1:
        raise RefusalError(f"{ctx}: chosen must contain exactly 1 assistant message")
    if not isinstance(pair["rejected"], list) or len(pair["rejected"]) != 1:
        raise RefusalError(f"{ctx}: rejected must contain exactly 1 assistant message")
    chosen_text = _validate_message(pair["chosen"][0], "assistant", f"{ctx}.chosen[0]")
    rejected_text = _validate_message(pair["rejected"][0], "assistant", f"{ctx}.rejected[0]")
    if _RETRY_FEEDBACK_RE.search(chosen_text) or _RETRY_FEEDBACK_RE.search(rejected_text):
        raise RefusalError(f"{ctx}: completions must not contain retry feedback")
    if _norm_ws(chosen_text) == _norm_ws(rejected_text):
        raise RefusalError(f"{ctx}: chosen and rejected completions must differ")

    meta = pair["meta"]
    _require_keys(meta, _PAIR_META_REQUIRED, _PAIR_META_ALLOWED, f"{ctx}.meta")
    for k in ("chosen_run", "rejected_run"):
        if not isinstance(meta[k], str) or not meta[k].strip() or not (1 <= len(meta[k]) <= 120):
            raise RefusalError(f"{ctx}.meta.{k}: must be a non-empty string")
    for k in ("chosen_turn", "rejected_turn"):
        if not _is_int(meta[k]) or meta[k] < 1:
            raise RefusalError(f"{ctx}.meta.{k}: must be an integer >= 1")
    if meta["chosen_verdict"] != "pass":
        raise RefusalError(f"{ctx}.meta.chosen_verdict: must be 'pass'")
    if meta["chosen_speedup"] is not None and not _is_positive_number(meta["chosen_speedup"]):
        raise RefusalError(f"{ctx}.meta.chosen_speedup: must be a positive finite number or null")
    if meta["rejected_verdict"] not in REJECTED_VERDICTS:
        raise RefusalError(f"{ctx}.meta.rejected_verdict: invalid verdict {meta['rejected_verdict']!r}")
    if meta["rejected_reason"] is not None and (
        not isinstance(meta["rejected_reason"], str) or len(meta["rejected_reason"]) > 2000
    ):
        raise RefusalError(f"{ctx}.meta.rejected_reason: must be string <= 2000 chars or null")
    if not isinstance(meta["failure_signature"], str) or not _FAILURE_SIG_RE.match(meta["failure_signature"]):
        raise RefusalError(f"{ctx}.meta.failure_signature: invalid signature {meta['failure_signature']!r}")
    if not isinstance(meta["chosen_sha256"], str) or meta["chosen_sha256"] != _sha256_text(chosen_text):
        raise RefusalError(f"{ctx}.meta.chosen_sha256: digest mismatch")
    if not isinstance(meta["rejected_sha256"], str) or meta["rejected_sha256"] != _sha256_text(rejected_text):
        raise RefusalError(f"{ctx}.meta.rejected_sha256: digest mismatch")
    if type(meta["pass_at_1_gap"]) is not bool or meta["pass_at_1_gap"] != (meta["rejected_turn"] == 1):
        raise RefusalError(f"{ctx}.meta.pass_at_1_gap: must equal (rejected_turn == 1)")
    if pair["contrast_source"] == "retry_self_repair":
        if meta["chosen_run"] != meta["rejected_run"] or meta["chosen_turn"] <= meta["rejected_turn"]:
            raise RefusalError(f"{ctx}: retry_self_repair requires same run and chosen_turn > rejected_turn")
    for key, max_len in (("tier", 80), ("regime", 80), ("dataset", 160), ("license", 80)):
        if key in meta and meta[key] is not None:
            if not isinstance(meta[key], str) or not meta[key].strip() or not (1 <= len(meta[key]) <= max_len):
                raise RefusalError(f"{ctx}.meta.{key}: invalid optional string")
    if "variant" in meta and meta["variant"] is not None:
        if not _is_int(meta["variant"]) or meta["variant"] < 0:
            raise RefusalError(f"{ctx}.meta.variant: must be a non-negative integer or null")
    hits = hygiene.contamination_hits(pair, _heldout_benches())
    if hits:
        benches = ", ".join(sorted({h["bench"] for h in hits}))
        raise RefusalError(f"{ctx}: held-out contamination detected ({benches})")


def validate_dataset(doc: Mapping[str, Any]) -> None:
    _require_keys(doc, _DATASET_KEYS, _DATASET_KEYS, "dataset")
    if doc["schema"] != DATASET_SCHEMA:
        raise RefusalError(f"dataset: schema must be {DATASET_SCHEMA!r}")
    if doc["goal"] != GOAL_ID:
        raise RefusalError(f"dataset: goal must be {GOAL_ID!r}")
    if doc["objective"] != OBJECTIVE:
        raise RefusalError(f"dataset: objective must be {OBJECTIVE!r}")
    if not _is_int(doc["target_pair_count"]) or doc["target_pair_count"] != TARGET_PAIR_COUNT:
        raise RefusalError(f"dataset: target_pair_count must be {TARGET_PAIR_COUNT}")
    if not _is_int(doc["pair_count"]) or doc["pair_count"] != TARGET_PAIR_COUNT:
        raise RefusalError(f"dataset: pair_count must be {TARGET_PAIR_COUNT}")
    if not _valid_utc_timestamp(doc["created_at"]):
        raise RefusalError(f"dataset: created_at must be a valid UTC ISO-8601 timestamp, got {doc['created_at']!r}")

    sources = doc["sources"]
    if not isinstance(sources, list) or not sources:
        raise RefusalError("dataset: sources must be a non-empty list")
    for i, src in enumerate(sources):
        _require_keys(src, _SOURCE_KEYS, _SOURCE_KEYS, f"dataset.sources[{i}]")
        if not isinstance(src["name"], str) or not src["name"].strip() or not (1 <= len(src["name"]) <= 120):
            raise RefusalError(f"dataset.sources[{i}].name: invalid")
        if not isinstance(src["path"], str) or not src["path"].strip() or not (1 <= len(src["path"]) <= 400):
            raise RefusalError(f"dataset.sources[{i}].path: invalid")
        if not isinstance(src["sha256"], str) or not _SHA256_RE.match(src["sha256"]):
            raise RefusalError(f"dataset.sources[{i}].sha256: invalid")
        for k in ("rows_read", "rows_usable", "rows_skipped_no_trace"):
            if not _is_int(src[k]) or src[k] < 0:
                raise RefusalError(f"dataset.sources[{i}].{k}: must be integer >= 0")
        if src["rows_usable"] + src["rows_skipped_no_trace"] != src["rows_read"]:
            raise RefusalError(
                f"dataset.sources[{i}]: rows_usable + rows_skipped_no_trace must equal rows_read"
            )

    pairs = doc["pairs"]
    if not isinstance(pairs, list) or len(pairs) != TARGET_PAIR_COUNT:
        raise RefusalError(f"dataset: pairs must contain exactly {TARGET_PAIR_COUNT} items")
    seen_ids: set[str] = set()
    for idx, pair in enumerate(pairs):
        validate_pair(pair, ctx=f"dataset.pairs[{idx}]")
        if pair["pair_index"] != idx:
            raise RefusalError(f"dataset.pairs[{idx}]: expected pair_index {idx}, got {pair['pair_index']}")
        if pair["pair_id"] in seen_ids:
            raise RefusalError(f"dataset.pairs[{idx}]: duplicate pair_id {pair['pair_id']!r}")
        seen_ids.add(pair["pair_id"])

    expected_benchmarks = sorted({p["benchmark"] for p in pairs})
    if doc["benchmarks"] != expected_benchmarks:
        raise RefusalError(f"dataset: benchmarks {doc['benchmarks']!r} != {expected_benchmarks!r}")

    cov = doc["coverage"]
    _require_keys(cov, _COVERAGE_KEYS, _COVERAGE_KEYS, "dataset.coverage")
    expected_cov = compute_coverage(pairs)
    if cov != expected_cov:
        raise RefusalError("dataset.coverage does not match pairs")

    expected_sha = canonical_pairs_sha256(pairs)
    if not isinstance(doc["dataset_sha256"], str) or doc["dataset_sha256"] != expected_sha:
        raise RefusalError("dataset.dataset_sha256 mismatch")


def validate_jsonl_pairs(rows: Sequence[Mapping[str, Any]]) -> None:
    if len(rows) != TARGET_PAIR_COUNT:
        raise RefusalError(f"expected exactly {TARGET_PAIR_COUNT} JSONL pairs, got {len(rows)}")
    seen_ids: set[str] = set()
    for idx, row in enumerate(rows):
        validate_pair(row, ctx=f"row[{idx}]")
        if row["pair_index"] != idx:
            raise RefusalError(f"row[{idx}]: expected pair_index {idx}, got {row['pair_index']}")
        if row["pair_id"] in seen_ids:
            raise RefusalError(f"row[{idx}]: duplicate pair_id {row['pair_id']!r}")
        seen_ids.add(row["pair_id"])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _dump_dataset(dataset: Mapping[str, Any], path: Path) -> str:
    if path.suffix.lower() in (".yaml", ".yml"):
        import yaml

        return yaml.safe_dump(dict(dataset), sort_keys=False, allow_unicode=True)
    return json.dumps(dataset, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _cmd_harvest(args: argparse.Namespace) -> int:
    if args.names and len(args.names) != len(args.rollouts):
        raise InputError("--names must match --rollouts count")
    names = args.names or [p.stem for p in args.rollouts]
    if len(set(names)) != len(names):
        raise InputError("run names must be unique; pass --names")

    path_map: dict[str, Path] = {f"--rollouts[{i}]": p for i, p in enumerate(args.rollouts)}
    path_map["--out"] = args.out
    if args.dataset_out is not None:
        path_map["--dataset-out"] = args.dataset_out
    try:
        require_distinct_paths(path_map)
    except ValueError as exc:
        raise InputError(str(exc)) from exc

    all_rows: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    for path, name in zip(args.rollouts, names, strict=True):
        rows, meta = load_rollout_file(path, name)
        all_rows.extend(rows)
        sources.append(meta)

    candidates = harvest_candidates(all_rows)
    selected = select_31_pairs(candidates, target=TARGET_PAIR_COUNT)
    dataset = build_dataset(selected, sources, created_at=args.created_at)

    targets = [args.out]
    if args.dataset_out is not None:
        targets.append(args.dataset_out)
    with atomic_texts(*targets) as streams:
        jsonl_stream = streams[0]
        for pair in selected:
            jsonl_stream.write(json.dumps(pair, ensure_ascii=False, allow_nan=False) + "\n")
        if args.dataset_out is not None:
            streams[1].write(_dump_dataset(dataset, args.dataset_out))

    summary = {
        "schema": DATASET_SCHEMA,
        "pair_count": dataset["pair_count"],
        "candidates_found": len(candidates),
        "coverage": dataset["coverage"],
        "dataset_sha256": dataset["dataset_sha256"],
        "out": str(args.out),
        "dataset_out": str(args.dataset_out) if args.dataset_out else None,
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    path: Path = args.inp
    if not path.is_file():
        raise InputError(f"{path}: file does not exist")
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows: list[dict[str, Any]] = []
        with path.open("rb") as fh:
            for lineno, raw in enumerate(fh, 1):
                try:
                    line = raw.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise InputError(f"{path}:{lineno}: invalid UTF-8: {exc.reason}") from exc
                if not line.strip():
                    continue
                try:
                    obj = _strict_json_loads(line)
                except (ValueError, RecursionError) as exc:
                    raise InputError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
                if not isinstance(obj, dict):
                    raise RefusalError(f"{path}:{lineno}: expected a JSON object")
                rows.append(obj)
        validate_jsonl_pairs(rows)
        print(json.dumps({"valid": True, "format": "jsonl", "pair_count": len(rows)}))
        return 0

    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise InputError(f"{path}: invalid UTF-8: {exc.reason}") from exc
    if suffix in (".yaml", ".yml"):
        import yaml

        try:
            doc = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise InputError(f"{path}: invalid YAML: {exc}") from exc
    else:
        try:
            doc = _strict_json_loads(text)
        except (ValueError, RecursionError) as exc:
            raise InputError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(doc, Mapping):
        raise RefusalError(f"{path}: top-level document must be an object")
    if doc.get("schema") == PAIR_SCHEMA:
        validate_pair(doc)
        print(json.dumps({"valid": True, "format": "pair"}))
    else:
        validate_dataset(doc)
        print(json.dumps({"valid": True, "format": "dataset", "pair_count": doc["pair_count"]}))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Goal G44: 31-pair contrastive DPO dataset harvester & validator for OptBench pass@1 lift."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_harvest = sub.add_parser("harvest", help="Harvest 31 contrastive DPO pairs from OptBench rollouts.")
    p_harvest.add_argument("--rollouts", type=Path, nargs="+", required=True,
                           help="Existing OptBench rollout JSONL files (--trace-out or flat rollouts)")
    p_harvest.add_argument("--names", nargs="*", default=None,
                           help="Run labels matching --rollouts order (default: file stems)")
    p_harvest.add_argument("--out", type=Path, required=True,
                           help="Output 31-line DPO pairs JSONL (consumable by preference_train.py)")
    p_harvest.add_argument("--dataset-out", type=Path, default=None,
                           help="Optional 31-pair dataset bundle (.json or .yaml/.yml)")
    p_harvest.add_argument("--created-at", default=None,
                           help="Optional UTC ISO-8601 timestamp (YYYY-MM-DDTHH:MM:SSZ) for deterministic bundles")

    p_val = sub.add_parser("validate", help="Validate a 31-pair dataset (.json/.yaml) or .jsonl file.")
    p_val.add_argument("--in", dest="inp", type=Path, required=True,
                       help="Dataset bundle (.json/.yaml/.yml) or 31-pair JSONL file")

    args = ap.parse_args(argv)
    try:
        return _cmd_harvest(args) if args.cmd == "harvest" else _cmd_validate(args)
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except RefusalError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return REFUSE


if __name__ == "__main__":
    sys.exit(main())
