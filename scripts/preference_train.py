#!/usr/bin/env python3
"""Turnkey offline preference training — DPO and SimPO on the
{chosen, rejected} contrastive rows prepare_corpus.py understands, plus
DeepSeek-R1 reward shaping usable as RLVR rewards (Workbook #204).

Three pieces:

1. ``pairs_from_rows`` — extracts {prompt, chosen, rejected} triples from
   contrastive corpus rows ({"messages": [...], "chosen": [...],
   "rejected": [...]}) and flat {"prompt", "chosen", "rejected"} rows.
   Plain SFT rows carry no preference signal and are skipped.

2. ``dpo_loss`` (Rafailov et al., arXiv:2305.18290) and ``simpo_loss``
   (Meng et al., arXiv:2405.14734) — pure-torch offline objectives over
   summed sequence log-probs. DPO needs a frozen reference model; SimPO
   is reference-free and divides by completion length so a long chosen
   answer does not eat the whole margin.

3. DeepSeek-R1 (arXiv:2501.12948) rule rewards for RLVR:
   ``language_consistency_reward`` is the share of reasoning-block
   letters in the prompt's dominant script (R1 trained this to stop CoT
   language mixing); ``think_cap_reward`` decays once the think block
   passes a word cap; ``r1_format_reward`` checks the well-formed
   <think>…</think> + answer shape; ``shaped_reward`` combines them and
   imports cleanly without torch. ``--shape-weight`` folds the same
   chosen-minus-rejected margin into the offline objective.

Usage:
    python3 scripts/preference_train.py \
        --model /path/to/base --corpus /path/to/pairs.jsonl \
        --objective dpo --out /path/to/run

    # Goal G44 strict 31-pair contrastive DPO with pass@1 delta receipt:
    python3 scripts/preference_train.py \
        --model /path/to/base --dataset-31 /path/to/dpo31.jsonl \
        --objective dpo --lora 6 --target-modules q_proj,o_proj \
        --out /path/to/run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

CONTRASTIVE_DPO_31_COUNT = 31
PASS_AT_1_RECEIPT_SCHEMA = "selfforge/contrastive-dpo-pass-at-1-receipt/v1"
GATE_REFUSAL_EXIT = 44

_FORBIDDEN_TASK_PREFIXES = (
    "v5-hld-",
    "v5-cfm-",
    "apl-hld-",
    "apl-knw-",
    "oa-cfm-",
    "hm-",
    "canary-",
    "canary_",
)
_FORBIDDEN_SPLITS = frozenset({
    "heldout",
    "held_out",
    "held-out",
    "held_out_expansion",
    "apple_held_out",
    "holdout",
    "confirm",
    "private",
    "private_confirm_manifest",
    "canary",
    "coding_canary_50",
    "coding-canary-50",
    "rsi3-print-50",
})
_FORBIDDEN_SPLIT_SUBSTRINGS = (
    "heldout",
    "held_out",
    "held-out",
    "holdout",
    "canary",
    "confirm",
    "private",
)
_FORBIDDEN_BENCHMARKS = frozenset({
    "optbench-v5h",
    "optbench_v5h",
    "optbench-apple-heldout",
    "optbench_apple_heldout",
    "coding_canary_50",
    "coding-canary-50",
    "canary-50",
    "canary_50",
    "rsi3-print-50",
    "heldout-math",
    "heldout_math",
})
_FORBIDDEN_ID_RE = re.compile(
    r"\b(?:v5-hld|v5-cfm|apl-hld|apl-knw|oa-cfm|canary)[-_]?\d+\b",
    re.IGNORECASE,
)
_HEX_COMMIT_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_HEX_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_FAIL_VERDICTS = frozenset({
    "fail",
    "error",
    "timeout",
    "crash",
    "compile_error",
    "incorrect",
    "skipped",
})
_INCOMPLETE_STATUSES = frozenset({
    "incomplete",
    "partial",
    "pending",
    "running",
    "aborted",
    "interrupted",
})
_EVAL_CASE_IDENTITY_FIELDS = (
    "benchmark",
    "suite",
    "dataset",
    "split",
    "tier",
    "family",
    "variant",
    "regime",
    "case_id",
    "prompt",
    "prompt_sha256",
    "spec_sha256",
    "input_sha256",
)
_EVAL_BUNDLE_IDENTITY_FIELDS = ("benchmark", "suite", "dataset", "split")
_EVAL_BUNDLE_COUNT_FIELDS = ("total_tasks", "expected_tasks", "n_tasks", "tasks_evaluated")


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _assistant_text(msgs) -> str:
    return "".join(m.get("content", "") for m in msgs)


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant not allowed: {token}")


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _strict_json_loads(text: str) -> Any:
    return json.loads(
        text,
        parse_constant=_reject_non_finite_constant,
        object_pairs_hook=_no_duplicate_keys,
    )


def _assert_finite_tree(obj: Any, where: str = "root") -> None:
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError(f"non-finite float at {where}: {obj!r}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite_tree(v, f"{where}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_finite_tree(v, f"{where}[{i}]")


def _strict_yaml_loads(text: str) -> Any:
    import yaml

    class _StrictSafeLoader(yaml.SafeLoader):
        pass

    def _construct_mapping(loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False):
        mapping: dict[Any, Any] = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            try:
                is_dup = key in mapping
            except TypeError as exc:
                raise ValueError(f"unhashable YAML key: {key!r}") from exc
            if is_dup:
                raise ValueError(f"duplicate YAML key: {key!r}")
            mapping[key] = loader.construct_object(value_node, deep=deep)
        return mapping

    _StrictSafeLoader.add_constructor(
        yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping
    )
    try:
        return yaml.load(text, Loader=_StrictSafeLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML: {exc}") from exc


def _extract_raw_rows(path: Path, raw_bytes: bytes, expected_count: int) -> list[Any]:
    suffix = path.suffix.lower()
    text = raw_bytes.decode("utf-8")
    if suffix == ".jsonl":
        return [_strict_json_loads(line) for line in text.splitlines() if line.strip()]
    if suffix == ".json":
        obj = _strict_json_loads(text)
    elif suffix in (".yaml", ".yml"):
        obj = _strict_yaml_loads(text)
        _assert_finite_tree(obj, path.name)
    else:
        raise ValueError(f"unsupported dataset extension {suffix!r} (expected .jsonl/.json/.yaml/.yml)")

    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict) and isinstance(obj.get("pairs"), list):
        bundle_split = obj.get("split")
        if bundle_split is not None and (
            not isinstance(bundle_split, str)
            or not bundle_split.strip()
            or _is_forbidden_split(bundle_split)
        ):
            raise ValueError(f"dataset declares forbidden non-public split {bundle_split!r}")
        bundle_bench = obj.get("benchmark")
        if bundle_bench is not None:
            if not isinstance(bundle_bench, str) or not bundle_bench.strip():
                raise ValueError(f"dataset declares invalid benchmark {bundle_bench!r}")
            if bundle_bench.strip().lower() in _FORBIDDEN_BENCHMARKS:
                raise ValueError(f"dataset declares forbidden held-out benchmark {bundle_bench!r}")
        bundle_benches = obj.get("benchmarks")
        if bundle_benches is not None:
            if not isinstance(bundle_benches, list):
                raise ValueError(f"dataset declares invalid benchmarks {bundle_benches!r}")
            for b in bundle_benches:
                if not isinstance(b, str) or not b.strip():
                    raise ValueError(f"dataset declares invalid benchmark entry {b!r}")
                if b.strip().lower() in _FORBIDDEN_BENCHMARKS:
                    raise ValueError(f"dataset declares forbidden held-out benchmark {b!r}")
        for count_key in ("pair_count", "target_pair_count"):
            declared = obj.get(count_key)
            if declared is not None and (type(declared) is not int or declared != expected_count):
                raise ValueError(f"dataset declares {count_key}={declared!r}, expected {expected_count}")
        declared_sha = obj.get("dataset_sha256")
        if declared_sha is not None:
            try:
                canonical = json.dumps(
                    obj["pairs"],
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                    allow_nan=False,
                )
            except TypeError as exc:
                raise ValueError(f"non-JSON-serializable value in pairs: {exc}") from exc
            actual_sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            if declared_sha != actual_sha:
                raise ValueError(
                    f"dataset_sha256 mismatch (expected {declared_sha!r}, got {actual_sha})"
                )
        return obj["pairs"]
    raise ValueError(f"{path}: expected a JSONL stream, list of pairs, or bundle with 'pairs' list")


def _iter_str_values(obj: Any) -> Iterator[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_str_values(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _iter_str_values(v)


def _is_forbidden_split(split: str) -> bool:
    norm = split.strip().lower()
    if norm in _FORBIDDEN_SPLITS:
        return True
    return any(tok in norm for tok in _FORBIDDEN_SPLIT_SUBSTRINGS)


def _validate_contrastive_row(row: Any, idx: int, expected_count: int) -> dict[str, Any]:
    if not isinstance(row, dict):
        raise ValueError(f"row {idx}: expected JSON object")

    raw_meta = row.get("meta")
    if raw_meta is not None and not isinstance(raw_meta, dict):
        raise ValueError(f"row {idx}: meta must be a JSON object")
    meta = raw_meta or {}
    top_tid, meta_tid = row.get("task_id"), meta.get("task_id")
    if top_tid is not None and (not isinstance(top_tid, str) or not top_tid.strip()):
        raise ValueError(f"row {idx}: invalid task_id {top_tid!r}")
    if meta_tid is not None and (not isinstance(meta_tid, str) or not meta_tid.strip()):
        raise ValueError(f"row {idx}: invalid meta.task_id {meta_tid!r}")
    if top_tid is not None and meta_tid is not None and top_tid.strip() != meta_tid.strip():
        raise ValueError(
            f"row {idx}: conflicting task_id ({top_tid!r} vs meta.task_id {meta_tid!r})"
        )
    raw_task_id = top_tid if top_tid is not None else meta_tid
    task_id: str | None = None
    if raw_task_id is not None:
        task_id = raw_task_id.strip()
        if task_id.lower().startswith(_FORBIDDEN_TASK_PREFIXES):
            raise ValueError(f"row {idx}: forbidden held-out task_id {task_id!r}")

    top_split, meta_split = row.get("split"), meta.get("split")
    if top_split is not None and meta_split is not None and top_split != meta_split:
        raise ValueError(
            f"row {idx}: conflicting split ({top_split!r} vs meta.split {meta_split!r})"
        )
    split = top_split if top_split is not None else meta_split
    if split is not None:
        if not isinstance(split, str) or not split.strip() or _is_forbidden_split(split):
            raise ValueError(f"row {idx}: forbidden non-public split {split!r}")

    top_bench, meta_bench = row.get("benchmark"), meta.get("benchmark")
    if top_bench is not None and meta_bench is not None and top_bench != meta_bench:
        raise ValueError(
            f"row {idx}: conflicting benchmark ({top_bench!r} vs meta.benchmark {meta_bench!r})"
        )
    benchmark = top_bench if top_bench is not None else meta_bench
    if benchmark is not None:
        if not isinstance(benchmark, str) or not benchmark.strip():
            raise ValueError(f"row {idx}: invalid benchmark {benchmark!r}")
        if benchmark.strip().lower() in _FORBIDDEN_BENCHMARKS:
            raise ValueError(f"row {idx}: forbidden held-out benchmark {benchmark!r}")

    for text_val in _iter_str_values(row):
        m = _FORBIDDEN_ID_RE.search(text_val)
        if m is not None:
            raise ValueError(
                f"row {idx}: forbidden held-out/canary task reference {m.group(0)!r}"
            )

    if "messages" in row and "chosen" in row and "rejected" in row:
        msgs, chosen_raw, rejected_raw = row["messages"], row["chosen"], row["rejected"]
        if (not isinstance(msgs, list) or not msgs
                or not all(isinstance(m, dict) and isinstance(m.get("role"), str)
                           and isinstance(m.get("content"), str) and m["content"].strip()
                           for m in msgs)):
            raise ValueError(f"row {idx}: invalid messages list")
        if (not isinstance(chosen_raw, list) or not chosen_raw
                or not all(isinstance(m, dict) and isinstance(m.get("content"), str)
                           for m in chosen_raw)):
            raise ValueError(f"row {idx}: invalid chosen messages list")
        if (not isinstance(rejected_raw, list) or not rejected_raw
                or not all(isinstance(m, dict) and isinstance(m.get("content"), str)
                           for m in rejected_raw)):
            raise ValueError(f"row {idx}: invalid rejected messages list")
        prompt: Any = list(msgs)
        chosen_text = _assistant_text(chosen_raw)
        rejected_text = _assistant_text(rejected_raw)
        prompt_is_messages = True
    elif all(isinstance(row.get(k), str) for k in ("prompt", "chosen", "rejected")):
        if not row["prompt"].strip():
            raise ValueError(f"row {idx}: empty prompt")
        prompt = row["prompt"]
        chosen_text = row["chosen"]
        rejected_text = row["rejected"]
        prompt_is_messages = False
    else:
        raise ValueError(f"row {idx}: missing required contrastive pair fields")

    if not chosen_text.strip() or not rejected_text.strip():
        raise ValueError(f"row {idx}: chosen and rejected completions must be non-empty")
    if chosen_text.strip() == rejected_text.strip():
        raise ValueError(f"row {idx}: chosen and rejected completions must be distinct")

    for side, text in (("chosen", chosen_text), ("rejected", rejected_text)):
        expected_sha = meta.get(f"{side}_sha256")
        if expected_sha is not None:
            actual_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if expected_sha != actual_sha:
                raise ValueError(
                    f"row {idx}: {side}_sha256 mismatch (expected {expected_sha}, got {actual_sha})"
                )

    pair_index = row.get("pair_index")
    if pair_index is not None and (
        type(pair_index) is not int or not 0 <= pair_index < expected_count
    ):
        raise ValueError(f"row {idx}: pair_index {pair_index!r} out of range 0..{expected_count - 1}")

    raw_pair_id = row.get("pair_id")
    if raw_pair_id is not None and (not isinstance(raw_pair_id, str) or not raw_pair_id.strip()):
        raise ValueError(f"row {idx}: invalid pair_id {raw_pair_id!r}")
    pair_id = raw_pair_id.strip() if raw_pair_id is not None else f"pair-{idx:02d}"

    pass_at_1_gap = meta.get("pass_at_1_gap")
    if pass_at_1_gap is not None and not isinstance(pass_at_1_gap, bool):
        raise ValueError(f"row {idx}: meta.pass_at_1_gap must be bool")

    return {
        "prompt": prompt,
        "chosen": chosen_text,
        "rejected": rejected_text,
        "prompt_is_messages": prompt_is_messages,
        "pair_id": pair_id,
        "pair_index": pair_index if pair_index is not None else idx,
        "has_explicit_pair_id": raw_pair_id is not None,
        "has_explicit_pair_index": pair_index is not None,
        "task_id": task_id,
        "family": row.get("family"),
        "contrast_source": row.get("contrast_source"),
        "pass_at_1_gap": pass_at_1_gap,
    }


def load_contrastive_dpo_31(
    dataset_path: Path,
    expected_count: int = CONTRASTIVE_DPO_31_COUNT,
    *,
    canary_path: Path | None = None,
    holdout_task_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Fail-closed loader for the Goal G44 31-pair contrastive DPO dataset.

    Accepts a 31-row JSONL file or a JSON/YAML bundle containing ``pairs``
    (matching specs/contrastive_dpo_31.schema.json). Refuses wrong pair counts,
    skipped rows, duplicate pair IDs/indices, identical chosen/rejected text,
    tampered completion SHA-256 digests, non-finite numbers, and held-out
    OptBench or Canary contamination (both ID/split checks and n-gram/AST
    hygiene checks via ``gen8_dataset_hygiene``).
    """
    import gen8_dataset_hygiene as hygiene

    if expected_count < 1:
        raise ValueError(f"expected_count must be >= 1, got {expected_count}")
    if not dataset_path.is_file():
        raise ValueError(f"31-pair dataset file not found: {dataset_path}")

    raw_bytes = dataset_path.read_bytes()
    dataset_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    raw_rows = _extract_raw_rows(dataset_path, raw_bytes, expected_count)
    if len(raw_rows) != expected_count:
        raise ValueError(
            f"expected exactly {expected_count} contrastive pairs, got {len(raw_rows)}"
        )

    benches = dict(hygiene.heldout_benches())
    if canary_path is not None:
        benches["coding-canary-50"] = hygiene.load_bench(canary_path)
    extra_holdout_ids = {
        tid.strip().lower() for tid in (holdout_task_ids or set()) if tid.strip()
    }

    pairs: list[dict[str, Any]] = []
    seen_pair_ids: set[str] = set()
    seen_indices: set[int] = set()
    task_ids: set[str] = set()
    families: set[str] = set()
    pass_at_1_gap_pairs = 0

    for idx, row in enumerate(raw_rows):
        pair = _validate_contrastive_row(row, idx, expected_count)
        if extra_holdout_ids:
            row_id_overlap = sorted(hygiene.row_ids(row) & extra_holdout_ids)
            if row_id_overlap:
                raise ValueError(
                    f"row {idx}: forbidden held-out/canary task_id overlap {row_id_overlap}"
                )
        hits = hygiene.contamination_hits(row, benches)
        if hits:
            hit_benches = ", ".join(h["bench"] for h in hits)
            raise ValueError(
                f"row {idx}: held-out contamination detected against {hit_benches}"
            )
        pid = pair["pair_id"]
        if pid in seen_pair_ids:
            raise ValueError(f"row {idx}: duplicate pair_id {pid!r}")
        seen_pair_ids.add(pid)
        if pair["has_explicit_pair_index"]:
            pidx = pair["pair_index"]
            if pidx in seen_indices:
                raise ValueError(f"row {idx}: duplicate pair_index {pidx}")
            seen_indices.add(pidx)
        if pair["task_id"]:
            task_ids.add(pair["task_id"])
        if pair["family"]:
            families.add(str(pair["family"]))
        if pair["pass_at_1_gap"] is True:
            pass_at_1_gap_pairs += 1
        pair.pop("has_explicit_pair_id", None)
        pair.pop("has_explicit_pair_index", None)
        pairs.append(pair)

    if seen_indices and len(seen_indices) != expected_count:
        raise ValueError(
            f"explicit pair_index values must cover 0..{expected_count - 1} cleanly"
        )

    log(f"loaded {len(pairs)}/{expected_count} contrastive DPO pairs from {dataset_path} "
        f"(sha256={dataset_sha256[:12]})")
    return {
        "path": str(dataset_path),
        "sha256": dataset_sha256,
        "pair_count": len(pairs),
        "pairs": pairs,
        "coverage": {
            "unique_tasks": len(task_ids),
            "unique_families": len(families),
            "pass_at_1_gap_pairs": pass_at_1_gap_pairs,
        },
        "holdout_overlap": {
            "checked_benches": sorted(benches.keys()),
            "canary_id_firewall": True,
            "canary_bench_checked": canary_path is not None,
            "optbench_holdout_overlap": 0,
            "canary_holdout_overlap": 0,
        },
    }


def parse_target_modules(spec: str) -> str | list[str]:
    """Parse --target-modules into either a PEFT string/regex or module list."""
    cleaned = spec.strip()
    if not cleaned:
        raise ValueError("--target-modules must not be empty")
    if "," in cleaned:
        modules = [part.strip() for part in cleaned.split(",") if part.strip()]
        if not modules:
            raise ValueError("--target-modules must contain at least one module name")
        return modules
    return cleaned


def _extract_eval_outcome(row: Any, idx: int, source: Path) -> tuple[str, bool, dict[str, Any]]:
    if not isinstance(row, dict):
        raise ValueError(f"{source} row {idx}: expected JSON object")

    id_values: dict[str, str] = {}
    for id_key in ("task_id", "id", "eval_id"):
        if id_key in row and row[id_key] is not None:
            raw_id = row[id_key]
            if not isinstance(raw_id, str) or not raw_id.strip():
                raise ValueError(f"{source} row {idx}: invalid {id_key} {raw_id!r}")
            id_values[id_key] = raw_id.strip()
    if not id_values:
        raise ValueError(f"{source} row {idx}: missing task_id")
    unique_ids = set(id_values.values())
    if len(unique_ids) > 1:
        raise ValueError(
            f"{source} row {idx}: conflicting task identifier fields {id_values!r}"
        )
    task_id = next(iter(unique_ids))

    if row.get("complete") is False:
        raise ValueError(f"{source} row {idx}: incomplete evaluation row for {task_id!r} (complete=false)")
    row_status = row.get("status")
    if row_status is not None:
        if not isinstance(row_status, str):
            raise ValueError(f"{source} row {idx}: status must be str")
        if row_status.strip().lower() in _INCOMPLETE_STATUSES:
            raise ValueError(
                f"{source} row {idx}: incomplete evaluation row for {task_id!r} "
                f"(status={row_status!r})"
            )

    outcomes: list[bool] = []
    for key in ("pass", "passed", "solved"):
        if key in row and row[key] is not None:
            if not isinstance(row[key], bool):
                raise ValueError(f"{source} row {idx}: {key} must be bool")
            outcomes.append(row[key])
    if "verdict" in row and row["verdict"] is not None:
        verdict = row["verdict"]
        if not isinstance(verdict, str):
            raise ValueError(f"{source} row {idx}: verdict must be str")
        v = verdict.strip().lower()
        if v == "pass":
            outcomes.append(True)
        elif v in _FAIL_VERDICTS:
            outcomes.append(False)
        else:
            raise ValueError(f"{source} row {idx}: unknown verdict {verdict!r}")

    if not outcomes:
        raise ValueError(f"{source} row {idx}: missing pass/passed/solved/verdict field")
    if len(set(outcomes)) > 1:
        raise ValueError(f"{source} row {idx}: contradictory pass/fail fields for {task_id!r}")

    case_meta = {
        field: row[field]
        for field in _EVAL_CASE_IDENTITY_FIELDS
        if field in row and row[field] is not None
    }
    return task_id, outcomes[0], case_meta


def _load_eval_outcomes(
    path: Path,
) -> tuple[dict[str, bool], str, dict[str, dict[str, Any]], dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"eval results file not found: {path}")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    text = raw.decode("utf-8")
    bundle_meta: dict[str, Any] = {}
    if path.suffix.lower() == ".json":
        obj = _strict_json_loads(text)
        if isinstance(obj, dict):
            if obj.get("complete") is False:
                raise ValueError(f"{path}: incomplete eval bundle (complete=false)")
            bundle_status = obj.get("status")
            if isinstance(bundle_status, str) and bundle_status.strip().lower() in _INCOMPLETE_STATUSES:
                raise ValueError(
                    f"{path}: incomplete eval bundle (status={bundle_status!r})"
                )
            rows = obj.get("results") if obj.get("results") is not None else obj.get("tasks")
            if not isinstance(rows, list):
                raise ValueError(f"{path}: expected list of per-task eval rows")
            for count_key in _EVAL_BUNDLE_COUNT_FIELDS:
                declared = obj.get(count_key)
                if declared is not None and (type(declared) is not int or declared != len(rows)):
                    raise ValueError(
                        f"{path}: incomplete eval bundle declares "
                        f"{count_key}={declared!r}, got {len(rows)} rows"
                    )
            bundle_meta = {
                field: obj[field]
                for field in _EVAL_BUNDLE_IDENTITY_FIELDS
                if field in obj and obj[field] is not None
            }
        elif isinstance(obj, list):
            rows = obj
        else:
            raise ValueError(f"{path}: expected list of per-task eval rows")
    else:
        rows = [_strict_json_loads(line) for line in text.splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{path}: eval results file is empty")
    outcomes: dict[str, bool] = {}
    case_meta_by_id: dict[str, dict[str, Any]] = {}
    seen_lower: dict[str, str] = {}
    for idx, row in enumerate(rows):
        tid, passed, case_meta = _extract_eval_outcome(row, idx, path)
        low_tid = tid.lower()
        if low_tid in seen_lower:
            raise ValueError(f"{path}: duplicate task_id {tid!r}")
        seen_lower[low_tid] = tid
        outcomes[tid] = passed
        case_meta_by_id[tid] = case_meta
    return outcomes, digest, case_meta_by_id, bundle_meta


def compute_paired_pass_at_1(
    baseline_path: Path,
    post_path: Path,
    train_task_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Compute paired OptBench pass@1 delta and exact two-sided McNemar test."""
    import eval_artifacts
    import winners_curse

    eval_artifacts.require_distinct_paths({
        "baseline_eval": baseline_path,
        "post_eval": post_path,
    })
    base_map, base_sha, base_case_meta, base_bundle_meta = _load_eval_outcomes(baseline_path)
    post_map, post_sha, post_case_meta, post_bundle_meta = _load_eval_outcomes(post_path)

    for field in sorted(set(base_bundle_meta) | set(post_bundle_meta)):
        if base_bundle_meta.get(field) != post_bundle_meta.get(field):
            raise ValueError(
                f"baseline and post eval bundle {field!r} differ "
                f"({base_bundle_meta.get(field)!r} vs {post_bundle_meta.get(field)!r})"
            )

    base_ids, post_ids = set(base_map), set(post_map)
    if base_ids != post_ids:
        missing_post = sorted(base_ids - post_ids)[:5]
        missing_base = sorted(post_ids - base_ids)[:5]
        raise ValueError(
            f"baseline and post eval task sets differ "
            f"(missing_in_post={missing_post}, missing_in_baseline={missing_base})"
        )

    for tid in sorted(base_ids):
        b_meta = base_case_meta[tid]
        p_meta = post_case_meta[tid]
        for field in sorted(set(b_meta) | set(p_meta)):
            if b_meta.get(field) != p_meta.get(field):
                raise ValueError(
                    f"baseline and post eval case metadata differ for {tid!r} on {field!r} "
                    f"({b_meta.get(field)!r} vs {p_meta.get(field)!r})"
                )

    norm_train_ids = {
        tid.strip().lower() for tid in (train_task_ids or set()) if tid and tid.strip()
    }
    overlap = sorted(tid for tid in base_ids if tid.lower() in norm_train_ids)
    if overlap:
        raise ValueError(
            f"train/eval task_id overlap detected ({len(overlap)} tasks): {overlap[:5]}"
        )

    task_ids = sorted(base_ids)
    b_gain = 0
    c_reg = 0
    base_passed = 0
    post_passed = 0
    per_task: list[dict[str, Any]] = []
    for tid in task_ids:
        bp, pp = base_map[tid], post_map[tid]
        base_passed += int(bp)
        post_passed += int(pp)
        if not bp and pp:
            b_gain += 1
            transition = "gain"
        elif bp and not pp:
            c_reg += 1
            transition = "regression"
        elif bp and pp:
            transition = "both_pass"
        else:
            transition = "both_fail"
        per_task.append({
            "task_id": tid,
            "baseline_passed": bp,
            "post_passed": pp,
            "transition": transition,
        })

    n = len(task_ids)
    base_rate = base_passed / n
    post_rate = post_passed / n
    return {
        "measured": True,
        "baseline_path": str(baseline_path),
        "baseline_sha256": base_sha,
        "post_path": str(post_path),
        "post_sha256": post_sha,
        "tasks_evaluated": n,
        "train_eval_overlap_count": 0,
        "baseline_passed": base_passed,
        "post_passed": post_passed,
        "baseline_pass_at_1": base_rate,
        "post_pass_at_1": post_rate,
        "pass_at_1_delta": post_rate - base_rate,
        "mcnemar_b_gain": b_gain,
        "mcnemar_c_regression": c_reg,
        "mcnemar_p_value": winners_curse.mcnemar_exact_two_sided(b_gain, c_reg),
        "per_task": per_task,
    }


def pairs_from_rows(rows) -> tuple[list[dict], int]:
    """Contrastive and flat-pair corpus rows -> preference triples.

    Returns (pairs, skipped). Each pair is
    {"prompt", "chosen", "rejected", "prompt_is_messages"} where prompt
    keeps the message list for chat-template rendering when the row had
    one; "chosen"/"rejected" are the assistant text of each branch."""
    pairs, skipped = [], 0
    for r in rows:
        if "messages" in r and r.get("chosen") and r.get("rejected"):
            pairs.append({
                "prompt": list(r["messages"]),
                "chosen": _assistant_text(r["chosen"]),
                "rejected": _assistant_text(r["rejected"]),
                "prompt_is_messages": True,
            })
        elif all(isinstance(r.get(k), str) for k in
                 ("prompt", "chosen", "rejected")):
            pairs.append({
                "prompt": r["prompt"],
                "chosen": r["chosen"],
                "rejected": r["rejected"],
                "prompt_is_messages": False,
            })
        else:
            skipped += 1
    return pairs, skipped


def _corpus_task_ids(corpus: Path) -> set[str]:
    files = [corpus] if corpus.is_file() else sorted(corpus.glob("*.jsonl"))
    tids: set[str] = set()
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                continue
            meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
            for cand in (row.get("task_id"), meta.get("task_id")):
                if isinstance(cand, str) and cand.strip():
                    tids.add(cand.strip())
    return tids


def load_pairs(corpus: Path) -> tuple[list[dict], int]:
    files = [corpus] if corpus.is_file() else sorted(corpus.glob("*.jsonl"))
    rows = []
    for f in files:
        for line in f.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    pairs, skipped = pairs_from_rows(rows)
    log(f"{len(pairs)} pairs from {corpus} ({skipped} rows skipped)")
    return pairs, skipped


# ---------------------------------------------------------------- losses

def dpo_loss(pol_c, pol_r, ref_c, ref_r, beta: float = 0.1, margin=None):
    """DPO (arXiv:2305.18290): -log sigmoid(beta * ((pol-ref)_c - (pol-ref)_r)).

    ``margin`` is an optional detached per-pair target reward margin
    (e.g. the R1 shaping margin) the policy log-ratio must clear —
    subtracted inside the sigmoid, the Offset-DPO convention. Returns
    (loss, metrics) with detached "margin" (chosen - rejected rewards)
    and "acc"."""
    import torch

    logratios = (pol_c - ref_c) - (pol_r - ref_r)
    logits = beta * logratios
    if margin is not None:
        logits = logits - margin
    loss = -torch.nn.functional.logsigmoid(logits).mean()
    with torch.no_grad():
        metrics = {"margin": logratios.mean().item(),
                   "acc": (logits > 0).float().mean().item()}
    return loss, metrics


def simpo_loss(pol_c, pol_r, len_c, len_r, beta: float = 10.0,
               gamma: float = 0.5, margin=None):
    """SimPO (arXiv:2405.14734): reference-free, length-normalized.

    -log sigmoid(beta * (pol_c/len_c - pol_r/len_r) - gamma): the average
    per-token log-prob margin must clear the target margin gamma.
    """
    import torch

    avg_margin = pol_c / len_c.clamp(min=1) - pol_r / len_r.clamp(min=1)
    logits = beta * avg_margin - gamma
    if margin is not None:
        logits = logits - margin
    loss = -torch.nn.functional.logsigmoid(logits).mean()
    with torch.no_grad():
        metrics = {"margin": avg_margin.mean().item(),
                   "acc": (logits > 0).float().mean().item()}
    return loss, metrics


# ----------------------------------------------------- R1 reward shaping

_SCRIPT_RANGES = {
    "cjk": [(0x2E80, 0x2EFF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF),
            (0xF900, 0xFAFF)],
    "hangul": [(0x1100, 0x11FF), (0xAC00, 0xD7AF)],
    "kana": [(0x3040, 0x30FF), (0x31F0, 0x31FF)],
    "cyrillic": [(0x0400, 0x04FF)],
    "arabic": [(0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF)],
    "hebrew": [(0x0590, 0x05FF)],
    "devanagari": [(0x0900, 0x097F)],
    "thai": [(0x0E00, 0x0E7F)],
    "latin": [(0x41, 0x5A), (0x61, 0x7A), (0xC0, 0x2AF),
              (0x1E00, 0x1EFF)],
}


def _script_of(ch: str) -> str | None:
    cp = ord(ch)
    for name, ranges in _SCRIPT_RANGES.items():
        for lo, hi in ranges:
            if lo <= cp <= hi:
                return name
    return None


def _script_counts(text: str) -> Counter:
    counts: Counter = Counter()
    for ch in text:
        s = _script_of(ch)
        if s is not None:
            counts[s] += 1
    return counts


def dominant_script(text: str) -> str | None:
    counts = _script_counts(text)
    return counts.most_common(1)[0][0] if counts else None


_THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)


def think_contents(text: str) -> list[str]:
    return _THINK_RE.findall(text)


def _scored_region(completion: str) -> str:
    spans = think_contents(completion)
    return spans[0] if spans else completion


def language_consistency_reward(prompt: str, completion: str) -> float:
    """DeepSeek-R1 language consistency: the share of reasoning-block
    letters in the prompt's dominant script. With no think block the
    whole completion is scored. A completion with no letters scores 1.0 —
    nothing to be inconsistent with."""
    target = dominant_script(prompt) or "latin"
    counts = _script_counts(_scored_region(completion))
    total = sum(counts.values())
    return counts.get(target, 0) / total if total else 1.0


def think_cap_reward(completion: str, cap_words: int = 1024) -> float:
    """1.0 while the think block stays within ``cap_words``, linear decay
    to 0.0 at twice the cap. No think block scores 1.0 — the cap shapes
    reasoning length, not its presence (r1_format_reward owns presence)."""
    if cap_words <= 0:
        raise ValueError("cap_words must be positive")
    spans = think_contents(completion)
    if not spans:
        return 1.0
    n = max(len(s.split()) for s in spans)
    if n <= cap_words:
        return 1.0
    return max(0.0, (2 * cap_words - n) / cap_words)


def r1_format_reward(completion: str) -> float:
    """1.0 for the R1 reply shape: one leading <think>…</think> with
    non-empty reasoning and a non-empty answer after it."""
    spans = think_contents(completion)
    if len(spans) != 1 or not spans[0].strip():
        return 0.0
    head, _, tail = completion.partition("</think>")
    if head != "<think>" + spans[0] or "<think>" in tail or not tail.strip():
        return 0.0
    return 1.0


def shaped_reward(prompt: str, completion: str, cap_words: int = 1024,
                  w_format: float = 0.25, w_lang: float = 0.5,
                  w_cap: float = 0.25) -> float:
    """Weighted R1 shaping reward for RLVR: format + language consistency
    + think cap, normalized by total weight."""
    w = w_format + w_lang + w_cap
    if w <= 0:
        raise ValueError("reward weights must sum to a positive value")
    return (w_format * r1_format_reward(completion)
            + w_lang * language_consistency_reward(prompt, completion)
            + w_cap * think_cap_reward(completion, cap_words)) / w


def shaping_margin(prompt: str, chosen: str, rejected: str,
                   **kw) -> float:
    """shaped_reward(chosen) - shaped_reward(rejected) — the offline
    counterpart of the RLVR reward."""
    return shaped_reward(prompt, chosen, **kw) - shaped_reward(
        prompt, rejected, **kw)


def _prompt_text(pair: dict) -> str:
    p = pair["prompt"]
    if isinstance(p, list):
        return "\n".join(m.get("content", "") for m in p)
    return p


# ---------------------------------------------------------------- encode

def _encode(tokenizer, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def encode_pair(tokenizer, pair: dict, max_prompt: int = 1024,
                max_completion: int = 1024) -> dict | None:
    """Tokenize one pair: prompt ids (chat template when the row carried
    messages) + completion ids per side with EOS appended. Prompt ids
    keep their tail (the question end), completions their head."""
    if pair["prompt_is_messages"]:
        prompt_text = tokenizer.apply_chat_template(
            pair["prompt"], tokenize=False, add_generation_prompt=True)
    else:
        prompt_text = pair["prompt"]
    prompt_ids = _encode(tokenizer, prompt_text)[-max_prompt:]
    if not prompt_ids:
        return None
    eos_id = getattr(tokenizer, "eos_token_id", None)
    out = {"prompt_ids": prompt_ids, "prompt_text": prompt_text}
    for key in ("chosen", "rejected"):
        ids = _encode(tokenizer, pair[key])
        if eos_id is not None:
            ids = ids + [eos_id]
        out[key + "_ids"] = ids[:max_completion]
        if not out[key + "_ids"]:
            return None
    return out


def _seq_logp(model, input_ids: list[int], n_completion: int, device):
    """Sum of per-token log-probs over the completion span."""
    import torch

    ids = torch.as_tensor([input_ids], dtype=torch.long, device=device)
    logits = model(ids).logits
    token_lp = torch.log_softmax(logits[:, :-1], dim=-1).gather(
        -1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    return token_lp[0, -n_completion:].sum()


def evaluate_pairwise_policy(
    model,
    ref,
    encoded: list[dict[str, Any]],
    device: str,
) -> dict[str, Any]:
    """Score policy preference pass@1 and DPO margins across encoded pairs."""
    import torch

    if not encoded:
        raise ValueError("cannot evaluate empty encoded pair list")

    was_training = model.training
    model.eval()
    rows: list[dict[str, Any]] = []
    try:
        with torch.no_grad():
            for enc in sorted(encoded, key=lambda e: e["pair_index"]):
                pol_c = _seq_logp(
                    model, enc["prompt_ids"] + enc["chosen_ids"],
                    len(enc["chosen_ids"]), device,
                )
                pol_r = _seq_logp(
                    model, enc["prompt_ids"] + enc["rejected_ids"],
                    len(enc["rejected_ids"]), device,
                )
                pol_c_val, pol_r_val = float(pol_c.item()), float(pol_r.item())
                raw_margin = pol_c_val - pol_r_val
                logratio_margin: float | None = None
                if ref is not None:
                    if "ref_logps" not in enc:
                        enc["ref_logps"] = (
                            _seq_logp(
                                ref, enc["prompt_ids"] + enc["chosen_ids"],
                                len(enc["chosen_ids"]), device,
                            ),
                            _seq_logp(
                                ref, enc["prompt_ids"] + enc["rejected_ids"],
                                len(enc["rejected_ids"]), device,
                            ),
                        )
                    ref_c, ref_r = enc["ref_logps"]
                    logratio_margin = float(
                        ((pol_c - ref_c) - (pol_r - ref_r)).item()
                    )
                for label, val in (
                    ("pol_c", pol_c_val),
                    ("pol_r", pol_r_val),
                    ("raw_margin", raw_margin),
                ):
                    if not math.isfinite(val):
                        raise ValueError(f"non-finite {label} on {enc['pair_id']}")
                if logratio_margin is not None and not math.isfinite(logratio_margin):
                    raise ValueError(f"non-finite logratio_margin on {enc['pair_id']}")
                rows.append({
                    "pair_index": enc["pair_index"],
                    "pair_id": enc["pair_id"],
                    "task_id": enc.get("task_id"),
                    "logp_chosen": pol_c_val,
                    "logp_rejected": pol_r_val,
                    "raw_margin": raw_margin,
                    "dpo_logratio_margin": logratio_margin,
                    "prefers_chosen": pol_c_val > pol_r_val,
                })
    finally:
        model.train(was_training)

    n = len(rows)
    pref_pass = sum(1 for r in rows if r["prefers_chosen"]) / n
    mean_raw = sum(r["raw_margin"] for r in rows) / n
    mean_logratio = (
        sum(r["dpo_logratio_margin"] for r in rows) / n
        if ref is not None else None
    )
    return {
        "pairs_evaluated": n,
        "preference_pass_at_1": pref_pass,
        "mean_raw_margin": mean_raw,
        "mean_dpo_logratio_margin": mean_logratio,
        "per_pair": rows,
    }


def resolve_tested_commit(root: Path | None = None) -> str | None:
    """Return the HEAD commit SHA when `root` is a git checkout, else None."""
    repo_root = (root or Path(__file__).resolve().parent.parent).resolve()
    try:
        top = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        if Path(top).resolve() != repo_root:
            return None
        commit = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--verify", "HEAD^{commit}"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        return commit or None
    except (OSError, subprocess.CalledProcessError):
        return None


def compute_artifact_checksum(path: str | Path | None) -> str | None:
    """Deterministic SHA-256 of a local file or checkpoint/adapter directory."""
    if path is None:
        return None
    p = Path(path)
    if p.is_file():
        return sha256_file(p)
    if p.is_dir():
        files = sorted(f for f in p.rglob("*") if f.is_file())
        if not files:
            raise ValueError(f"artifact directory is empty: {p}")
        h = hashlib.sha256()
        for f in files:
            rel = f.relative_to(p).as_posix()
            h.update(f"{rel} {sha256_file(f)}\n".encode("utf-8"))
        return h.hexdigest()
    return None


def build_pending_pass_at_1_receipt(
    *,
    pending_reason: str,
    tested_commit: str | None = None,
    model: str | None = None,
    dataset_path: str | None = None,
    dataset_sha256: str | None = None,
    lora_r: int | None = None,
    target_modules: str | list[str] | None = None,
) -> dict[str, Any]:
    """Assemble an honest pending pass@1 delta receipt when no real run backs it."""
    if not pending_reason or not pending_reason.strip():
        raise ValueError("pending_reason must be non-empty")
    receipt = {
        "schema": PASS_AT_1_RECEIPT_SCHEMA,
        "goal": "G44",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "pending",
        "real_training_run": False,
        "pending_reason": pending_reason.strip(),
        "tested_commit": tested_commit,
        "base_checksum": None,
        "adapter_checksum": None,
        "dataset": {
            "path": dataset_path,
            "sha256": dataset_sha256,
            "target_pair_count": CONTRASTIVE_DPO_31_COUNT,
            "pair_count": 0,
            "encoded_count": 0,
            "coverage": None,
        },
        "training": {
            "model": model,
            "objective": "dpo",
            "lora_r": lora_r,
            "target_modules": target_modules,
            "initial_loss": None,
            "final_loss": None,
            "loss_delta": None,
            "epoch_history": [],
        },
        "pairwise_contrastive_eval": None,
        "optbench_pass_at_1": {
            "measured": False,
            "status": "pending",
            "reason": pending_reason.strip(),
            "baseline_pass_at_1": None,
            "post_pass_at_1": None,
            "pass_at_1_delta": None,
            "per_task": [],
        },
        "per_task_results": [],
        "pass_at_1_delta_summary": {
            "metric_source": "pending_optbench_eval",
            "pre_pass_at_1": None,
            "post_pass_at_1": None,
            "delta": None,
            "lift_observed": False,
        },
    }
    _assert_finite_tree(receipt, "receipt")
    return receipt


def build_pass_at_1_delta_receipt(
    *,
    dataset_info: dict[str, Any],
    encoded_count: int,
    training_cfg: dict[str, Any],
    history: list[dict[str, Any]],
    pre_eval: dict[str, Any],
    post_eval: dict[str, Any],
    optbench_eval: dict[str, Any] | None = None,
    tested_commit: str | None = None,
    base_checksum: str | None = None,
    adapter_checksum: str | None = None,
    pending_reason: str | None = None,
) -> dict[str, Any]:
    """Assemble a strict, finite pass@1 delta receipt for contrastive DPO.

    Names ``tested_commit``, ``base_checksum``, ``adapter_checksum``, and
    ``per_task_results``. When no external paired OptBench eval backs the run
    (or ``pending_reason`` is supplied), marks ``status`` explicitly as
    ``"pending"`` rather than claiming a held-out pass@1 win from in-loop
    training-pair preference accuracy alone.
    """
    if not history:
        raise ValueError("training history must be non-empty")
    initial_loss = float(history[0]["loss"])
    final_loss = float(history[-1]["loss"])
    if not (math.isfinite(initial_loss) and math.isfinite(final_loss)):
        raise ValueError("non-finite training loss")

    pre_rows = pre_eval.get("per_pair")
    post_rows = post_eval.get("per_pair")
    if not isinstance(pre_rows, list) or not pre_rows:
        raise ValueError("pre_eval.per_pair must be a non-empty list")
    if not isinstance(post_rows, list) or not post_rows:
        raise ValueError("post_eval.per_pair must be a non-empty list")
    if pre_eval.get("pairs_evaluated") != len(pre_rows):
        raise ValueError(
            f"pre_eval pairs_evaluated ({pre_eval.get('pairs_evaluated')!r}) "
            f"!= len(per_pair) ({len(pre_rows)})"
        )
    if post_eval.get("pairs_evaluated") != len(post_rows):
        raise ValueError(
            f"post_eval pairs_evaluated ({post_eval.get('pairs_evaluated')!r}) "
            f"!= len(per_pair) ({len(post_rows)})"
        )

    pre_by_id: dict[str, dict[str, Any]] = {}
    for r in pre_rows:
        pid = r["pair_id"]
        if pid in pre_by_id:
            raise ValueError(f"pre_eval has duplicate pair_id {pid!r}")
        pre_by_id[pid] = r

    post_by_id: dict[str, dict[str, Any]] = {}
    for r in post_rows:
        pid = r["pair_id"]
        if pid in post_by_id:
            raise ValueError(f"post_eval has duplicate pair_id {pid!r}")
        post_by_id[pid] = r

    if set(pre_by_id) != set(post_by_id):
        missing_post = sorted(set(pre_by_id) - set(post_by_id))[:5]
        missing_pre = sorted(set(post_by_id) - set(pre_by_id))[:5]
        raise ValueError(
            f"pre_eval and post_eval pair sets differ "
            f"(missing_in_post={missing_post}, missing_in_pre={missing_pre})"
        )

    per_pair: list[dict[str, Any]] = []
    for post_r in post_rows:
        pre_r = pre_by_id[post_r["pair_id"]]
        if pre_r.get("pair_index") != post_r.get("pair_index"):
            raise ValueError(
                f"pre_eval and post_eval pair_index differ for {post_r['pair_id']!r} "
                f"({pre_r.get('pair_index')!r} vs {post_r.get('pair_index')!r})"
            )
        if pre_r.get("task_id") != post_r.get("task_id"):
            raise ValueError(
                f"pre_eval and post_eval task_id differ for {post_r['pair_id']!r} "
                f"({pre_r.get('task_id')!r} vs {post_r.get('task_id')!r})"
            )
        per_pair.append({
            "pair_index": post_r["pair_index"],
            "pair_id": post_r["pair_id"],
            "task_id": post_r["task_id"],
            "pre_raw_margin": pre_r["raw_margin"],
            "post_raw_margin": post_r["raw_margin"],
            "raw_margin_delta": post_r["raw_margin"] - pre_r["raw_margin"],
            "post_dpo_logratio_margin": post_r["dpo_logratio_margin"],
            "pre_prefers_chosen": pre_r["prefers_chosen"],
            "post_prefers_chosen": post_r["prefers_chosen"],
        })

    if optbench_eval is not None:
        ob_per_task = optbench_eval.get("per_task")
        if not isinstance(ob_per_task, list) or not ob_per_task:
            raise ValueError("optbench_eval.per_task must be a non-empty list")
        if optbench_eval.get("tasks_evaluated") != len(ob_per_task):
            raise ValueError(
                f"optbench_eval tasks_evaluated ({optbench_eval.get('tasks_evaluated')!r}) "
                f"!= len(per_task) ({len(ob_per_task)})"
            )

    pw_delta = post_eval["preference_pass_at_1"] - pre_eval["preference_pass_at_1"]
    pairwise_block = {
        "pairs_evaluated": post_eval["pairs_evaluated"],
        "pre_preference_pass_at_1": pre_eval["preference_pass_at_1"],
        "post_preference_pass_at_1": post_eval["preference_pass_at_1"],
        "preference_pass_at_1_delta": pw_delta,
        "pre_mean_raw_margin": pre_eval["mean_raw_margin"],
        "post_mean_raw_margin": post_eval["mean_raw_margin"],
        "mean_raw_margin_delta": post_eval["mean_raw_margin"] - pre_eval["mean_raw_margin"],
        "post_mean_dpo_logratio_margin": post_eval["mean_dpo_logratio_margin"],
        "per_pair": per_pair,
    }

    if optbench_eval is not None and pending_reason is None:
        lift_observed = optbench_eval["pass_at_1_delta"] > 0.0
        status = "pass" if lift_observed else "fail_no_lift"
        optbench_block = {**optbench_eval, "status": status}
        per_task_results = list(optbench_eval["per_task"])
        resolved_pending_reason = None
        real_training_run = True
        summary = {
            "metric_source": "optbench_paired_eval",
            "pre_pass_at_1": optbench_eval["baseline_pass_at_1"],
            "post_pass_at_1": optbench_eval["post_pass_at_1"],
            "delta": optbench_eval["pass_at_1_delta"],
            "lift_observed": lift_observed,
            "pairwise_preference_delta": pw_delta,
            "pairwise_lift_observed": pw_delta > 0.0,
        }
    else:
        resolved_pending_reason = (
            pending_reason.strip()
            if pending_reason and pending_reason.strip()
            else (
                "no external --baseline-eval/--post-eval JSONL supplied; "
                "pairwise_contrastive_eval reports in-loop preference delta only"
            )
        )
        status = "pending"
        real_training_run = False
        per_task_results = (
            list(optbench_eval["per_task"]) if optbench_eval is not None else []
        )
        optbench_block = (
            {**optbench_eval, "status": "pending", "reason": resolved_pending_reason}
            if optbench_eval is not None
            else {
                "measured": False,
                "status": "pending",
                "reason": resolved_pending_reason,
                "baseline_pass_at_1": None,
                "post_pass_at_1": None,
                "pass_at_1_delta": None,
                "per_task": [],
            }
        )
        summary = {
            "metric_source": "pending_optbench_eval",
            "pre_pass_at_1": None,
            "post_pass_at_1": None,
            "delta": None,
            "lift_observed": False,
            "pairwise_preference_delta": pw_delta,
            "pairwise_lift_observed": pw_delta > 0.0,
        }

    dataset_block: dict[str, Any] = {
        "path": dataset_info["path"],
        "sha256": dataset_info["sha256"],
        "pair_count": dataset_info["pair_count"],
        "encoded_count": encoded_count,
        "coverage": dataset_info["coverage"],
    }
    if "holdout_overlap" in dataset_info:
        dataset_block["holdout_overlap"] = dataset_info["holdout_overlap"]

    receipt = {
        "schema": PASS_AT_1_RECEIPT_SCHEMA,
        "goal": "G44",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tested_commit": tested_commit,
        "base_checksum": base_checksum,
        "adapter_checksum": adapter_checksum,
        "real_training_run": real_training_run,
        "pending_reason": resolved_pending_reason,
        "dataset": dataset_block,
        "training": {
            **training_cfg,
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "loss_delta": final_loss - initial_loss,
            "epoch_history": history,
        },
        "pairwise_contrastive_eval": pairwise_block,
        "optbench_pass_at_1": optbench_block,
        "per_task_results": per_task_results,
        "pass_at_1_delta_summary": summary,
        "status": status,
    }
    _assert_finite_tree(receipt, "receipt")
    return receipt


# ------------------------------------------------------------------ main

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_optimizer(named_parameters, args):
    """Build the training optimizer for ``--optimizer``.

    ``adamw`` is the historical default. ``rc-muon`` (scripts/rc_muon.py,
    Workbook #190) data-clocks every 2D trainable matrix while 1D
    parameters and embed/lm_head stay on the step-clocked AdamW
    companion; it is returned with a ``step(tokens)`` adapter so the loop
    passes the accumulation window's supervised-token count. ``wave-muon``
    (scripts/wave_muon.py, Workbook #286) is step-clocked, so its adapter
    ignores the token count.
    """
    import torch

    if args.optimizer == "rc-muon":
        import rc_muon
        opt = rc_muon.RCMuon(named_parameters, lr=args.muon_lr)

        def step(tokens: float) -> None:
            opt.step(tokens)

        return opt, step

    if args.optimizer == "wave-muon":
        import wave_muon
        opt = wave_muon.WaveMuon(named_parameters, lr=args.muon_lr)
        return opt, lambda _tokens: opt.step()

    params = [p for _, p in named_parameters if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)
    return opt, lambda _tokens: opt.step()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref-model", default=None,
                    help="DPO reference; defaults to a frozen copy of --model")
    ap.add_argument("--corpus", default=None, help="file or dir of .jsonl")
    ap.add_argument("--dataset-31", default=None,
                    help="strict Goal G44 31-pair contrastive DPO dataset "
                    "(.jsonl, .json, or .yaml/.yml); fails closed (exit 44) "
                    "on count, integrity, or contamination errors")
    ap.add_argument("--out", required=True)
    ap.add_argument("--receipt-out", default=None,
                    help="path for the pass@1 delta receipt JSON "
                    "(defaults to <out>/pass_at_1_delta_receipt.json in "
                    "--dataset-31 or eval-receipt mode)")
    ap.add_argument("--baseline-eval", default=None,
                    help="pre-DPO per-task OptBench eval JSONL/JSON for paired pass@1 delta")
    ap.add_argument("--post-eval", default=None,
                    help="post-DPO per-task OptBench eval JSONL/JSON for paired pass@1 delta")
    ap.add_argument("--canary", default=None,
                    help="optional Coding Canary-50 holdout JSONL checked for zero overlap "
                    "in --dataset-31 mode")
    ap.add_argument("--tested-commit", default=None,
                    help="git commit SHA recorded on the pass@1 delta receipt "
                    "(defaults to HEAD of this repo)")
    ap.add_argument("--base-checksum", default=None,
                    help="64-hex SHA-256 of the base model when --model is not a local path")
    ap.add_argument("--require-lift", action="store_true",
                    help="exit 44 if the emitted pass@1 delta receipt does not pass with positive lift")
    ap.add_argument("--objective", choices=["dpo", "simpo"], default="dpo")
    ap.add_argument("--beta", type=float, default=None,
                    help="logit scale (default 0.1 dpo / 10.0 simpo)")
    ap.add_argument("--gamma", type=float, default=0.5,
                    help="simpo target reward margin")
    ap.add_argument("--shape-weight", type=float, default=0.0,
                    help="weight of the R1 shaping margin inside the sigmoid")
    ap.add_argument("--think-cap", type=int, default=1024,
                    help="think-block word cap for the shaping reward")
    ap.add_argument("--lora", type=int, default=16,
                    help="LoRA rank (0 = full fine-tune)")
    ap.add_argument("--target-modules", default="all-linear",
                    help="LoRA target modules (default all-linear; comma-separated "
                    "names like q_proj,o_proj or a PEFT regex)")
    ap.add_argument("--lr", type=float, default=5e-7)
    ap.add_argument("--optimizer", choices=["adamw", "rc-muon", "wave-muon"],
                    default="adamw",
                    help="rc-muon: Workbook #190 data-clocked polar "
                    "optimizer; wave-muon: Workbook #286 wave-damped "
                    "spectral-orthogonal optimizer; both for the 2D "
                    "LoRA/trainable matrices")
    ap.add_argument("--muon-lr", type=float, default=2e-2,
                    help="polar learning rate for --optimizer rc-muon / "
                    "wave-muon")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-prompt", type=int, default=1024)
    ap.add_argument("--max-completion", type=int, default=1024)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=10815)
    args = ap.parse_args(argv)

    if bool(args.corpus) == bool(args.dataset_31):
        ap.error("specify exactly one of --corpus or --dataset-31")
    if args.canary and not args.dataset_31:
        ap.error("--canary requires --dataset-31")
    if bool(args.baseline_eval) != bool(args.post_eval):
        ap.error("--baseline-eval and --post-eval must be supplied together")
    if args.epochs < 1 or args.grad_accum < 1:
        ap.error("--epochs and --grad-accum must be >= 1")

    try:
        target_modules = parse_target_modules(args.target_modules)
    except ValueError as exc:
        ap.error(str(exc))

    tested_commit: str | None = None
    if args.tested_commit is not None:
        cleaned_commit = args.tested_commit.strip().lower()
        if not _HEX_COMMIT_RE.fullmatch(cleaned_commit):
            ap.error("--tested-commit must be a 7-40 hex character git SHA")
        tested_commit = cleaned_commit
    else:
        tested_commit = resolve_tested_commit()

    explicit_base_checksum: str | None = None
    if args.base_checksum is not None:
        cleaned_sha = args.base_checksum.strip().lower()
        if not _HEX_SHA256_RE.fullmatch(cleaned_sha):
            ap.error("--base-checksum must be a 64-character hex SHA-256")
        explicit_base_checksum = cleaned_sha

    try:
        local_base_checksum = compute_artifact_checksum(args.model)
    except (ValueError, OSError) as exc:
        log(f"base model checksum refused: {exc}")
        return GATE_REFUSAL_EXIT
    if (
        explicit_base_checksum is not None
        and local_base_checksum is not None
        and explicit_base_checksum != local_base_checksum
    ):
        log(
            f"base model checksum mismatch: --base-checksum={explicit_base_checksum} "
            f"!= local {local_base_checksum}"
        )
        return GATE_REFUSAL_EXIT
    base_checksum = explicit_base_checksum or local_base_checksum

    dataset_info: dict[str, Any] | None = None
    if args.dataset_31:
        try:
            dataset_info = load_contrastive_dpo_31(
                Path(args.dataset_31),
                canary_path=Path(args.canary) if args.canary else None,
            )
        except (ValueError, OSError) as exc:
            log(f"31-pair dataset refused: {exc}")
            return GATE_REFUSAL_EXIT
        pairs = dataset_info["pairs"]
        skipped = 0
    else:
        pairs, skipped = load_pairs(Path(args.corpus))
        if not pairs:
            log("no preference pairs — nothing to train")
            return 1

    train_task_ids = (
        {p["task_id"] for p in pairs if p.get("task_id")}
        if args.dataset_31
        else (_corpus_task_ids(Path(args.corpus)) if args.baseline_eval else set())
    )
    optbench_eval: dict[str, Any] | None = None
    if args.baseline_eval and args.post_eval:
        try:
            optbench_eval = compute_paired_pass_at_1(
                Path(args.baseline_eval),
                Path(args.post_eval),
                train_task_ids=train_task_ids,
            )
        except (ValueError, OSError) as exc:
            log(f"paired eval refused: {exc}")
            return GATE_REFUSAL_EXIT

    emit_receipt = bool(
        args.dataset_31 or args.receipt_out or optbench_eval is not None or args.require_lift
    )
    out = Path(args.out)
    receipt_path = (
        Path(args.receipt_out)
        if args.receipt_out
        else out / "pass_at_1_delta_receipt.json"
    ) if emit_receipt else None
    if receipt_path is not None:
        import eval_artifacts

        try:
            eval_artifacts.require_distinct_paths({
                "receipt_out": receipt_path,
                "report_out": out / "report.json",
            })
        except ValueError as exc:
            log(f"receipt path refused: {exc}")
            return GATE_REFUSAL_EXIT

    import torch

    device = args.device
    if device == "auto":
        device = ("cuda" if torch.cuda.is_available()
                  else "mps" if torch.backends.mps.is_available() else "cpu")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype="auto").to(device)
    if args.lora:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(
            r=args.lora, lora_alpha=args.lora * 2,
            target_modules=target_modules))
    model.train()

    ref = None
    if args.objective == "dpo":
        ref = AutoModelForCausalLM.from_pretrained(
            args.ref_model or args.model, torch_dtype="auto").to(device)
        ref.requires_grad_(False)
        ref.eval()

    beta = args.beta if args.beta is not None else (
        0.1 if args.objective == "dpo" else 10.0)
    rng = random.Random(args.seed)
    opt, opt_step = make_optimizer(model.named_parameters(), args)

    encoded = []
    for idx, pair in enumerate(pairs):
        enc = encode_pair(tokenizer, pair, args.max_prompt,
                          args.max_completion)
        if enc is None:
            skipped += 1
            continue
        enc["pair_index"] = pair.get("pair_index", idx)
        enc["pair_id"] = pair.get("pair_id", f"pair-{idx:02d}")
        enc["task_id"] = pair.get("task_id")
        enc["margin"] = args.shape_weight * shaping_margin(
            _prompt_text(pair), pair["chosen"], pair["rejected"],
            cap_words=args.think_cap)
        encoded.append(enc)
    log(f"{len(encoded)} pairs encoded ({skipped} skipped), "
        f"objective={args.objective} beta={beta:g} device={device}")

    if args.dataset_31 and len(encoded) != CONTRASTIVE_DPO_31_COUNT:
        log(
            f"31-pair encoding refused: expected {CONTRASTIVE_DPO_31_COUNT} "
            f"encoded pairs, got {len(encoded)}"
        )
        return GATE_REFUSAL_EXIT
    if not encoded:
        log("no encoded preference pairs — nothing to train")
        return 1

    pre_eval = (
        evaluate_pairwise_policy(model, ref, encoded, device)
        if emit_receipt else None
    )

    def lp(enc, name, m=model):
        ids = enc["prompt_ids"] + enc[name + "_ids"]
        return _seq_logp(m, ids, len(enc[name + "_ids"]), device)

    history = []
    for epoch in range(args.epochs):
        rng.shuffle(encoded)
        losses, accs, margins = [], [], []
        opt.zero_grad()
        window_tokens = 0
        for i, enc in enumerate(encoded):
            if args.objective == "dpo":
                if "ref_logps" not in enc:
                    with torch.no_grad():
                        enc["ref_logps"] = (
                            lp(enc, "chosen", ref),
                            lp(enc, "rejected", ref),
                        )
                ref_c, ref_r = enc["ref_logps"]
                loss, m = dpo_loss(
                    lp(enc, "chosen"), lp(enc, "rejected"),
                    ref_c, ref_r, beta, enc["margin"])
            else:
                loss, m = simpo_loss(
                    lp(enc, "chosen"), lp(enc, "rejected"),
                    torch.as_tensor(float(len(enc["chosen_ids"])),
                                    device=device),
                    torch.as_tensor(float(len(enc["rejected_ids"])),
                                    device=device),
                    beta, args.gamma, enc["margin"])
            loss_val = loss.item()
            if not math.isfinite(loss_val):
                log(f"non-finite loss on epoch {epoch} step {i}: {loss_val!r}")
                return GATE_REFUSAL_EXIT
            (loss / args.grad_accum).backward()
            losses.append(loss_val)
            accs.append(m["acc"])
            margins.append(m["margin"])
            window_tokens += len(enc["chosen_ids"]) + len(enc["rejected_ids"])
            if (i + 1) % args.grad_accum == 0 or i + 1 == len(encoded):
                opt_step(window_tokens)
                opt.zero_grad()
                window_tokens = 0
        row = {"epoch": epoch, "loss": sum(losses) / len(losses),
               "acc": sum(accs) / len(accs),
               "margin": sum(margins) / len(margins)}
        history.append(row)
        log(json.dumps(row, sort_keys=True))

    save_dir = out / ("adapter" if args.lora else "model")
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(out)

    receipt: dict[str, Any] | None = None
    if emit_receipt:
        import eval_artifacts

        post_eval = evaluate_pairwise_policy(model, ref, encoded, device)
        if dataset_info is None:
            corpus_path = Path(args.corpus)
            dataset_info = {
                "path": str(corpus_path),
                "sha256": sha256_file(corpus_path) if corpus_path.is_file() else None,
                "pair_count": len(pairs),
                "coverage": {
                    "unique_tasks": len(train_task_ids),
                    "unique_families": len({p["family"] for p in pairs if p.get("family")}),
                    "pass_at_1_gap_pairs": sum(1 for p in pairs if p.get("pass_at_1_gap") is True),
                },
            }
        adapter_checksum = compute_artifact_checksum(save_dir)
        receipt = build_pass_at_1_delta_receipt(
            dataset_info=dataset_info,
            encoded_count=len(encoded),
            training_cfg={
                "model": args.model,
                "ref_model": args.ref_model or args.model if args.objective == "dpo" else None,
                "objective": args.objective,
                "beta": beta,
                "gamma": args.gamma if args.objective == "simpo" else None,
                "shape_weight": args.shape_weight,
                "lr": args.lr,
                "optimizer": args.optimizer,
                "epochs": args.epochs,
                "grad_accum": args.grad_accum,
                "seed": args.seed,
                "lora_r": args.lora,
                "target_modules": target_modules,
            },
            history=history,
            pre_eval=pre_eval,
            post_eval=post_eval,
            optbench_eval=optbench_eval,
            tested_commit=tested_commit,
            base_checksum=base_checksum,
            adapter_checksum=adapter_checksum,
        )
        assert receipt_path is not None
        with eval_artifacts.atomic_text(receipt_path) as fh:
            fh.write(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        delta_val = receipt["pass_at_1_delta_summary"]["delta"]
        delta_str = f"{delta_val:+.4f}" if delta_val is not None else "pending"
        log(f"wrote pass@1 delta receipt to {receipt_path} "
            f"(status={receipt['status']}, delta={delta_str})")

    report = {
        "model": args.model,
        "ref_model": args.ref_model or args.model
        if args.objective == "dpo" else None,
        "objective": args.objective,
        "beta": beta,
        "gamma": args.gamma if args.objective == "simpo" else None,
        "shape_weight": args.shape_weight,
        "think_cap": args.think_cap,
        "lora": args.lora,
        "target_modules": target_modules,
        "lr": args.lr,
        "pairs_in": len(pairs),
        "skipped": skipped,
        "encoded": len(encoded),
        "history": history,
        "files": {str(p.relative_to(out)): sha256_file(p)
                  for p in sorted(out.rglob("*")) if p.is_file()
                  and p.name != "report.json"},
    }
    if receipt_path is not None:
        report["pass_at_1_receipt"] = {
            "path": str(receipt_path),
            "sha256": sha256_file(receipt_path),
            "status": receipt["status"],
        }
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    log(f"saved to {save_dir} + report.json")

    if args.require_lift and (receipt is None or receipt["status"] != "pass"):
        return GATE_REFUSAL_EXIT
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
