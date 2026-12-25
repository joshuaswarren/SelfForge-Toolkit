#!/usr/bin/env python3
"""OptBench-Apple Hugging Face dataset packager (#15987).

Apple Silicon sibling of ``optbench_v5_hf.py``: exports the frozen
``public_benchmark`` split of ``optbench_apple.py`` into the publish-ready
HF layout — ``data/public_benchmark.jsonl`` + a parquet shard, per-task
directories (``meta.json`` / ``prompt.md`` / ``ref_impl.py`` /
``bench_impl.py``), Apache-2.0 ``LICENSE``, dataset-card ``README.md`` and a
``MANIFEST.json`` sha256 receipt over every file.

Validation is fail-closed: ``validate_public_jsonl`` replays the schema per
row AND requires row-for-row identity with the pinned manifest table, so a
tampered or drifted export can never publish.

Usage:
    python3 scripts/optbench_apple_hf.py --export /tmp/optbench-apple
    python3 scripts/optbench_apple_hf.py --validate /tmp/optbench-apple/data/public_benchmark.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optbench_apple as oa  # noqa: E402
import optbench_v5_hf as h5  # noqa: E402  (Apache text, parquet writer, sha helpers)

SCHEMA = "optbench-apple-hf/1"
HF_REPO = "joshuaswarren/OptBench-Apple"
LICENSE_ID = "apache-2.0"
# All three OptBench-Apple splits; validate_task_row additionally enforces the
# public prefix, since it validates the public_benchmark schema.
TASK_ID_RE = re.compile(r"^oa-(?:pub|hld|cfm)-\d{3}$")
TASK_FILE_SET = ("meta.json", "prompt.md", "ref_impl.py", "bench_impl.py")

_sha256 = h5._sha256
_is_nonneg_num = h5._is_nonneg_num
_is_nonneg_int = h5._is_nonneg_int
_APACHE_2 = h5._APACHE_2
_FEATURES_YAML = h5._FEATURES_YAML
_write_parquet = h5._write_parquet
PARQUET_NAME = h5.PARQUET_NAME


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------

def validate_task_row(row: Mapping[str, Any]) -> list[str]:
    """Issues with one ``public_benchmark`` JSONL row; [] means valid."""
    issues: list[str] = []
    task_id = row.get("task_id")
    if not isinstance(task_id, str) or not TASK_ID_RE.match(task_id):
        issues.append(f"task_id {task_id!r} must match {TASK_ID_RE.pattern}")
    elif not task_id.startswith("oa-pub-"):
        issues.append(
            f"task_id {task_id!r} is a non-public prefix; "
            "public_benchmark rows must be oa-pub-*")
    if row.get("tier") not in oa.TIERS:
        issues.append(f"tier {row.get('tier')!r} not one of {oa.TIERS}")
    family = row.get("family")
    if not isinstance(family, str) or family not in oa.FAMILY_SPECS:
        issues.append(f"family {family!r} not a known OptBench-Apple family")
    variant = row.get("variant")
    if not _is_nonneg_int(variant) or variant > 2:
        issues.append(f"variant {variant!r} must be an int in 0..2")
    if not isinstance(row.get("regime"), str) or not row["regime"]:
        issues.append("regime must be a non-empty string")

    inputs, dtypes = row.get("inputs"), row.get("dtypes")
    if not isinstance(inputs, list) or not inputs or not all(isinstance(i, str) for i in inputs):
        issues.append("inputs must be a non-empty list of strings")
    if not isinstance(dtypes, list) or not dtypes or not all(isinstance(d, str) for d in dtypes):
        issues.append("dtypes must be a non-empty list of strings")
    shapes = None
    try:
        shapes = json.loads(row.get("shapes_json") or "")
    except (TypeError, json.JSONDecodeError):
        shapes = None
    if not isinstance(shapes, list):
        # also a bare "{}" / "3" / "\"x\"" that parses but is not a list:
        # the old check silently validated such a row
        issues.append("shapes_json must be a JSON list of int lists")
    elif isinstance(inputs, list) and isinstance(dtypes, list):
        if not (len(inputs) == len(dtypes) == len(shapes)):
            issues.append(
                f"inputs/dtypes/shapes arity mismatch: {len(inputs)}/{len(dtypes)}/{len(shapes)}"
            )
        elif not all(
            isinstance(s, list) and s and all(isinstance(d, int) and d >= 1 for d in s)
            for s in shapes
        ):
            issues.append("shapes_json: every shape must be a non-empty list of ints >= 1")

    for key in ("tolerance", "min_speedup", "vram_mult"):
        if not _is_nonneg_num(row.get(key)) or row.get(key) == 0:
            issues.append(f"{key} must be a positive number")
    for key in ("spec", "prompt", "ref_impl", "bench_impl"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            issues.append(f"{key} must be a non-empty string")
    for key in ("ref_impl", "bench_impl"):
        if isinstance(row.get(key), str) and "def forward(" not in row[key]:
            issues.append(f"{key} must define def forward(")
    if not isinstance(row.get("input_meta"), dict):
        issues.append("input_meta must be an object")
    if row.get("split") != oa.PUBLIC_SPLIT:
        issues.append(f"split {row.get('split')!r} must be {oa.PUBLIC_SPLIT!r}")
    return issues


def validate_result_row(row: Mapping[str, Any]) -> list[str]:
    """Issues with one solver-run receipt row (#15615 accounting fields):
    ``solved``/``verdict``, token counts, and wall-clock solve time."""
    issues: list[str] = []
    task_id = row.get("task_id")
    if not isinstance(task_id, str) or not TASK_ID_RE.match(task_id):
        issues.append(f"task_id {task_id!r} must match {TASK_ID_RE.pattern}")
    if "solved" in row:
        if not isinstance(row["solved"], bool):
            issues.append("solved must be a bool")
    elif row.get("verdict") not in ("pass", "fail", "skip", "SKIP", "INCONCLUSIVE"):
        issues.append("row needs a bool 'solved' or a verdict in pass/fail/skip")
    for key in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens"):
        if key in row and not _is_nonneg_int(row[key]):
            issues.append(f"{key} must be a non-negative int")
    if "prompt_tokens" in row and "completion_tokens" in row and "total_tokens" in row:
        if all(_is_nonneg_int(row[k]) for k in
               ("prompt_tokens", "completion_tokens", "total_tokens")) and (
            row["total_tokens"] < row["prompt_tokens"] + row["completion_tokens"]
        ):
            issues.append("total_tokens must cover prompt_tokens + completion_tokens")
    for key in ("wall_s", "gen_s"):
        if key in row and not _is_nonneg_num(row[key]):
            issues.append(f"{key} (solve wall-clock) must be a non-negative number")
    return issues


def validate_public_jsonl(path: str | Path) -> dict[str, Any]:
    """Replay-validate an exported JSONL: schema per row AND row-for-row
    identity with the canonical pinned table. Fail-closed on any drift."""
    issues: list[str] = []
    rows: list[dict[str, Any]] = []
    p = Path(path)
    try:
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                issues.append(f"line {n}: invalid JSON ({exc.msg})")
                continue
            if not isinstance(row, dict):
                issues.append(f"line {n}: row is not a JSON object ({type(row).__name__})")
                continue
            rows.append(row)
    except OSError as exc:
        return {"schema": SCHEMA, "ok": False, "issues": [f"cannot read {p}: {exc}"],
                "rows": 0}

    for n, row in enumerate(rows, start=1):
        for issue in validate_task_row(row):
            issues.append(f"row {n} ({row.get('task_id', '?')}): {issue}")

    ids = [r["task_id"] for r in rows if isinstance(r.get("task_id"), str)]
    if len(ids) != len(set(ids)):
        issues.append("duplicate task_id values in export")

    canonical = [t.to_public_row() for t in oa.load_tasks_apple()]
    canon_by_id = {r["task_id"]: r for r in canonical}
    for row in rows:
        task_id = row.get("task_id")
        ref = canon_by_id.get(task_id) if isinstance(task_id, str) else None
        if ref is None:
            continue  # already flagged by the schema checks
        if row != ref:
            diff = sorted(k for k in set(row) | set(ref) if row.get(k) != ref.get(k))
            issues.append(f"row {row['task_id']} differs from the pinned table in: {diff}")
    missing = sorted(set(canon_by_id) - set(ids))
    if missing:
        issues.append(f"export is missing {len(missing)} canonical tasks: {missing[:5]}...")

    return {
        "schema": SCHEMA,
        "ok": not issues,
        "issues": issues,
        "rows": len(rows),
        "sha256": _sha256(p) if p.is_file() else None,
        "manifest_sha256": oa.manifest_sha256(),
    }


# ---------------------------------------------------------------------------
# Dataset card
# ---------------------------------------------------------------------------

def build_dataset_card(
    tasks: Sequence[oa.TaskApple],
    *,
    data_sha256: str,
    manifest_sha256: str,
    parquet_num_bytes: int | None = None,
) -> str:
    """Deterministic README.md dataset card for joshuaswarren/OptBench-Apple."""
    tier_counts = {tier: sum(1 for t in tasks if t.tier == tier) for tier in oa.TIERS}
    splits_yaml = (
        f"  splits:\n  - {{name: public_benchmark, num_examples: {len(tasks)}"
        + (f", num_bytes: {parquet_num_bytes}}}" if parquet_num_bytes is not None else "}")
    )
    tier_table = "\n".join(
        f"| `{tier}` | {tier_counts[tier]} |" for tier in oa.TIERS
    )
    card = f"""---
license: {LICENSE_ID}
pretty_name: OptBench-Apple
task_categories:
- text-generation
tags:
- code
- benchmark
- gpu-kernels
- llm-inference
- kernel-optimization
- apple-silicon
- metal
- mlx
size_categories:
- n<1K
configs:
- config_name: public_benchmark
  data_files:
  - split: public_benchmark
    path: data/{PARQUET_NAME}
dataset_info:
{_FEATURES_YAML}
{splits_yaml}
---

# OptBench-Apple

{oa.OPTBENCH_APPLE_VERSION}: **{len(tasks)} Apple Silicon kernel-optimization
tasks** for local LLM inference on unified-memory Macs (M1 through M5):
{len(oa.FAMILY_SPECS)} operator families across {len(oa.TIERS)} architectural
tiers, 3 shape variants each (including unaligned and odd shapes). Each task
ships a self-contained prompt, a naive reference implementation (`ref_impl`),
and a timing-correct baseline (`bench_impl`); a submission wins only when it
is numerically exact (strict `tolerance` parity) AND at least `min_speedup`x
faster than the baseline on real Apple Silicon GPU timing (PyTorch MPS).

This is the Apple Silicon sibling of
[joshuaswarren/OptBench-v5](https://huggingface.co/datasets/joshuaswarren/OptBench-v5).
Where OptBench-v5 targets CUDA decode/prefill kernels, OptBench-Apple targets
the workloads that actually bottleneck on Apple Silicon: unified-memory
decode bandwidth (packed INT4/NVFP4 GEMV, quantized-KV attention), hybrid
linear-attention recurrences (GDN, RWKV, SSD), attention topologies MPS has
no fused path for (GQA, MLA compressed KV, sliding-window sinks, speculative
trees), MoE routed decode, low-bit KV/weight layouts, and multi-op fusion.

## Layout

| Path | Contents |
|---|---|
| `data/{PARQUET_NAME}` | canonical HF table (`datasets.load_dataset` target) |
| `data/public_benchmark.jsonl` | one frozen task row per line (the eval index) |
| `tasks/<task_id>/meta.json` | typed task metadata (shapes, dtypes, tolerance) |
| `tasks/<task_id>/prompt.md` | the exact solver prompt |
| `tasks/<task_id>/ref_impl.py` | naive reference forward() |
| `tasks/<task_id>/bench_impl.py` | baseline being beaten |
| `LICENSE` | Apache-2.0 license text |
| `MANIFEST.json` | sha256 over every file in this repo |

The parquet `input_meta` column is a JSON string (keys vary per operator
family, so no fixed struct can express it); the JSONL index keeps the raw
object.

## Tiers

| Tier | Tasks |
|---|---|
{tier_table}

## Run receipts

Solver runs are reported per task with `solved`, `prompt_tokens`,
`completion_tokens`, `reasoning_tokens`, `total_tokens` (**tokens to solve**),
`wall_s` (**wall-clock solve time**) and `gen_s`; summaries aggregate to
`total_tokens_to_solve` so models compare on *total tokens needed to solve*,
not raw tok/s.

## Integrity

- Public manifest SHA-256: `{manifest_sha256}`
- `public_benchmark.jsonl` SHA-256: `{data_sha256}`
- The private confirmation split (`oa-cfm-*`) is **never** part of this
  dataset; every row here is `split == "public_benchmark"`.

## License

Apache-2.0.
"""
    return card


# ---------------------------------------------------------------------------
# Multi-file export
# ---------------------------------------------------------------------------

def export_hf_dataset(
    out_dir: str | Path,
    tasks: Sequence[oa.TaskApple] | None = None,
    *,
    validate: bool = True,
) -> dict[str, Any]:
    """Write the publish-ready HF layout and return a receipt."""
    tasks = list(tasks if tasks is not None else oa.load_tasks_apple())
    out = Path(out_dir)
    data_dir, task_root = out / "data", out / "tasks"
    # MANIFEST.json below hashes every file under ``out``, so a reused
    # staging dir must not carry anything from an earlier export: a stale
    # task dir (a renamed/removed task) or a stray data file would ship to
    # the hub next to the fresh split while every check stays green.
    if task_root.is_dir():
        stale = sorted(p.name for p in task_root.iterdir()
                       if p.name not in {t.task_id for t in tasks})
        if stale:
            raise ValueError(
                f"{task_root} holds {len(stale)} entries outside this export "
                f"(e.g. {stale[:3]}); stage from a clean directory")
    if data_dir.is_dir():
        strays = sorted(p.name for p in data_dir.iterdir()
                        if p.name not in ("public_benchmark.jsonl", PARQUET_NAME))
        if strays:
            raise ValueError(
                f"{data_dir} holds unexpected files {strays[:3]}; "
                "stage from a clean directory")
    data_dir.mkdir(parents=True, exist_ok=True)
    task_root.mkdir(parents=True, exist_ok=True)

    jsonl_path = data_dir / "public_benchmark.jsonl"
    oa.export_public_jsonl(tasks, jsonl_path)
    _write_parquet(tasks, data_dir / PARQUET_NAME)
    (out / "LICENSE").write_text(_APACHE_2)

    for t in tasks:
        tdir = task_root / t.task_id
        tdir.mkdir(parents=True, exist_ok=True)
        row = t.to_public_row()
        meta = {k: row[k] for k in row if k not in ("prompt", "ref_impl", "bench_impl")}
        meta["files"] = list(TASK_FILE_SET)
        (tdir / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        (tdir / "prompt.md").write_text(row["prompt"] + "\n")
        (tdir / "ref_impl.py").write_text(row["ref_impl"])
        (tdir / "bench_impl.py").write_text(row["bench_impl"])

    data_sha = _sha256(jsonl_path)
    parquet_path = data_dir / PARQUET_NAME
    card = build_dataset_card(tasks, data_sha256=data_sha,
                              manifest_sha256=oa.manifest_sha256(tasks),
                              parquet_num_bytes=parquet_path.stat().st_size)
    (out / "README.md").write_text(card)

    manifest: dict[str, Any] = {"schema": SCHEMA, "repo": HF_REPO, "files": {}}
    for f in sorted(out.rglob("*")):
        if f.is_file() and f.name != "MANIFEST.json":
            manifest["files"][str(f.relative_to(out))] = _sha256(f)
    manifest["tasks"] = len(tasks)
    manifest["manifest_sha256"] = oa.manifest_sha256(tasks)
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    receipt: dict[str, Any] = {
        "schema": SCHEMA,
        "out_dir": str(out),
        "tasks": len(tasks),
        "data_sha256": data_sha,
        "manifest_sha256": manifest["manifest_sha256"],
        "files": len(manifest["files"]),
    }
    if validate:
        check = validate_public_jsonl(jsonl_path)
        receipt["validation_ok"] = check["ok"]
        receipt["issues"] = check["issues"]
    return receipt


# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="OptBench-Apple HF dataset packager")
    ap.add_argument("--export", type=Path, metavar="DIR",
                    help="write the multi-file HF dataset layout into DIR")
    ap.add_argument("--validate", type=Path, metavar="JSONL",
                    help="validate a public_benchmark.jsonl against schema + pinned table")
    args = ap.parse_args(argv)

    if args.export:
        rec = export_hf_dataset(args.export)
        print(json.dumps(rec, indent=2))
        return 0 if rec.get("validation_ok", True) else 1

    if args.validate:
        rec = validate_public_jsonl(args.validate)
        print(json.dumps(rec, indent=2))
        return 0 if rec["ok"] else 1

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
