#!/usr/bin/env python3
"""OptBench-v5 Hugging Face dataset packager (#15594, #15615).

Three responsibilities on top of the frozen 180-task public split in
``optbench_v5.py``:

1. **Schema validator** — ``validate_task_row`` checks every public-benchmark
   JSONL row against the OptBench-v5 schema (typed fields, tier/family
   enums, shape/dtype arity, split firewall) and ``validate_result_row``
   checks a solver-run receipt row (``total_tokens`` = the
   tokens-to-solve measure, ``wall_s`` = wall-clock solve time).
   ``validate_public_jsonl`` goes further: it replays the canonical table and
   requires the exported file to be row-for-row identical, so a publish gate
   can prove the artifact *is* the pinned manifest.

2. **Multi-file export** — ``export_hf_dataset`` lays the dataset out the way
   a HF datasets repo wants it: one ``data/public_benchmark.jsonl`` index plus
   a ``tasks/<task_id>/`` directory per task carrying ``meta.json``,
   ``prompt.md``, ``ref_impl.py`` and ``bench_impl.py``, plus a
   ``MANIFEST.json`` sha256 receipt over every emitted file.

3. **Dataset-card builder** — ``build_dataset_card`` emits the ``README.md``
   card (YAML frontmatter + body) deterministically: same tasks in, same
   bytes out.

Usage:
    python3 scripts/optbench_v5_hf.py --export /tmp/optbench-v5
    python3 scripts/optbench_v5_hf.py --validate /tmp/optbench-v5/data/public_benchmark.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optbench_v5 as v5  # noqa: E402

SCHEMA = "optbench-v5-hf/1"
HF_REPO = "joshuaswarren/OptBench-v5"
LICENSE_ID = "apache-2.0"
TASK_ID_RE = re.compile(r"^v5-pub-\d{3}$")
TASK_FILE_SET = ("meta.json", "prompt.md", "ref_impl.py", "bench_impl.py")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_nonneg_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and val >= 0


def _is_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------

def validate_task_row(row: Mapping[str, Any]) -> list[str]:
    """Issues with one ``public_benchmark`` JSONL row; [] means valid."""
    issues: list[str] = []
    task_id = row.get("task_id")
    if not isinstance(task_id, str) or not TASK_ID_RE.match(task_id):
        issues.append(f"task_id {task_id!r} must match {TASK_ID_RE.pattern}")
    if row.get("tier") not in v5.TIERS:
        issues.append(f"tier {row.get('tier')!r} not one of {v5.TIERS}")
    family = row.get("family")
    if not isinstance(family, str) or family not in v5.FAMILY_SPECS:
        issues.append(f"family {family!r} not a known OptBench-v5 family")
    variant = row.get("variant")
    if not _is_nonneg_int(variant) or variant > 5:
        issues.append(f"variant {variant!r} must be an int in 0..5")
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
        issues.append("shapes_json must be a JSON list of int lists")
    if isinstance(shapes, list) and isinstance(inputs, list) and isinstance(dtypes, list):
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
    if row.get("split") != v5.PUBLIC_SPLIT:
        issues.append(f"split {row.get('split')!r} must be {v5.PUBLIC_SPLIT!r}")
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
        if _is_nonneg_int(row["total_tokens"]) and (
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
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                issues.append(f"line {n}: invalid JSON ({exc.msg})")
    except OSError as exc:
        return {"schema": SCHEMA, "ok": False, "issues": [f"cannot read {p}: {exc}"],
                "rows": 0}

    for n, row in enumerate(rows, start=1):
        for issue in validate_task_row(row):
            issues.append(f"row {n} ({row.get('task_id', '?')}): {issue}")

    ids = [r.get("task_id") for r in rows]
    if len(ids) != len(set(ids)):
        issues.append("duplicate task_id values in export")

    canonical = [t.to_public_row() for t in v5.load_tasks_v5()]
    canon_by_id = {r["task_id"]: r for r in canonical}
    for row in rows:
        ref = canon_by_id.get(row.get("task_id"))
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
        "manifest_sha256": v5.manifest_sha256(),
    }


# ---------------------------------------------------------------------------
# Dataset card
# ---------------------------------------------------------------------------

_FEATURES_YAML = """\
  features:
  - {name: task_id, dtype: string}
  - {name: tier, dtype: string}
  - {name: family, dtype: string}
  - {name: variant, dtype: int32}
  - {name: regime, dtype: string}
  - {name: inputs, dtype: 'list[string]'}
  - {name: dtypes, dtype: 'list[string]'}
  - {name: shapes_json, dtype: string}
  - {name: tolerance, dtype: float64}
  - {name: min_speedup, dtype: float64}
  - {name: vram_mult, dtype: float64}
  - {name: spec, dtype: string}
  - {name: prompt, dtype: string}
  - {name: ref_impl, dtype: string}
  - {name: bench_impl, dtype: string}
  - {name: input_meta, dtype: struct}
  - {name: split, dtype: string}
  splits:
  - {name: public_benchmark, num_examples: 180}"""


def build_dataset_card(
    tasks: Sequence[v5.TaskV5],
    *,
    data_sha256: str,
    manifest_sha256: str,
) -> str:
    """Deterministic README.md dataset card for joshuaswarren/OptBench-v5."""
    tier_counts = {tier: sum(1 for t in tasks if t.tier == tier) for tier in v5.TIERS}
    tier_table = "\n".join(
        f"| `{tier}` | {tier_counts[tier]} |" for tier in v5.TIERS
    )
    card = f"""---
license: {LICENSE_ID}
pretty_name: OptBench-v5
task_categories:
- text-generation
tags:
- code
- benchmark
- gpu-kernels
- llm-inference
- kernel-optimization
size_categories:
- n<1K
configs:
- config_name: public_benchmark
  data_files: data/public_benchmark.jsonl
dataset_info:
{_FEATURES_YAML}
---

# OptBench-v5

{v5.OPTBENCH_V5_VERSION}: **{len(tasks)} production GPU kernel tasks** for local
LLM-inference workloads — {len(v5.FAMILY_SPECS)} operator families across
{len(v5.TIERS)} architectural tiers, 6 shape variants each (including unaligned
and odd shapes). Each task ships a self-contained prompt, a naive reference
implementation (`ref_impl`), and a timing-correct baseline (`bench_impl`); a
submission wins only when it is numerically exact (strict `tolerance` parity)
AND at least `min_speedup`x faster than the baseline on real GPU timing.

## Layout

| Path | Contents |
|---|---|
| `data/public_benchmark.jsonl` | one frozen task row per line (the eval index) |
| `tasks/<task_id>/meta.json` | typed task metadata (shapes, dtypes, tolerance) |
| `tasks/<task_id>/prompt.md` | the exact solver prompt |
| `tasks/<task_id>/ref_impl.py` | naive reference forward() |
| `tasks/<task_id>/bench_impl.py` | baseline being beaten |
| `MANIFEST.json` | sha256 over every file in this repo |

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
- The private confirmation split (`v5-cfm-*`) is **never** part of this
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
    tasks: Sequence[v5.TaskV5] | None = None,
    *,
    validate: bool = True,
) -> dict[str, Any]:
    """Write the publish-ready HF layout and return a receipt."""
    tasks = list(tasks if tasks is not None else v5.load_tasks_v5())
    out = Path(out_dir)
    data_dir, task_root = out / "data", out / "tasks"
    data_dir.mkdir(parents=True, exist_ok=True)
    task_root.mkdir(parents=True, exist_ok=True)

    jsonl_path = data_dir / "public_benchmark.jsonl"
    v5.export_public_jsonl(tasks, jsonl_path)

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
    card = build_dataset_card(tasks, data_sha256=data_sha,
                              manifest_sha256=v5.manifest_sha256(tasks))
    (out / "README.md").write_text(card)

    manifest: dict[str, Any] = {"schema": SCHEMA, "repo": HF_REPO, "files": {}}
    for f in sorted(out.rglob("*")):
        if f.is_file() and f.name != "MANIFEST.json":
            manifest["files"][str(f.relative_to(out))] = _sha256(f)
    manifest["tasks"] = len(tasks)
    manifest["manifest_sha256"] = v5.manifest_sha256(tasks)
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
    ap = argparse.ArgumentParser(description="OptBench-v5 HF dataset packager")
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
