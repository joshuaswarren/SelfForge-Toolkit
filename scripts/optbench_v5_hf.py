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
# All three OptBench-v5 splits; validate_task_row additionally enforces the
# public prefix, since it validates the public_benchmark schema.
TASK_ID_RE = re.compile(r"^v5-(?:pub|hld|cfm)-\d{3}$")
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
    elif not task_id.startswith("v5-pub-"):
        issues.append(
            f"task_id {task_id!r} is a non-public prefix; "
            "public_benchmark rows must be v5-pub-*")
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
    if all(_is_nonneg_int(row.get(key))
           for key in ("prompt_tokens", "completion_tokens", "total_tokens")):
        if row["total_tokens"] < row["prompt_tokens"] + row["completion_tokens"]:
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
                issues.append(f"line {n}: not a JSON object ({type(row).__name__})")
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

    canonical = [t.to_public_row() for t in v5.load_tasks_v5()]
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
  - {name: inputs, list: string}
  - {name: dtypes, list: string}
  - {name: shapes_json, dtype: string}
  - {name: tolerance, dtype: float64}
  - {name: min_speedup, dtype: float64}
  - {name: vram_mult, dtype: float64}
  - {name: spec, dtype: string}
  - {name: prompt, dtype: string}
  - {name: ref_impl, dtype: string}
  - {name: bench_impl, dtype: string}
  - {name: input_meta, dtype: string}
  - {name: split, dtype: string}"""


# PyArrow schema for the parquet view. `input_meta` is a heterogeneous dict in
# the JSONL eval index (keys vary per family), so the parquet column carries it
# as a JSON string; `datasets` has no free-form JSON dtype and a fixed struct
# cannot cover every family's keys.
_PARQUET_SCHEMA = {
    "task_id": "string",
    "tier": "string",
    "family": "string",
    "variant": "int32",
    "regime": "string",
    "inputs": "list<string>",
    "dtypes": "list<string>",
    "shapes_json": "string",
    "tolerance": "float64",
    "min_speedup": "float64",
    "vram_mult": "float64",
    "spec": "string",
    "prompt": "string",
    "ref_impl": "string",
    "bench_impl": "string",
    "input_meta": "string",
    "split": "string",
}

PARQUET_NAME = "test-00000-of-00001.parquet"


def _write_parquet(tasks: Sequence[v5.TaskV5], path: Path) -> None:
    """Write the canonical HF parquet shard for the public split."""
    import pyarrow as pa  # lazy: only the export path needs it
    import pyarrow.parquet as pq

    rows = []
    for t in tasks:
        row = t.to_public_row()
        row["input_meta"] = json.dumps(row.get("input_meta") or {},
                                       sort_keys=True)
        rows.append(row)
    schema = pa.schema([
        pa.field(name, pa.list_(pa.string()) if typ.startswith("list<")
                 else pa.type_for_alias(typ))
        for name, typ in _PARQUET_SCHEMA.items()
    ])
    table = pa.Table.from_pylist(rows, schema=schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


_APACHE_2 = """\
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was necessarily
      submitted. If You institute patent litigation against any entity
      (including a cross-claim or counterclaim in a lawsuit) alleging that
      the Work or any Contribution incorporated within the Work constitutes
      direct or contributory patent infringement, then any patent
      license to You under this License for that Work is terminated
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works to the same location in which
          it is provided, with or without modification; provided that
          such additional attribution notices cannot be construed as
          modifying the Work.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of such works otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your use of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, unless such Contributor
      provides the Work (and each Contributor provides its Contributions)
      on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
      either express or implied, including, without limitation, any
      warranties or conditions of TITLE, NON-INFRINGEMENT, MERCHANTABILITY,
      or FITNESS FOR A PARTICULAR PURPOSE. In no event and under no legal
      theory or other form of action, shall any Contributor be liable to
      You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as
      a result of this License or out of any breach or series thereof, of
      liability to use the Work, even if such Contributor has been advised
      of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on any
      Contributor obligation other than required by the foregoing warranty
      or conditions of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or
      FITNESS FOR A PARTICULAR PURPOSE, and then only in the manner
      permitted by the License and stated herein, provided that You
      expressly accept and agree to the terms and conditions of this
      License.

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""



def build_dataset_card(
    tasks: Sequence[v5.TaskV5],
    *,
    data_sha256: str,
    manifest_sha256: str,
    parquet_num_bytes: int | None = None,
) -> str:
    """Deterministic README.md dataset card for joshuaswarren/OptBench-v5."""
    tier_counts = {tier: sum(1 for t in tasks if t.tier == tier) for tier in v5.TIERS}
    splits_yaml = (
        f"  splits:\n  - {{name: public_benchmark, num_examples: {len(tasks)}"
        + (f", num_bytes: {parquet_num_bytes}}}" if parquet_num_bytes is not None else "}")
    )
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
  data_files:
  - split: public_benchmark
    path: data/{PARQUET_NAME}
dataset_info:
{_FEATURES_YAML}
{splits_yaml}
---

# OptBench-v5

{v5.OPTBENCH_V5_VERSION}: **{len(tasks)} production GPU kernel tasks** for local
LLM-inference workloads: {len(v5.FAMILY_SPECS)} operator families across
{len(v5.TIERS)} architectural tiers, 6 shape variants each (including unaligned
and odd shapes). Each task ships a self-contained prompt, a naive reference
implementation (`ref_impl`), and a timing-correct baseline (`bench_impl`); a
submission wins only when it is numerically exact (strict `tolerance` parity)
AND at least `min_speedup`x faster than the baseline on real GPU timing.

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
                              manifest_sha256=v5.manifest_sha256(tasks),
                              parquet_num_bytes=parquet_path.stat().st_size)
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
