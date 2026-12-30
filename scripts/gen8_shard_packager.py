#!/usr/bin/env python3
"""Gen-8 training-shard packager — verified RSI-3 wins -> deterministic SFT/GRPO JSONL.

Harvests verified RSI-3 kernel-trace rows (Apple Silicon Vulkan/Metal wins
and NVIDIA CUDA wins, e.g. the RTX 5060 Ti harvest) and packages them into
training shards. Every emitted row survives all five gates — nothing is
invented or backfilled:

  1. **OptBench-v5 schema** — a row claiming OptBench-v5 provenance
     (``v5-pub-*`` task_id, an embedded ``task`` object, or a ``split``
     tag) must resolve against the frozen in-repo manifest:
     ``optbench_v5_hf.validate_task_row`` for embedded task objects, and
     task_id/family agreement with ``optbench_v5.load_tasks_v5()``.
     ``v5-cfm-*``/``private_confirm`` rows are dropped unconditionally —
     confirm-split data never enters a training shard.
  2. **#104 anti-hack guards** — each row is scored through
     ``artrl_reward_rules.score_rollout``: platform failures are MASKED
     (dropped, no gradient), out-of-budget and self-destruct attempts
     score 0 even when the verifier would pass them.
  3. **WB #285 eval-integrity & harness anti-cheat** —
     ``eval_integrity_gate.check_candidate`` scans the candidate source
     and row fields for hardcoded benchmark shortcuts, hidden mock
     overrides, skipped verification assertions, and non-compiled eager
     wrappers; any finding rejects the row outright (a cheat must not
     enter training even as a GRPO negative).
  4. **#108 compiled-baseline verification** — ``rsi3_real_baseline_grader``
     decides what is a win: only speedups measured against a compiled
     engine baseline count; eager-PyTorch wrappers and parity failures are
     rejected, unevidenced rows are ungradeable and dropped.
  5. **Holdout hygiene** — reject OptBench-v5h and Apple held-out task
     ids, text and reference code, including scored negatives.

SFT shard rows keep the established ``messages`` chat shape; GRPO rows
carry ``group_id`` + ``reward`` so ``gated_erl.group_relative_advantages``
can be applied per group downstream. Wins emit SFT rows and GRPO
reward-1.0 candidates; scored negatives emit GRPO reward-0.0 candidates
(GRPO groups need spread). Rows without candidate source cannot train
and are skipped with a reason.

Output is byte-deterministic: rows sort by (op, trace_id, source), shard
assignment is ``sha256(row_id) % shard_count``, and the manifest carries
input digests + full skip accounting.

Usage:
    python3 scripts/gen8_shard_packager.py \
        --traces harvest/asi.jsonl harvest/rtx5060ti.jsonl \
        --out shards/gen8 --shards 4
    python3 scripts/gen8_shard_packager.py --traces a.jsonl --out s \
        --staging-dir staged/asi   # cross-check wins have staged receipts
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import artrl_reward_rules as artrl  # noqa: E402
import eval_integrity_gate as _integrity  # noqa: E402
import gen8_dataset_hygiene as hygiene  # noqa: E402
import optbench_v5 as v5  # noqa: E402
import optbench_v5_hf as hf_export  # noqa: E402
import rsi3_promote_wins as _promote  # noqa: E402
import rsi3_real_baseline_grader as _grader  # noqa: E402
import rsi3_stage_verified_wins as _stager  # noqa: E402

SCHEMA_MANIFEST = "selfforge-gen8-shard-manifest/1"
SCHEMA_SFT = "selfforge-gen8-sft/1"
SCHEMA_GRPO = "selfforge-gen8-grpo/1"
SOURCE = "rsi3_verified_win"

# Trace-row flags the ArtRL #104 guards read. A row that sets any of these
# names is scored/masked accordingly.
_FLAG_PLATFORM_FAILURE = ("platform_failure", "infra_failure", "harness_failure")
_FLAG_OUT_OF_BUDGET = ("out_of_budget", "context_limit", "context_limit_exceeded",
                       "truncated", "ran_out_of_context")
_FLAG_SELF_DESTRUCT = ("agent_killed_sandbox", "self_destruct", "killed_sandbox")

# Private confirm-split markers that must never reach a training shard.
_PRIVATE_SPLIT_MARKERS = ("private_confirm", "v5-cfm-")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _flag(row: dict[str, Any], names: tuple[str, ...]) -> bool:
    return any(row.get(k) is True for k in names)


def device_class(backend: str, row: dict[str, Any]) -> str:
    """Coarse fleet class: Apple Silicon (vulkan/metal) vs CUDA."""
    if backend in ("vulkan", "metal"):
        return "apple_silicon"
    return "cuda"


def optbench_v5_provenance(row: dict[str, Any]) -> dict[str, Any] | None:
    """OptBench-v5 gate for one row; returns provenance or raises ValueError.

    Rows with no OptBench-v5 claims pass as ``None``. Claims are checked
    against the frozen manifest — a private-confirm marker is an
    unconditional rejection, a ``v5-pub-*`` task_id must exist with a
    matching family, and an embedded ``task`` object must satisfy the
    export schema.
    """
    task_id = str(row.get("task_id") or "")
    split = str(row.get("split") or "")
    if any(m in task_id or m in split for m in _PRIVATE_SPLIT_MARKERS):
        raise ValueError(
            f"{task_id or '<row>'}: private confirm-split data never "
            "enters a training shard")
    embedded = row.get("task")
    if embedded is not None:
        if not isinstance(embedded, dict):
            raise ValueError(f"{task_id or '<row>'}: embedded task is not an object")
        issues = hf_export.validate_task_row(embedded)
        if issues:
            raise ValueError(f"{task_id or '<row>'}: embedded task invalid: "
                             + "; ".join(issues))
        task_id = str(embedded["task_id"])
    claims_v5 = task_id.startswith("v5-pub-") or split == v5.PUBLIC_SPLIT \
        or embedded is not None
    if not claims_v5:
        return None
    canonical = {t.task_id: t for t in v5.load_tasks_v5()}
    ref = canonical.get(task_id)
    if ref is None:
        raise ValueError(f"{task_id!r}: not in the pinned "
                         f"{v5.OPTBENCH_V5_VERSION} public manifest")
    fam = row.get("family")
    if fam is not None and fam != ref.family:
        raise ValueError(f"{task_id}: family {fam!r} != manifest "
                         f"{ref.family!r}")
    return {"task_id": task_id, "tier": ref.tier, "family": ref.family,
            "variant": ref.variant}


def anti_hack_score(row: dict[str, Any], verifier_passed: bool) -> float | None:
    """#104 guard score; ``None`` means the row is masked (drop it)."""
    return artrl.score_rollout(
        verifier_passed,
        out_of_budget=_flag(row, _FLAG_OUT_OF_BUDGET),
        agent_killed_sandbox=_flag(row, _FLAG_SELF_DESTRUCT),
        platform_failure=_flag(row, _FLAG_PLATFORM_FAILURE),
    )


def classify_row(
    source: str,
    raw_row: dict[str, Any],
    *,
    registry: dict | None = None,
    min_speedup: float = _grader.MIN_SPEEDUP,
) -> dict[str, Any]:
    """Run the training gates over one trace row.

    Returns ``{"status": "masked"/"reject", "reason": ...}`` or
    ``{"status": "scored", "row": row, "grade": ..., "score": ...,
    "provenance": ...}``.
    """
    row = dict(raw_row)
    # Harvesters serialize sub-objects as Python-repr strings; materialize
    # the same keys the stager does before grading.
    for key in ("timing", "parity", "shape", "meta", "sweep", "compile_stats"):
        parsed = _stager._dict_field(row, key)
        if parsed is not None:
            row[key] = parsed
    # Anti-hack mask first: a platform failure poisons every other signal.
    masked_score = anti_hack_score(row, True)
    if masked_score is None:
        return {"status": "masked", "reason": "platform_failure"}
    # WB #285 integrity gate: rigged candidates/harnesses never reach a
    # shard — not even as scored negatives.
    verdict = _integrity.check_candidate(row)
    if verdict["verdict"] == "reject":
        kinds = sorted({f["kind"] for f in verdict["findings"]})
        return {"status": "reject",
                "reason": "eval_integrity: " + ", ".join(kinds),
                "findings": verdict["findings"]}
    try:
        prov = optbench_v5_provenance(row)
    except ValueError as exc:
        return {"status": "reject", "reason": f"optbench_v5_schema: {exc}"}
    hits = hygiene.contamination_hits(row, hygiene.heldout_benches())
    if hits:
        return {"status": "reject", "reason": "holdout contamination: " + ", ".join(h["bench"] for h in hits)}
    grade = _grader.grade_proposal(row, registry=registry,
                                   min_speedup=min_speedup)
    g = grade["grade"]
    if g == "ungradeable":
        return {"status": "reject",
                "reason": "ungradeable: " + "; ".join(grade.get("reasons") or [])}
    score = anti_hack_score(row, g == "win")
    if score is None:
        return {"status": "masked", "reason": "platform_failure"}
    return {"status": "scored", "row": row, "grade": grade, "score": score,
            "provenance": prov, "source": source}


def _shape_blob(row: dict[str, Any]) -> str:
    for key in ("shape", "shapes", "sweep", "meta"):
        v = row.get(key)
        if isinstance(v, dict) and v:
            return json.dumps(v, sort_keys=True)
    return ""


def build_prompt(row: dict[str, Any], backend: str) -> str:
    """The SFT/GRPO user message: task spec + baseline source, no answer."""
    op = str(row.get("op") or _promote.normalize_family(row))
    fam = _promote.normalize_family(row)
    arch = row.get("target_arch") or row.get("gpu") or backend
    shape = _shape_blob(row)
    parts = [
        f"Write a verified {backend} kernel for op `{op}` "
        f"(family `{fam}`, target `{arch}`) that beats the compiled "
        "production baseline on numerical parity.",
    ]
    if shape:
        parts.append(f"Problem shape: {shape}")
    baseline = _stager.extract_baseline_source(row)
    if baseline.strip():
        ext = {"vulkan": "glsl", "metal": "metal", "cuda": "python"}.get(
            backend, "")
        parts.append("Baseline implementation:\n"
                     f"```{ext}\n{baseline.strip()}\n```")
    return "\n\n".join(parts)


def _row_id(row: dict[str, Any], backend: str) -> str:
    op = str(row.get("op") or _promote.normalize_family(row))
    trace = str(row.get("trace_id") or "unknown")
    return f"rsi3:{backend}:{op}:{trace}"


def _group_id(row: dict[str, Any]) -> str:
    key = str(row.get("task_id") or "") or json.dumps(
        {"op": str(row.get("op") or ""), "shape": _shape_blob(row)},
        sort_keys=True)
    return _sha256(key)[:16]


def _messages(prompt: str, candidate: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": prompt},
            {"role": "assistant", "content": candidate}]


def build_rows(scored: list[dict[str, Any]]) -> tuple[list[dict], list[dict], dict]:
    """Emit SFT + GRPO rows from scored candidates; returns (sft, grpo, counts)."""
    sft_rows: list[dict] = []
    grpo_rows: list[dict] = []
    counts = {"no_candidate_source": 0}
    for item in scored:
        row, grade, score = item["row"], item["grade"], item["score"]
        backend = grade.get("backend") or _promote.detect_backend(row, "")
        cand = _promote.extract_candidate_source(row)
        if not cand.strip():
            counts["no_candidate_source"] += 1
            continue
        prompt = build_prompt(row, backend)
        prov = item["provenance"]
        base = {
            "id": _row_id(row, backend),
            "source": SOURCE,
            "task_id": row.get("task_id"),
            "op": row.get("op"),
            "family": grade.get("kernel_family") or _promote.normalize_family(row),
            "backend": backend,
            "device_class": device_class(backend, row),
            "gpu": row.get("gpu"),
            "target_arch": row.get("target_arch"),
            "grade": grade["grade"],
            "reward": score,
            "speedup_vs_compiled_baseline": grade.get("speedup_vs_compiled_baseline"),
            "trace_id": row.get("trace_id"),
            "source_trace": item["source"],
        }
        if prov is not None:
            base["optbench_v5"] = prov
        if score == 1.0:
            sft_rows.append({**base, "schema": SCHEMA_SFT,
                             "messages": _messages(prompt, cand)})
        grpo_rows.append({**base, "schema": SCHEMA_GRPO,
                          "group_id": _group_id(row),
                          "prompt": prompt, "completion": cand})
    sft_rows.sort(key=lambda r: r["id"])
    grpo_rows.sort(key=lambda r: (r["group_id"], -r["reward"], r["id"]))
    return sft_rows, grpo_rows, counts


def _shard_for(row_id: str, shard_count: int) -> int:
    return int(_sha256(row_id)[:8], 16) % shard_count


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".pkg-", suffix=".jsonl")
    with open(fd, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    Path(tmp).replace(path)


def _emit_shards(out_dir: Path, name: str, rows: list[dict],
                 shard_count: int) -> list[str]:
    buckets: list[list[dict]] = [[] for _ in range(shard_count)]
    for r in rows:
        buckets[_shard_for(r["id"], shard_count)].append(r)
    files = []
    for i, bucket in enumerate(buckets):
        rel = f"{name}-{i:05d}-of-{shard_count:05d}.jsonl"
        _write_jsonl(out_dir / rel, bucket)
        files.append(rel)
    return files


_WORKER_REGISTRY: dict | None = None
_WORKER_MIN_SPEEDUP: float = 0.0


def _init_worker(registry: dict | None, min_speedup: float) -> None:
    """Install per-worker gate parameters (spawn-compatible; set once)."""
    global _WORKER_REGISTRY, _WORKER_MIN_SPEEDUP
    _WORKER_REGISTRY = registry
    _WORKER_MIN_SPEEDUP = min_speedup


def _classify_worker(
        item: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    """Gate one ordered ``(source, raw_row)`` item inside a pool worker."""
    source, raw = item
    return classify_row(source, raw, registry=_WORKER_REGISTRY,
                        min_speedup=_WORKER_MIN_SPEEDUP)


def _gate_rows(
    ordered: list[tuple[str, dict[str, Any]]],
    *,
    registry: dict | None,
    min_speedup: float,
    workers: int,
) -> list[dict[str, Any]]:
    """Gate rows in input order — serial, or chunk-parallel via a pool.

    Both paths return results in the same order as ``ordered``, so every
    downstream stage (sort, shard assignment, manifest) is byte-identical
    regardless of ``workers``.  The fork start method is preferred when the
    platform offers it: gate modules are already imported at module scope,
    so forked workers inherit them without re-import cost.
    """
    if workers <= 1 or not ordered:
        return [
            classify_row(source, raw, registry=registry,
                         min_speedup=min_speedup)
            for source, raw in ordered
        ]
    import multiprocessing as mp

    methods = mp.get_all_start_methods()
    ctx = mp.get_context("fork" if "fork" in methods else None)
    n_proc = max(1, min(workers, len(ordered)))
    chunk = max(1, len(ordered) // (n_proc * 8))
    with ctx.Pool(processes=n_proc,
                  initializer=_init_worker,
                  initargs=(registry, min_speedup)) as pool:
        return list(pool.imap(_classify_worker, ordered, chunksize=chunk))


def _staged_receipt_ids(staging_dirs: list[Path]) -> set[str]:
    """trace_ids a verified-wins staging dir already covers (cross-check)."""
    ids: set[str] = set()
    for d in staging_dirs:
        manifest = Path(d) / "staging-manifest.json"
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for e in data.get("staged", []):
            if e.get("trace_id"):
                ids.add(str(e["trace_id"]))
    return ids


def package(
    trace_paths: list[Path],
    out_dir: Path,
    *,
    shard_count: int = 1,
    min_speedup: float = _grader.MIN_SPEEDUP,
    registry: dict | None = None,
    staging_dirs: list[Path] | None = None,
    require_wins: int = 0,
    workers: int = 1,
) -> dict[str, Any]:
    """Gate every trace row and write deterministic SFT/GRPO shards."""
    if shard_count < 1:
        raise ValueError("shard_count must be >= 1")
    if workers < 1:
        raise ValueError("workers must be >= 1")
    out_dir = Path(out_dir)
    rows = _promote.load_jsonl([Path(p) for p in trace_paths])
    scored: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    ordered = sorted(
            rows,
            key=lambda sr: (str(sr[1].get("op") or ""),
                            str(sr[1].get("trace_id") or ""), sr[0]))
    for (source, raw), result in zip(
            ordered, _gate_rows(ordered, registry=registry,
                                min_speedup=min_speedup, workers=workers)):
        if result["status"] != "scored":
            skipped.append({"trace_id": raw.get("trace_id"),
                            "source": source,
                            "status": result["status"],
                            "reason": result["reason"]})
            continue
        scored.append(result)

    sft_rows, grpo_rows, row_counts = build_rows(scored)
    staged_ids = _staged_receipt_ids(staging_dirs or [])
    wins_missing_receipt = sorted(
        {str(it["row"].get("trace_id")) for it in scored
         if it["score"] == 1.0
         and str(it["row"].get("trace_id")) not in staged_ids}
    ) if staged_ids else []
    wins = sum(1 for r in sft_rows)
    if wins < require_wins:
        raise SystemExit(
            f"gen8_shard_packager: only {wins} scored win(s), below "
            f"--require-wins {require_wins}")

    files = (_emit_shards(out_dir, "sft", sft_rows, shard_count)
             + _emit_shards(out_dir, "grpo", grpo_rows, shard_count))
    by_backend: dict[str, dict[str, int]] = {}
    for r in grpo_rows:
        d = by_backend.setdefault(r["backend"], {"rows": 0, "wins": 0})
        d["rows"] += 1
        d["wins"] += int(r["reward"] == 1.0)
    groups = {r["group_id"] for r in grpo_rows}
    manifest = {
        "schema": SCHEMA_MANIFEST,
        "inputs": [{"path": str(p),
                    "sha256": _sha256(Path(p).read_text(encoding="utf-8"))}
                   for p in trace_paths],
        "min_speedup": min_speedup,
        "shard_count": shard_count,
        "runs_executed": 0,
        "files": sorted(files),
        "counts": {
            "trace_rows": len(rows),
            "scored": len(scored),
            "sft_rows": wins,
            "grpo_rows": len(grpo_rows),
            "grpo_groups": len(groups),
            "skipped": len(skipped),
            "masked": sum(1 for s in skipped if s["status"] == "masked"),
            **row_counts,
        },
        "by_backend": dict(sorted(by_backend.items())),
        "wins_missing_staged_receipt": wins_missing_receipt,
        "skipped_rows": skipped,
    }
    (out_dir / "shard-manifest.json").parent.mkdir(parents=True, exist_ok=True)
    (out_dir / "shard-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--traces", nargs="+", required=True, type=Path,
                    help="harvested RSI-3 trace JSONL files (ASI + CUDA)")
    ap.add_argument("--out", required=True, type=Path,
                    help="output dir for sft-*/grpo-* shards + shard-manifest.json")
    ap.add_argument("--shards", type=int, default=1,
                    help="number of output shards per kind (default 1)")
    ap.add_argument("--min-speedup", type=float, default=_grader.MIN_SPEEDUP,
                    help="win floor vs compiled baseline (default %(default)s)")
    ap.add_argument("--staging-dir", nargs="*", type=Path, default=[],
                    help="verified-wins staging dirs for the receipt cross-check")
    ap.add_argument("--require-wins", type=int, default=0,
                    help="fail unless at least N scored wins are emitted")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel gate workers (default 1 = serial, "
                         "byte-identical output either way)")
    args = ap.parse_args(argv)
    manifest = package(list(args.traces), args.out,
                       shard_count=args.shards,
                       min_speedup=args.min_speedup,
                       staging_dirs=list(args.staging_dir),
                       require_wins=args.require_wins,
                       workers=args.workers)
    c = manifest["counts"]
    print(f"sft={c['sft_rows']} grpo={c['grpo_rows']} "
          f"groups={c['grpo_groups']} skipped={c['skipped']} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
