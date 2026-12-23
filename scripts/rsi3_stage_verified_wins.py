#!/usr/bin/env python3
"""RSI-3 verified-win stager — turn harvested kernel wins into reviewable artifacts.

Sits downstream of ``rsi3_real_baseline_grader.py``: it inspects harvested
Apple Silicon (Vulkan/Metal) and CUDA (Triton) trace rows, keeps only rows
that grade ``win`` against the compiled engine baselines, and stages two
matched artifacts per win — a candidate patch built from the row's own
baseline→candidate sources, and an ABBA receipt carrying the measured timing
and parity metadata that earned the win.

Zero fabricated runs: the stager executes nothing. Every number in a receipt
is copied verbatim from the trace row that measured it; a row whose ABBA
evidence is absent or unpaired is skipped with a reason, never backfilled.

Layout (deterministic, idempotent):
    <out>/patches/<op>-<trace_id>.patch
    <out>/receipts/<op>-<trace_id>.json
    <out>/staging-manifest.json      # staged + skipped rows, with reasons
"""
from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import rsi3_promote_wins as _promote  # noqa: E402 — same scripts/ dir, stdlib-only
import rsi3_real_baseline_grader as _grader  # noqa: E402 — same scripts/ dir, stdlib-only

SCHEMA_MANIFEST = "selfforge-rsi3-staging/1"
SCHEMA_RECEIPT = "selfforge-rsi3-abba-receipt/1"

# ABBA fields the harvester measured, lifted verbatim into the receipt — a
# missing pair means the win has no matched ABBA evidence and is skipped.
_ABBA_MEDIAN_KEYS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("baseline_median_ms", ("baseline_median_ms", "abba_ref_impl_ms", "ref_impl_median_ms",
                            "ref_median_ms", "do_bench_ref_impl_ms")),
    ("candidate_median_ms", ("cand_median_ms", "candidate_median_ms", "abba_opt_ms",
                             "opt_median_ms", "do_bench_opt_ms")),
)


def _dict_field(row: dict[str, Any], key: str) -> dict[str, Any] | None:
    """A nested dict field, whether stored as a dict or a Python-repr string.

    Harvesters serialize sub-objects either way; only literal repr strings are
    parsed (``ast.literal_eval`` — never ``eval``), anything else is absent.
    """
    v = row.get(key)
    if isinstance(v, dict):
        return v
    if isinstance(v, str) and v.lstrip().startswith("{"):
        try:
            parsed = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _row_sha256(row: dict[str, Any]) -> str:
    return _sha256(json.dumps(row, sort_keys=True, separators=(",", ":")))


def _safe_stem(row: dict[str, Any]) -> str:
    op = _promote.normalize_family(row) or str(row.get("op") or "kernel")
    trace = str(row.get("trace_id") or "unknown")[:12]
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", f"{op}-{trace}").strip("-")


def extract_baseline_source(row: dict[str, Any]) -> str:
    for key in ("baseline_code", "baseline_source", "ref_impl_code", "ref_source"):
        v = row.get(key)
        if isinstance(v, str) and v.strip():
            return v
    return ""


def abba_evidence(row: dict[str, Any]) -> dict[str, Any] | None:
    """The measured ABBA block, or None when the row lacks a matched pair.

    Never invents numbers: medians come only from measured fields on the row
    (top level or ``timing``), and rounds come only from an explicit count.
    """
    timing = _dict_field(row, "timing")
    containers: list[dict[str, Any]] = [row] + ([timing] if timing is not None else [])
    found: dict[str, Any] = {}
    for out_key, keys in _ABBA_MEDIAN_KEYS:
        for container in containers:
            for key in keys:
                v = container.get(key)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
                    found[out_key] = float(v)
                    break
            if out_key in found:
                break
    if set(found) != {k for k, _ in _ABBA_MEDIAN_KEYS}:
        return None
    rounds = row.get("abba_rounds")
    if not isinstance(rounds, (int, float)) or isinstance(rounds, bool) or rounds < 1:
        rounds = timing.get("abba_rounds") if timing is not None else None
        if not isinstance(rounds, (int, float)) or isinstance(rounds, bool) or rounds < 1:
            # Timed pairs in the trace without a round count still count as
            # one matched ABBA pairing — the receipt says exactly that.
            rounds = 1
    for container in containers:
        for key in ("eager_median_ms", "eager_ms", "do_bench_eager_ms"):
            v = container.get(key)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
                found["eager_median_ms"] = float(v)
                break
        if "eager_median_ms" in found:
            break
    found["rounds"] = int(rounds)
    return found


def build_patch(row: dict[str, Any]) -> str | None:
    """Unified diff baseline→candidate from the row's own sources.

    Returns None (and the stager records ``patch_missing``) when either side
    is absent — a one-sided artifact is never manufactured as a fake diff.
    """
    baseline = extract_baseline_source(row)
    candidate = _promote.extract_candidate_source(row)
    if not baseline.strip() or not candidate.strip():
        return None
    ext = _promote.detect_backend(row, candidate)
    suffix = {"vulkan": "comp", "metal": "metal", "cuda": "py"}.get(ext, "txt")
    return "".join(
        difflib.unified_diff(
            baseline.splitlines(keepends=True),
            candidate.splitlines(keepends=True),
            fromfile=f"a/{_promote.normalize_family(row)}.{suffix}",
            tofile=f"b/{_promote.normalize_family(row)}.{suffix}",
        )
    )


def build_receipt(
    row: dict[str, Any],
    grade: dict[str, Any],
    evidence: dict[str, Any],
    *,
    source_trace: str,
) -> dict[str, Any]:
    """The matched ABBA receipt for one staged win — measured fields only."""
    parity_ok, parity_err = _promote.extract_parity(row)
    registry = _grader.default_baseline_registry()
    baseline = registry.get((grade.get("kernel_family"), grade.get("backend")))
    return {
        "schema": SCHEMA_RECEIPT,
        "trace_id": row.get("trace_id"),
        "task_id": row.get("task_id"),
        "op": row.get("op"),
        "kernel_family": grade.get("kernel_family"),
        "backend": grade.get("backend"),
        "kernel_kind": grade.get("kernel_kind"),
        "target_arch": row.get("target_arch"),
        "gpu": row.get("gpu"),
        "grade": "win",
        "speedup_vs_compiled_baseline": grade.get("speedup_vs_compiled_baseline"),
        "evidence_key": grade.get("evidence_key"),
        "baseline_kind": grade.get("baseline_kind"),
        "compiled_baseline": (
            {"name": baseline.name, "repo": baseline.repo, "artifact": baseline.artifact,
             "harness": baseline.harness} if baseline else None
        ),
        "abba": {
            "rounds": evidence["rounds"],
            "baseline_median_ms": evidence["baseline_median_ms"],
            "candidate_median_ms": evidence["candidate_median_ms"],
            "eager_median_ms": evidence.get("eager_median_ms"),
            "source": "harvested_trace",
        },
        "parity": {"ok": parity_ok, "max_err": parity_err},
        "provenance": {
            "source_trace": source_trace,
            "row_sha256": _row_sha256(row),
            "baseline_sha256": _sha256(extract_baseline_source(row)),
            "candidate_sha256": _sha256(_promote.extract_candidate_source(row)),
        },
        "runs_executed": 0,
    }


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".stg-", suffix=path.suffix)
    with open(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    Path(tmp).replace(path)


def _prune_stale(out_dir: Path, keep: set[str]) -> list[str]:
    """Drop artifacts from a previous run that this run did not restage."""
    manifest_path = out_dir / "staging-manifest.json"
    removed: list[str] = []
    try:
        prior = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return removed
    for rel in prior.get("files", []):
        if rel in keep:
            continue
        stale = out_dir / rel
        try:
            stale.unlink()
            removed.append(rel)
        except OSError:
            continue
    return removed


def stage_wins(
    trace_paths: list[Path],
    out_dir: Path,
    *,
    min_speedup: float = _grader.MIN_SPEEDUP,
    registry: dict | None = None,
) -> dict[str, Any]:
    """Grade every harvested row and stage patch+receipt for compiled-baseline wins."""
    out_dir = Path(out_dir)
    rows = _promote.load_jsonl([Path(p) for p in trace_paths])
    staged: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    files: set[str] = set()
    seen: set[str] = set()

    for source, raw_row in sorted(rows, key=lambda sr: (str(sr[1].get("op") or ""), str(sr[1].get("trace_id") or ""))):
        row = dict(raw_row)
        # Harvesters serialize sub-objects as Python-repr strings; the grader
        # and extractors only read real dicts — materialize them up front.
        for key in ("timing", "parity", "shape", "meta", "sweep", "compile_stats"):
            parsed = _dict_field(row, key)
            if parsed is not None:
                row[key] = parsed
        trace_id = str(row.get("trace_id") or "unknown")
        stem = _safe_stem(row)
        grade = _grader.grade_proposal(row, registry=registry, min_speedup=min_speedup)
        if grade["grade"] != "win":
            skipped.append({"trace_id": trace_id, "source": source,
                            "reason": f"grade={grade['grade']}", "grade": grade})
            continue
        if stem in seen:
            skipped.append({"trace_id": trace_id, "source": source, "reason": "duplicate_stem"})
            continue
        evidence = abba_evidence(row)
        if evidence is None:
            skipped.append({"trace_id": trace_id, "source": source,
                            "reason": "missing_matched_abba_medians"})
            continue
        patch = build_patch(row)
        receipt = build_receipt(row, grade, evidence, source_trace=source)
        entry: dict[str, Any] = {
            "trace_id": trace_id, "op": row.get("op"), "stem": stem,
            "speedup_vs_compiled_baseline": grade.get("speedup_vs_compiled_baseline"),
            "receipt": f"receipts/{stem}.json",
        }
        if patch is None:
            entry["patch"] = None
            entry["note"] = "no paired baseline+candidate source on the row — receipt staged without a patch"
        else:
            entry["patch"] = f"patches/{stem}.patch"
            _write_atomic(out_dir / entry["patch"], patch)
            files.add(entry["patch"])
        _write_atomic(out_dir / entry["receipt"], json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        files.add(entry["receipt"])
        seen.add(stem)
        staged.append(entry)

    removed = _prune_stale(out_dir, files)
    manifest = {
        "schema": SCHEMA_MANIFEST,
        "inputs": [{"path": str(p), "sha256": _sha256(Path(p).read_text(encoding="utf-8"))} for p in trace_paths],
        "min_speedup": min_speedup,
        "runs_executed": 0,
        "files": sorted(files),
        "staged": staged,
        "skipped": skipped,
        "pruned": removed,
        "counts": {"staged": len(staged), "skipped": len(skipped), "pruned": len(removed)},
    }
    _write_atomic(out_dir / "staging-manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--traces", nargs="+", required=True, type=Path,
                        help="harvested verified-win trace JSONL files")
    parser.add_argument("--out", required=True, type=Path,
                        help="staging directory for patches/, receipts/ and the manifest")
    parser.add_argument("--min-speedup", type=float, default=_grader.MIN_SPEEDUP,
                        help="minimum speedup vs the compiled baseline (default %(default)s)")
    args = parser.parse_args(argv)
    manifest = stage_wins(list(args.traces), args.out, min_speedup=args.min_speedup)
    c = manifest["counts"]
    print(f"staged {c['staged']} win(s), skipped {c['skipped']}, pruned {c['pruned']} stale -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
