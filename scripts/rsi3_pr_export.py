#!/usr/bin/env python3
"""RSI-3 PR-candidate exporter/validator — staged wins -> reviewable engine-PR bundles.

Sits at the end of the RSI-3 win pipeline:

    harvest traces -> rsi3_real_baseline_grader (win vs compiled baseline)
                 -> rsi3_stage_verified_wins (patch + selfforge-rsi3-abba-receipt/1)
                 -> rsi3_promote_wins promote (selfforge-rsi3-pr-candidate/1 queue)
                 -> THIS: one bundle per win, validated, ready for an engine PR.

Each exported bundle carries the candidate patch (or raw source when no
baseline source exists), the matched ABBA + parity receipt verbatim, a
target-engine patch manifest (repo, target file, suggested branch/title,
provenance hashes), and a drafted PR body. Bundles group by engine repo in
``export-manifest.json`` so a sweep feeds straight into engine PRs.

Zero fabricated runs: the exporter executes nothing. Every receipt number is
copied verbatim; a candidate that fails validation is recorded under
``skipped`` with the failing check names — a broken bundle is never emitted.

Layout (deterministic, idempotent):
    <out>/<candidate_id>/patch.diff | source.<ext>
    <out>/<candidate_id>/receipt.json
    <out>/<candidate_id>/manifest.json     # selfforge-rsi3-pr-export/1
    <out>/<candidate_id>/pr_body.md
    <out>/export-manifest.json

Usage:
    python3 scripts/rsi3_pr_export.py export \
        --queue rsi3-pr-candidates.jsonl --staging-dir staged/asi --out out/pr
    python3 scripts/rsi3_pr_export.py validate --dir out/pr   # exit 1 on failure
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rsi3_promote_wins as _promote  # noqa: E402 — same scripts/ dir, stdlib-only
import rsi3_stage_verified_wins as _stager  # noqa: E402 — same scripts/ dir, stdlib-only

SCHEMA_BUNDLE = "selfforge-rsi3-pr-export/1"
SCHEMA_EXPORT = "selfforge-rsi3-export/1"

# Engines an RSI-3 win may target: the PRODUCTION_TARGETS registry plus
# NeuralSplice, which accepts PR-candidate rows without a compiled-baseline
# registry entry of its own.
KNOWN_ENGINES: frozenset[str] = frozenset(
    {t["target_repo"] for t in _promote.PRODUCTION_TARGETS.values()} | {"joshuaswarren/neuralsplice"}
)

_BACKEND_SUFFIX = {"vulkan": "comp", "metal": "metal", "cuda": "cu"}
_KIND_BACKEND = {"vulkan": "vulkan", "metal": "metal", "cuda": "cuda", "triton": "cuda"}

# A candidate_id becomes <out>/<candidate_id>: only single-segment names.
# Leading alnum rejects ".", "..", and dotfiles; no '/' or '\' anywhere, so
# a crafted queue row or staged receipt cannot traverse out of the export root.
_SAFE_CANDIDATE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def _safe_candidate_id(candidate_id: str) -> bool:
    return _SAFE_CANDIDATE_ID.fullmatch(candidate_id) is not None


def _backend_of(candidate: dict[str, Any]) -> str:
    kind = str(candidate.get("kernel_kind") or "").lower()
    for needle, backend in _KIND_BACKEND.items():
        if needle in kind:
            return backend
    arch = str(candidate.get("target_arch") or candidate.get("backend") or "").lower()
    for needle, backend in _KIND_BACKEND.items():
        if needle in arch:
            return backend
    return "cuda" if "cuda" in str(candidate.get("target_repo", "")).lower() else "vulkan"


def _candidate_id(row: dict[str, Any], receipt: dict[str, Any]) -> str:
    cid = str(row.get("candidate_id") or "").strip()
    if cid:
        return cid
    fam = receipt.get("kernel_family") or "kernel"
    arch = receipt.get("target_arch") or "unknown"
    sha = str(receipt.get("provenance", {}).get("candidate_sha256") or "")[:8] or "nosha"
    return f"rsi3-{fam}-{arch}-{sha}"


def _abba(receipt: dict[str, Any]) -> dict[str, Any]:
    abba = receipt.get("abba") if isinstance(receipt.get("abba"), dict) else {}
    return abba


def _speedup(receipt: dict[str, Any]) -> float | None:
    v = receipt.get("speedup_vs_compiled_baseline")
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


# ---------------------------------------------------------------------------
# Bundle validation — every check fail-closed, named so skips stay explainable.
# ---------------------------------------------------------------------------

def validate_bundle(bundle_dir: Path) -> dict[str, Any]:
    """Re-check an exported bundle's completeness and internal consistency.

    Returns {"ok": bool, "failures": [check names]}. Never raises on missing
    files — absence is itself a named failure.
    """
    failures: list[str] = []
    bundle_dir = Path(bundle_dir)

    manifest_path = bundle_dir / "manifest.json"
    receipt_path = bundle_dir / "receipt.json"
    body_path = bundle_dir / "pr_body.md"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"ok": False, "failures": ["manifest_missing_or_unreadable"]}
    if manifest.get("schema") != SCHEMA_BUNDLE:
        failures.append("manifest_schema")
    for key in ("candidate_id", "target", "evidence", "provenance"):
        if key not in manifest:
            failures.append(f"manifest_field:{key}")
    target = manifest.get("target") if isinstance(manifest.get("target"), dict) else {}
    if target.get("repo") not in KNOWN_ENGINES:
        failures.append("target_repo_known")

    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        receipt = None
        failures.append("receipt_missing_or_unreadable")
    if receipt is not None:
        if receipt.get("schema") != _stager.SCHEMA_RECEIPT:
            failures.append("receipt_schema")
        abba = _abba(receipt)
        base_ms = abba.get("baseline_median_ms")
        cand_ms = abba.get("candidate_median_ms")
        medians_ok = all(isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0
                         for v in (base_ms, cand_ms))
        if not medians_ok:
            failures.append("abba_matched")
        elif not cand_ms < base_ms:
            failures.append("abba_win_direction")
        rounds = abba.get("rounds")
        # bool is a subclass of int — `rounds: true` would satisfy the raw
        # isinstance check and `True >= 1` would pass; reject it explicitly.
        if not isinstance(rounds, int) or isinstance(rounds, bool) or rounds < 1:
            failures.append("abba_rounds")
        parity = receipt.get("parity") if isinstance(receipt.get("parity"), dict) else {}
        max_err = parity.get("max_err")
        if parity.get("ok") is not True or (
            max_err is not None
            and (isinstance(max_err, bool)
                 or not isinstance(max_err, (int, float))
                 or max_err != 0)
        ):
            failures.append("parity_bit_exact")
        speedup = _speedup(receipt)
        if medians_ok and speedup is not None and base_ms and cand_ms:
            measured = base_ms / cand_ms
            if abs(measured - speedup) > max(0.02, speedup * 0.01):
                failures.append("speedup_consistent")
        if receipt.get("trace_id") != manifest.get("trace_id") and manifest.get("trace_id") is not None:
            failures.append("field_consistency:trace_id")

    cand_sha = manifest.get("provenance", {}).get("candidate_sha256") if isinstance(
        manifest.get("provenance"), dict) else None
    if receipt is not None and cand_sha:
        rec_sha = (receipt.get("provenance") or {}).get("candidate_sha256")
        if rec_sha is not None and rec_sha != cand_sha:
            failures.append("sha_consistency")

    payload = bundle_dir / "patch.diff"
    if not payload.exists():
        sources = list(bundle_dir.glob("source.*"))
        payload = sources[0] if sources else None
    if payload is None:
        failures.append("payload_missing")
    else:
        try:
            text = payload.read_text(encoding="utf-8")
        except OSError:
            text = ""
        if payload.name == "patch.diff":
            if not ("--- " in text and "+++ " in text and re.search(r"^@@ ", text, re.M)):
                failures.append("payload_wellformed")
        elif not text.strip():
            failures.append("payload_wellformed")

    try:
        body = body_path.read_text(encoding="utf-8")
    except OSError:
        body = ""
        failures.append("pr_body_missing")
    if body and manifest.get("candidate_id") and manifest["candidate_id"] not in body:
        failures.append("pr_body_candidate")
    return {"ok": not failures, "failures": failures}


# ---------------------------------------------------------------------------
# Bundle construction
# ---------------------------------------------------------------------------

def _receipt_from_queue_row(row: dict[str, Any]) -> dict[str, Any]:
    """A selfforge-rsi3-abba-receipt/1 view of a promote-queue candidate row."""
    return {
        "schema": _stager.SCHEMA_RECEIPT,
        "trace_id": row.get("source_trace_id"),
        "task_id": row.get("task_id"),
        "op": row.get("op"),
        "kernel_family": row.get("kernel_family"),
        "backend": _backend_of(row),
        "kernel_kind": row.get("kernel_kind"),
        "target_arch": row.get("target_arch"),
        "gpu": row.get("gpu"),
        "grade": "win",
        "speedup_vs_compiled_baseline": row.get("head_to_head_speedup"),
        "evidence_key": row.get("evidence_key"),
        "baseline_kind": "compiled",
        "compiled_baseline": {"name": f"{row.get('target_repo')}::{row.get('target_shader')}",
                              "repo": row.get("target_repo"),
                              "artifact": row.get("target_shader"),
                              "harness": row.get("verification_mode") or "trace_abba_verified"},
        # Verbatim, un-coerced: validate_bundle applies the int (non-bool)
        # contract so `abba_rounds: true` cannot launder through int() as 1.
        "abba": {"rounds": row.get("abba_rounds"),
                 "baseline_median_ms": row.get("baseline_median_ms"),
                 "candidate_median_ms": row.get("cand_median_ms"),
                 "eager_median_ms": row.get("eager_median_ms"),
                 "source": "harvested_trace"},
        "parity": {"ok": bool(row.get("parity_pass")), "max_err": row.get("max_abs_err")},
        "provenance": {"source_trace": row.get("source_trace_id"),
                       "candidate_sha256": row.get("candidate_sha256"),
                       "baseline_ref": row.get("baseline_ref")},
        "runs_executed": 0,
    }


def _target_for(receipt: dict[str, Any], queue_row: dict[str, Any] | None) -> dict[str, Any] | None:
    """The engine target for a win: explicit queue fields first, then the registry."""
    if queue_row and queue_row.get("target_repo") and queue_row.get("target_shader"):
        tgt = {"repo": str(queue_row["target_repo"]), "file": str(queue_row["target_shader"]),
               "branch": str(queue_row.get("suggested_branch") or ""),
               "title": str(queue_row.get("suggested_pr_title") or "")}
        reg = _promote.PRODUCTION_TARGETS.get((receipt.get("kernel_family"), receipt.get("backend")))
        tgt["bench_op"] = (reg or {}).get("bench_op") or receipt.get("op") or receipt.get("kernel_family")
        return tgt
    reg = _promote.PRODUCTION_TARGETS.get((receipt.get("kernel_family"), receipt.get("backend")))
    if reg is None:
        return None
    fam = receipt.get("kernel_family") or "kernel"
    arch = receipt.get("target_arch") or "unknown"
    cand_sha = str(receipt.get("provenance", {}).get("candidate_sha256") or "")[:6]
    speedup = _speedup(receipt)
    pct = ((speedup - 1.0) * 100.0) if speedup else 0.0
    return {"repo": reg["target_repo"], "file": reg["target_shader"], "bench_op": reg["bench_op"],
            "branch": f"rsi3/{fam}-{arch}-{cand_sha}",
            "title": f"perf({fam}): +{pct:.1f}% ({speedup:.2f}x) on {arch} via RSI-3 verified kernel"
            if speedup else f"perf({fam}): RSI-3 verified kernel on {arch}"}


def _pr_body(candidate_id: str, manifest: dict[str, Any], receipt: dict[str, Any]) -> str:
    abba = _abba(receipt)
    target = manifest["target"]
    ev = manifest["evidence"]
    lines = [
        f"## {manifest['candidate_id']}",
        "",
        f"RSI-3 verified kernel win for `{target['file']}` in `{target['repo']}`.",
        "",
        f"### Measured (matched ABBA, {abba.get('rounds')} round(s), harvested trace)",
        "",
        "| baseline median | candidate median | speedup vs compiled baseline |",
        "|---|---|---|",
        f"| {abba.get('baseline_median_ms')} ms | {abba.get('candidate_median_ms')} ms "
        f"| {receipt.get('speedup_vs_compiled_baseline')}x |",
        "",
        "### Parity",
        "",
        f"{'bit-exact' if (receipt.get('parity') or {}).get('max_err') == 0 else 'ok'} "
        f"(max_err: {(receipt.get('parity') or {}).get('max_err')})",
        "",
        "### Provenance",
        "",
        f"- trace_id: {receipt.get('trace_id')}  task_id: {receipt.get('task_id')}",
        f"- candidate_sha256: {manifest['provenance'].get('candidate_sha256')}",
        f"- receipt_sha256: {ev['receipt_sha256']}",
        f"- payload: {ev['payload']} ({ev['payload_sha256']})",
        "",
        "### Test plan",
        "",
        f"- [ ] apply `{ev['payload']}` to `{target['file']}` on a clean checkout",
        f"- [ ] run the `{target.get('bench_op')}` bench probe: expect ~"
        f"{receipt.get('speedup_vs_compiled_baseline')}x vs baseline",
        "- [ ] parity suite bit-exact before merge",
    ]
    return "\n".join(lines) + "\n"


def _export_one(
    out_dir: Path,
    candidate_id: str,
    receipt: dict[str, Any],
    *,
    payload_text: str,
    payload_name: str,
    target: dict[str, Any],
    trace_id: Any,
) -> dict[str, Any]:
    """Write one candidate bundle and return its manifest dict."""
    receipt_text = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    receipt_sha = _stager._sha256(receipt_text)
    payload_sha = _stager._sha256(payload_text)
    manifest = {
        "schema": SCHEMA_BUNDLE,
        "candidate_id": candidate_id,
        "trace_id": receipt.get("trace_id") if trace_id is None else trace_id,
        "kernel_family": receipt.get("kernel_family"),
        "kernel_kind": receipt.get("kernel_kind"),
        "backend": receipt.get("backend"),
        "target_arch": receipt.get("target_arch"),
        "status": "ready_for_pr",
        "target": target,
        "evidence": {
            "receipt": "receipt.json",
            "receipt_sha256": receipt_sha,
            "payload": payload_name,
            "payload_sha256": payload_sha,
            "abba_rounds": _abba(receipt).get("rounds"),
            "baseline_median_ms": _abba(receipt).get("baseline_median_ms"),
            "candidate_median_ms": _abba(receipt).get("candidate_median_ms"),
            "speedup_vs_compiled_baseline": _speedup(receipt),
        },
        "provenance": dict(receipt.get("provenance") or {}),
        "runs_executed": 0,
    }
    if not _safe_candidate_id(candidate_id):
        raise ValueError(f"unsafe candidate_id rejected for bundle path: {candidate_id!r}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Build + validate in a private temp dir under out_dir and publish by
    # rename only when the bundle passes: a failed candidate must never leave
    # an invalid bundle dir behind for validate_dir to trip over.
    staging = Path(tempfile.mkdtemp(prefix=".exporting-", dir=out_dir))
    try:
        _stager._write_atomic(staging / payload_name, payload_text)
        _stager._write_atomic(staging / "receipt.json", receipt_text)
        _stager._write_atomic(staging / "pr_body.md", _pr_body(candidate_id, manifest, receipt))
        _stager._write_atomic(staging / "manifest.json",
                              json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        validation = validate_bundle(staging)
        manifest["validation"] = validation
        _stager._write_atomic(staging / "manifest.json",
                              json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        if validation["ok"]:
            bundle = out_dir / candidate_id
            if bundle.exists():
                shutil.rmtree(bundle)
            os.replace(staging, bundle)
            staging = None  # renamed into place — nothing left to clean
        return manifest
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)


def export_candidates(
    out_dir: Path,
    *,
    queue_paths: list[Path] = (),
    staging_dirs: list[Path] = (),
) -> dict[str, Any]:
    """Export validated PR-candidate bundles from the promote queue and staged dirs."""
    out_dir = Path(out_dir)
    bundles: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    seen: set[str] = set()

    # --- promote-queue rows (selfforge-rsi3-pr-candidate/1) ---
    for source, row in _promote.load_jsonl([Path(p) for p in queue_paths]):
        if row.get("schema") != _promote.SCHEMA_CANDIDATE:
            skipped.append({"source": source, "candidate_id": row.get("candidate_id"),
                            "reason": "bad_schema"})
            continue
        receipt = _receipt_from_queue_row(row)
        candidate_id = _candidate_id(row, receipt)
        if not _safe_candidate_id(candidate_id):
            skipped.append({"source": source, "candidate_id": candidate_id,
                            "reason": "unsafe_candidate_id"})
            continue
        if candidate_id in seen:
            skipped.append({"source": source, "candidate_id": candidate_id, "reason": "duplicate"})
            continue
        target = _target_for(receipt, row)
        if target is None:
            skipped.append({"source": source, "candidate_id": candidate_id,
                            "reason": "unmapped_target"})
            continue
        cand_src = _promote.extract_candidate_source(row) or str(row.get("candidate_source") or "")
        baseline_src = _stager.extract_baseline_source(row)
        backend = receipt.get("backend") or _backend_of(row)
        if baseline_src.strip() and cand_src.strip():
            fam = receipt.get("kernel_family") or "kernel"
            suffix = _BACKEND_SUFFIX.get(backend, "txt")
            payload_text = "".join(difflib.unified_diff(
                baseline_src.splitlines(keepends=True), cand_src.splitlines(keepends=True),
                fromfile=f"a/{fam}.{suffix}", tofile=f"b/{fam}.{suffix}"))
            payload_name = "patch.diff"
        elif cand_src.strip():
            payload_text = cand_src if cand_src.endswith("\n") else cand_src + "\n"
            payload_name = f"source.{_BACKEND_SUFFIX.get(backend, 'txt')}"
        else:
            skipped.append({"source": source, "candidate_id": candidate_id,
                            "reason": "missing_candidate_source"})
            continue
        manifest = _export_one(out_dir, candidate_id, receipt,
                               payload_text=payload_text, payload_name=payload_name,
                               target=target, trace_id=row.get("source_trace_id"))
        if manifest["validation"]["ok"]:
            bundles.append(manifest)
            seen.add(candidate_id)
        else:
            skipped.append({"source": source, "candidate_id": candidate_id,
                            "reason": "validation_failed",
                            "failures": manifest["validation"]["failures"]})

    # --- staged pairs (patches/ + receipts/ from rsi3_stage_verified_wins) ---
    for staging_dir in staging_dirs:
        staging_dir = Path(staging_dir)
        try:
            staged_manifest = json.loads((staging_dir / "staging-manifest.json").read_text())
        except (OSError, json.JSONDecodeError):
            skipped.append({"source": str(staging_dir), "candidate_id": None,
                            "reason": "staging_manifest_unreadable"})
            continue
        for entry in staged_manifest.get("staged", []):
            try:
                receipt = json.loads((staging_dir / entry["receipt"]).read_text())
            except (OSError, json.JSONDecodeError, KeyError):
                skipped.append({"source": str(staging_dir), "candidate_id": entry.get("stem"),
                                "reason": "receipt_unreadable"})
                continue
            candidate_id = _candidate_id({}, receipt)
            if not _safe_candidate_id(candidate_id):
                skipped.append({"source": str(staging_dir), "candidate_id": candidate_id,
                                "reason": "unsafe_candidate_id"})
                continue
            if candidate_id in seen:
                skipped.append({"source": str(staging_dir), "candidate_id": candidate_id,
                                "reason": "duplicate"})
                continue
            target = _target_for(receipt, None)
            if target is None:
                skipped.append({"source": str(staging_dir), "candidate_id": candidate_id,
                                "reason": "unmapped_target"})
                continue
            patch_rel = entry.get("patch")
            if patch_rel:
                try:
                    payload_text = (staging_dir / patch_rel).read_text(encoding="utf-8")
                except OSError:
                    skipped.append({"source": str(staging_dir), "candidate_id": candidate_id,
                                    "reason": "patch_unreadable"})
                    continue
                payload_name = "patch.diff"
            else:
                skipped.append({"source": str(staging_dir), "candidate_id": candidate_id,
                                "reason": "no_payload_receipt_only"})
                continue
            manifest = _export_one(out_dir, candidate_id, receipt,
                                   payload_text=payload_text, payload_name=payload_name,
                                   target=target, trace_id=None)
            if manifest["validation"]["ok"]:
                bundles.append(manifest)
                seen.add(candidate_id)
            else:
                skipped.append({"source": str(staging_dir), "candidate_id": candidate_id,
                                "reason": "validation_failed",
                                "failures": manifest["validation"]["failures"]})

    by_repo: dict[str, list[str]] = {}
    for m in sorted(bundles, key=lambda m: m["candidate_id"]):
        by_repo.setdefault(m["target"]["repo"], []).append(m["candidate_id"])
    inputs = [{"path": str(p), "sha256": _stager._sha256(Path(p).read_text(encoding="utf-8"))}
              for p in queue_paths]
    inputs += [{"staging_dir": str(d)} for d in staging_dirs]
    manifest = {
        "schema": SCHEMA_EXPORT,
        "inputs": inputs,
        "runs_executed": 0,
        "by_repo": by_repo,
        "bundles": [{"candidate_id": m["candidate_id"], "dir": m["candidate_id"],
                     "target_repo": m["target"]["repo"], "target_file": m["target"]["file"],
                     "branch": m["target"].get("branch"), "title": m["target"].get("title")}
                    for m in sorted(bundles, key=lambda m: m["candidate_id"])],
        "skipped": skipped,
        "counts": {"exported": len(bundles), "skipped": len(skipped)},
    }
    _stager._write_atomic(out_dir / "export-manifest.json",
                          json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def validate_dir(out_dir: Path) -> dict[str, Any]:
    """Validate every bundle directory under an export root."""
    out_dir = Path(out_dir)
    results: list[dict[str, Any]] = []
    children = sorted(out_dir.iterdir()) if out_dir.is_dir() else []
    for child in children:
        # Hidden dirs are _export_one's private staging dirs — a crash-leftover
        # there is not a bundle and must not be validated (or counted).
        if child.is_dir() and not child.name.startswith(".") \
                and (child / "manifest.json").exists():
            res = validate_bundle(child)
            results.append({"bundle": child.name, **res})
    return {"dir": str(out_dir), "bundles": results,
            "ok": bool(results) and all(r["ok"] for r in results),
            "counts": {"valid": sum(1 for r in results if r["ok"]),
                       "invalid": sum(1 for r in results if not r["ok"])}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_exp = sub.add_parser("export", help="export validated PR-candidate bundles")
    p_exp.add_argument("--queue", nargs="*", default=[], type=Path,
                       help="rsi3-pr-candidate JSONL queue files (selfforge-rsi3-pr-candidate/1)")
    p_exp.add_argument("--staging-dir", nargs="*", default=[], type=Path,
                       help="rsi3_stage_verified_wins output dirs (staging-manifest.json + patches/)")
    p_exp.add_argument("--out", required=True, type=Path)
    p_val = sub.add_parser("validate", help="re-validate an export directory")
    p_val.add_argument("--dir", required=True, type=Path)
    args = parser.parse_args(argv)

    if args.cmd == "export":
        if not args.queue and not args.staging_dir:
            parser.error("export needs --queue and/or --staging-dir")
        manifest = export_candidates(args.out, queue_paths=list(args.queue),
                                     staging_dirs=list(args.staging_dir))
        c = manifest["counts"]
        print(f"exported {c['exported']} bundle(s), skipped {c['skipped']} -> {args.out}")
        for repo, ids in sorted(manifest["by_repo"].items()):
            print(f"  {repo}: {len(ids)} candidate(s)")
        return 0
    report = validate_dir(args.dir)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
