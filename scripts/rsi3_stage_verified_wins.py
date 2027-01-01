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

``--trajectory-out FILE`` also writes one ``selfforge-rd-trajectory/1`` row
(``selfforge/rd_trajectory.py``) per harvested row that closed the whole loop,
wins and dead ends alike. The hypothesis, commit and Coreglass profile are read
from the row's ``hypothesis``, ``commit_sha`` and ``coreglass_profile`` fields
and the hardware from ``hardware_id`` or the host; a row without them gets no
trajectory and the manifest names what it lacks. ``--loop-context FILE`` joins
the loop's own turn journal (one JSON object per line, keyed by ``trace_id``)
so wins whose trace rows predate those in-band fields still close the loop: it
fills only what the row lacks, never overrides the row, and a row still missing
a field gets no trajectory. With ``--trajectory-target N``, preserve the
validated output from earlier harvests, add only new turns up to N, and
exit 1 if the resulting file still falls short.
"""
from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
import math
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import rsi3_promote_wins as _promote  # noqa: E402 — same scripts/ dir, stdlib-only
import rsi3_real_baseline_grader as _grader  # noqa: E402 — same scripts/ dir, stdlib-only

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfforge import rd_trajectory as _trajectory  # noqa: E402 — repo root, stdlib-only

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
    trace = str(row.get("trace_id") or "unknown")
    # The whole id: loops open it with the task name, so a prefix is shared by
    # every win of a kernel. An id the file name cannot carry verbatim gets a digest.
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", trace)
    if safe != trace or len(safe) > 120:
        safe = f"{safe[:120]}-{_sha256(trace)[:12]}"
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", f"{op}-{safe}").strip("-")


def extract_baseline_source(row: dict[str, Any]) -> str:
    for key in ("baseline_code", "baseline_source", "ref_impl_code", "ref_source"):
        v = row.get(key)
        if isinstance(v, str) and v.strip():
            return v
    return ""


def _positive_measurement(value: Any) -> bool:
    return ((type(value) is int and 0 < value < 2**63)
            or (type(value) is float and 0 < value < math.inf))


def abba_evidence(row: dict[str, Any]) -> dict[str, Any] | None:
    """The measured ABBA block, or None when the row lacks a matched pair.

    Medians come only from measured fields on the row (top level or ``timing``).
    Older traces without a round count record one pairing.
    """
    timing = _dict_field(row, "timing")
    containers: list[dict[str, Any]] = [row] + ([timing] if timing is not None else [])
    found: dict[str, Any] = {}
    for out_key, keys in _ABBA_MEDIAN_KEYS:
        for container in containers:
            for key in keys:
                v = container.get(key)
                if _positive_measurement(v):
                    found[out_key] = v
                    break
            if out_key in found:
                break
    if set(found) != {k for k, _ in _ABBA_MEDIAN_KEYS}:
        return None
    rounds = row.get("abba_rounds")
    if not _positive_measurement(rounds) or not 1 <= rounds < 2**63:
        rounds = timing.get("abba_rounds") if timing is not None else None
        if not _positive_measurement(rounds) or not 1 <= rounds < 2**63:
            # Timed pairs in the trace without a round count still count as
            # one matched ABBA pairing — the receipt says exactly that.
            rounds = 1
    for container in containers:
        for key in ("eager_median_ms", "eager_ms", "do_bench_eager_ms"):
            v = container.get(key)
            if _positive_measurement(v):
                found["eager_median_ms"] = v
                break
        if "eager_median_ms" in found:
            break
    found["rounds"] = int(rounds)
    return found


def _matched_abba(evidence: dict[str, Any]) -> _trajectory.MatchedAbba:
    return {
        "rounds": evidence["rounds"], "unit": "ms", "higher_is_better": False,
        "before_median": evidence["baseline_median_ms"],
        "after_median": evidence["candidate_median_ms"],
    }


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


# What only the loop knows about a turn. No harvested number stands in for these.
_LOOP_KEYS = ("trace_id", "hypothesis", "commit_sha", "coreglass_profile")
_CONTEXT_KEYS = _LOOP_KEYS[1:] + ("hardware_id",)
_HARDWARE_KEYS = ("hardware_id", "host", "machine", "hostname", "box")


def load_loop_context(path: Path) -> dict[str, dict[str, Any]]:
    """The loop's own turn journal, keyed by ``trace_id``.

    One JSON object per line with a ``trace_id`` and the loop fields a turn
    recorded out of band: ``hypothesis``, ``commit_sha``, ``coreglass_profile``
    and optionally ``hardware_id``. Values are copied verbatim; a
    ``coreglass_profile`` given as a Python-repr string is parsed like the trace
    rows'. A line that is not such an object is refused loudly, and a
    ``trace_id`` recorded twice with different context is a broken journal.
    """
    context: dict[str, dict[str, Any]] = {}
    with Path(path).open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            where = f"{path}:{lineno}"
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as why:
                raise SystemExit(f"{where}: not JSON: {why}") from why
            if not isinstance(entry, dict):
                raise SystemExit(f"{where}: not a JSON object")
            trace_id = entry.get("trace_id")
            if not isinstance(trace_id, str) or not trace_id.strip():
                raise SystemExit(f"{where}: needs a trace_id string")
            fields: dict[str, Any] = {}
            for key in _CONTEXT_KEYS:
                value = entry.get(key)
                if key == "coreglass_profile" and not isinstance(value, dict):
                    parsed = _dict_field(entry, key)
                    if parsed is not None:
                        value = parsed
                if (isinstance(value, str) and value.strip()) or (isinstance(value, dict) and value):
                    fields[key] = value
            known = context.get(trace_id)
            if known is not None and known != fields:
                raise SystemExit(f"{where}: trace_id {trace_id!r} is recorded twice with different context")
            context[trace_id] = fields
    return context


def trajectory_row(row: dict[str, Any], grade: dict[str, Any], *, min_speedup: float,
                   loop_context: dict[str, dict[str, Any]] | None = None,
                   ) -> tuple[dict[str, Any] | None, str]:
    """The row's R&D trajectory, or the reason it has none.

    The patch, parity and ABBA medians come from the extractors the receipt uses,
    so both artifacts carry the same numbers. The loop fields come from the row;
    a loop-context journal fills in only what the row itself lacks and never
    overrides it. A decision that disagrees with the compiled-baseline grade is
    not emitted.
    """
    def present(key: str) -> bool:
        return row.get(key) not in (None, "")  # the row's own presence rule, unchanged

    extra = (loop_context or {}).get(row["trace_id"], {}) if isinstance(row.get("trace_id"), str) else {}
    values = {k: row.get(k) if present(k) else extra.get(k) for k in _LOOP_KEYS[1:]}
    hardware = next((row[k] for k in _HARDWARE_KEYS if isinstance(row.get(k), str) and row[k].strip()), None)
    if hardware is None:
        hardware = extra.get("hardware_id")  # the journal's, only when the row names no device
    missing = (([] if present("trace_id") else ["trace_id"])
               + [k for k in _LOOP_KEYS[1:] if values[k] in (None, "")]
               + ([] if hardware else ["hardware_id"]))
    if missing:
        return None, "missing_" + "+".join(missing)
    patch = build_patch(row)
    if patch is None:
        return None, "patch_missing"
    parity_ok, parity_err = _promote.extract_parity(row)
    evidence = abba_evidence(row) if parity_ok else None
    if parity_ok and evidence is None:
        return None, "missing_matched_abba_medians"
    try:
        trajectory = _trajectory.build(
            trajectory_id=f"rsi3:{row['trace_id']}", loop="rsi3", hardware_id=hardware,
            commit_sha=values["commit_sha"], hypothesis=values["hypothesis"],
            coreglass_profile=values["coreglass_profile"], patch_diff=patch,
            bit_parity={"ok": parity_ok, "max_abs_err": parity_err},
            matched_abba=_matched_abba(evidence) if evidence is not None else None,
            min_speedup=min_speedup)
    except _trajectory.TrajectoryError as why:
        return None, f"invalid: {why}"
    verdict = trajectory["decision"]["verdict"]
    if (verdict == "keep") != (grade["grade"] == "win"):
        return None, f"decision_{verdict}_but_grade={grade['grade']}"
    return dict(trajectory), ""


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


def _extend_trajectories(path: Path, candidates: dict[str, dict[str, Any]], target: int,
                         extra_deferred: int = 0) -> dict[str, int]:
    """Serialize incremental harvests across the atomic replacement of the JSONL."""
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(path.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prior = _trajectory.load(path) if path.exists() else []
        known = {row["trajectory_id"]: row for row in prior}
        fresh = []
        for tid, candidate in candidates.items():
            if tid not in known:
                fresh.append(candidate)
            elif known[tid] != candidate:
                raise ValueError(f"conflicting trajectory_id {tid!r} in {path}")

        additions = fresh[:max(0, target - len(prior))]
        if additions or not path.exists():
            _trajectory.write(path, [*prior, *additions])
        # Count what a downstream reader can actually load, including the
        # schema checks on every Coreglass report digest and counter map.
        verified = _trajectory.load(path)
        return {"target": target, "previous": len(prior), "added": len(additions),
                "replayed": len(candidates) - len(fresh),
                "deferred": len(fresh) - len(additions) + extra_deferred,
                "deferred_no_matched_abba": extra_deferred,
                "verified": len(verified)}


def stage_wins(
    trace_paths: list[Path],
    out_dir: Path,
    *,
    min_speedup: float = _grader.MIN_SPEEDUP,
    registry: dict | None = None,
    trajectory_out: Path | None = None,
    loop_context: Path | None = None,
    trajectory_target: int | None = None,
    trajectory_require_matched_abba: bool = False,
    trajectory_resume_from: Path | None = None,
) -> dict[str, Any]:
    """Stage graded wins whose matched ABBA medians also clear the promotion floor."""
    if not _positive_measurement(min_speedup) or min_speedup < 1:
        raise ValueError("min_speedup must be a finite number >= 1")
    if trajectory_target is not None:
        if trajectory_out is None or type(trajectory_target) is not int or trajectory_target < 1:
            raise ValueError("trajectory_target requires trajectory_out and a positive integer target")
    if trajectory_require_matched_abba and trajectory_target is None:
        raise ValueError("trajectory_require_matched_abba requires trajectory_target")
    if trajectory_resume_from is not None:
        trajectory_resume_from = Path(trajectory_resume_from)
    if trajectory_resume_from is not None and trajectory_out is None:
        raise ValueError("trajectory_resume_from requires trajectory_out")
    out_dir = Path(out_dir)
    if trajectory_resume_from is not None and not Path(trajectory_out).exists():
        # A reproduce from a clean scratch (or a first run against a new file)
        # starts from the recorded prior turns, so an incremental harvest's
        # bytes are reproducible without the live checkout's state.
        seed = Path(trajectory_resume_from)
        seed_text = seed.read_text(encoding="utf-8")
        for line in seed_text.splitlines():  # a broken prior stops the run before any write
            if line.strip():
                _trajectory.loads(line)
        Path(trajectory_out).parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(Path(trajectory_out), seed_text)
    if loop_context is not None:
        loop_context = Path(loop_context)
        context = load_loop_context(loop_context)  # a broken journal stops the run, before any write
    else:
        context = None
    rows = _promote.load_jsonl([Path(p) for p in trace_paths])
    staged: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    files: set[str] = set()
    seen: set[str] = set()
    trajectories: dict[str, dict[str, Any]] = {}
    no_trajectory: list[dict[str, Any]] = []

    for source, raw_row in sorted(rows, key=lambda sr: (str(sr[1].get("op") or ""), str(sr[1].get("trace_id") or ""))):
        row = dict(raw_row)
        # Harvesters serialize sub-objects as Python-repr strings; the grader
        # and extractors only read real dicts — materialize them up front.
        for key in ("timing", "parity", "shape", "meta", "sweep", "compile_stats", "coreglass_profile"):
            parsed = _dict_field(row, key)
            if parsed is not None:
                row[key] = parsed
        trace_id = str(row.get("trace_id") or "unknown")
        stem = _safe_stem(row)
        grade = _grader.grade_proposal(row, registry=registry, min_speedup=min_speedup)
        if trajectory_out is not None:
            trajectory, reason = trajectory_row(row, grade, min_speedup=min_speedup,
                                                loop_context=context)
            if trajectory is not None and trajectory["trajectory_id"] in trajectories:
                if trajectory_target is not None and trajectories[trajectory["trajectory_id"]] != trajectory:
                    raise ValueError(f"conflicting trajectory_id {trajectory['trajectory_id']!r} in traces")
                trajectory, reason = None, "duplicate_trace_id"
            if trajectory is None:
                no_trajectory.append({"trace_id": trace_id, "source": source, "reason": reason})
            else:
                trajectories[trajectory["trajectory_id"]] = trajectory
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
        # A stale/rounded speedup can win the grader while its measured pair
        # fails the trajectory's gate. Do not publish that pair as a win.
        if _trajectory.decide(True, _matched_abba(evidence), min_speedup)["verdict"] != "keep":
            skipped.append({"trace_id": trace_id, "source": source,
                            "reason": "matched_abba_does_not_clear_speedup_floor", "grade": grade})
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
    if trajectory_out is not None:
        manifest["trajectories"] = {"schema": _trajectory.SCHEMA, "path": str(trajectory_out),
                                    "skipped": no_trajectory}
        if trajectory_target is None:
            manifest["trajectories"]["emitted"] = _trajectory.write(trajectory_out, trajectories.values())
        else:
            extension, unmeasured = trajectories, 0
            if trajectory_require_matched_abba:
                # A harvest that extends only with fully measured turns: the
                # parity-failed dead ends keep their honest rows out of this
                # artifact until an unfiltered harvest closes them.
                extension = {tid: t for tid, t in trajectories.items()
                             if t["matched_abba"] is not None}
                unmeasured = len(trajectories) - len(extension)
            progress = _extend_trajectories(Path(trajectory_out), extension, trajectory_target,
                                            extra_deferred=unmeasured)
            manifest["trajectories"].update(emitted=progress["added"],
                                            require_matched_abba=trajectory_require_matched_abba,
                                            progress=progress)
            if trajectory_resume_from is not None:
                manifest["trajectories"]["resume_from"] = {
                    "path": str(trajectory_resume_from),
                    "sha256": _sha256(trajectory_resume_from.read_text(encoding="utf-8")),
                }
        if loop_context is not None:
            manifest["trajectories"]["loop_context"] = {
                "path": str(loop_context), "entries": len(context),
                "sha256": _sha256(loop_context.read_text(encoding="utf-8")),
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
    parser.add_argument("--trajectory-out", type=Path,
                        help="also write one selfforge-rd-trajectory/1 row per closed loop turn here")
    parser.add_argument("--trajectory-target", type=int,
                        help="extend --trajectory-out up to this many unique validated turns; "
                             "exit 1 if short (default: replace the file)")
    parser.add_argument("--trajectory-require-matched-abba", action="store_true",
                        help="with --trajectory-target, extend only with turns whose matched "
                             "ABBA medians were measured (parity-failed dead ends stay deferred)")
    parser.add_argument("--trajectory-resume-from", type=Path,
                        help="seed --trajectory-out from this prior-trajectory JSONL when the "
                             "output file does not exist yet, so an incremental harvest's bytes "
                             "reproduce from recorded state alone")
    parser.add_argument("--loop-context", type=Path,
                        help="the loop's turn journal (JSONL, keyed by trace_id); fills only "
                             "the loop fields the trace rows lack")
    args = parser.parse_args(argv)
    if args.trajectory_target is not None and (args.trajectory_out is None or args.trajectory_target < 1):
        parser.error("--trajectory-target requires --trajectory-out and a positive integer target")
    if args.trajectory_require_matched_abba and args.trajectory_target is None:
        parser.error("--trajectory-require-matched-abba requires --trajectory-target")
    manifest = stage_wins(list(args.traces), args.out, min_speedup=args.min_speedup,
                          trajectory_out=args.trajectory_out, loop_context=args.loop_context,
                          trajectory_target=args.trajectory_target,
                          trajectory_require_matched_abba=args.trajectory_require_matched_abba,
                          trajectory_resume_from=args.trajectory_resume_from)
    c = manifest["counts"]
    print(f"staged {c['staged']} win(s), skipped {c['skipped']}, pruned {c['pruned']} stale -> {args.out}")
    if args.trajectory_out is not None:
        t = manifest["trajectories"]
        if "progress" in t:
            p = t["progress"]
            measured = "matched-ABBA " if t.get("require_matched_abba") else ""
            print(f"verified {p['verified']}/{p['target']} {measured}trajectories with schema-valid "
                  f"Coreglass profiles (previous={p['previous']}, added={p['added']}, "
                  f"replayed={p['replayed']}, deferred={p['deferred']}, skipped={len(t['skipped'])})"
                  f" -> {args.trajectory_out}")
            return 0 if p["verified"] >= p["target"] else 1
        print(f"wrote {t['emitted']} trajectories, {len(t['skipped'])} row(s) without one -> {args.trajectory_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
