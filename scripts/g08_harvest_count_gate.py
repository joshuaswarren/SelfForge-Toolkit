#!/usr/bin/env python3
"""G08 count gate: recompute the committed harvest receipt from the checkout.

The G08 goal is 500 verified ``selfforge-rd-trajectory/1`` rows — closed RSI
turns with a matched Coreglass profile and a matched ABBA pair. The committed
receipt (``data/receipts/g08_rsi3_harvest_receipt.json``) records the measured
count. This gate re-runs the receipt's own ``reproduce`` command on the
committed inputs in a scratch directory and compares every recorded number
against the fresh output: input SHA-256, manifest SHA-256, staged wins,
matched ABBA receipts and medians, bit parity, the trajectory count read back
through the schema validator, and the SHA-256 of the recomputed trajectory
file. The committed trajectory artifact must be byte-identical to that fresh
output. The recomputation is also semantically audited row by row against the
harvested inputs and per-row ABBA receipts: loop fields, patch source, parity
evidence, medians, and derived verdicts must link back to the same turn. A
receipt edited after the fact, a stale trajectory artifact, a row that does not
match its evidence, or reading inputs that moved exits 1. Nothing is
re-measured: the stager still runs zero experiments.

    python3 scripts/g08_harvest_count_gate.py                      # honesty gate (CI)
    python3 scripts/g08_harvest_count_gate.py --require-target     # the 500-row goal gate
    python3 scripts/g08_harvest_count_gate.py --json               # machine-readable report

Exit 0 when the receipt is a faithful record of the committed inputs and, with
``--require-target``, the recomputed verified count reaches the target; 1 when
the receipt disagrees with the recomputation or the target is short; 2 on
refused arguments or an unreadable receipt.

The receipt's ``reproduce`` command is not executed verbatim: only
``scripts/rsi3_stage_verified_wins.py`` is accepted, every path argument must
stay inside the checkout, and the stager runs in a scratch copy of the inputs
with ``sys.executable``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

RECEIPT_SCHEMA = "selfforge-g08-harvest-receipt/1"
REPORT_SCHEMA = "selfforge-g08-count-gate/1"
TOOL = "scripts/rsi3_stage_verified_wins.py"
DEFAULT_RECEIPT = "data/receipts/g08_rsi3_harvest_receipt.json"
TRAJECTORY_ARTIFACT = "data/receipts/g08_rsi3_trajectories.jsonl"
REPO_ROOT = Path(__file__).resolve().parents[1]

# Flags the stager accepts, split by how they consume the next token(s).
_MULTI_PATH_FLAGS = ("--traces",)
_ONE_PATH_FLAGS = ("--out", "--trajectory-out", "--loop-context", "--trajectory-resume-from")
_VALUE_FLAGS = ("--trajectory-target", "--min-speedup")
_BOOL_FLAGS = ("--trajectory-require-matched-abba",)
_LOOP_FIELDS = ("hypothesis", "commit_sha", "coreglass_profile", "hardware_id")
_TIMEOUT_S = 600


class Refused(ValueError):
    """The receipt or its reproduce command cannot be run as written (exit 2)."""


@dataclass(frozen=True)
class Repro:
    args: list[str]
    traces: list[str]
    out: str
    trajectory_out: str | None
    loop_context: str | None
    resume_from: str | None


def _check_relative(path: str) -> None:
    pure = PurePosixPath(path)
    if not path or pure.is_absolute() or ".." in pure.parts:
        raise Refused(f"reproduce: path {path!r} must stay inside the checkout")


def parse_reproduce(command: str) -> Repro:
    """The reproduce command's stager arguments, refusing anything else.

    Only ``python3 scripts/rsi3_stage_verified_wins.py`` is accepted; flags are
    the stager's own, and every path they name is relative and inside the
    checkout. The command string is never handed to a shell.
    """
    try:
        tokens = shlex.split(command)
    except ValueError as why:
        raise Refused(f"reproduce: not a command: {why}") from why
    if len(tokens) < 2 or tokens[0] not in ("python3", "python") or tokens[1] != TOOL:
        raise Refused(f"reproduce: must run `python3 {TOOL} ...`, got {command!r}")
    args = tokens[2:]
    traces: list[str] = []
    out: str | None = None
    trajectory_out: str | None = None
    loop_context: str | None = None
    resume_from: str | None = None
    seen: set[str] = set()
    i = 0
    while i < len(args):
        flag = args[i]
        if flag in seen:
            raise Refused(f"reproduce: {flag} appears twice")
        seen.add(flag)
        if flag in _MULTI_PATH_FLAGS:
            j = i + 1
            while j < len(args) and not args[j].startswith("-"):
                _check_relative(args[j])
                traces.append(args[j])
                j += 1
            if j == i + 1:
                raise Refused("reproduce: --traces needs at least one path")
            i = j
        elif flag in _ONE_PATH_FLAGS:
            if i + 1 >= len(args) or args[i + 1].startswith("-"):
                raise Refused(f"reproduce: {flag} needs a path")
            _check_relative(args[i + 1])
            if flag == "--out":
                out = args[i + 1]
            elif flag == "--trajectory-out":
                trajectory_out = args[i + 1]
            elif flag == "--loop-context":
                loop_context = args[i + 1]
            else:
                resume_from = args[i + 1]
            i += 2
        elif flag in _VALUE_FLAGS:
            if i + 1 >= len(args) or args[i + 1].startswith("-"):
                raise Refused(f"reproduce: {flag} needs a value")
            i += 2
        elif flag in _BOOL_FLAGS:
            i += 1
        else:
            raise Refused(f"reproduce: unknown argument {flag!r}")
    if not traces or out is None:
        raise Refused("reproduce: needs --traces and --out")
    return Repro(args=args, traces=traces, out=out, trajectory_out=trajectory_out,
                 loop_context=loop_context, resume_from=resume_from)


def _copy_input(repo_root: Path, workdir: Path, rel: str) -> None:
    src = repo_root / rel
    if not src.is_file():
        raise Refused(f"reproduce: input {rel!r} is not a file in the checkout")
    dst = workdir / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def _rd_module(repo_root: Path) -> Any:
    sys.path.insert(0, str(repo_root))
    try:
        from selfforge import rd_trajectory
    finally:
        sys.path.pop(0)
    return rd_trajectory


def _audit_module(repo_root: Path) -> Any:
    sys.path.insert(0, str(repo_root / "scripts"))
    try:
        import g08_final_evidence_audit
    finally:
        sys.path.pop(0)
    return g08_final_evidence_audit


def _input_counts(repo_root: Path, rel: str) -> tuple[str, int, dict[str, int]]:
    """SHA-256 of the input's text (as the stager hashes it), rows, and loop-field counts."""
    try:
        text = (repo_root / rel).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as why:
        raise Refused(f"input traces {rel!r} cannot be read: {why}") from why
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as why:
            raise Refused(f"input traces {rel}:{lineno}: not JSON: {why}") from why
        if not isinstance(row, dict):
            raise Refused(f"input traces {rel}:{lineno}: not a JSON object")
        rows.append(row)
    carrying = {key: sum(1 for row in rows if row.get(key) not in (None, "")) for key in _LOOP_FIELDS}
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return sha, len(rows), carrying


def _median(values: list[float]) -> float | None:
    return round(statistics.median(values), 4) if values else None


def measure(receipt: dict[str, Any], repo_root: Path) -> dict[str, Any]:
    """Re-run the receipt's reproduce command in a scratch copy and measure it."""
    command = receipt.get("reproduce")
    if not isinstance(command, str):
        raise Refused("receipt: reproduce must be a string")
    repro = parse_reproduce(command)
    with tempfile.TemporaryDirectory(prefix="g08-count-gate-") as tmp:
        workdir = Path(tmp)
        for rel in repro.traces:
            _copy_input(repo_root, workdir, rel)
        if repro.loop_context is not None:
            _copy_input(repo_root, workdir, repro.loop_context)
        if repro.resume_from is not None:
            _copy_input(repo_root, workdir, repro.resume_from)
        try:
            done = subprocess.run(
                [sys.executable, str(repo_root / TOOL), *repro.args],
                cwd=workdir, capture_output=True, text=True, timeout=_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired as why:
            raise Refused(f"reproduce: the stager timed out after {_TIMEOUT_S}s") from why
        out_dir = workdir / repro.out
        manifest_path = out_dir / "staging-manifest.json"
        if not manifest_path.is_file():
            tail = (done.stderr or "").strip().splitlines()[-1:] or ["(no stderr)"]
            raise Refused(f"reproduce: the stager wrote no staging-manifest.json: {tail[0]}")
        raw = manifest_path.read_bytes()
        manifest = json.loads(raw)
        manifest_sha = hashlib.sha256(raw).hexdigest()

        verified = 0
        trajectory_sha256 = None
        semantic_problem_count = 0
        semantic_first_problems: list[str] = []
        if repro.trajectory_out is not None:
            traj_path = workdir / repro.trajectory_out
            if traj_path.is_file():
                trajectory_sha256 = hashlib.sha256(traj_path.read_bytes()).hexdigest()
                rd = _rd_module(repo_root)
                try:
                    trajectory_rows = rd.load(traj_path)
                    verified = len(trajectory_rows)
                except rd.TrajectoryError as why:
                    raise Refused(f"reproduce: the stager wrote an invalid trajectory file: {why}") from why
                audit = _audit_module(repo_root)
                semantic = audit.audit(
                    [workdir / rel for rel in repro.traces], traj_path, out_dir / "receipts",
                    target=verified,
                    loop_context_path=(workdir / repro.loop_context) if repro.loop_context is not None else None)
                semantic_problem_count = len(semantic["problems"])
                semantic_first_problems = semantic["problems"][:5]

        receipts = [json.loads((out_dir / entry["receipt"]).read_text(encoding="utf-8"))
                    for entry in manifest["staged"]]
        speedups = [r["abba"]["baseline_median_ms"] / r["abba"]["candidate_median_ms"] for r in receipts]
        compiled = [entry["speedup_vs_compiled_baseline"] for entry in manifest["staged"]]
        families: dict[str, list[float]] = {}
        for entry, receipt_row in zip(manifest["staged"], receipts, strict=True):
            families.setdefault(receipt_row["kernel_family"], []).append(
                receipt_row["abba"]["baseline_median_ms"] / receipt_row["abba"]["candidate_median_ms"])

        traj = manifest.get("trajectories") or {}
        progress = traj.get("progress") or {}
        skipped = traj.get("skipped") or []
        reasons = Counter(str(s.get("reason")) for s in skipped)
        target = progress.get("target")
        input_sha, input_rows, carrying = _input_counts(repo_root, repro.traces[0])
        resume = traj.get("resume_from") or {}
        if repro.resume_from is not None:
            # The seed the recompute actually used is the checkout's own bytes.
            recorded = (resume.get("path"), resume.get("sha256"))
            expected = (repro.resume_from,
                        hashlib.sha256((repo_root / repro.resume_from).read_bytes()).hexdigest())
            if recorded != expected:
                problems_resume = f"recorded {recorded!r}, expected {expected!r}"
            else:
                problems_resume = None
        else:
            problems_resume = None if not resume else "reproduce records no --trajectory-resume-from"
        return {
            "input_sha256": input_sha,
            "input_rows": input_rows,
            "rows_carrying": carrying,
            "traces": repro.traces,
            "manifest_sha256": manifest_sha,
            "staged": len(manifest["staged"]),
            "skipped_ties": sum(1 for s in manifest["skipped"] if s.get("reason") == "grade=tie"),
            "runs_executed": manifest.get("runs_executed"),
            "files": len(manifest["files"]),
            "matched_abba": {
                "receipts": len(receipts),
                "abba_rounds": sorted({r["abba"]["rounds"] for r in receipts}),
                "speedup_median": _median(speedups),
                "speedup_min": round(min(speedups), 4) if speedups else None,
                "speedup_max": round(max(speedups), 4) if speedups else None,
                "speedup_vs_compiled_median": _median(compiled),
                "by_family": {family: {"n": len(values), "median": _median(values)}
                              for family, values in sorted(families.items())},
            },
            "bit_parity": {"ok": sum(1 for r in receipts if r["parity"]["ok"]), "of": len(receipts)},
            "trajectories": {
                "artifact_path": TRAJECTORY_ARTIFACT,
                "artifact_sha256": trajectory_sha256,
                "semantic_audit_problem_count": semantic_problem_count,
                "semantic_audit_first_problems": semantic_first_problems,
                "resume_from": problems_resume,
                "require_matched_abba": bool(traj.get("require_matched_abba")),
                "verified": verified,
                "target": target,
                "previous": progress.get("previous"),
                "added": progress.get("added"),
                "deferred": progress.get("deferred"),
                "deferred_no_matched_abba": progress.get("deferred_no_matched_abba"),
                "skipped": len(skipped),
                "skipped_reasons": dict(reasons),
                "exit_code": done.returncode,
                "shortfall": None if target is None else max(0, target - verified),
            },
        }


def compare(receipt: dict[str, Any], measured: dict[str, Any]) -> list[str]:
    """Every field where the receipt and the recomputation disagree."""
    problems: list[str] = []

    def check(name: str, recorded: Any, fresh: Any) -> None:
        if recorded != fresh:
            problems.append(f"{name}: recorded {recorded!r}, recomputed {fresh!r}")

    inp = receipt.get("input_traces") or {}
    if inp.get("path") not in measured["traces"]:
        problems.append(f"input_traces.path: {inp.get('path')!r} is not one of the reproduce --traces inputs")
    check("input_traces.sha256", inp.get("sha256"), measured["input_sha256"])
    check("input_traces.rows", inp.get("rows"), measured["input_rows"])
    for key in _LOOP_FIELDS:
        check(f"input_traces.rows_carrying_{key}", inp.get(f"rows_carrying_{key}"),
              measured["rows_carrying"][key])
    check("manifest_sha256", receipt.get("manifest_sha256"), measured["manifest_sha256"])

    wins = receipt.get("wins") or {}
    check("wins.staged", wins.get("staged"), measured["staged"])
    check("wins.skipped_ties", wins.get("skipped_ties"), measured["skipped_ties"])
    check("wins.runs_executed", wins.get("runs_executed"), measured["runs_executed"])
    check("wins.patches_written", wins.get("patches_written"), measured["files"])

    abba = receipt.get("matched_abba") or {}
    fresh_abba = measured["matched_abba"]
    check("matched_abba.receipts", abba.get("receipts"), fresh_abba["receipts"])
    check("matched_abba.abba_rounds", abba.get("abba_rounds"), fresh_abba["abba_rounds"])
    for key in ("speedup_median", "speedup_min", "speedup_max", "speedup_vs_compiled_median"):
        check(f"matched_abba.{key}", abba.get(key), fresh_abba[key])
    check("matched_abba.by_family", abba.get("by_family"), fresh_abba["by_family"])

    check("bit_parity", receipt.get("bit_parity"), measured["bit_parity"])

    traj = receipt.get("trajectories") or {}
    fresh_traj = measured["trajectories"]
    for key in ("artifact_path", "artifact_sha256", "semantic_audit_problem_count",
                "semantic_audit_first_problems", "resume_from", "require_matched_abba",
                "verified", "target",
                "previous", "added", "deferred", "deferred_no_matched_abba", "skipped",
                "skipped_reasons", "exit_code", "shortfall"):
        check(f"trajectories.{key}", traj.get(key), fresh_traj[key])
    if fresh_traj["semantic_audit_problem_count"]:
        first = "; ".join(fresh_traj["semantic_audit_first_problems"])
        problems.append(f"trajectories.semantic_audit: {fresh_traj['semantic_audit_problem_count']} problems: {first}")
    return problems


def check(receipt_path: Path, *, repo_root: Path = REPO_ROOT, target: int | None = None) -> dict[str, Any]:
    """The gate report for one receipt: verified, target, target_met, problems."""
    try:
        receipt = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as why:
        raise Refused(f"receipt {receipt_path} cannot be read: {why}") from why
    if not isinstance(receipt, dict) or receipt.get("schema") != RECEIPT_SCHEMA:
        raise Refused(f"receipt {receipt_path}: schema must be {RECEIPT_SCHEMA!r}")
    measured = measure(receipt, Path(repo_root))
    problems = compare(receipt, measured)
    fresh_sha = measured["trajectories"]["artifact_sha256"]
    if fresh_sha is not None:
        artifact_path = Path(repo_root) / TRAJECTORY_ARTIFACT
        if not artifact_path.is_file():
            problems.append(f"trajectories.artifact: {TRAJECTORY_ARTIFACT} is missing from the checkout")
        else:
            committed_sha = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
            if committed_sha != fresh_sha:
                problems.append(
                    "trajectories.artifact: committed sha256 "
                    f"{committed_sha!r}, recomputed {fresh_sha!r}")
    verified = measured["trajectories"]["verified"]
    recorded_target = measured["trajectories"]["target"]
    if recorded_target is None:
        recorded_target = (receipt.get("trajectories") or {}).get("target")
    want = target if target is not None else recorded_target
    if want is not None and (type(want) is not int or want < 1):
        raise Refused(f"target must be a positive integer, got {want!r}")
    return {
        "schema": REPORT_SCHEMA,
        "receipt": str(receipt_path),
        "verified": verified,
        "target": want,
        "target_met": None if want is None else verified >= want,
        "shortfall": None if want is None else max(0, want - verified),
        "problems": problems,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--receipt", type=Path, default=REPO_ROOT / DEFAULT_RECEIPT,
                        help="G08 harvest receipt (default: %(default)s)")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT,
                        help="checkout the reproduce command runs in (default: this repository)")
    parser.add_argument("--target", type=int,
                        help="verified-trajectory target to gate on (default: the receipt's own)")
    parser.add_argument("--require-target", action="store_true",
                        help="exit 1 unless the recomputed verified count reaches the target")
    parser.add_argument("--json", action="store_true", help="print the report as one JSON object")
    args = parser.parse_args(argv)
    try:
        report = check(args.receipt, repo_root=args.repo_root.resolve(), target=args.target)
    except Refused as why:
        print(f"g08 count gate: {why}", file=sys.stderr)
        return 2
    if args.require_target and report["target"] is None:
        print("g08 count gate: --require-target needs a target (--target or the receipt's)", file=sys.stderr)
        return 2
    ok = not report["problems"] and (not args.require_target or report["target_met"] is True)
    report["required_target_met"] = args.require_target
    report["ok"] = ok
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        for problem in report["problems"]:
            print(f"problem: {problem}", file=sys.stderr)
        line = (f"g08 count gate: {report['verified']} verified trajectories; receipt "
                + ("matches recomputation" if not report["problems"]
                   else f"disagrees in {len(report['problems'])} field(s)"))
        if report["target"] is not None:
            if report["target_met"]:
                line += f"; target {report['target']} met"
            else:
                line += f"; {report['shortfall']} short of target {report['target']}"
        print(line)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
