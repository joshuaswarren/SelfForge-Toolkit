#!/usr/bin/env python3
"""Solver-backed verification for SelfForge kernel specification proofs.

The proof track stores kernel obligations as SMT-LIB v2 bit-vector scripts
under ``specs/kernel/`` and records their expected solver result in
``specs/kernel/manifest.json``. Correctness obligations are written as the
negation of the desired property, so ``unsat`` is the proof.

``verify`` reruns every selected obligation and writes a
``kernel-spec-proof-verify/1`` receipt. ``check`` recomputes the receipt's
canonical payload digest, spec hashes, solver outcomes and verdict from the
current tree, making the receipt machine-checkable rather than a claim.

Usage:
    python3 scripts/kernel_spec_prover.py verify \
        --out data/receipts/kernel_spec_proofs_receipt.json
    python3 scripts/kernel_spec_prover.py check \
        --receipt data/receipts/kernel_spec_proofs_receipt.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "kernel-spec-proof-verify/1"
MANIFEST_SCHEMA = "kernel-spec-proof-manifest/1"
CHECK_SCHEMA = "kernel-spec-proof-check/1"

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = Path("specs/kernel/manifest.json")
DEFAULT_RECEIPT = Path("data/receipts/kernel_spec_proofs_receipt.json")

EXPECTED_STATUSES = {"sat", "unsat"}
SPLITS = {"training", "verification"}
SPEC_COMPARE_KEYS = (
    "id",
    "path",
    "split",
    "expected",
    "status",
    "pass",
    "sha256",
    "bytes",
    "timeout_ms",
    "property",
)
TOP_COMPARE_KEYS = (
    "track",
    "manifest_path",
    "manifest_sha256",
    "split_filter",
    "solver",
    "verifier",
    "n_specs",
    "n_passed",
    "n_failed",
    "verdict",
    "splits",
)

ALLOWED_SMT_COMMANDS = {"assert", "declare-const", "declare-fun", "define-fun", "set-logic"}


class ManifestError(ValueError):
    """The proof manifest is malformed or unsafe to consume."""


class SolverUnavailable(RuntimeError):
    """The z3-solver Python package is not installed."""


class SpecFormatError(ValueError):
    """An SMT-LIB file is not a pure QF_BV proof obligation."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(Path(path).read_bytes())


def payload_digest(receipt: dict[str, Any]) -> str:
    """Canonical SHA-256 of a receipt with its self-hash field removed."""
    payload = {key: value for key, value in receipt.items() if key != "payload_sha256"}
    return _sha256_bytes(_canonical_json(payload))


def with_payload_digest(receipt: dict[str, Any]) -> dict[str, Any]:
    out = dict(receipt)
    out["payload_sha256"] = payload_digest(receipt)
    return out


def require_z3():
    try:
        import z3  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise SolverUnavailable(
            "z3-solver is required for kernel spec proofs; install it with "
            "`pip install z3-solver`"
        ) from exc
    return z3


def _repo_path(path: str | Path, root: Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else root / p


def _display_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _resolve_spec_path(manifest_dir: Path, rel: str) -> Path:
    rel_path = Path(rel)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        raise ManifestError(f"spec path must stay below the manifest directory: {rel!r}")
    base = manifest_dir.resolve()
    path = (base / rel_path).resolve()
    if not path.is_relative_to(base):
        raise ManifestError(f"spec path escapes the manifest directory: {rel!r}")
    return path


def _strip_smt_comments(source: str) -> str:
    """Remove SMT-LIB `;` comments while preserving string literals."""
    out: list[str] = []
    in_string = False
    i = 0
    while i < len(source):
        ch = source[i]
        if in_string:
            out.append(ch)
            if ch == '"':
                if i + 1 < len(source) and source[i + 1] == '"':
                    out.append('"')
                    i += 1
                else:
                    in_string = False
        elif ch == '"':
            in_string = True
            out.append(ch)
        elif ch == ";":
            while i < len(source) and source[i] != "\n":
                i += 1
            if i < len(source):
                out.append("\n")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def _top_level_smt_commands(source: str) -> tuple[list[str], str]:
    clean = _strip_smt_comments(source)
    commands: list[str] = []
    depth = 0
    in_string = False
    i = 0
    while i < len(clean):
        ch = clean[i]
        if in_string:
            if ch == '"':
                if i + 1 < len(clean) and clean[i + 1] == '"':
                    i += 1
                else:
                    in_string = False
        elif ch == '"':
            in_string = True
        elif ch == "(":
            if depth == 0:
                match = re.match(r"\(\s*([^\s()]+)", clean[i:])
                if match:
                    commands.append(match.group(1))
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise SpecFormatError("unbalanced SMT-LIB parentheses")
        i += 1
    if depth != 0 or in_string:
        raise SpecFormatError("unbalanced SMT-LIB parentheses or string literal")
    return commands, clean


def validate_smt_source(source: str) -> None:
    """Require a pure QF_BV obligation rather than an interactive solver script.

    Only declarations, function definitions and assertions are allowed. In
    particular, `(check-sat)`, `(get-model)`, `(set-option ...)`, `(push)` and
    `(pop)` cannot smuggle solver control into a proof artifact. Exactly one
    QF_BV logic declaration and at least one assertion are required.
    """
    commands, clean = _top_level_smt_commands(source)
    if not commands:
        raise SpecFormatError("SMT-LIB file has no top-level commands")
    disallowed = sorted(set(commands) - ALLOWED_SMT_COMMANDS)
    if disallowed:
        raise SpecFormatError(
            "disallowed top-level SMT-LIB command(s): " + ", ".join(disallowed)
        )
    logics = re.findall(r"\(\s*set-logic\s+([^\s()]+)", clean)
    if logics != ["QF_BV"]:
        raise SpecFormatError("SMT-LIB proof obligations must declare exactly `(set-logic QF_BV)`")
    if "assert" not in commands:
        raise SpecFormatError("SMT-LIB proof obligation contains no assertion")


def load_manifest(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load and strictly validate a kernel-spec-proof manifest."""
    try:
        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ManifestError(f"invalid manifest JSON: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ManifestError("manifest must be a JSON object")
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ManifestError(f"manifest schema must be {MANIFEST_SCHEMA!r}")
    if not isinstance(manifest.get("track"), str) or not manifest["track"]:
        raise ManifestError("manifest track must be a non-empty string")
    proofs = manifest.get("proofs")
    if not isinstance(proofs, list) or not proofs:
        raise ManifestError("manifest must contain a non-empty proofs array")

    allowed = {"id", "path", "expected", "split", "timeout_ms", "property"}
    seen: set[str] = set()
    entries: list[dict[str, Any]] = []
    for index, raw in enumerate(proofs):
        where = f"proofs[{index}]"
        if not isinstance(raw, dict):
            raise ManifestError(f"{where} must be an object")
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ManifestError(f"{where} has unknown field(s): {', '.join(unknown)}")
        spec_id = raw.get("id")
        spec_path = raw.get("path")
        expected = raw.get("expected")
        if not isinstance(spec_id, str) or not spec_id:
            raise ManifestError(f"{where}.id must be a non-empty string")
        if spec_id in seen:
            raise ManifestError(f"duplicate proof id: {spec_id}")
        seen.add(spec_id)
        if not isinstance(spec_path, str) or not spec_path:
            raise ManifestError(f"{where}.path must be a non-empty string")
        if expected not in EXPECTED_STATUSES:
            raise ManifestError(f"{where}.expected must be one of {sorted(EXPECTED_STATUSES)}")
        split = raw.get("split", "verification")
        if split not in SPLITS:
            raise ManifestError(f"{where}.split must be one of {sorted(SPLITS)}")
        timeout_ms = raw.get("timeout_ms", 10_000)
        if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int) or timeout_ms <= 0:
            raise ManifestError(f"{where}.timeout_ms must be a positive integer")
        prop = raw.get("property", "")
        if not isinstance(prop, str):
            raise ManifestError(f"{where}.property must be a string")
        entries.append(
            {
                "id": spec_id,
                "path": spec_path,
                "expected": expected,
                "split": split,
                "timeout_ms": timeout_ms,
                "property": prop,
            }
        )
    return manifest, entries


def verify_spec(entry: dict[str, Any], manifest_dir: Path, z3) -> dict[str, Any]:
    """Run one SMT-LIB proof obligation and return its receipt row."""
    started = time.perf_counter()
    row: dict[str, Any] = {
        "id": entry["id"],
        "path": entry["path"],
        "split": entry["split"],
        "expected": entry["expected"],
        "timeout_ms": entry["timeout_ms"],
        "property": entry["property"],
        "status": "error",
        "pass": False,
        "detail": "",
        "sha256": "",
        "bytes": 0,
    }
    try:
        spec_path = _resolve_spec_path(manifest_dir, entry["path"])
        data = spec_path.read_bytes()
        row["sha256"] = _sha256_bytes(data)
        row["bytes"] = len(data)
        source = data.decode("utf-8")
        validate_smt_source(source)
        solver = z3.Solver()
        solver.set("timeout", entry["timeout_ms"])
        solver.from_string(source)
        status = str(solver.check())
        row["status"] = status
        if status == "unknown":
            row["detail"] = solver.reason_unknown() or "solver returned unknown"
        row["pass"] = status == entry["expected"]
    except (OSError, UnicodeDecodeError, ManifestError, SpecFormatError) as exc:
        row["detail"] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:
        # z3 raises Z3Exception for malformed SMT-LIB. Keep the failure in
        # the receipt rather than losing half the batch to one bad proof.
        if exc.__class__.__module__.startswith("z3"):
            row["detail"] = f"{type(exc).__name__}: {exc}"
        else:
            raise
    finally:
        row["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return row


def verify_manifest(
    manifest_path: str | Path = DEFAULT_MANIFEST,
    *,
    root: str | Path = REPO_ROOT,
    split: str | None = None,
) -> dict[str, Any]:
    """Run the proof manifest and return a machine-checkable receipt."""
    if split is not None and split not in SPLITS:
        raise ManifestError(f"split filter must be one of {sorted(SPLITS)}")
    root_path = Path(root).resolve()
    manifest_file = _repo_path(manifest_path, root_path).resolve()
    manifest, entries = load_manifest(manifest_file)
    selected = [entry for entry in entries if split is None or entry["split"] == split]
    if not selected:
        raise ManifestError(f"manifest has no proofs for split {split!r}")

    z3 = require_z3()
    rows = [verify_spec(entry, manifest_file.parent, z3) for entry in selected]
    n_passed = sum(1 for row in rows if row["pass"])
    split_summary: dict[str, dict[str, int]] = {}
    for name in sorted(SPLITS):
        split_rows = [row for row in rows if row["split"] == name]
        if split_rows:
            split_summary[name] = {
                "specs": len(split_rows),
                "passed": sum(1 for row in split_rows if row["pass"]),
            }
    receipt: dict[str, Any] = {
        "schema": SCHEMA,
        "track": manifest["track"],
        "created_utc": _utc_now(),
        "manifest_path": _display_path(manifest_file, root_path),
        "manifest_sha256": _sha256_file(manifest_file),
        "split_filter": split,
        "solver": {"name": "z3", "version": z3.get_version_string()},
        "verifier": {
            "path": _display_path(Path(__file__).resolve(), root_path),
            "sha256": _sha256_file(Path(__file__)),
        },
        "n_specs": len(rows),
        "n_passed": n_passed,
        "n_failed": len(rows) - n_passed,
        "verdict": "PASS" if n_passed == len(rows) else "FAIL",
        "splits": split_summary,
        "specs": rows,
    }
    return with_payload_digest(receipt)


def _diff_keys(receipt_row: dict[str, Any], fresh_row: dict[str, Any]) -> list[str]:
    diffs = []
    for key in SPEC_COMPARE_KEYS:
        if receipt_row.get(key) != fresh_row.get(key):
            diffs.append(f"{key}: receipt={receipt_row.get(key)!r} fresh={fresh_row.get(key)!r}")
    return diffs


def check_receipt(
    receipt_path: str | Path = DEFAULT_RECEIPT,
    *,
    manifest_path: str | Path | None = None,
    root: str | Path = REPO_ROOT,
) -> dict[str, Any]:
    """Recompute the proof evidence represented by a receipt.

    The check intentionally ignores timestamps, timings and solver diagnostic
    prose. It does compare the canonical payload digest, solver/verifier
    provenance, split summaries, manifest hash, every spec content hash and
    every solver result. A receipt edited after the run therefore fails even
    when its prose verdict still says PASS.
    """
    root_path = Path(root).resolve()
    receipt_file = _repo_path(receipt_path, root_path).resolve()
    findings: list[str] = []
    try:
        stored = json.loads(receipt_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ManifestError(f"invalid receipt JSON: {exc}") from exc
    if not isinstance(stored, dict):
        raise ManifestError("receipt must be a JSON object")
    if stored.get("schema") != SCHEMA:
        findings.append(f"schema is {stored.get('schema')!r}, expected {SCHEMA!r}")
    recorded_digest = stored.get("payload_sha256")
    actual_digest = payload_digest(stored)
    if recorded_digest != actual_digest:
        findings.append(
            f"payload_sha256 mismatch: receipt={recorded_digest!r} recomputed={actual_digest!r}"
        )

    manifest_ref = manifest_path if manifest_path is not None else stored.get("manifest_path")
    if not isinstance(manifest_ref, (str, Path)) or not manifest_ref:
        raise ManifestError("receipt does not name a manifest_path")
    manifest_file = _repo_path(manifest_ref, root_path).resolve()
    fresh = verify_manifest(
        manifest_file,
        root=root_path,
        split=stored.get("split_filter"),
    )

    for key in TOP_COMPARE_KEYS:
        if stored.get(key) != fresh.get(key):
            findings.append(f"{key}: receipt={stored.get(key)!r} fresh={fresh.get(key)!r}")

    stored_specs = stored.get("specs")
    fresh_specs = fresh.get("specs", [])
    if not isinstance(stored_specs, list):
        findings.append("receipt specs field is not an array")
    elif len(stored_specs) != len(fresh_specs):
        findings.append(f"spec count: receipt={len(stored_specs)} fresh={len(fresh_specs)}")
    else:
        for index, (stored_row, fresh_row) in enumerate(zip(stored_specs, fresh_specs, strict=True)):
            if not isinstance(stored_row, dict):
                findings.append(f"specs[{index}] is not an object")
                continue
            diffs = _diff_keys(stored_row, fresh_row)
            if diffs:
                proof_id = stored_row.get("id", f"index {index}")
                findings.append(f"spec {proof_id}: " + "; ".join(diffs))

    return {
        "schema": CHECK_SCHEMA,
        "checked_utc": _utc_now(),
        "receipt_path": _display_path(receipt_file, root_path),
        "receipt_sha256": _sha256_file(receipt_file),
        "manifest_path": _display_path(manifest_file, root_path),
        "solver": fresh["solver"],
        "verdict": "PASS" if not findings else "FAIL",
        "findings": findings,
    }


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    verify = sub.add_parser("verify", help="run proof obligations and write a receipt")
    verify.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    verify.add_argument("--out", type=Path, default=DEFAULT_RECEIPT)
    verify.add_argument("--split", choices=sorted(SPLITS), default=None)

    check = sub.add_parser("check", help="recompute and validate an existing receipt")
    check.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    check.add_argument("--manifest", type=Path, default=None)
    check.add_argument("--out", type=Path, default=None,
                       help="optionally write the kernel-spec-proof-check/1 report")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "verify":
            receipt = verify_manifest(args.manifest, split=args.split)
            out = _repo_path(args.out, REPO_ROOT).resolve()
            write_json(out, receipt)
            summary = {
                "verdict": receipt["verdict"],
                "receipt": _display_path(out, REPO_ROOT),
                "n_specs": receipt["n_specs"],
                "n_passed": receipt["n_passed"],
                "payload_sha256": receipt["payload_sha256"],
            }
            print(json.dumps(summary, sort_keys=True))
            return 0 if receipt["verdict"] == "PASS" else 1

        report = check_receipt(args.receipt, manifest_path=args.manifest)
        if args.out is not None:
            write_json(_repo_path(args.out, REPO_ROOT).resolve(), report)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["verdict"] == "PASS" else 1
    except (ManifestError, SolverUnavailable, OSError) as exc:
        print(f"kernel-spec-prover: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
