#!/usr/bin/env python3
"""Lean 4 kernel-proof verification for the SelfForge kernel specification track.

The SMT track (``scripts/kernel_spec_prover.py``) checks kernel obligations with
z3. This runner is its Lean 4 counterpart: it compiles every proof file named by
``specs/kernel/lean/manifest.json`` with the pinned Lean toolchain, audits the
axioms each required theorem depends on, and writes a machine-checkable
``lean-kernel-spec-proof-verify/1`` receipt.

``verify`` runs the kernel and writes the receipt. ``check`` recomputes the
receipt's canonical payload digest, manifest hash, per-file hashes, per-theorem
statuses and verdict *from a fresh kernel run*, so a receipt edited after the
fact fails even when its prose still says PASS. A missing Lean toolchain is
inconclusive (exit 3), never a pass.

Usage:
    python3 scripts/lean_kernel_spec_prover.py verify \
        --out data/receipts/lean_kernel_spec_proofs_receipt.json
    python3 scripts/lean_kernel_spec_prover.py check \
        --receipt data/receipts/lean_kernel_spec_proofs_receipt.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "lean-kernel-spec-proof-verify/1"
MANIFEST_SCHEMA = "lean-kernel-spec-proof-manifest/1"
CHECK_SCHEMA = "lean-kernel-spec-proof-check/1"

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = Path("specs/kernel/lean/manifest.json")
DEFAULT_RECEIPT = Path("data/receipts/lean_kernel_spec_proofs_receipt.json")

SPLITS = {"training", "verification"}
THEOREM_STATUSES = {"proved", "missing", "failed"}
ROW_STATUSES = {"proved", "failed", "refused", "error"}

# The three axioms Lean's own standard library is allowed to use. Anything else
# (sorryAx, Lean.ofReduceBool from native_decide, a user-declared axiom) means
# the theorem is not proved by the kernel as stated.
ALLOWED_AXIOMS = frozenset({"propext", "Quot.sound", "Classical.choice"})

# Refused before the kernel ever runs. A proof file that can import a library,
# declare its own axiom, or admit a goal proves nothing about the kernel spec,
# so the suite stays stdlib-only and axiom-free by construction.
BANNED_TOKENS = (
    "sorry",
    "sorryAx",
    "admit",
    "axiom",
    "opaque",
    "unsafe",
    "partial",
    "implemented_by",
    "extern",
    "native_decide",
    "import",
    # Anything that can print during elaboration would let a file forge the
    # `#print axioms` / `#check` output this runner parses.
    "IO",
    "eval",
    "dbgTrace",
    "dbg_trace",
    "trace",
    "logInfo",
    "macro",
    "macro_rules",
    "syntax",
    "elab",
    "elab_rules",
    "run_cmd",
    "initialize",
)

# Directives that evaluate or reduce terms, and so can emit forged reports.
BANNED_DIRECTIVES = ("eval", "reduce", "whnf", "synth", "guard_msgs")

SPEC_COMPARE_KEYS = (
    "id",
    "path",
    "split",
    "property",
    "timeout_ms",
    "smt_spec",
    "theorems",
    "status",
    "pass",
    "sha256",
    "bytes",
)
TOP_COMPARE_KEYS = (
    "track",
    "manifest_path",
    "manifest_sha256",
    "split_filter",
    "lean",
    "verifier",
    "n_specs",
    "n_passed",
    "n_failed",
    "n_theorems",
    "n_theorems_proved",
    "verdict",
    "splits",
)

_AXIOM_REPORT_RE = re.compile(
    r"'([^']+)'\s+(?:does not depend on any axioms|depends on axioms:\s*\[([^\]]*)\])"
)
# ``#check @foo`` prints ``foo : <type>``; long types wrap onto indented lines.
_CHECK_LINE_RE = re.compile(
    r"^(?:\S*:\d+:\d+:[ \t]*(?:information:[ \t]*)?)?([A-Za-z_][A-Za-z0-9_'.]*)[ \t]*:[ \t]+(.*)$"
)
_LEAN_VERSION_RE = re.compile(r"version\s+(\d+\.\d+\.\d+)")
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_'.]*")
_IDENT_CHAR_RE = re.compile(r"[A-Za-z0-9_']")
_CHAR_LITERAL_RE = re.compile(r"'(?:\\.|[^'\\\n])'")
_DIRECTIVE_RE = re.compile(r"#[ \t]*([A-Za-z_][A-Za-z0-9_']*)[ \t]*([^\n]*)")


class ManifestError(ValueError):
    """The proof manifest is malformed or unsafe to consume."""


class LeanUnavailable(RuntimeError):
    """No Lean toolchain is on PATH — inconclusive, never a pass."""


class ToolchainMismatch(RuntimeError):
    """The Lean on PATH is not the version the manifest pins."""


class SpecFormatError(ValueError):
    """A Lean proof file is not an acceptable kernel-spec proof."""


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


def _repo_path(path: str | Path, root: Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else root / p


def _display_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _resolve_spec_path(manifest_dir: Path, rel: str) -> Path:
    p = Path(rel)
    if p.is_absolute():
        raise ManifestError(f"spec path must be relative to the manifest: {rel!r}")
    resolved = (manifest_dir / p).resolve()
    try:
        resolved.relative_to(manifest_dir.resolve())
    except ValueError as exc:
        raise ManifestError(f"spec path escapes the manifest directory: {rel!r}") from exc
    return resolved


def _strip_lean_comments(source: str) -> str:
    """Blank out Lean comments and literals, keeping offsets stable.

    ``--`` line comments, nested ``/- -/`` block comments, ``"..."`` string
    literals and ``'c'`` character literals are replaced by spaces so the
    banned-token scan cannot be dodged by a comment and cannot be tripped by
    prose that mentions ``sorry``. Character literals matter: ``'"'`` would
    otherwise open a fake string and hide whatever follows it. An unterminated
    comment or string is a hard error rather than a silent partial scan.
    """
    out = list(source)
    i = 0
    n = len(source)
    block_depth = 0
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if ch == "'" and not (i and _IDENT_CHAR_RE.match(source[i - 1])):
            literal = _CHAR_LITERAL_RE.match(source, i)
            if literal is not None:
                for index in range(i, literal.end()):
                    out[index] = " "
                i = literal.end()
                continue
        if block_depth:
            if ch == "/" and nxt == "-":
                block_depth += 1
                out[i] = out[i + 1] = " "
                i += 2
                continue
            if ch == "-" and nxt == "/":
                block_depth -= 1
                out[i] = out[i + 1] = " "
                i += 2
                continue
            if ch != "\n":
                out[i] = " "
            i += 1
            continue
        if ch == "/" and nxt == "-":
            block_depth = 1
            out[i] = out[i + 1] = " "
            i += 2
            continue
        if ch == "-" and nxt == "-":
            while i < n and source[i] != "\n":
                out[i] = " "
                i += 1
            continue
        if ch == '"':
            out[i] = " "
            i += 1
            closed = False
            while i < n:
                if source[i] == "\\" and i + 1 < n:
                    out[i] = out[i + 1] = " "
                    i += 2
                    continue
                if source[i] == '"':
                    out[i] = " "
                    i += 1
                    closed = True
                    break
                if source[i] != "\n":
                    out[i] = " "
                i += 1
            if not closed:
                raise SpecFormatError("unterminated string literal")
            continue
        i += 1
    if block_depth:
        raise SpecFormatError("unterminated block comment")
    return "".join(out)


def validate_lean_source(source: str, theorems: list[str]) -> None:
    """Refuse anything that is not a self-contained, axiom-free kernel proof.

    Checked on the comment-stripped source so a doc comment cannot smuggle a
    banned construct past the scan, and so prose may still mention one. Each
    required theorem must be declared, must audit its own axioms, and must
    print its own type — the runner compares that type against the statement
    the manifest pins, so a file cannot quietly prove something weaker.
    """
    code = _strip_lean_comments(source)
    tokens = set(_TOKEN_RE.findall(code))
    banned = sorted(tokens & set(BANNED_TOKENS))
    if banned:
        raise SpecFormatError(f"banned construct(s) in proof file: {', '.join(banned)}")

    # Only the two audit directives this runner parses may appear, and only for
    # a required theorem: anything else could print a line the parsers mistake
    # for a kernel report.
    audits: dict[str, int] = {}
    checks: dict[str, int] = {}
    for match in _DIRECTIVE_RE.finditer(code):
        directive, argument = match.group(1), match.group(2).strip()
        if directive in BANNED_DIRECTIVES:
            raise SpecFormatError(f"banned directive in proof file: #{directive}")
        if directive == "print":
            audit = re.fullmatch(r"axioms[ \t]+([A-Za-z_][A-Za-z0-9_'.]*)", argument)
            if audit is None or audit.group(1) not in theorems:
                raise SpecFormatError(
                    f"unexpected directive '#print {argument}' — only "
                    "'#print axioms <required theorem>' is allowed"
                )
            audits[audit.group(1)] = audits.get(audit.group(1), 0) + 1
        elif directive == "check":
            checked = re.fullmatch(r"@([A-Za-z_][A-Za-z0-9_'.]*)", argument)
            if checked is None or checked.group(1) not in theorems:
                raise SpecFormatError(
                    f"unexpected directive '#check {argument}' — only "
                    "'#check @<required theorem>' is allowed"
                )
            checks[checked.group(1)] = checks.get(checked.group(1), 0) + 1

    for name in theorems:
        decl = re.search(
            rf"^[ \t]*(?:@\[[^\]]*\][ \t]*)?(?:private[ \t]+|protected[ \t]+)?(?:theorem|lemma)[ \t]+{re.escape(name)}\b",
            code,
            re.MULTILINE,
        )
        if decl is None:
            raise SpecFormatError(f"required theorem {name!r} is not declared as a theorem or lemma")
        if audits.get(name, 0) == 0:
            raise SpecFormatError(f"required theorem {name!r} has no '#print axioms' audit")
        if audits[name] > 1:
            raise SpecFormatError(
                f"required theorem {name!r} has {audits[name]} '#print axioms' audits; exactly one is required"
            )
        if checks.get(name, 0) == 0:
            raise SpecFormatError(f"required theorem {name!r} has no '#check @{name}' statement print")
        if checks[name] > 1:
            raise SpecFormatError(
                f"required theorem {name!r} has {checks[name]} '#check @{name}' prints; exactly one is required"
            )


def load_manifest(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load and strictly validate a lean-kernel-spec-proof manifest."""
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
    lean = manifest.get("lean")
    if not isinstance(lean, dict) or not isinstance(lean.get("version"), str) or not lean["version"]:
        raise ManifestError("manifest lean.version must pin a non-empty Lean version")
    if not isinstance(lean.get("archive_sha256"), str) or len(lean["archive_sha256"]) != 64:
        raise ManifestError("manifest lean.archive_sha256 must be a sha256 of the pinned archive")
    proofs = manifest.get("proofs")
    if not isinstance(proofs, list) or not proofs:
        raise ManifestError("manifest must contain a non-empty proofs array")

    allowed = {"id", "path", "split", "theorems", "timeout_ms", "property", "smt_spec"}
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
        if not isinstance(spec_id, str) or not spec_id:
            raise ManifestError(f"{where}.id must be a non-empty string")
        if spec_id in seen:
            raise ManifestError(f"duplicate proof id: {spec_id}")
        seen.add(spec_id)
        if not isinstance(spec_path, str) or not spec_path:
            raise ManifestError(f"{where}.path must be a non-empty string")
        split = raw.get("split", "verification")
        if split not in SPLITS:
            raise ManifestError(f"{where}.split must be one of {sorted(SPLITS)}")
        theorems = raw.get("theorems")
        if not isinstance(theorems, list) or not theorems:
            raise ManifestError(f"{where}.theorems must be a non-empty array")
        parsed_theorems: list[dict[str, str]] = []
        for position, item in enumerate(theorems):
            if not isinstance(item, dict):
                raise ManifestError(f"{where}.theorems[{position}] must be an object")
            extra = sorted(set(item) - {"name", "statement"})
            if extra:
                raise ManifestError(
                    f"{where}.theorems[{position}] has unknown field(s): {', '.join(extra)}"
                )
            name = item.get("name")
            statement = item.get("statement")
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_'.]*", name):
                raise ManifestError(f"{where}.theorems[{position}].name must be a Lean identifier")
            if not isinstance(statement, str) or not statement.strip():
                raise ManifestError(
                    f"{where}.theorems[{position}].statement must pin the theorem's type"
                )
            parsed_theorems.append({"name": name, "statement": statement})
        if len({item["name"] for item in parsed_theorems}) != len(parsed_theorems):
            raise ManifestError(f"{where}.theorems has duplicate names")
        timeout_ms = raw.get("timeout_ms", 120_000)
        if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int) or timeout_ms <= 0:
            raise ManifestError(f"{where}.timeout_ms must be a positive integer")
        prop = raw.get("property", "")
        if not isinstance(prop, str):
            raise ManifestError(f"{where}.property must be a string")
        smt_spec = raw.get("smt_spec")
        if smt_spec is not None and (not isinstance(smt_spec, str) or not smt_spec):
            raise ManifestError(f"{where}.smt_spec must be a non-empty string when present")
        entries.append(
            {
                "id": spec_id,
                "path": spec_path,
                "split": split,
                "theorems": parsed_theorems,
                "timeout_ms": timeout_ms,
                "property": prop,
                "smt_spec": smt_spec,
            }
        )
    return manifest, entries


def resolve_lean(lean: str | None = None) -> str:
    """Find the Lean binary, or report the run as inconclusive."""
    candidate = lean or os.environ.get("LEAN_KERNEL_SPEC_LEAN") or shutil.which("lean")
    if not candidate:
        raise LeanUnavailable(
            "no Lean binary on PATH (set --lean or LEAN_KERNEL_SPEC_LEAN): "
            "the proof is unverified, not accepted"
        )
    return candidate


def lean_version(lean: str) -> str:
    try:
        proc = subprocess.run(
            [lean, "--version"], capture_output=True, text=True, timeout=120, check=False
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise LeanUnavailable(f"could not run {lean} --version: {exc}") from exc
    if proc.returncode != 0:
        raise LeanUnavailable(f"{lean} --version exited {proc.returncode}: {proc.stderr.strip()}")
    return proc.stdout.strip().splitlines()[0] if proc.stdout.strip() else ""


def parse_axiom_report(output: str) -> dict[str, list[list[str]]]:
    """Map theorem name -> every axiom list its `#print axioms` audit reported.

    Every occurrence is kept: a name reported twice is ambiguous, and the
    caller fails it rather than trusting whichever line came first.
    """
    report: dict[str, list[list[str]]] = {}
    for match in _AXIOM_REPORT_RE.finditer(output):
        name = match.group(1)
        raw = match.group(2)
        axioms = [] if raw is None else [item.strip() for item in raw.split(",") if item.strip()]
        report.setdefault(name, []).append(axioms)
    return report


def parse_check_report(output: str) -> dict[str, list[str]]:
    """Map theorem name -> every type its `#check @name` printed.

    Only unindented lines start a new message; indented lines continue the
    previous type, which is how Lean wraps a long signature. Every occurrence
    is kept so a duplicated report fails instead of silently winning.
    """
    lines = output.splitlines()
    report: dict[str, list[str]] = {}
    index = 0
    while index < len(lines):
        match = _CHECK_LINE_RE.match(lines[index])
        if match is None or lines[index][:1] in (" ", "\t"):
            index += 1
            continue
        parts = [match.group(2).strip()]
        index += 1
        while index < len(lines) and lines[index][:1] in (" ", "\t") and lines[index].strip():
            parts.append(lines[index].strip())
            index += 1
        report.setdefault(match.group(1), []).append(" ".join(part for part in parts if part))
    return report


def normalize_statement(statement: str) -> str:
    """Whitespace-insensitive form used to compare a pinned and printed type."""
    return re.sub(r"\s+", "", statement)


def verify_spec(
    entry: dict[str, Any], manifest_dir: Path, lean: str, *, isolated: bool = False,
) -> dict[str, Any]:
    """Compile one Lean proof file and audit its required theorems.

    The exporter opts into a fresh working directory, no inherited Lean search
    paths, and strict kernel/warning flags. It stages the exact bytes it exports.
    """
    started = time.perf_counter()
    names = [item["name"] for item in entry["theorems"]]
    row: dict[str, Any] = {
        "id": entry["id"],
        "path": entry["path"],
        "split": entry["split"],
        "property": entry["property"],
        "timeout_ms": entry["timeout_ms"],
        "smt_spec": entry["smt_spec"],
        "theorems": {
            item["name"]: {
                "statement": item["statement"],
                "kernel_statement": "",
                "status": "missing",
                "axioms": [],
            }
            for item in entry["theorems"]
        },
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
        validate_lean_source(source, names)
    except (OSError, UnicodeDecodeError, ManifestError, SpecFormatError) as exc:
        row["status"] = "refused"
        row["detail"] = f"{type(exc).__name__}: {exc}"
        row["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
        return row

    command = [lean, str(spec_path)]
    env = None
    cwd = None
    if isolated:
        command = [lean, "-t0", "-DwarningAsError=true", spec_path.name]
        env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8"}
        cwd = spec_path.parent
    try:
        proc = subprocess.run(
            command,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=entry["timeout_ms"] / 1000,
            check=False,
        )
    except subprocess.TimeoutExpired:
        row["status"] = "error"
        row["detail"] = f"TimeoutExpired: lean exceeded {entry['timeout_ms']} ms"
        row["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
        return row
    except OSError as exc:
        row["status"] = "error"
        row["detail"] = f"OSError: {exc}"
        row["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
        return row

    output = f"{proc.stdout}\n{proc.stderr}"
    reports = parse_axiom_report(output)
    printed = parse_check_report(output)
    detail = ""
    for item in entry["theorems"]:
        name = item["name"]
        pinned = item["statement"]
        record = row["theorems"][name]
        axiom_reports = reports.get(name, [])
        statements = printed.get(name, [])
        measured = statements[0] if len(statements) == 1 else ""
        record["kernel_statement"] = measured
        if len(axiom_reports) > 1 or len(statements) > 1:
            record["status"] = "failed"
            detail = detail or (
                f"{name} produced {len(axiom_reports)} axiom report(s) and "
                f"{len(statements)} statement print(s); exactly one of each is required"
            )
            continue
        if not axiom_reports:
            record["status"] = "missing"
            detail = detail or f"no '#print axioms' report for {name}"
            continue
        record["axioms"] = axiom_reports[0]
        if not measured:
            record["status"] = "missing"
            detail = detail or f"no '#check @{name}' statement was printed"
            continue
        if normalize_statement(measured) != normalize_statement(pinned):
            record["status"] = "failed"
            detail = detail or (
                f"{name} proves a different statement than the manifest pins: "
                f"kernel={measured!r} manifest={pinned!r}"
            )
            continue
        disallowed = sorted(set(record["axioms"]) - ALLOWED_AXIOMS)
        if disallowed:
            record["status"] = "failed"
            detail = detail or f"{name} depends on disallowed axiom(s): {', '.join(disallowed)}"
            continue
        record["status"] = "proved"

    if proc.returncode != 0:
        row["status"] = "failed"
        row["detail"] = f"lean exited {proc.returncode}: {output.strip()[-500:]}"
    elif any(item["status"] != "proved" for item in row["theorems"].values()):
        row["status"] = "failed"
        row["detail"] = detail or "a required theorem is not proved by the kernel"
    else:
        row["status"] = "proved"
        row["pass"] = True
        row["detail"] = ""
    row["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return row


def verify_manifest(
    manifest_path: str | Path = DEFAULT_MANIFEST,
    *,
    root: str | Path = REPO_ROOT,
    split: str | None = None,
    lean: str | None = None,
) -> dict[str, Any]:
    """Run the Lean kernel over the manifest and return a machine-checkable receipt."""
    if split is not None and split not in SPLITS:
        raise ManifestError(f"split filter must be one of {sorted(SPLITS)}")
    root_path = Path(root).resolve()
    manifest_file = _repo_path(manifest_path, root_path).resolve()
    manifest, entries = load_manifest(manifest_file)
    selected = [entry for entry in entries if split is None or entry["split"] == split]
    if not selected:
        raise ManifestError(f"manifest has no proofs for split {split!r}")

    for entry in selected:
        if entry["smt_spec"] is not None:
            reference = (manifest_file.parent / entry["smt_spec"]).resolve()
            if not reference.is_file():
                raise ManifestError(
                    f"proof {entry['id']} names a missing smt_spec: {entry['smt_spec']!r}"
                )

    lean_bin = resolve_lean(lean)
    version = lean_version(lean_bin)
    measured = _LEAN_VERSION_RE.search(version)
    pinned = manifest["lean"]["version"]
    if measured is None or measured.group(1) != pinned:
        raise ToolchainMismatch(
            f"manifest pins Lean {pinned} but {lean_bin} reports {version!r}"
        )

    rows = [verify_spec(entry, manifest_file.parent, lean_bin) for entry in selected]
    n_passed = sum(1 for row in rows if row["pass"])
    theorem_rows = [item for row in rows for item in row["theorems"].values()]
    split_summary: dict[str, dict[str, int]] = {}
    for name in sorted(SPLITS):
        split_rows = [row for row in rows if row["split"] == name]
        if split_rows:
            split_theorems = [item for row in split_rows for item in row["theorems"].values()]
            split_summary[name] = {
                "specs": len(split_rows),
                "passed": sum(1 for row in split_rows if row["pass"]),
                "theorems": len(split_theorems),
                "theorems_proved": sum(1 for item in split_theorems if item["status"] == "proved"),
            }
    receipt: dict[str, Any] = {
        "schema": SCHEMA,
        "track": manifest["track"],
        "created_utc": _utc_now(),
        "manifest_path": _display_path(manifest_file, root_path),
        "manifest_sha256": _sha256_file(manifest_file),
        "split_filter": split,
        "lean": {
            "version": version,
            "pinned": pinned,
            "archive_sha256": manifest["lean"]["archive_sha256"],
        },
        "verifier": {
            "path": _display_path(Path(__file__).resolve(), root_path),
            "sha256": _sha256_file(Path(__file__)),
        },
        "n_specs": len(rows),
        "n_passed": n_passed,
        "n_failed": len(rows) - n_passed,
        "n_theorems": len(theorem_rows),
        "n_theorems_proved": sum(1 for item in theorem_rows if item["status"] == "proved"),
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
    split: str | None = None,
    root: str | Path = REPO_ROOT,
    lean: str | None = None,
) -> dict[str, Any]:
    """Recompute the proof evidence a receipt represents, from a fresh kernel run.

    Timestamps, timings and compiler prose are metadata and are deliberately
    excluded from the comparison; everything a proof depends on is not.

    The receipt's own ``manifest_path`` and ``split_filter`` are evidence, not
    instructions: the recomputation targets the manifest and split given by the
    caller (the full committed suite by default), and a receipt that names a
    different manifest or a narrower split is reported as a finding. Otherwise
    an edited, re-sealed receipt could point the check at a weaker suite.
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
    if split is not None and split not in SPLITS:
        raise ManifestError(f"split filter must be one of {sorted(SPLITS)}")

    manifest_ref = manifest_path if manifest_path is not None else DEFAULT_MANIFEST
    manifest_file = _repo_path(manifest_ref, root_path).resolve()
    fresh = verify_manifest(
        manifest_file,
        root=root_path,
        split=split,
        lean=lean,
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
        "lean": fresh["lean"],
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
    parser.add_argument("--lean", default=None, help="path to the pinned Lean binary")
    sub = parser.add_subparsers(dest="command", required=True)

    verify = sub.add_parser("verify", help="run the Lean kernel over the manifest and write a receipt")
    verify.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    verify.add_argument("--out", type=Path, default=DEFAULT_RECEIPT)
    verify.add_argument("--split", choices=sorted(SPLITS), default=None)
    verify.add_argument("--lean", default=argparse.SUPPRESS, help="path to the pinned Lean binary")

    check = sub.add_parser("check", help="recompute and validate an existing receipt")
    check.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    check.add_argument("--manifest", type=Path, default=None,
                       help="manifest to recompute against (default: the committed suite)")
    check.add_argument("--split", choices=sorted(SPLITS), default=None,
                       help="split to recompute; must match the receipt's split_filter")
    check.add_argument("--lean", default=argparse.SUPPRESS, help="path to the pinned Lean binary")
    check.add_argument("--out", type=Path, default=None,
                       help="optionally write the lean-kernel-spec-proof-check/1 report")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "verify":
            receipt = verify_manifest(args.manifest, split=args.split, lean=args.lean)
            out = _repo_path(args.out, REPO_ROOT).resolve()
            write_json(out, receipt)
            summary = {
                "verdict": receipt["verdict"],
                "receipt": _display_path(out, REPO_ROOT),
                "n_specs": receipt["n_specs"],
                "n_passed": receipt["n_passed"],
                "n_theorems": receipt["n_theorems"],
                "n_theorems_proved": receipt["n_theorems_proved"],
                "payload_sha256": receipt["payload_sha256"],
            }
            print(json.dumps(summary, sort_keys=True))
            return 0 if receipt["verdict"] == "PASS" else 1

        report = check_receipt(
            args.receipt, manifest_path=args.manifest, split=args.split, lean=args.lean
        )
        if args.out is not None:
            write_json(_repo_path(args.out, REPO_ROOT).resolve(), report)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["verdict"] == "PASS" else 1
    except LeanUnavailable as exc:
        print(f"lean-kernel-spec-prover: {exc}", file=sys.stderr)
        return 3
    except ToolchainMismatch as exc:
        print(f"lean-kernel-spec-prover: {exc}", file=sys.stderr)
        return 1
    except (ManifestError, SpecFormatError, OSError) as exc:
        print(f"lean-kernel-spec-prover: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
