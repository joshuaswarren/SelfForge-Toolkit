#!/usr/bin/env python3
"""Export standalone Lean kernel specs as chat SFT JSONL. No network or Lake."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__:
    from . import lean_kernel_proof_gate as benchmark
    from . import lean_kernel_spec_prover as verifier
else:
    import lean_kernel_proof_gate as benchmark
    import lean_kernel_spec_prover as verifier

SPEC_MANIFEST = verifier.REPO_ROOT / verifier.DEFAULT_MANIFEST
BENCHMARK_HOLDOUT = SPEC_MANIFEST.with_name("benchmark_holdout.json")
LEAN_BUILD = "Lean (version 4.5.0, commit 1a3021f98e55, Release)"
DECLARATION = re.compile(r"(?<![\w.'])(?:theorem|lemma)\s+([^\s(:{\[]+)")
# Do not allow a candidate to change the printer, kernel options, or syntax
# the existing verifier bases its reports on. This is a standalone spec
# format for reviewed sources, not a sandbox for arbitrary Lean programs.
EXTRA_BANNED = {
    "set_option", "notation", "infix", "infixl", "infixr", "prefix", "postfix",
    "run_tac", "run_elab", "prelude", "declare_syntax_cat",
    # Namespaces and sections change the full name a theorem elaborates under;
    # candidates must declare the manifest's theorems directly.
    "namespace", "section", "end", "open", "example",
    # Instances, attributes and deriving clauses silently reinterpret the very
    # identifiers a pinned statement uses. Defs are explicit values named in
    # the exported row; instances are not, so they are refused outright.
    "instance", "structure", "class", "attribute", "deriving",
}
# Mirror of the verifier's isolated environment: no inherited LEAN_PATH, no
# project search paths, no user config for the restatement probes either.
PROBE_ENV = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8"}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value: dict) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _key(value: str) -> str:
    return re.sub(r"[-_]+", "-", value.casefold())


def _identities(entry: dict) -> set[str]:
    keys = {entry["id"], Path(entry["path"]).stem}
    keys.update(item["name"] for item in entry["theorems"])
    if entry["smt_spec"]:
        keys.add(Path(entry["smt_spec"]).stem)
    return {_key(key) for key in keys}


def _statements(entry: dict) -> set[str]:
    return {verifier.normalize_statement(item["statement"]) for item in entry["theorems"]}


def _holdout(canonical_entries: list[dict]) -> tuple[set[str], set[str], list[tuple[str, str]]]:
    """Reserve all of Coreglass's pinned benchmark and SelfForge verification."""
    index = json.loads(BENCHMARK_HOLDOUT.read_text(encoding="utf-8"))
    names = {name for names in benchmark.REQUIRED.values() for name in names}
    if (not isinstance(index, dict) or index.get("coreglass_ref") != benchmark.COREGLASS_REF
            or not isinstance(index.get("statements"), dict)
            or index["statements"].keys() != names
            or any(not isinstance(s, str) or not s.strip() for s in index["statements"].values())):
        raise verifier.ManifestError("held-out statement index does not match the pinned Coreglass benchmark")
    ids = {_key(name) for name in names} | {_key(Path(path).stem) for path in benchmark.REQUIRED}
    statements = {verifier.normalize_statement(s) for s in index["statements"].values()}
    for entry in canonical_entries:
        if entry["split"] == "verification":
            ids.update(_identities(entry))
            statements.update(_statements(entry))
    named = sorted(index["statements"].items())
    return ids, statements, named


def _toolchain(alias: str | None) -> tuple[str, str]:
    selected = shutil.which(verifier.resolve_lean(alias))
    if selected is None:
        raise verifier.LeanUnavailable("the installed Lean release executable was not found")
    binary = Path(selected).resolve()
    # Invoking an elan shim can fetch a toolchain on demand. The offline
    # command only invokes an installed distribution, never a launcher.
    if not (binary.parent.parent / "lib/lean/Init.olean").is_file():
        raise verifier.LeanUnavailable("use --lean /path/to/installed/release/bin/lean (not an elan shim)")
    version = verifier.lean_version(str(binary))
    if version != LEAN_BUILD:
        raise verifier.ToolchainMismatch(f"expected {LEAN_BUILD}, got {version!r}")
    return str(binary), version


def _validate_payload(source: str, theorems: list[dict]) -> None:
    code = verifier._strip_lean_comments(source)
    # The entire file becomes the completion; do not silently ship extra
    # theorem declarations that weren't checked against the task and split.
    names = sorted(item["name"] for item in theorems)
    if sorted(DECLARATION.findall(code)) != names:
        raise verifier.SpecFormatError("source must declare exactly the manifest theorems")
    banned = sorted(set(verifier._TOKEN_RE.findall(code)) & EXTRA_BANNED)
    if banned or any(ch in code for ch in "«»"):
        raise verifier.SpecFormatError(f"unsupported proof syntax: {', '.join(banned) or 'quoted identifier'}")
    if any(m[1] not in {"print", "check"} for m in verifier._DIRECTIVE_RE.finditer(code)):
        raise verifier.SpecFormatError("only #print axioms and #check directives are permitted")


def _probe_error_lines(output: str) -> set[int]:
    """Line numbers of probe.lean diagnostics in a kernel run's output.

    Only message-leading locations count (optionally prefixed by Lean's
    ``info:``/``information:``/``warning:``/``error:`` tag); a ``probe.lean:N:M``
    mentioned inside a message body is never a diagnostic location.
    """
    pattern = r"(?m)^(?:(?:info|information|warning|error):\s*)?probe\.lean:(\d+):\d+:"
    return {int(line) for line in re.findall(pattern, output)}


def _probe(
    binary: str,
    source: str,
    candidate_statements: list[str],
    holdout_statements: list[tuple[str, str]],
    prior_statements: list[tuple[str, str]],
    timeout_ms: int,
) -> dict | None:
    """Ask the kernel whether a candidate restates a held-out or earlier row.

    Text matching only catches verbatim copies. For everything else the probe
    appends one `example : (S) = (C) := rfl` per pair and lets the pinned
    kernel decide definitional equality of the two propositions — alpha-renamed
    binders and whitespace agree, so they are rejected too. A holdout statement
    naming an identifier the candidate never defines simply fails to elaborate
    (no match), while a candidate actually restating the benchmark problem must
    define that identifier and then compares definitionally equal.
    """
    pairs: list[dict] = [
        {"reason": "held_out", "label": name, "stmt": stmt, "cand": cand}
        for name, stmt in holdout_statements
        for cand in candidate_statements
    ] + [
        {"reason": "duplicate", "label": row_id, "stmt": stmt, "cand": cand}
        for row_id, stmt in prior_statements
        for cand in candidate_statements
    ]
    if not pairs:
        return None
    body = source.splitlines(keepends=True)
    if body and not body[-1].endswith("\n"):
        body[-1] += "\n"
    body.append("\n")
    offsets = []
    for pair in pairs:
        offsets.append(len(body) + 1)  # 1-indexed line of the example being appended
        body.append(f"example : ({pair['stmt']}) = ({pair['cand']}) := rfl\n")
    with tempfile.TemporaryDirectory() as probe_dir:
        path = Path(probe_dir) / "probe.lean"
        path.write_text("".join(body), encoding="utf-8")
        try:
            proc = subprocess.run(
                [binary, "-t0", "-DwarningAsError=true", path.name],
                cwd=probe_dir,
                env=PROBE_ENV,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=timeout_ms / 1000,
                check=False,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            return {"reason": "error", "detail": f"restatement probe failed: {exc}"}
    reported = _probe_error_lines(f"{proc.stdout}\n{proc.stderr}")
    if reported - set(offsets):
        # The candidate body was already kernel-verified in this environment,
        # so any diagnostic outside the probe examples is unexpected — fail
        # closed instead of silently shipping the row.
        return {"reason": "error", "detail": "restatement probe reported diagnostics outside the probe examples"}
    matched = [pairs[index] for index, offset in enumerate(offsets) if offset not in reported]
    for reason in ("held_out", "duplicate"):
        hits = [pair for pair in matched if pair["reason"] == reason]
        if hits:
            hit = hits[0]
            detail = (
                f"statement is a kernel-level restatement of held-out problem {hit['label']!r} "
                f"({hit['stmt']!r})"
                if reason == "held_out"
                else f"statement is a kernel-level restatement of earlier row {hit['label']!r} "
                     f"({hit['stmt']!r})"
            )
            return {"reason": reason, "detail": detail}
    return None


def _sft_row(entry: dict, source: str, proof: dict, toolchain: dict, provenance: dict) -> dict:
    source_hash = proof["sha256"]
    receipt = {
        "schema": "lean-spec-sft-proof-receipt/1",
        "proof_id": entry["id"],
        "source_sha256": source_hash,
        "toolchain": toolchain,
        "verifier_sha256": provenance["verifier"],
        "exporter_sha256": provenance["exporter"],
        "holdout_index_sha256": provenance["holdout_index"],
        "manifest_sha256": provenance["manifest"],
        "status": proof["status"],
        "theorems": proof["theorems"],
    }
    expected = "\n".join(f"- {t['name']} : {t['statement']}" for t in entry["theorems"])
    return {
        "schema": "lean-spec-sft/1",
        "id": entry["id"],
        "split": "training",
        "messages": [
            {"role": "user", "content": (
                f"Write a self-contained Lean 4 proof of this kernel spec: {entry['property']}\n\n"
                f"Required theorem types:\n{expected}"
            )},
            {"role": "assistant", "content": source},
        ],
        "source_sha256": source_hash,
        "lean_version": toolchain["version"],
        "proof_receipt_sha256": _sha256(_json_bytes(receipt)),
        "proof_receipt": receipt,
    }


def export(manifest_path: Path, out: Path, lean: str | None = None) -> dict:
    pinned, canonical_entries = verifier.load_manifest(SPEC_MANIFEST)
    manifest, entries = verifier.load_manifest(manifest_path)
    if manifest["lean"] != pinned["lean"]:
        raise verifier.ToolchainMismatch("candidate manifest must use the repository's pinned toolchain")
    holdout_ids, holdout_statements, holdout_named = _holdout(canonical_entries)
    binary, version = _toolchain(lean)
    toolchain = {"version": version, "archive_sha256": pinned["lean"]["archive_sha256"]}
    provenance = {
        "verifier": _sha256(Path(verifier.__file__).read_bytes()),
        "exporter": _sha256(Path(__file__).read_bytes()),
        "holdout_index": _sha256(BENCHMARK_HOLDOUT.read_bytes()),
        "manifest": _sha256(manifest_path.read_bytes()),
    }
    seen_sources: set[str] = set()
    seen_statements: set[str] = set()
    seen_identities: set[str] = set()
    prior_statements: list[tuple[str, str]] = []
    rejected = []
    dataset_hash = hashlib.sha256()
    count = 0

    # Publish only a complete, deterministic file, even when some proofs fail.
    with tempfile.TemporaryDirectory(dir=out.parent) as output_dir:
        staged_out = Path(output_dir) / "dataset.jsonl"
        with staged_out.open("wb") as dataset:
            for entry in sorted(entries, key=lambda item: item["id"]):
                proof_id = entry["id"]
                statements = _statements(entry)
                identities = _identities(entry)
                if (entry["split"] != "training" or identities & holdout_ids
                        or statements & holdout_statements):
                    rejected.append({"id": proof_id, "reason": "held_out"})
                    continue
                try:
                    data = verifier._resolve_spec_path(manifest_path.parent, entry["path"]).read_bytes()
                    source = data.decode("utf-8")
                    _validate_payload(source, entry["theorems"])
                except (OSError, ValueError) as exc:
                    rejected.append({"id": proof_id, "reason": "refused", "detail": str(exc)})
                    continue
                source_hash = _sha256(data)
                if (source_hash in seen_sources or statements & seen_statements
                        or identities & seen_identities):
                    rejected.append({"id": proof_id, "reason": "duplicate"})
                    continue
                with tempfile.TemporaryDirectory() as proof_dir:
                    path = Path(proof_dir) / "Submission.lean"
                    path.write_bytes(data)
                    proof = verifier.verify_spec(
                        {**entry, "path": path.name}, path.parent, binary, isolated=True,
                    )
                if not proof["pass"] or proof["sha256"] != source_hash:
                    rejected.append({"id": proof_id, "reason": proof["status"], "detail": proof["detail"]})
                    continue
                candidate_statements = [item["statement"] for item in entry["theorems"]]
                probe = _probe(
                    binary, source, candidate_statements, holdout_named,
                    prior_statements, entry["timeout_ms"],
                )
                if probe is not None:
                    rejected.append({"id": proof_id, **probe})
                    continue
                line = _json_bytes(_sft_row(entry, source, proof, toolchain, provenance)) + b"\n"
                dataset.write(line)
                dataset_hash.update(line)
                count += 1
                seen_sources.add(source_hash)
                seen_statements.update(statements)
                seen_identities.update(identities)
                prior_statements.extend((proof_id, item["statement"]) for item in entry["theorems"])
        staged_out.replace(out)
    return {"rows": count, "sha256": dataset_hash.hexdigest(), "rejected": rejected}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=SPEC_MANIFEST,
                        help="trusted candidate manifest, defaults to the repository kernel specs")
    parser.add_argument("--out", type=Path, required=True, help="output JSONL (parent must exist)")
    parser.add_argument("--lean", help="installed release executable (not an elan shim)")
    args = parser.parse_args(argv)
    try:
        result = export(args.manifest, args.out, args.lean)
    except (OSError, ValueError, verifier.LeanUnavailable, verifier.ToolchainMismatch) as exc:
        print(f"export-lean-spec-sft: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0 if result["rows"] else 1


if __name__ == "__main__":
    sys.exit(main())
