#!/usr/bin/env python3
"""Report pass/fail per kernel spec from Coreglass's Lean 4 proof benchmark.

Reads the evidence JSON written by Coreglass's ``tools/lean_proof_bench.py`` and
exits 1 when a required proof fails or is missing. Usage:

    python3 scripts/lean_kernel_proof_gate.py lean-proof-evidence.json

The same evidence is also the source of the committed Lean 4 receipt
(``data/receipts/lean_kernel_proofs_receipt.json``) that CI keeps current:

    python3 scripts/lean_kernel_proof_gate.py --write evidence.json --out receipt.json
    python3 scripts/lean_kernel_proof_gate.py --check receipt.json [--suite proofs/lean]

``--check`` exits 1 when the receipt is missing, was edited after the fact,
is stale (pinned Coreglass ref or suite bytes moved), or records a proof
regression for a required theorem.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

# The Coreglass runner only counts files, so a dropped theorem would still pass there.
REQUIRED = {
    "01_kernel_arithmetic.lean": ("kernel_zero_add", "kernel_add_comm", "kernel_add_assoc"),
    "02_bit_lanes.lean": ("bitxor_comm", "bitxor_self", "bitxor_zero", "bitxor_assoc"),
    "03_memory_bounds.lean": (
        "clamp_index_in_bounds",
        "wrap_index_in_bounds",
        "clamp_index_zero_when_empty",
    ),
}

# Keep in sync with the coreglass checkout ref in .github/workflows/ci.yml.
COREGLASS_REF = "999d932ceb96cd61b7bad2afd5888afb57a6728f"
RECEIPT_SCHEMA = "lean-kernel-proof-receipt/1"


def _canonical(payload) -> bytes:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def payload_digest(receipt: dict) -> str:
    return hashlib.sha256(_canonical({k: v for k, v in receipt.items() if k != "payload_sha256"})).hexdigest()


def with_payload_digest(receipt: dict) -> dict:
    out = {k: v for k, v in receipt.items() if k != "payload_sha256"}
    out["payload_sha256"] = payload_digest(out)
    return out


def suite_digest(suite: Path) -> str:
    """Same digest Coreglass's tools/lean_proof_bench.py records in its evidence."""
    digest = hashlib.sha256()
    for path in sorted(p for p in suite.rglob("*.lean") if p.is_file()):
        rel = path.relative_to(suite).as_posix()
        digest.update(rel.encode("utf-8") + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def theorem_status(case: dict | None, name: str) -> str:
    if case is None:
        return "missing"
    if case["failures"]:
        return "failed"
    return "proved" if any(line.startswith(f"'{name}' ") for line in case["axiom_report"]) else "missing"


def problems(spec: str, case: dict | None) -> list[str]:
    if spec not in REQUIRED:
        return ["not listed in REQUIRED"]
    if case is None:
        return ["missing: no benchmark result"]
    found = list(case["failures"])
    for name in REQUIRED[spec]:
        if not any(line.startswith(f"'{name}' ") for line in case["axiom_report"]):
            found.append(f"missing proof: {name}")
    return found


def build_receipt(evidence: dict) -> dict:
    cases = {case["file"]: case for case in evidence.get("cases", [])}
    theorems = {
        spec: {name: theorem_status(cases.get(spec), name) for name in names}
        for spec, names in REQUIRED.items()
    }
    return with_payload_digest({
        "schema": RECEIPT_SCHEMA,
        "coreglass_ref": COREGLASS_REF,
        "suite_sha256": evidence.get("suite", {}).get("sha256", ""),
        "lean_version": evidence.get("lean", {}).get("version", ""),
        "theorems": theorems,
        "ok": all(status == "proved" for row in theorems.values() for status in row.values()),
    })


def write_main(argv: list[str]) -> int:
    if len(argv) != 3 or argv[1] != "--out":
        print("usage: lean_kernel_proof_gate.py --write EVIDENCE.json --out RECEIPT.json", file=sys.stderr)
        return 2
    path = Path(argv[0])
    if not path.is_file():
        print(f"{path}: no evidence, the benchmark did not run", file=sys.stderr)
        return 1
    try:
        evidence = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        print(f"{path}: unreadable evidence: {exc}", file=sys.stderr)
        return 1
    receipt = build_receipt(evidence)
    Path(argv[2]).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    proved = sum(status == "proved" for row in receipt["theorems"].values() for status in row.values())
    total = sum(len(row) for row in receipt["theorems"].values())
    print(f"{proved}/{total} required theorems proved; receipt: {argv[2]}", file=sys.stderr)
    for spec, row in receipt["theorems"].items():
        for name, status in row.items():
            if status != "proved":
                print(f"  {spec}: {name} {status}", file=sys.stderr)
    return 0 if receipt["ok"] else 1


def check_main(argv: list[str]) -> int:
    if len(argv) not in (1, 3) or (len(argv) == 3 and argv[1] != "--suite"):
        print("usage: lean_kernel_proof_gate.py --check RECEIPT.json [--suite proofs/lean]", file=sys.stderr)
        return 2
    path = Path(argv[0])
    if not path.is_file():
        print(f"{path}: missing receipt — generate it with --write from the benchmark evidence and commit it",
              file=sys.stderr)
        return 1
    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        print(f"{path}: unreadable receipt: {exc}", file=sys.stderr)
        return 1
    if not isinstance(receipt, dict) or receipt.get("schema") != RECEIPT_SCHEMA:
        print(f"{path}: not a {RECEIPT_SCHEMA} receipt", file=sys.stderr)
        return 1
    if receipt.get("payload_sha256") != payload_digest(receipt):
        print(f"{path}: edited after the fact (payload_sha256 mismatch)", file=sys.stderr)
        return 1
    if receipt.get("coreglass_ref") != COREGLASS_REF:
        print(f"{path}: stale — receipt pins {receipt.get('coreglass_ref')!r}, the gate pins {COREGLASS_REF}",
              file=sys.stderr)
        return 1
    if len(argv) == 3:
        suite = Path(argv[2])
        actual = suite_digest(suite) if suite.is_dir() else None
        if actual != receipt.get("suite_sha256"):
            print(f"{path}: stale — suite bytes changed (receipt records "
                  f"{str(receipt.get('suite_sha256'))[:12]}, checkout is {str(actual)[:12]}); rerun --write",
                  file=sys.stderr)
            return 1
    failed = [(spec, name, status)
              for spec, row in sorted(receipt.get("theorems", {}).items())
              for name, status in row.items()
              if status != "proved"]
    if failed:
        print(f"{path}: proof regression:", file=sys.stderr)
        for spec, name, status in failed:
            print(f"  {spec}: {name} {status}", file=sys.stderr)
        return 1
    total = sum(len(row) for row in receipt.get("theorems", {}).values())
    print(f"PASS: {total} required theorems proved; suite {str(receipt.get('suite_sha256'))[:12]}")
    return 0


def main(argv: list[str]) -> int:
    if argv and argv[0] == "--write":
        return write_main(argv[1:])
    if argv and argv[0] == "--check":
        return check_main(argv[1:])
    if len(argv) != 1:
        print("usage: lean_kernel_proof_gate.py EVIDENCE.json | "
              "--write EVIDENCE.json --out RECEIPT.json | --check RECEIPT.json [--suite proofs/lean]",
              file=sys.stderr)
        return 2
    path = Path(argv[0])
    if path.is_file():
        cases = {case["file"]: case for case in json.loads(path.read_text(encoding="utf-8"))["cases"]}
    else:
        print(f"{path}: no evidence, the benchmark did not run", file=sys.stderr)
        cases = {}

    failed = False
    print("| Kernel spec | Result | Detail |\n|---|---|---|")
    for spec in sorted(REQUIRED.keys() | cases.keys()):
        found = problems(spec, cases.get(spec))
        failed = failed or bool(found)
        detail = "; ".join(found) or f"{len(REQUIRED[spec])} theorems proved"
        print(f"| {spec} | {'FAIL' if found else 'PASS'} | {detail} |")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
