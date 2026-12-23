#!/usr/bin/env python3
"""RSI-3 kernel.genome — signed manifest for the discovered-kernel genome.

A ``kernel.genome`` document catalogs kernel candidates the RSI-3 pipeline
has discovered, each bound to its evidence: source hash, matched ABBA
receipt, wide-BF16 exactness case hash, and hardware-gate receipt. The whole
document is canonicalized (sorted keys, tight separators) and signed with
Ed25519 (``rsi3_ed25519``, RFC 8032) so a genome can be shipped to engine
repos and verified without trusting the transport.

Fail-closed rules:
- every entry needs ``kernel_id`` (unique), ``op`` and ``backend``;
- evidence hash fields, when present, must be 64-char sha256 hex;
- ``genome_id`` is the sha256 of the canonical entries array — editing any
  entry changes the id, and the signature covers the id, so tampering
  fails verification.

Usage:
    python3 scripts/rsi3_kernel_genome.py keygen
    python3 scripts/rsi3_kernel_genome.py sign --in genome-unsigned.json \
        --key <64-hex-seed> --out genome.json
    python3 scripts/rsi3_kernel_genome.py verify --file genome.json \
        --pub <64-hex-pubkey>
    python3 scripts/rsi3_kernel_genome.py build --entries entries.jsonl \
        --key <64-hex-seed> --out genome.json
    python3 scripts/rsi3_kernel_genome.py inspect --file genome.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rsi3_ed25519 as ed25519  # noqa: E402 — same scripts/ dir, stdlib-only

SCHEMA_GENOME = "selfforge-rsi3-kernel-genome/1"

_REQUIRED_ENTRY_FIELDS = ("kernel_id", "op", "backend")
_HASH_FIELDS = (
    "source_sha256",
    "candidate_patch_sha256",
    "abba_receipt_sha256",
    "pr_export_manifest_sha256",
)


def canonical_bytes(doc: dict[str, Any]) -> bytes:
    """Deterministic serialization covered by the signature."""
    return json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _is_sha256(text: Any) -> bool:
    return (
        isinstance(text, str)
        and len(text) == 64
        and all(c in "0123456789abcdef" for c in text)
    )


def validate_entries(entries: Any) -> list[str]:
    """Return a list of contract violations; empty means valid."""
    problems: list[str] = []
    if not isinstance(entries, list):
        return ["entries must be a list"]
    seen: set[str] = set()
    for i, entry in enumerate(entries):
        where = f"entries[{i}]"
        if not isinstance(entry, dict):
            problems.append(f"{where}: not an object")
            continue
        for field in _REQUIRED_ENTRY_FIELDS:
            if not isinstance(entry.get(field), str) or not entry[field].strip():
                problems.append(f"{where}: missing {field}")
        kid = entry.get("kernel_id")
        if isinstance(kid, str) and kid.strip():
            if kid in seen:
                problems.append(f"{where}: duplicate kernel_id {kid!r}")
            seen.add(kid)
        for field in _HASH_FIELDS:
            if (
                field in entry
                and entry[field] is not None
                and not _is_sha256(entry[field])
            ):
                problems.append(f"{where}: {field} is not a sha256 hex digest")
        for section in ("exactness", "hw_gate"):
            block = entry.get(section)
            if block is None:
                continue
            if not isinstance(block, dict):
                problems.append(f"{where}: {section} must be an object")
                continue
            for key, value in block.items():
                if (
                    key.endswith("_sha256")
                    and value is not None
                    and not _is_sha256(value)
                ):
                    problems.append(
                        f"{where}: {section}.{key} is not a sha256 hex digest"
                    )
    return problems


def build_genome(
    entries: list[dict[str, Any]], created_utc: str | None = None
) -> dict[str, Any]:
    """Unsigned genome document; genome_id binds the canonical entries."""
    problems = validate_entries(entries)
    if problems:
        raise ValueError("invalid entries: " + "; ".join(problems))
    genome_id = hashlib.sha256(
        canonical_bytes({"schema": SCHEMA_GENOME, "entries": entries})
    ).hexdigest()
    return {
        "schema": SCHEMA_GENOME,
        "genome_id": genome_id,
        "created_utc": created_utc
        or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "entry_count": len(entries),
        "entries": entries,
    }


def _signing_payload(doc: dict[str, Any]) -> bytes:
    """The bytes the signature covers: everything except the signature block."""
    return canonical_bytes({k: v for k, v in doc.items() if k != "signature"})


def sign_genome(doc: dict[str, Any], sk: bytes) -> dict[str, Any]:
    if doc.get("schema") != SCHEMA_GENOME:
        raise ValueError(f"not a {SCHEMA_GENOME} document")
    problems = validate_entries(doc.get("entries"))
    if problems:
        raise ValueError("invalid entries: " + "; ".join(problems))
    pk = ed25519.publickey(sk)
    sig = ed25519.sign(_signing_payload(doc), sk)
    out = dict(doc)
    out["signature"] = {
        "alg": "ed25519",
        "key_id": hashlib.sha256(pk).hexdigest()[:16],
        "public_key": pk.hex(),
        "sig": sig.hex(),
    }
    return out


def verify_genome(
    doc: dict[str, Any], pub_hex: str | None = None
) -> tuple[bool, list[str]]:
    """Verify schema, genome_id self-consistency, and the Ed25519 signature."""
    problems: list[str] = []
    if doc.get("schema") != SCHEMA_GENOME:
        problems.append(f"schema is {doc.get('schema')!r}, expected {SCHEMA_GENOME!r}")
        return False, problems
    problems.extend(validate_entries(doc.get("entries")))

    expected_id = hashlib.sha256(
        canonical_bytes({"schema": SCHEMA_GENOME, "entries": doc.get("entries")})
    ).hexdigest()
    if doc.get("genome_id") != expected_id:
        problems.append("genome_id does not match canonical entries (tampered?)")

    sig_block = doc.get("signature")
    if not isinstance(sig_block, dict):
        problems.append("missing signature block")
        return False, problems
    if sig_block.get("alg") != "ed25519":
        problems.append(f"unsupported signature alg {sig_block.get('alg')!r}")
    pk_hex = pub_hex or sig_block.get("public_key")
    try:
        pk = bytes.fromhex(pk_hex) if isinstance(pk_hex, str) else b""
    except ValueError:
        pk = b""
    if len(pk) != 32:
        problems.append("no usable public key (pass --pub or fix signature.public_key)")
        return False, problems
    sig_hex = sig_block.get("sig")
    try:
        sig = bytes.fromhex(sig_hex) if isinstance(sig_hex, str) else b""
    except ValueError:
        sig = b""
    if len(sig) != 64:
        problems.append("signature.sig is not 64 bytes of hex")
        return False, problems
    if not ed25519.verify(_signing_payload(doc), sig, pk):
        problems.append("Ed25519 signature does not verify")
    return not problems, problems


def _load_key(text: str) -> bytes:
    """Accept a 64-hex seed or a path to a file containing one."""
    candidate = text.strip()
    path = Path(candidate)
    if not _is_sha256(candidate) and path.is_file():
        candidate = path.read_text(encoding="utf-8").strip()
    try:
        sk = bytes.fromhex(candidate)
    except ValueError:
        raise SystemExit(f"bad key: expected 64-hex Ed25519 seed, got {text!r}")
    if len(sk) != 32:
        raise SystemExit("bad key: Ed25519 seed must be 32 bytes (64 hex chars)")
    return sk


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="RSI-3 signed kernel.genome manifest")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser(
        "keygen", help="Print a fresh Ed25519 seed + public key (seed is secret)"
    )

    p_sign = sub.add_parser("sign", help="Sign an unsigned genome JSON")
    p_sign.add_argument("--in", dest="inp", required=True)
    p_sign.add_argument("--key", required=True, help="64-hex seed or path to one")
    p_sign.add_argument("--out", required=True)

    p_ver = sub.add_parser("verify", help="Verify a signed genome JSON")
    p_ver.add_argument("--file", required=True)
    p_ver.add_argument("--pub", default=None, help="64-hex pubkey (default: embedded)")

    p_build = sub.add_parser("build", help="Build+sign a genome from an entries JSONL")
    p_build.add_argument(
        "--entries", required=True, help="JSONL of entry objects, or a JSON list"
    )
    p_build.add_argument("--key", required=True)
    p_build.add_argument("--out", required=True)

    p_insp = sub.add_parser("inspect", help="Print genome summary")
    p_insp.add_argument("--file", required=True)

    args = ap.parse_args(argv)

    if args.cmd == "keygen":
        sk, pk = ed25519.keygen()
        print(f"secret seed (keep private): {sk.hex()}")
        print(f"public key:                 {pk.hex()}")
        print("key_id:", hashlib.sha256(pk).hexdigest()[:16])
        return 0

    if args.cmd == "sign":
        doc = json.loads(Path(args.inp).read_text(encoding="utf-8"))
        signed = sign_genome(doc, _load_key(args.key))
        Path(args.out).write_text(
            json.dumps(signed, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"signed genome {signed['genome_id'][:16]} -> {args.out}")
        return 0

    if args.cmd == "verify":
        doc = json.loads(Path(args.file).read_text(encoding="utf-8"))
        ok, problems = verify_genome(doc, args.pub)
        for p in problems:
            print(f"FAIL: {p}", file=sys.stderr)
        print("verify:", "ok" if ok else "FAILED")
        return 0 if ok else 1

    if args.cmd == "build":
        raw = Path(args.entries).read_text(encoding="utf-8").strip()
        if raw.startswith("["):
            entries = json.loads(raw)
        else:
            entries = [json.loads(line) for line in raw.splitlines() if line.strip()]
        doc = build_genome(entries)
        signed = sign_genome(doc, _load_key(args.key))
        Path(args.out).write_text(
            json.dumps(signed, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(
            f"genome {signed['genome_id'][:16]} "
            f"({signed['entry_count']} entries) -> {args.out}"
        )
        return 0

    doc = json.loads(Path(args.file).read_text(encoding="utf-8"))
    ok, _problems = verify_genome(doc)
    print(
        json.dumps(
            {
                "schema": doc.get("schema"),
                "genome_id": doc.get("genome_id"),
                "entry_count": doc.get("entry_count"),
                "signature_valid": ok,
                "ops": sorted(
                    {e.get("op") for e in doc.get("entries", []) if isinstance(e, dict)}
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
