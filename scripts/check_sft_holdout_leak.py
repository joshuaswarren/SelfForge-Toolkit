#!/usr/bin/env python3
"""Fail when any held-out Lean theorem appears in an exported SFT dataset.

The exporter (``scripts/export_lean_spec_sft.py``) rejects holdout overlap at
export time. This checker is the belt to those braces: it scans the dataset
that was actually written and fails CI if any row names a held-out theorem or
states a held-out problem — at identity level, statement level, or as a
normalized substring of any chat message. Run it on every dataset this repo
exports:

    python3 scripts/export_lean_spec_sft.py --out rows.jsonl
    python3 scripts/check_sft_holdout_leak.py --dataset rows.jsonl

Exit codes: 0 no held-out theorem found, 1 leak(s) found, 2 structural error.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__:
    from . import export_lean_spec_sft as exporter
    from . import lean_kernel_spec_prover as verifier
    from . import run_lean_holdout_benchmark as bench
else:
    import export_lean_spec_sft as exporter
    import lean_kernel_spec_prover as verifier
    import run_lean_holdout_benchmark as bench


def row_leaks(row: dict, ids: set[str], statements: set[str]) -> list[str]:
    """Every way one dataset row leaks a held-out theorem. Empty means clean."""
    leaks: list[str] = []
    row_id = row.get("id")
    if isinstance(row_id, str) and exporter._key(row_id) in ids:
        leaks.append(f"row id {row_id!r} is a held-out theorem identity")
    receipt = row.get("proof_receipt")
    theorems = receipt.get("theorems") if isinstance(receipt, dict) else None
    if isinstance(theorems, dict):
        for name, item in theorems.items():
            if exporter._key(str(name)) in ids:
                leaks.append(f"row proves held-out theorem {name!r}")
            if not isinstance(item, dict):
                continue
            for field in ("statement", "kernel_statement"):
                value = item.get(field)
                if isinstance(value, str) and verifier.normalize_statement(value) in statements:
                    leaks.append(
                        f"row theorem {name!r} states a held-out problem ({field}: {value!r})"
                    )
    for message in row.get("messages", []):
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            continue
        # Raw content, comments included: any occurrence of a holdout name in
        # the dataset is contamination, whatever syntax carries it.
        named = sorted(
            token for token in verifier._TOKEN_RE.findall(content)
            if exporter._key(token) in ids
        )
        if named:
            leaks.append(f"message names held-out theorem(s): {', '.join(sorted(set(named)))}")
        normalized = verifier.normalize_statement(content)
        for statement in statements:
            if statement in normalized:
                leaks.append(f"message states a held-out problem ({statement!r})")
    return leaks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dataset", type=Path, required=True, help="exported SFT JSONL to scan")
    parser.add_argument(
        "--index", type=Path,
        help="held-out index to scan against (default: specs/kernel/lean/benchmark_holdout.json)",
    )
    args = parser.parse_args(argv)
    try:
        holdout = bench.load_holdout(args.index)
    except bench.BenchmarkConfigError as exc:
        print(f"check-sft-holdout-leak: {exc}", file=sys.stderr)
        return 2
    ids = {exporter._key(name) for name in holdout}
    statements = {verifier.normalize_statement(text) for text in holdout.values()}

    leaks: list[str] = []
    rows = 0
    try:
        with args.dataset.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    print(f"check-sft-holdout-leak: {args.dataset}:{line_no}: invalid JSON: {exc}",
                          file=sys.stderr)
                    return 2
                if not isinstance(row, dict):
                    print(f"check-sft-holdout-leak: {args.dataset}:{line_no}: row must be an object",
                          file=sys.stderr)
                    return 2
                rows += 1
                for leak in row_leaks(row, ids, statements):
                    leaks.append(f"{args.dataset}:{line_no}: {leak}")
    except OSError as exc:
        print(f"check-sft-holdout-leak: cannot read dataset: {exc}", file=sys.stderr)
        return 2
    for leak in leaks:
        print(f"check-sft-holdout-leak: LEAK {leak}", file=sys.stderr)
    if leaks:
        print(
            f"check-sft-holdout-leak: {len(leaks)} leak(s) in {rows} row(s) of {args.dataset}",
            file=sys.stderr,
        )
        return 1
    print(
        f"check-sft-holdout-leak: {rows} row(s) scanned, no held-out theorem found"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
