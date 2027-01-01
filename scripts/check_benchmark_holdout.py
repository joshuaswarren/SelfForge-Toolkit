#!/usr/bin/env python3
"""Check the committed SFT holdout index against the pinned Coreglass kernel output.

`specs/kernel/lean/benchmark_holdout.json` is the statement-level index the SFT
exporter uses to refuse held-out benchmark problems. Hand-transcribed types
drift silently, and a wrong statement disables leakage rejection for exactly
that problem — so this checker regenerates each required theorem's type from
the pinned Coreglass checkout with the pinned Lean kernel (`#check @name`) and
compares it to the committed index. Any drift, stale ref, missing or extra
name fails the run; `--fix` rewrites the index from kernel output.

Usage:
    python3 scripts/check_benchmark_holdout.py --suite /path/to/coreglass/proofs/lean
    python3 scripts/check_benchmark_holdout.py --suite ... --fix
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__:
    from . import lean_kernel_proof_gate as gate
    from . import lean_kernel_spec_prover as verifier
    from . import export_lean_spec_sft as exporter
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import lean_kernel_proof_gate as gate
    import lean_kernel_spec_prover as verifier
    import export_lean_spec_sft as exporter


def printed_statements(suite: Path, binary: str) -> dict[str, str]:
    """Kernel-printed type of every required benchmark theorem."""
    printed: dict[str, str] = {}
    for rel, names in sorted(gate.REQUIRED.items()):
        source = (suite / rel).read_text(encoding="utf-8")
        probe = source.rstrip("\n") + "\n" + "".join(f"#check @{name}\n" for name in names)
        with tempfile.TemporaryDirectory() as probe_dir:
            path = Path(probe_dir) / "suite.lean"
            path.write_text(probe, encoding="utf-8")
            proc = subprocess.run(
                [binary, "-t0", path.name],
                cwd=probe_dir,
                env=exporter.PROBE_ENV,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=120,
                check=False,
            )
        reports = verifier.parse_check_report(f"{proc.stdout}\n{proc.stderr}")
        for name in names:
            variants = reports.get(name, [])
            if len(variants) != 1:
                raise SystemExit(
                    f"{rel}: expected exactly one kernel type print for {name!r}, got {len(variants)}"
                )
            printed[name] = variants[0]
    return printed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True,
                        help="pinned Coreglass checkout's proofs/lean directory")
    parser.add_argument("--lean", help="installed release executable (not an elan shim)")
    parser.add_argument("--index", type=Path, default=exporter.BENCHMARK_HOLDOUT,
                        help="committed holdout index to check or rewrite")
    parser.add_argument("--fix", action="store_true",
                        help="rewrite the index from kernel output instead of only checking")
    args = parser.parse_args(argv)

    try:
        binary, _ = exporter._toolchain(args.lean)
        index = json.loads(args.index.read_text(encoding="utf-8"))
    except (OSError, ValueError, exporter.verifier.LeanUnavailable,
            exporter.verifier.ToolchainMismatch) as exc:
        print(f"check-benchmark-holdout: {exc}", file=sys.stderr)
        return 2

    names = {name for required in gate.REQUIRED.values() for name in required}
    problems: list[str] = []
    statements = index.get("statements") if isinstance(index, dict) else None
    if index.get("coreglass_ref") != gate.COREGLASS_REF:
        problems.append(
            f"coreglass_ref is {index.get('coreglass_ref')!r}, the gate pins {gate.COREGLASS_REF!r}"
        )
    if not isinstance(statements, dict):
        problems.append("statements must be a JSON object")
        statements = {}
    missing = sorted(names - set(statements))
    extra = sorted(set(statements) - names)
    if missing:
        problems.append(f"missing statement entries: {', '.join(missing)}")
    if extra:
        problems.append(f"unexpected statement entries: {', '.join(extra)}")

    printed = printed_statements(args.suite, binary)
    mismatched = sorted(
        name for name in names & set(statements)
        if verifier.normalize_statement(statements[name]) != verifier.normalize_statement(printed[name])
    )
    for name in mismatched:
        problems.append(
            f"{name}: index pins {statements[name]!r} but the kernel prints {printed[name]!r}"
        )
    if problems and not args.fix:
        for problem in problems:
            print(f"check-benchmark-holdout: {problem}", file=sys.stderr)
        return 1

    if problems and args.fix:
        for problem in problems:
            print(f"check-benchmark-holdout: fixing {problem}", file=sys.stderr)
        rewritten = {
            "coreglass_ref": gate.COREGLASS_REF,
            "statements": {name: printed[name] for name in sorted(names)},
        }
        args.index.write_text(
            json.dumps(rewritten, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"check-benchmark-holdout: rewrote {args.index} from kernel output")
        return 0

    print(
        f"check-benchmark-holdout: {len(names)} held-out statements match the pinned "
        f"Coreglass ({gate.COREGLASS_REF[:12]}) kernel output"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
