#!/usr/bin/env python3
"""Report pass/fail per kernel spec from Coreglass's Lean 4 proof benchmark.

Reads the evidence JSON written by Coreglass's ``tools/lean_proof_bench.py`` and
exits 1 when a required proof fails or is missing. Usage:

    python3 scripts/lean_kernel_proof_gate.py lean-proof-evidence.json
"""
from __future__ import annotations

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


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: lean_kernel_proof_gate.py EVIDENCE.json", file=sys.stderr)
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
