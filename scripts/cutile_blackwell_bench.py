#!/usr/bin/env python3
"""Weight-free cuTile-rs Blackwell reference-kernel benchmark plan (Workbook #246).

This is a harness stub, not a GPU result. It pins the contract for a future
runner over NVIDIA/cuda-rust's cutile-rs component on SM120/SM121: the
``safe_gemm_sol`` reference kernel, zero spills, and cuBLASLt parity. A real
runner must emit the coreglass ``cuda-xray-tile-ir/1`` and
``cuda-xray-safe-kernel/1`` receipts; this script never downloads model
weights and never claims a measurement.

Usage:
    python3 scripts/cutile_blackwell_bench.py --emit-plan
    python3 scripts/cutile_blackwell_bench.py --arch sm_121 --selfcheck
"""
from __future__ import annotations

import argparse
import json
from typing import Any

SCHEMA = "cutile-blackwell-bench/1"
ARCHS = ("sm_120", "sm_121")
RECEIPTS = ("cuda-xray-tile-ir/1", "cuda-xray-safe-kernel/1")


def build_plan(archs: tuple[str, ...] = ARCHS) -> dict[str, Any]:
    """Return the deterministic, weight-free benchmark contract."""
    unknown = sorted(set(archs) - set(ARCHS))
    if unknown:
        raise ValueError(f"unsupported arch(s): {', '.join(unknown)}; expected {ARCHS}")
    if not archs:
        raise ValueError("at least one target arch is required")
    return {
        "schema": SCHEMA,
        "status": "stub",
        "source": {
            "repo": "NVIDIA/cuda-rust",
            "component": "cutile-rs",
            "license": "Apache-2.0",
        },
        "weight_free": True,
        "targets": [{"arch": arch, "family": "Blackwell"} for arch in archs],
        "kernels": [
            {
                "name": "safe_gemm_sol",
                "kind": "gemm",
                "tile_shape": {"m": 128, "n": 128, "k": 64},
                "parity_reference": "cublasLt",
                "gates": {
                    "zero_spill": True,
                    "cublaslt_parity": {"abs_tol": 0.01, "rel_tol": 0.01},
                },
            }
        ],
        "receipts": list(RECEIPTS),
        "runner": {
            "implemented": False,
            "note": "Compile and time cutile-rs on each target, then emit the pinned coreglass receipts.",
        },
    }


def validate_plan(plan: dict[str, Any]) -> None:
    """Fail closed if the stub contract is weakened."""
    assert plan["schema"] == SCHEMA
    assert plan["weight_free"] is True
    assert {t["arch"] for t in plan["targets"]} <= set(ARCHS)
    assert plan["receipts"] == list(RECEIPTS)
    kernel = plan["kernels"][0]
    assert kernel["gates"]["zero_spill"] is True
    assert kernel["parity_reference"] == "cublasLt"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", action="append", choices=ARCHS, help="target (repeatable; default: both)")
    parser.add_argument("--emit-plan", action="store_true", help="print the JSON benchmark contract (default)")
    parser.add_argument("--selfcheck", action="store_true", help="validate the contract instead of printing it")
    args = parser.parse_args()
    plan = build_plan(tuple(args.arch) if args.arch else ARCHS)
    validate_plan(plan)
    if args.selfcheck:
        print(f"ok: {SCHEMA} targets={','.join(t['arch'] for t in plan['targets'])} weight_free=true")
    else:
        print(json.dumps(plan, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
