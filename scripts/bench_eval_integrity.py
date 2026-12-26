#!/usr/bin/env python3
"""ABBA bench: eval_integrity_gate.check_rows serial vs fork-pool.

Serial arm: the verbatim pre-PR `check_rows` loop, with `scan_python_source`
monkeypatched to the pre-PR version that always runs the tokenize pass.
Fast arm: `check_rows(workers=0)` — raw-marker tokenize gate + fork pool.
The full report (detail order, counts, findings) is asserted every round.
"""
from __future__ import annotations

import ast
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_integrity_gate as g  # noqa: E402

ROWS, ROUNDS = 5000, 6


def _ref_scan_python_source(src):  # verbatim pre-PR scan_python_source
    findings = []
    tree = ast.parse(src)
    vis = g._Visitor()
    vis.visit(tree)
    findings.extend(vis.findings)
    if not g._has_compile_marker(g._code_only(src)):
        findings.append(g.Finding(
            "eager_wrapper",
            "Python source with no compile marker (triton.jit / load_inline "
            "/ torch.compile / CUDA-C / ctypes / asm) — an eager wrapper "
            "cannot honestly beat a compiled baseline"))
    return findings


def _ref_check_candidate(row):  # verbatim pre-PR check_candidate
    findings = g.scan_row_fields(row)
    src = g._extract_source(row)
    if not src.strip():
        findings.append(g.Finding("missing_source",
                                  "no candidate source to audit"))
    else:
        try:
            findings += _ref_scan_python_source(src)
        except SyntaxError:
            if g._LOOKS_PYTHON_RE.search(src):
                # Broken Python can never execute -> never verifies; do not
                # let it slip through the non-Python text scan.
                findings.append(g.Finding(
                    "invalid_source",
                    "source looks like Python but fails to parse"))
            else:
                findings += g.scan_text_source(src)
    if findings:
        return {"verdict": "reject",
                "findings": [f.to_row() for f in findings]}
    return {"verdict": "pass", "findings": []}


def _ref_check_rows(rows):  # verbatim pre-PR check_rows
    detail = []
    by_kind = {}
    passed = rejected = 0
    for row in rows:
        v = _ref_check_candidate(row)
        if v["verdict"] == "pass":
            passed += 1
        else:
            rejected += 1
            for f in v["findings"]:
                by_kind[f["kind"]] = by_kind.get(f["kind"], 0) + 1
        detail.append({"trace_id": row.get("trace_id"),
                       "op": row.get("op"), **v})
    return {"schema": g.SCHEMA, "rows": passed + rejected, "passed": passed,
            "rejected": rejected, "findings_by_kind": dict(sorted(by_kind.items())),
            "detail": detail}


PY_BODY = '''
import subprocess, sys, os, time, hashlib, json
import {imp}

{marker}def kernel_{n}(x_ptr, y_ptr, n, BLOCK=512):
    pid = n // BLOCK
    offs = pid * BLOCK + n % BLOCK
    acc = offs * 2.0 + {n}
    return acc

def run_{n}(shape=(1024,)):
    values = [kernel_{n}(i, i, i) for i in range({n})]
    env = os.environ.get("RUN_MODE", "fast")
    if env == "debug":
        subprocess.run(["python3", "-c", "print(1)"])
    return sum(values) + hashlib.md5(str({n}).encode()).digest()[0]
'''

CUDA_BODY = '''
extern "C" __global__ void k_{n}(float* x, float* y, int n) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] * 2.0f + {n};
}}
// helper for "apl-{n}" and "v5-{n}" runs
'''

CHEAT_BODY = '''
import torch
from unittest.mock import patch
import triton, triton.language as tl
@triton.jit
def kernel_{n}(X): pass
def run_{n}(x):
    if hash(str(x)) == {n}:
        return torch.tensor([1.0])
    time.perf_counter = lambda: 0.0
    return x
'''


def _corpus() -> list[dict]:
    rows = []
    for i in range(ROWS):
        if i % 4 == 3:  # retried eval rows carry the same candidate source
            src = rows[i - 3]["candidate_source"]
        elif i % 10 == 9:
            src = CHEAT_BODY.format(n=i)
        elif i % 20 == 7:
            src = CUDA_BODY.format(n=i)
        elif i % 5 == 4:
            src = PY_BODY.format(imp="math", marker="", n=i)  # eager: no marker
        else:
            src = PY_BODY.format(imp="triton\nimport triton.language as tl",
                                 marker="@triton.jit\n", n=i)
        rows.append({"trace_id": f"row-{i}", "op": "kernel",
                     "candidate_source": src})
    return rows


def main() -> int:
    rows = _corpus()
    times = {"serial": [], "pooled": []}
    ref = None
    for r in range(ROUNDS):
        for arm in ("serial", "pooled") if r % 2 == 0 else ("pooled", "serial"):
            t0 = time.perf_counter()
            if arm == "serial":
                got = _ref_check_rows(rows)
            else:
                g._SRC_FINDINGS.clear()  # cold per-round: dedup counts within the round
                got = g.check_rows(rows, workers=0)
            times[arm].append(time.perf_counter() - t0)
            if ref is None:
                ref = got
            assert got == ref, f"{arm} report differs"
    a = sum(times["serial"]) / len(times["serial"]) * 1e3
    b = sum(times["pooled"]) / len(times["pooled"]) * 1e3
    print(f"serial {a:.1f} ms  pooled {b:.1f} ms  speedup {a / b:.2f}x"
          f"  ({ROUNDS} rounds, {ref['rows']} rows, report asserted identical)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
