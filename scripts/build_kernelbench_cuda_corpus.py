#!/usr/bin/env python3
"""build_kernelbench_cuda_corpus.py -- Gen-8.1 CUDA-only kernel corpus (#16746).

Packages the audited kernelbench-mega-traces runs that carry a real
kernel source (CUDA/Triton) into JSONL rows shaped like the PR-187
fenced-twin rows, minus the twin: {"run_id", "source", "source_kind",
"flags", "solution_bytes", "source": "kernelbench-mega"}. Per Main's
option (2), the #187 fenced-twin gate stays 100% strict for
OptBench-Apple rows; this corpus is separate and CUDA-only -- eager
rows are refused, not packaged, and every packaged run must be
grader-v3 audit-clean (all 61 clean runs are, per the extraction
receipt).

Reads the extraction receipt written by the fenced-twin extraction
pass (data/receipts/mega_traces_fenced_twin_extraction.json) for the
run census, and the extracted solution files it references for the
source text.

Usage:
    python3 scripts/build_kernelbench_cuda_corpus.py \
        --out data/kernelbench_cuda_corpus.jsonl
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path

SOURCE_TAG = "kernelbench-mega"


def load_runs(receipt: Path) -> list[dict]:
    doc = json.loads(receipt.read_text())
    if doc.get("fenced_json_kernel_python_twin") != 0:
        # The receipt pins the negative result that justifies this
        # corpus existing at all; a changed contract needs a re-look.
        raise ValueError(
            "receipt no longer reports the fenced-twin negative; re-review before packaging"
        )
    if doc.get("source_dataset") != "Infatoshi/kernelbench-mega-traces (HF)":
        raise ValueError(f"unexpected source dataset: {doc.get('source_dataset')!r}")
    return [r for r in doc["runs"] if r.get("real_kernel")]


def validate_source_text(run_id: str, text: str) -> None:
    """Fail closed on unusable extractions: an audited corpus row must
    be runnable Python. Upstream audit redactions (w12, PR #192) leave
    a literal marker where a statement used to be, and any truncated
    or mangled extraction fails ast.parse -- both must never ship.
    """
    if "[REDACTED" in text:
        raise ValueError(f"run {run_id}: upstream redaction marker in extracted source")
    try:
        ast.parse(text)
    except SyntaxError as e:
        raise ValueError(f"run {run_id}: extracted source fails ast.parse: {e}") from e


def build_row(run: dict) -> dict:
    path = Path(run["path"])
    try:
        text = path.read_text()
    except FileNotFoundError as e:
        raise FileNotFoundError(f"extracted solution missing: {path}") from e
    validate_source_text(run["run_id"], text)
    n = len(text.encode())
    if n != run["solution_bytes"]:
        # The extraction receipt's byte count disagrees with its own
        # extracted file for a few rows (bookkeeping, not content
        # drift -- the file is the extracted artifact). Carry both
        # numbers so the drift is explicit, never silent.
        run = dict(run, receipt_bytes=run["solution_bytes"], solution_bytes=n)
    flags = run["flags"]
    if flags.get("cuda_raw") or flags.get("triton_jit"):
        kind = "triton" if flags.get("triton_jit") else "cuda"
    else:
        # Main option (2): zero eager rows in the CUDA-only corpus.
        raise ValueError(f"eager row refused: {run['run_id']}")
    row = {
        "run_id": run["run_id"],
        "source": SOURCE_TAG,
        "source_kind": kind,
        "flags": dict(flags),
        "solution_bytes": len(text.encode()),
        "source_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "text": text,
    }
    if "receipt_bytes" in run:
        row["receipt_bytes"] = run["receipt_bytes"]
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--receipt",
        type=Path,
        default=Path("data/receipts/mega_traces_fenced_twin_extraction.json"),
    )
    ap.add_argument(
        "--solution-root", type=Path, default=Path("/tmp/mega-clean-solutions")
    )
    ap.add_argument(
        "--out", type=Path, default=Path("data/kernelbench_cuda_corpus.jsonl")
    )
    args = ap.parse_args()
    out: Path = args.out

    runs = load_runs(args.receipt)
    rows: list[dict] = []
    seen: set[str] = set()
    for run in runs:
        if run["run_id"] in seen:
            raise ValueError(f"duplicate run_id in receipt: {run['run_id']}")
        seen.add(run["run_id"])
        row = build_row(run)
        row["text"] = row["text"].replace(str(args.solution_root), "<solutions>")
        rows.append(row)

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    print(f"wrote {len(rows)} rows -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
