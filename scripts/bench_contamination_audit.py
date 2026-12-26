#!/usr/bin/env python3
"""ABBA wall time of the contamination audit command, baseline checkout against this one.

Pass --baseline /path/to/baseline/checkout. The text is this repository's own
Markdown and Python files, so no private corpus or third-party package is needed.
Every run starts the real command and must write the same report bytes.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = "scripts/checkpoint_contamination_audit.py"


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _run(checkout, work):
    out = work / "out"
    cmd = [sys.executable, str(checkout / SCRIPT), "--losses", str(work / "losses.jsonl"),
           "--eval-docs", str(work / "eval.jsonl"), "--train", str(work / "train.jsonl"), "--out-dir", str(out)]
    start = time.perf_counter()
    code = subprocess.run(cmd, stdout=subprocess.DEVNULL).returncode
    elapsed = time.perf_counter() - start
    if code not in (0, 1):  # 1: some documents are excluded
        raise RuntimeError(f"{checkout}: the audit failed with exit status {code}")
    return elapsed, (code, (out / "report.json").read_bytes())


def _compare(label, held_out, train, baseline, rounds):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        _write(work / "eval.jsonl", ({"doc_id": name, "text": text} for name, text in held_out))
        _write(work / "train.jsonl", ({"text": text} for _, text in train))
        _write(work / "losses.jsonl", ({"doc_id": name, "category": "repo", "checkpoint": step, "loss": 4.0 / step}
                                       for name, _ in held_out for step in (1, 2)))
        checkouts = (baseline, ROOT)
        expected = _run(baseline, work)[1]  # untimed warmup, also for the candidate
        if _run(ROOT, work)[1] != expected:
            raise RuntimeError(f"{label}: the reports differ")
        elapsed = ([], [])
        for _ in range(rounds):
            for variant in (0, 1, 1, 0):
                seconds, report = _run(checkouts[variant], work)
                if report != expected:
                    raise RuntimeError(f"{label}: the reports differ")
                elapsed[variant].append(seconds)
    old, new = map(statistics.median, elapsed)
    size = sum(len(text) for _, text in train) / 1e6
    print(f"| {label} | {len(held_out)} | {size:.1f} | {old:.2f} | {new:.2f} | {old / new:.2f}x |", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--rounds", type=int, default=5, choices=range(1, 21))
    args = parser.parse_args(argv)
    names = subprocess.run(["git", "ls-files", "*.md", "*.py"], cwd=ROOT, check=True,
                           capture_output=True, text=True).stdout.split("\n")
    files = [(n, text) for n in names if n and (text := (ROOT / n).read_text(encoding="utf-8")).strip()]
    print(f"CPython {sys.version.split()[0]}; median of {2 * args.rounds} runs each, order ABBA; every report equal.\n")
    print("| Workload | Eval docs | Training text MB | Baseline s | Candidate s | Speedup |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    _compare("Every 25th file held out", files[::25], [f for i, f in enumerate(files) if i % 25],
             args.baseline, args.rounds)
    _compare("Worst case: every file leaked", files, files, args.baseline, args.rounds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
