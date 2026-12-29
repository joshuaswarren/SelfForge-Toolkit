#!/usr/bin/env python3
"""Matched before/after benchmark for the hygiene gate's parallel row pipeline.

Generates one deterministic synthetic SFT/DPO corpus, audits it with
``--workers 1`` vs ``--workers N`` (ABBA pairs), asserts the two output trees
are byte-identical (clean/quarantine/env_fail/flags JSONL + report.json), and
reports wall times with the measured speedup.  Correctness (byte equality) is
what this script enforces; the timing evidence is printed for the operator.

Usage:
    python3 scripts/bench_hygiene_gate.py --rows 40000 --files 8 --workers 8
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dataset_rlvr_hygiene_gate as gate  # noqa: E402

_WORDS = ("the gradient checkpointing kernel quantizes activations "
          "into packed nibbles then fuses the backward pass through "
          "shared memory tiles while the scheduler pins each warp").split()


def _row(rng: random.Random, index: int) -> dict:
    prompt = " ".join(rng.choices(_WORDS, k=rng.randint(60, 160)))
    response = " ".join(rng.choices(_WORDS, k=rng.randint(120, 320)))
    row = {"row_id": f"r{index}", "prompt": prompt, "response": response,
           "teacher": f"t{index % 6}", "domain": ("code", "math")[index % 2]}
    marker = index % 50
    if marker == 0:
        row["dataset"] = "DeepMath-103K"                      # quarantine: deny
    elif marker == 1:
        row["status"] = "env_fail"                          # env_fail lane
    elif marker == 2:
        row["thinking_style"] = "summarized_thinking"       # clean + flag
        row["billed_reasoning_tokens"] = 200
        row["visible_reasoning_tokens"] = 3
    elif marker == 3:
        del row["response"]                                 # quarantine: missing
    return row


def build_corpus(base: Path, rows: int, files: int, seed: int) -> list[Path]:
    rng = random.Random(seed)
    paths = [base / f"train-{i}.jsonl" for i in range(files)]
    handles = [p.open("w", encoding="utf-8") for p in paths]
    try:
        for i in range(rows):
            handles[i % files].write(json.dumps(_row(rng, i)) + "\n")
    finally:
        for handle in handles:
            handle.close()
    return paths


def run_audit(paths, out: Path, workers: int) -> dict:
    started = time.perf_counter()
    report = gate.audit(paths, out, benchmark=_BENCH, workers=workers)
    return {"report": report, "seconds": time.perf_counter() - started}


def digest_tree(root: Path) -> dict:
    return {p.name: p.read_bytes() for p in sorted(root.iterdir())}


_BENCH = {"ids": set(), "grams": set(), "short_docs": set()}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=40000)
    parser.add_argument("--files", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=343)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="hygiene-gate-bench-") as td:
        base = Path(td)
        paths = build_corpus(base, args.rows, args.files, args.seed)
        size_mib = sum(p.stat().st_size for p in paths) / (1024 * 1024)
        bench_text = base / "bench.txt"
        bench_text.write_text(" ".join(_WORDS) + "\n", encoding="utf-8")
        loaded = gate.benches.load_bench(bench_text, n=gate.NGRAM)
        for key in _BENCH:
            _BENCH[key].update(loaded[key])
        print(f"corpus: {args.rows} rows in {args.files} files, "
              f"{size_mib:.1f} MiB, seed {args.seed}")

        timings = {"serial": [], "parallel": []}
        trees = {}
        # ABBA pairs: serial, parallel, parallel, serial, ...
        for rep in range(args.reps):
            order = (("serial", 1), ("parallel", args.workers)) if rep % 2 == 0 else \
                    (("parallel", args.workers), ("serial", 1))
            for label, workers in order:
                out = base / f"audit-{rep}-{label}"
                result = run_audit(paths, out, workers)
                timings[label].append(result["seconds"])
                trees.setdefault(label, digest_tree(out))
                if trees[label] != digest_tree(out):
                    raise SystemExit(f"run-to-run mismatch in {label} tree")
        if trees["serial"] != trees["parallel"]:
            differing = sorted(k for k in trees["serial"]
                               if trees["serial"][k] != trees["parallel"].get(k))
            raise SystemExit("BYTE MISMATCH between serial and parallel "
                             f"runs: {differing}")

        t_serial = statistics.median(timings["serial"])
        t_parallel = statistics.median(timings["parallel"])
        speedup = t_serial / t_parallel if t_parallel > 0 else float("inf")
        summary = {"rows": args.rows, "files": args.files, "workers": args.workers,
                   "input_mib": round(size_mib, 2),
                   "serial_s": round(t_serial, 3), "parallel_s": round(t_parallel, 3),
                   "speedup": round(speedup, 2), "byte_identical": True}
        print(f"serial   (workers=1): {t_serial:.3f}s")
        print(f"parallel (workers={args.workers}): {t_parallel:.3f}s")
        print(f"speedup: {speedup:.2f}x  (outputs byte-identical)")
        if args.json_out:
            args.json_out.write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
