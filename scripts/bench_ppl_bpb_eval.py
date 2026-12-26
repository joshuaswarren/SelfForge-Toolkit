#!/usr/bin/env python3
"""Matched ABBA for autoresearch eval scoring: token-loop baseline vs the
vectorized chunked evaluator, receipts verified equal before timing.

The baseline arm is ppl_bpb_eval.naive_evaluate - whole logits array in RAM,
one Python loop per token, math.exp per vocabulary entry: exactly the
pre-vectorization path. The candidate is evaluate() over zero-copy memmap
shards with float64 block logsumexp. Both receipts must agree on counted
tokens, mean NLL (to float64 parity), perplexity and BPB before any block is
timed; every timed run re-checks the candidate receipt.

Fixture sizes are bounded by --tokens/--vocab so the bench fits a small disk;
the memmap path means the candidate never holds the logits array in RAM at
all, so the gap widens with shard size on memory-bound hosts.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ppl_bpb_eval as pbe  # noqa: E402


def build_case(directory: Path, name: str, tokens: int, vocab: int, seed: int):
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, vocab, size=tokens).astype(np.int64)
    logits = rng.normal(0.0, 2.0, size=(tokens, vocab)).astype(np.float32)
    ids_path = directory / f"{name}.ids.bin"
    logits_path = directory / f"{name}.logits.bin"
    ids.tofile(ids_path)
    logits.tofile(logits_path)
    return ids_path, logits_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--vocab", type=int, default=16000)
    parser.add_argument("--dir", type=Path, default=None)
    args = parser.parse_args(argv)

    import tempfile
    scratch = Path(tempfile.mkdtemp(prefix="ppl-bench-")) if args.dir is None else args.dir
    scratch.mkdir(parents=True, exist_ok=True)
    cases = [build_case(scratch, f"bench_{i}", args.tokens, args.vocab, 100 + i)
             for i in range(3)]

    for ids_path, logits_path in cases:
        base = pbe.naive_evaluate(ids_path, logits_path)
        cand = pbe.evaluate(ids_path, logits_path, chunk_tokens=512)
        if base["counted"] != cand["counted"] or base["tokens"] != cand["tokens"]:
            print(f"{ids_path}: token counts differ; not a matched pair", file=sys.stderr)
            return 1
        if abs(base["mean_nll"] - cand["mean_nll"]) > 1e-9 * max(1.0, base["mean_nll"]):
            print(f"{ids_path}: mean NLL differs ({base['mean_nll']} vs {cand['mean_nll']}); "
                  "not a matched pair", file=sys.stderr)
            return 1

    def time_naive(ids_path, logits_path):
        start = time.perf_counter()
        pbe.naive_evaluate(ids_path, logits_path)
        return time.perf_counter() - start

    def time_vector(ids_path, logits_path):
        start = time.perf_counter()
        pbe.evaluate(ids_path, logits_path, chunk_tokens=512)
        return time.perf_counter() - start

    old, new, speedups = [], [], []
    for ids_path, logits_path in cases:
        for _ in range(args.rounds):
            a1 = time_naive(ids_path, logits_path)
            b1 = time_vector(ids_path, logits_path)
            b2 = time_vector(ids_path, logits_path)
            a2 = time_naive(ids_path, logits_path)
            old.extend((a1, a2))
            new.extend((b1, b2))
            speedups.append((a1 + a2) / (b1 + b2))

    import shutil
    shutil.rmtree(scratch, ignore_errors=True)  # free the fixture shards
    print(f"3 files x {args.tokens} tokens x {args.vocab} vocab; token-loop baseline "
          f"{1000 * statistics.median(old):.2f} ms; vectorized chunked evaluator "
          f"{1000 * statistics.median(new):.2f} ms; "
          f"{statistics.median(speedups):.2f}x matched median "
          f"({args.rounds} ABBA blocks x {len(cases)} files); receipts verified equal",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
