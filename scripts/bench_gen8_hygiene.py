#!/usr/bin/env python3
"""Matched ABBA microbenchmark: parallel MinHash-LSH near-dedup in the gen-8
dataset-hygiene gate.

The pre-PR path ran one serial 128-permutation MinHash inner loop per shingle
per survivor — minutes of pure-Python signature math on a real rollout-log
corpus. The new path steps each permutation incrementally (one add + one
conditional subtract instead of a multiply + full division, identical values)
and computes the per-document signatures across a fork pool.

Arms run the full ``run_hygiene`` on the same trace corpus:

  - ``serial``  : ``pc.near_dup_drop`` swapped for a verbatim copy of the
                  pre-PR implementation (old minhash_sig + old drop loop),
                  workers=1.
  - ``parallel``: the real ``run_hygiene`` with near_dedup_workers=N.

Rounds interleave serial / parallel / parallel / serial (ABBA) so pool warm-up
and clock drift land on both sides. Every round asserts byte-identical
hygiene reports — a win that drops different rows is not a win.

Usage: python3 scripts/bench_gen8_hygiene.py [--rows=N] [--reps=N] [--workers=N]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen8_dataset_hygiene as gh  # noqa: E402
import prepare_corpus as pc  # noqa: E402


# ---------------------------------------------------------------------------
# Verbatim pre-PR reference implementations
# ---------------------------------------------------------------------------

def _ref_minhash_sig(shingles: frozenset) -> list:
    if not shingles:
        return []
    sig = [pc._MH_PRIME] * pc._MH_PERMS
    for s in shingles:
        h1, h2 = pc._shingle_hash(s)
        for i in range(pc._MH_PERMS):
            v = (h1 + i * h2) % pc._MH_PRIME
            if v < sig[i]:
                sig[i] = v
    return sig


def _ref_near_dup_drop(shingle_sets: list, threshold: float, *, workers: int = 1):
    del workers  # the pre-PR path is always serial
    rows_per_band = pc._MH_PERMS // pc._MH_BANDS
    buckets = {}
    sigs = []
    for idx, shingles in enumerate(shingle_sets):
        sig = _ref_minhash_sig(shingles)
        sigs.append(sig)
        for b in range(pc._MH_BANDS):
            band = tuple(sig[b * rows_per_band:(b + 1) * rows_per_band])
            buckets.setdefault((b, band), []).append(idx)

    parent = list(range(len(shingle_sets)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    verified = 0
    seen = set()
    for members in buckets.values():
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                pair = (members[i], members[j])
                if pair in seen:
                    continue
                seen.add(pair)
                sa, sb = shingle_sets[pair[0]], shingle_sets[pair[1]]
                inter = len(sa & sb)
                if inter and inter / len(sa | sb) >= threshold:
                    verified += 1
                    union(pair[0], pair[1])

    drop = {i for i in range(len(sigs)) if find(i) != i}
    return drop, verified


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------

def make_rows(n_rows: int) -> list[dict]:
    """Rollout-log shaped rows: chat messages with ~120-word bodies, ~12%
    exact duplicates, and near-duplicate clusters so the LSH verify path is
    exercised, not just the signature stage."""
    vocab = [f"tok{i}" for i in range(400)]
    rows: list[dict] = []
    for i in range(n_rows):
        body = " ".join(vocab[(i * 7 + j) % len(vocab)] for j in range(120))
        rows.append({
            "task_id": f"rollout-{i:05d}",
            "messages": [
                {"role": "user", "content": f"optimize kernel variant {i}: {body}"},
                {"role": "assistant", "content": f"applied pass {i}: {body}"},
            ],
        })
    # Near-dup clusters: copy a doc and append two words (>=85% shingle overlap).
    for base in range(0, n_rows, 10):
        clone = json.loads(json.dumps(rows[base]))
        clone["task_id"] = f"rollout-{base:05d}-retry"
        clone["messages"][1]["content"] += " extra tail"
        rows.append(clone)
    # Exact dups (first copy wins).
    for base in range(3, n_rows, 20):
        rows.append(json.loads(json.dumps(rows[base])))
    return rows


def report_key(report: dict) -> str:
    return json.dumps(report, sort_keys=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=800)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="ghygiene-bench-"))
    traces = tmp / "traces.jsonl"
    rows = make_rows(args.rows)
    traces.write_text("".join(json.dumps(r) + "\n" for r in rows))
    bench_file = tmp / "bench.jsonl"
    bench_file.write_text(json.dumps({"task_id": "held-out", "prompt": "zz unique phrase"}) + "\n")
    benches = {"bench": gh.load_bench(bench_file)}
    print(f"corpus: {len(rows)} rows x ~250 words, workers={args.workers}")

    real_drop = pc.near_dup_drop
    times: dict[str, list[float]] = {"serial": [], "parallel": []}
    expected: str | None = None
    for _ in range(args.reps):
        for arm in ("serial", "parallel", "parallel", "serial"):
            if arm == "serial":
                pc.near_dup_drop = _ref_near_dup_drop
                workers = 1
            else:
                pc.near_dup_drop = real_drop
                workers = args.workers
            t0 = time.perf_counter()
            report = gh.run_hygiene([traces], benches, near_dedup_workers=workers)
            times[arm].append(time.perf_counter() - t0)
            key = report_key(report)
            if expected is None:
                expected = key
            if key != expected:
                print(f"PARITY FAIL: {arm} report diverged from reference", file=sys.stderr)
                return 1
    pc.near_dup_drop = real_drop

    a = statistics.median(times["serial"])
    b = statistics.median(times["parallel"])
    print(f"serial  : {a*1e3:.1f} ms median / run_hygiene")
    print(f"parallel: {b*1e3:.1f} ms median / run_hygiene")
    print(f"speedup : {a/b:.2f}x")
    print(f"counts  : {report['counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
