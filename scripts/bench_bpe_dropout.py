#!/usr/bin/env python3
"""Matched ABBA benchmark for tokenizer/bpe_dropout.py merge-index hoisting.

Measures corpus-scale encode cost two ways on the same merges table and
pretoken set:

  * per-word index build — the old ``encode_symbols`` behavior, which
    rebuilt ``rank_of``/``new_id_of`` dicts over all |merges| entries for
    every pretoken (kept here as ``_legacy_encode``);
  * hoisted index — ``build_index(merges)`` once, ``index=`` per word.

Ordering is A B B A per round (default 2 rounds): each arm's median is
taken over both its runs so drift affects the pair symmetrically.
Outputs must be identical for the same seed — the harness asserts that
before timing anything.

Usage: ``python3 scripts/bench_bpe_dropout.py [--rounds 2] [--merges 50000]``
"""
from __future__ import annotations

import argparse
import heapq
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tokenizer"))
import bpe_dropout as bd


def _legacy_encode(symbols, merges, dropout, rng):
    """The pre-change encode_symbols: rebuilds pair->(rank, merged) per call."""
    rank_of: dict[tuple[str, str], int] = {}
    new_id_of: dict[tuple[str, str], str] = {}
    for i, (a, b) in enumerate(merges):
        rank_of[(a, b)] = i
        new_id_of[(a, b)] = a + b
    n = len(symbols)
    sym = [{"c": s,
            "prev": i - 1 if i > 0 else -1,
            "next": i + 1 if i + 1 < n else -1,
            "dead": False} for i, s in enumerate(symbols)]
    queue = []
    for i in range(n - 1):
        pair = (symbols[i], symbols[i + 1])
        if pair in rank_of:
            queue.append((rank_of[pair], i, new_id_of[pair]))
    heapq.heapify(queue)
    skip = []
    while queue:
        rank, pos, new_id = heapq.heappop(queue)
        if rng.random() < dropout:
            skip.append((rank, pos, new_id))
            continue
        if skip:
            queue.extend(skip)
            skip.clear()
            heapq.heapify(queue)
        s = sym[pos]
        if s["dead"]:
            continue
        nxt = s["next"]
        if nxt == -1:
            continue
        right = sym[nxt]
        pair = (s["c"], right["c"])
        if pair not in rank_of or new_id_of[pair] != new_id:
            continue
        s["c"] = new_id
        s["next"] = right["next"]
        right["dead"] = True
        if right["next"] > -1:
            sym[right["next"]]["prev"] = pos
        prev = s["prev"]
        if prev >= 0:
            pp = (sym[prev]["c"], s["c"])
            if pp in rank_of:
                heapq.heappush(queue, (rank_of[pp], prev, new_id_of[pp]))
        if s["next"] != -1:
            np_ = (s["c"], sym[s["next"]]["c"])
            if np_ in rank_of:
                heapq.heappush(queue, (rank_of[np_], pos, new_id_of[np_]))
    return [s["c"] for s in sym if not s["dead"]]


def _merges(n_merges: int, seed: int = 0) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    tokens = [chr(c) for c in range(97, 123)]
    merges = []
    for _ in range(n_merges):
        a, b = rng.choice(tokens), rng.choice(tokens)
        merges.append((a, b))
        tokens.append(a + b)
    return merges


def _corpus() -> list[str]:
    base = ["the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog",
            "tokenization", "regularization", "subword", "segmentation",
            "performance", "benchmark", "mergeable", "activation"]
    return base * 40


def _run(corpus, merges, hoisted):
    rng = random.Random(7)
    index = bd.build_index(merges) if hoisted else None
    return [bd.encode_symbols(list(w), merges, 0.1, rng, index=index)
            if hoisted else _legacy_encode(list(w), merges, 0.1, rng)
            for w in corpus]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--merges", type=int, default=50_000)
    args = ap.parse_args()

    merges = _merges(args.merges)
    corpus = _corpus()
    assert _run(corpus, merges, False) == _run(corpus, merges, True), \
        "indexed and per-call encodes differ"

    times: dict[str, list[float]] = {"per-word index": [], "hoisted index": []}
    for _ in range(args.rounds):
        for name, hoisted in (("per-word index", False), ("hoisted index", True),
                              ("hoisted index", True), ("per-word index", False)):
            t0 = time.perf_counter()
            _run(corpus, merges, hoisted)
            times[name].append(time.perf_counter() - t0)

    a = statistics.median(times["per-word index"])
    b = statistics.median(times["hoisted index"])
    print(f"{len(corpus)} pretokens x {len(merges)} merges, ABBA x{args.rounds}")
    print(f"  per-word index build: {[f'{t:.3f}s' for t in times['per-word index']]} median {a:.3f}s")
    print(f"  hoisted index:        {[f'{t:.3f}s' for t in times['hoisted index']]} median {b:.3f}s")
    print(f"  speedup: {a / b:.0f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
