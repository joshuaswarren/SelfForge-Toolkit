#!/usr/bin/env python3
"""A/B bench for the bpe_dropout merge index: per-word rebuild vs build-once.

The old path rebuilds ``rank_of``/``new_id_of`` from the whole merges table
inside ``encode_symbols`` for every word. The new path builds them once via
``build_index()`` and passes ``index=`` down. Both arms run on the same
deterministic corpus with the same seeds, alternating rounds on one boot;
outputs are compared element-wise every round and must be identical.

    python3 scripts/bench_bpe_dropout_index.py                 # default sizing
    python3 scripts/bench_bpe_dropout_index.py -m 50000 -n 800
"""
from __future__ import annotations

import argparse
import platform
import random
import socket
import statistics
import string
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tokenizer"))
import bpe_dropout as bd


def synthetic_table(n: int, seed: int) -> list[tuple[str, str]]:
    """Production-shaped table: a few rank-ordered chain merges over {a, b}
    that actually fire, then random pairs that mostly never fire for a given
    word -- the regime where the per-word rebuild hurts."""
    rng = random.Random(seed)
    seen: set[tuple[str, str]] = set()
    out: list[tuple[str, str]] = []
    for letter in "ab":
        s = letter
        for _ in range(10):
            if len(out) >= n // 10:
                break
            if (s, letter) not in seen:
                seen.add((s, letter))
                out.append((s, letter))
            s += letter
    letters = string.ascii_lowercase[:8]
    while len(out) < n:
        a = "".join(rng.choice(letters) for _ in range(rng.randint(1, 3)))
        b = "".join(rng.choice(letters) for _ in range(rng.randint(1, 3)))
        if (a, b) not in seen:
            seen.add((a, b))
            out.append((a, b))
    return out


def synthetic_words(n: int, seed: int) -> list[str]:
    rng = random.Random(seed + 1)
    return ["".join(rng.choice("ab") for _ in range(rng.randint(2, 14)))
            for _ in range(n)]


def encode_corpus(words: list[str], merges: list[tuple[str, str]], index,
                  p: float, seed: int) -> list[list[str]]:
    out = []
    for w in words:
        if index is None:
            out.append(bd.encode_word(w, merges, p, random.Random(seed)))
        else:
            out.append(bd.encode_word(w, merges, p, random.Random(seed), index=index))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--merges", type=int, default=20000)
    ap.add_argument("-n", "--words", type=int, default=400)
    ap.add_argument("-r", "--rounds", type=int, default=5)
    ap.add_argument("-p", "--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print(f"host={socket.gethostname()} python={platform.python_version()} "
          f"platform={platform.platform()}")
    print(f"merges={args.merges} words={args.words} rounds={args.rounds} "
          f"dropout={args.dropout} seed={args.seed}")

    merges = synthetic_table(args.merges, args.seed)
    words = synthetic_words(args.words, args.seed)

    t0 = time.perf_counter()
    index = bd.build_index(merges)
    t_build = time.perf_counter() - t0
    print(f"index build (once): {t_build * 1e3:.1f} ms for {len(merges)} merges")

    # Untimed equivalence pass first: the arms must agree before any timing.
    legacy_out = encode_corpus(words, merges, None, args.dropout, args.seed)
    hoisted_out = encode_corpus(words, merges, index, args.dropout, args.seed)
    assert legacy_out == hoisted_out, "outputs differ on the untimed pass"
    print(f"corpus: {len(words)} words, {sum(map(len, words))} chars, "
          f"{sum(len(o) for o in hoisted_out)} subwords after merges "
          f"(merges do fire)")

    legacy_times, hoisted_times = [], []
    for rnd in range(args.rounds):
        t0 = time.perf_counter()
        legacy = encode_corpus(words, merges, None, args.dropout, args.seed)
        legacy_times.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        hoisted = encode_corpus(words, merges, index, args.dropout, args.seed)
        hoisted_times.append(time.perf_counter() - t0)
        assert legacy == hoisted, f"round {rnd}: outputs differ!"

    med_l = statistics.median(legacy_times)
    med_h = statistics.median(hoisted_times)
    print("rounds legacy (s):", " ".join(f"{t:.3f}" for t in legacy_times))
    print("rounds hoisted(s):", " ".join(f"{t:.3f}" for t in hoisted_times))
    print(f"median legacy : {med_l:.3f} s  ({med_l / len(words) * 1e6:.0f} us/word)")
    print(f"median hoisted: {med_h:.3f} s  ({med_h / len(words) * 1e6:.0f} us/word)")
    print(f"speedup: {med_l / med_h:.1f}x  "
          f"(outputs identical on the untimed pass and all {args.rounds} rounds)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
