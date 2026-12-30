#!/usr/bin/env python3
"""Compare cached dense positional softmax and sparse gather with paired ABBA."""
from __future__ import annotations

import argparse
import statistics
import time

import numpy as np

if __package__:
    from . import looped_wsp as wsp
else:
    import looped_wsp as wsp


def _board(size: int) -> tuple[str, ...]:
    # Deterministic walls, with a clear left edge and bottom row. The demo's
    # output path converges by 4*(size-1), twice the start-to-goal distance.
    return tuple("".join("S" if (r, c) == (0, 0) else "G" if (r, c) == (size - 1, size - 1)
                         else "#" if c and r != size - 1 and (3 * r + 5 * c) % 11 == 0 else " "
                         for c in range(size)) for r in range(size))


def compare(size: int, rounds: int):
    block = wsp.maze_block()
    x = wsp.maze_embedding(_board(size))
    loops = 4 * (size - 1) + 2
    reference = wsp.run(block, x, loops, backend="dense")
    np.testing.assert_array_equal(wsp.run(block, x, loops), reference)
    samples = {"dense": [], "sparse": []}
    ratios = []
    for _ in range(rounds):
        quartet = []
        for backend in ("dense", "sparse", "sparse", "dense"):
            start = time.perf_counter()
            got = wsp.run(block, x, loops, backend=backend)
            elapsed = time.perf_counter() - start
            np.testing.assert_array_equal(got, reference)
            quartet.append(elapsed)
            samples[backend].append(elapsed)
        ratios.append((quartet[0] + quartet[3]) / (quartet[1] + quartet[2]))
    a, b = (statistics.median(samples[name]) * 1000 for name in ("dense", "sparse"))
    return loops, a, b, statistics.median(ratios)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=5, choices=range(1, 31))
    args = parser.parse_args(argv)
    print(f"NumPy {np.__version__}; {args.rounds} matched ABBA blocks; full state parity on every run.\n")
    print("| Board | Loops | Dense ms | Sparse ms | Paired speedup |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for size in (12, 20):
        loops, a, b, ratio = compare(size, args.rounds)
        print(f"| {size} × {size} | {loops} | {a:.2f} | {b:.2f} | {ratio:.2f}x |", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
