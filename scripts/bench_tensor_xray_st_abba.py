#!/usr/bin/env python3
"""Offline ABBA of safetensors tensor-header diffs. Run from the repo root."""

import argparse
import importlib.util
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfforge.tensor_xray import _diff_st_headers  # noqa: E402


def header(count, change_every=0):
    return {"tensors": [
        {"name": f"model.layers.{i // 32}.weight_{i % 32}",
         "dtype": "BF16" if change_every and i % change_every == 0 else "F16",
         "shape": [64, 64], "begin": i * 8192, "end": (i + 1) * 8192}
        for i in range(count)
    ]}


def compare(before, count, change_every):
    a, b = header(count), header(count, change_every)
    arms = (lambda: before(a, b), lambda: _diff_st_headers(a, b))
    assert arms[0]() == arms[1]()
    blocks = []
    for _ in range(9):
        times = []
        for i in (0, 1, 1, 0):
            start = time.thread_time_ns()
            for _ in range(10):
                arms[i]()
            times.append((time.thread_time_ns() - start) / 1e7)
        old, new = statistics.mean(times[::3]), statistics.mean(times[1:3])
        blocks.append((old, new, old / new))
    old, new, speedup = map(statistics.median, zip(*blocks))
    print(f"{count} tensors, change_every={change_every}: {old:.3f} -> {new:.3f} ms, {speedup:.2f}x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("tensor_xray_before", args.baseline)
    before = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(before)
    for count, change_every in ((128, 0), (4096, 0), (4096, 128), (4096, 1)):
        compare(before._diff_st_headers, count, change_every)


if __name__ == "__main__":
    main()
