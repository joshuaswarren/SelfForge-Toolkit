#!/usr/bin/env python3
"""Matched WB #382 rank-one prepare ABBA on an in-memory projection."""

import argparse
import importlib.util
import json
import platform
import resource
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

import torch

import sf_self_rewrite

NAME = "model.layers.23.mlp.down_proj.weight"


class ProjectionTarget:
    """Use the real HF weight snapshot and materialization, with one tensor."""

    weight = sf_self_rewrite.HFBackend.weight
    materialize = sf_self_rewrite.HFBackend.materialize

    def __init__(self, weight):
        self.params = {NAME: weight}

    def targets(self):
        return {NAME: ("rank1", self.params[NAME].shape)}


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("sf_self_rewrite_before", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def fixture(args):
    rng = torch.Generator().manual_seed(15937)
    base = torch.randn((args.rows, args.cols), dtype=getattr(torch, args.dtype), generator=rng)
    direction = (2 * torch.rand(args.rows, generator=rng) - 1).tolist() if args.direction == "dense" else args.rows // 2
    return ProjectionTarget(base), direction


def abba(before, after, rounds):
    calls, samples = (before, after), [[], []]
    for call in calls:
        call()
    for _ in range(rounds):
        for i in (0, 1, 1, 0):
            start = perf_counter_ns()
            calls[i]()
            samples[i].append((perf_counter_ns() - start) / 1e6)
    old, new = map(statistics.median, samples)
    return {"before_ms": old, "after_ms": new, "speedup": old / new,
            "before_samples_ms": samples[0], "after_samples_ms": samples[1]}


def peak_rss_mib():
    if sys.platform == "linux":
        # VmHWM belongs to this process's address space after exec().
        # getrusage() can also reflect an inherited peak from before exec().
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 2**10
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 2**10)


def rss_measure(arm, args):
    # Measure the two peaks in separate processes, not after ABBA warmups.
    cmd = [sys.executable, __file__, "--baseline", str(args.baseline), "--rows", str(args.rows),
           "--cols", str(args.cols), "--dtype", args.dtype, "--direction", args.direction,
           "--threads", str(args.threads), "--rss-arm", arm]
    return json.loads(subprocess.check_output(cmd, text=True))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True, help="Base SHA's sf_self_rewrite.py")
    ap.add_argument("--rows", type=int, default=4096)
    ap.add_argument("--cols", type=int, default=4096)
    ap.add_argument("--dtype", choices=("bfloat16", "float32", "float64"), default="bfloat16")
    ap.add_argument("--direction", choices=("dense", "row"), default="dense")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--rss-arm", choices=("before", "after"), help=argparse.SUPPRESS)
    args = ap.parse_args()
    if not 2 <= args.rows <= 16384 or args.cols < 2 or min(args.threads, args.rounds) < 1:
        ap.error("require 2..16384 rows, at least two columns, and positive threads/rounds")
    torch.set_num_threads(args.threads)
    target, direction = fixture(args)

    def run(module):
        return module.prepare(target, NAME, direction, 0.3525, None)

    if args.rss_arm:
        module = load_baseline(args.baseline) if args.rss_arm == "before" else sf_self_rewrite
        edit = run(module)
        print(json.dumps({"peak_rss_mib": peak_rss_mib(), "replacement_bytes": edit.after[NAME].nbytes}))
        return

    base = load_baseline(args.baseline)
    before, after = run(base), run(sf_self_rewrite)
    for a, b in ((before.before[NAME], after.before[NAME]), (before.after[NAME], after.after[NAME]),
                 (before.direction, after.direction)):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)), "patch bytes differ"
    del before, after
    print(json.dumps({
        "scope": "WB #382 CPU prepare with an in-memory projection; no checkpoint I/O or generation",
        "platform": platform.platform(), "torch": torch.__version__, "threads": args.threads,
        "rows": args.rows, "cols": args.cols, "dtype": args.dtype, "direction": args.direction,
        "order": "ABBA", "rounds": args.rounds, "bit_exact": True,
        "prepare": abba(lambda: run(base), lambda: run(sf_self_rewrite), args.rounds),
        "rss_scope": "isolated process peak RSS including imports, fixture and replacement",
        "before_rss": rss_measure("before", args), "after_rss": rss_measure("after", args),
    }, indent=2))


if __name__ == "__main__":
    main()
