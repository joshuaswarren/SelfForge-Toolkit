#!/usr/bin/env python3
"""Time the Code BPB report against a baseline checkout on identical records.

Pass --baseline /path/to/baseline/scripts/code_bpb_harness.py. No model,
private corpus, or third-party dependencies are needed to run the benchmark.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

if __package__:
    from . import code_bpb_harness as candidate
else:
    import code_bpb_harness as candidate


def _load_baseline(path: Path):
    spec = importlib.util.spec_from_file_location("code_bpb_baseline", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot import baseline {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _rows(repos, items):
    for s, side in enumerate(candidate.SIDES):
        for r in range(repos):
            for i in range(items):
                size = 256 + (341 * i + 97 * r + 23 * s) % 4096
                # Binary-exact nats keep the receipt comparison exact even
                # when the two implementations group the floating-point sums differently.
                yield {"side": side, "repo": f"repo-{r:02}", "item_id": f"item-{i:04}",
                       "bytes": size, "nats": size * (5 + (r + 3 * s) % 11) / 16}


def _compare(label, before, after, repeats):
    # Untimed warmup and exact output comparison. Alternate the timing order
    # so the same variant doesn't always run first on a shared runner.
    expected = before()
    if after() != expected:
        raise RuntimeError(f"{label}: mismatched receipts")
    functions = (before, after)
    elapsed = ([], [])
    for repeat in range(repeats):
        for variant in ((0, 1) if repeat % 2 == 0 else (1, 0)):
            start = time.perf_counter()
            actual = functions[variant]()
            elapsed[variant].append(time.perf_counter() - start)
            if actual != expected:
                raise RuntimeError(f"{label}: mismatched receipt in repeat {repeat}, variant {variant}")
    old, new = map(statistics.median, elapsed)
    print(f"| {label} | {old * 1000:.2f} | {new * 1000:.2f} | {old / new:.2f}x |", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=5, choices=range(1, 21))
    args = parser.parse_args(argv)
    baseline = _load_baseline(args.baseline)
    settings = {"bootstraps": 2000, "seed": 10815, "private_weight": 0.5}
    print(f"CPython {sys.version.split()[0]}; {settings['bootstraps']} draws, "
          f"seed {settings['seed']}; median of {args.repeats} paired runs; all receipts checked.\n")
    print("| Workload (repos per side × items per repo) | Baseline ms | Candidate ms | Speedup |")
    print("| --- | ---: | ---: | ---: |")
    for repos, items in ((4, 32), (16, 512)):
        sides = candidate.load_records(_rows(repos, items))
        _compare(f"Report, {repos} × {items}", lambda: baseline.bpb_report(sides, **settings),
                 lambda: candidate.bpb_report(sides, **settings), args.repeats)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "losses.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for row in _rows(repos, items):
                f.write(json.dumps(row) + "\n")

        def load_and_report(module):
            sides = module.load_records(module.read_jsonl(path))
            return module.bpb_report(sides, **settings)

        _compare(f"JSONL load + report, {repos} × {items}", lambda: load_and_report(baseline),
                 lambda: load_and_report(candidate), args.repeats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
