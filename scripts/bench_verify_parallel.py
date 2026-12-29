#!/usr/bin/env python3
"""Matched before/after benchmark for the parallel checkpoint-gate
verification path.

Generates one deterministic synthetic corpus — ``--shards`` JSONL trace
shards plus a tree of verifier files — and times three arms interleaved
ABBA:

  legacy    — the old per-shard pipeline: file_sha256 + count_shard_rows
              run serially for every shard (two full reads per shard),
              loaded from --base-ref so it measures the pre-change code.
  serial    — verify_manifest(workers=1): the fused single-pass hash +
              row count, still one shard at a time.
  parallel  — verify_manifest(workers=N): fused pass fanned across
              threads (hashlib releases the GIL per chunk).
  verifier  — cascade_rl_gate.verifier_digest, workers=1 vs N: the
              pre/post-training file-tree digest the autoresearch gate
              runs on both sides of every step.

Every arm asserts identical output (receipt/digest equality) — correctness
is enforced, the timings are what differs.

Usage:
    python3 scripts/bench_verify_parallel.py --shards 8 --rows 40000 --workers 8
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import cascade_rl_gate as gate  # noqa: E402
import trace_shard_loader as t  # noqa: E402


def load_baseline(ref, directory):
    """The base commit's trace_shard_loader: the legacy arm must measure the
    pre-change module, not the current one (its count_shard_rows shares any
    new _is_blank, which would bill new work to the old pipeline)."""
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"],
        cwd=ROOT, text=True, timeout=10,
    ).strip()
    source = subprocess.check_output(
        ["git", "show", f"{commit}:scripts/trace_shard_loader.py"], cwd=ROOT, timeout=10)
    path = Path(directory) / "trace_shard_loader_baseline.py"
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location("trace_shard_loader_baseline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_corpus(out: Path, shards: int, rows: int, seed: int) -> Path:
    """Deterministic JSONL shard corpus + a manifest over it."""
    rng = random.Random(seed)
    words = "kernel tile gather lse argmax cache draft verify splice".split()
    traces = out / "traces"
    traces.mkdir(parents=True, exist_ok=True)
    for s in range(shards):
        with open(traces / f"shard-{s:02d}.jsonl", "w") as fh:
            for r in range(rows):
                row = {
                    "id": f"{seed}-{s}-{r}",
                    "task": words[rng.randrange(len(words))],
                    "text": " ".join(rng.choices(words, k=rng.randrange(4, 40))),
                    "score": round(rng.random(), 4),
                }
                fh.write(json.dumps(row, separators=(",", ":")) + "\n")
    manifest = traces / "manifest.json"
    t._write_manifest(manifest, t.build_index([traces]).manifest())
    return manifest


def _write_verifier_tree(out: Path, files: int, size: int, seed: int) -> Path:
    rng = random.Random(seed + 1)
    root = out / "verifier"
    for i in range(files):
        d = root / f"pkg{i % 8}"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"mod{i}.py").write_bytes(
            bytes(rng.randrange(256) for _ in range(4096)) * (size // 4096))
    return root


def _legacy_verify(manifest_path: Path, base):
    """The old per-shard pipeline: a serial sha256 pass plus a separate
    serial row recount — the work ``verify_manifest`` used to do. ``base``
    is the base commit's module so the recount runs the pre-change code."""
    manifest = json.loads(Path(manifest_path).read_text())
    receipts = []
    for shard in manifest["shards"]:
        digest, size = base.file_sha256(manifest_path.parent / shard["path"])
        rows = base.count_shard_rows(manifest_path.parent / shard["path"])
        receipts.append((digest, size, rows))
    return receipts


def _receipts(report: dict):
    return [(s["sha256"], s["size"], s["rows"]) for s in report["shards"]]


def _abba(arms: dict, reps: int):
    """Mirrored interleave of every arm; returns {name: median seconds}."""
    times = {name: [] for name in arms}
    for _ in range(reps):
        for fn in list(arms.values()) + list(arms.values())[::-1]:
            t0 = time.perf_counter()
            fn()
            for name, candidate in arms.items():
                if candidate is fn:
                    times[name].append(time.perf_counter() - t0)
                    break
    return {name: statistics.median(ts) for name, ts in times.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", type=int, default=8)
    ap.add_argument("--rows", type=int, default=40000, help="rows per shard")
    ap.add_argument("--files", type=int, default=64, help="verifier-tree files")
    ap.add_argument("--file-size", type=int, default=1 << 21)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=17309)
    ap.add_argument("--base-ref", default="origin/main",
                    help="trusted baseline commit for the legacy arm")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    results = {}
    with tempfile.TemporaryDirectory(prefix="sf-verify-bench-") as tmp:
        tmp = Path(tmp)
        base = load_baseline(args.base_ref, tmp)

        manifest = _write_corpus(tmp, args.shards, args.rows, args.seed)
        legacy = _legacy_verify(manifest, base)
        serial = t.verify_manifest(manifest, workers=1)
        parallel = t.verify_manifest(manifest, workers=args.workers)
        assert serial == parallel, "parallel manifest verify diverged from serial"
        assert legacy == _receipts(parallel), "fused verify diverged from the old pipeline"
        arms = {
            "legacy": lambda: _legacy_verify(manifest, base),
            "serial": lambda: t.verify_manifest(manifest, workers=1),
            "parallel": lambda: t.verify_manifest(manifest, workers=args.workers),
        }
        ts = _abba(arms, args.reps)
        results["manifest_verify"] = {
            "shards": args.shards, "rows_per_shard": args.rows,
            "workers": args.workers,
            "legacy_s": ts["legacy"], "serial_s": ts["serial"],
            "parallel_s": ts["parallel"],
            "fused_speedup": ts["legacy"] / ts["serial"],
            "parallel_speedup": ts["legacy"] / ts["parallel"],
        }

        vroot = _write_verifier_tree(tmp, args.files, args.file_size, args.seed)
        assert gate.verifier_digest(vroot, workers=1) == gate.verifier_digest(
            vroot, workers=args.workers), "parallel verifier digest diverged"
        ts = _abba({
            "serial": lambda: gate.verifier_digest(vroot, workers=1),
            "parallel": lambda: gate.verifier_digest(vroot, workers=args.workers),
        }, args.reps)
        results["verifier_digest"] = {
            "files": args.files, "file_size": args.file_size,
            "workers": args.workers,
            "serial_s": ts["serial"], "parallel_s": ts["parallel"],
            "speedup": ts["serial"] / ts["parallel"],
        }

    if args.json_out:
        args.json_out.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    m = results["manifest_verify"]
    print(f"manifest_verify: legacy {m['legacy_s']:.3f}s -> fused-serial "
          f"{m['serial_s']:.3f}s ({m['fused_speedup']:.2f}x) -> "
          f"workers={m['workers']} {m['parallel_s']:.3f}s "
          f"({m['parallel_speedup']:.2f}x)")
    v = results["verifier_digest"]
    print(f"verifier_digest: workers=1 {v['serial_s']:.3f}s -> "
          f"workers={v['workers']} {v['parallel_s']:.3f}s "
          f"({v['speedup']:.2f}x)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
