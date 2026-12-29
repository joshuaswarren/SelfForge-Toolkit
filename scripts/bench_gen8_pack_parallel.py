#!/usr/bin/env python3
"""Matched before/after benchmark for the Gen-8 packer's parallel gate path.

Generates one deterministic synthetic harvest corpus, packages it twice
(``--workers 1`` vs ``--workers N``) from the same input file, asserts the
two runs are byte-identical (SFT/GRPO shards + manifest), and reports wall
times with the measured speedup.  The timing evidence is printed for the
operator; correctness (byte equality) is what this script enforces.

Usage:
    python3 scripts/bench_gen8_pack_parallel.py --rows 20000 --workers 8
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen8_shard_packager as pkg  # noqa: E402

_OPS = ("gemv", "gemm", "softmax", "layernorm", "rope", "rmsnorm", "attention",
        "swiglu", "reduction", "transpose")
_GPUS = ("RTX 5060 Ti", "Apple M4", "Apple M2 Ultra", "RTX 4090")
_ARCH = {"RTX 5060 Ti": "sm_120", "RTX 4090": "sm_89", "Apple M4": "vulkan",
         "Apple M2 Ultra": "vulkan"}

_CUDA_BASELINE = (
    "__global__ void baseline_kernel(float* y, const float* x, int n) {\n"
    "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
    "    if (i < n) y[i] = x[i] * 2.0f;\n"
    "}\n")
_METAL_BASELINE = (
    "#include <metal_stdlib>\n"
    "kernel void baseline_kernel(device float* y [[buffer(0)]],\n"
    "                            device const float* x [[buffer(1)]],\n"
    "                            uint i [[thread_position_in_grid]]) {\n"
    "    y[i] = x[i] * 2.0f;\n"
    "}\n")


def _candidate(rng: random.Random, idx: int) -> str:
    """A plausible kernel source (~1-2 KiB) so gate regex work is real."""
    body = []
    for k in range(rng.randint(12, 22)):
        body.append(
            f"    float v{k} = data[({idx} + {k}) % N] * {rng.uniform(0.5, 2.0):.6f};")
    return ("#include <metal_stdlib>\n"
            "using namespace metal;\n"
            "kernel void cand_kernel(device float* y [[buffer(0)]],\n"
            "                        device const float* x [[buffer(1)]],\n"
            "                        constant uint& n [[buffer(2)]],\n"
            "                        uint gid [[thread_position_in_grid]]) {\n"
            + "\n".join(body)
            + "\n    y[gid] = x[gid] * 2.0f;\n}\n")


def build_corpus(rows: int, seed: int) -> list[dict]:
    """Synthetic harvest rows in the gen8 trace schema (deterministic)."""
    rng = random.Random(seed)
    out = []
    for idx in range(rows):
        gpu = rng.choice(_GPUS)
        vulkan = gpu.startswith("Apple")
        row = {
            "trace_id": f"bench-{idx:06d}",
            "op": rng.choice(_OPS),
            "family": "bench",
            "task_id": f"v5-pub-bench-{idx:06d}",
            "gpu": gpu,
            "target_arch": _ARCH[gpu],
            "candidate_source": _candidate(rng, idx),
            "parity_pass": rng.random() > 0.05,
            "max_abs_err": rng.uniform(1e-9, 1e-5),
            "abba_speedup_vs_ref_impl": round(rng.uniform(0.9, 1.6), 4),
            "timing": {
                "baseline_median_ms": rng.uniform(0.2, 3.0),
                "candidate_median_ms": rng.uniform(0.1, 2.5),
                "abba_rounds": 8,
            },
        }
        # Exercise the full gate surface: mixed outcomes, not all-wins.
        roll = rng.random()
        if roll < 0.08:
            row["platform_failure"] = True
        elif roll < 0.14:
            row["out_of_budget"] = True
        elif roll < 0.18:
            row["task_id"] = f"v5-cfm-bench-{idx:06d}"  # private split: drop
        row["baseline_source"] = _METAL_BASELINE if vulkan else _CUDA_BASELINE
        out.append(row)
    return out


def _digest_tree(out_dir: Path) -> dict[str, str]:
    return {p.name: p.read_bytes() for p in sorted(out_dir.iterdir())
            if p.is_file()}


def run_case(label: str, traces: Path, base: Path, workers: int,
             shards: int) -> tuple[float, dict[str, str]]:
    out = base / f"out-w{workers}"
    t0 = time.perf_counter()
    manifest = pkg.package([traces], out, shard_count=shards, workers=workers)
    wall = time.perf_counter() - t0
    counts = manifest["counts"]
    print(f"  {label}: {wall:.2f}s  (rows={counts['trace_rows']} "
          f"scored={counts['scored']} sft={counts['sft_rows']} "
          f"grpo={counts['grpo_rows']} skipped={counts['skipped']})")
    return wall, _digest_tree(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", type=int, default=20000,
                    help="synthetic harvest rows to generate")
    ap.add_argument("--workers", type=int, default=8,
                    help="parallel worker count for the 'after' run")
    ap.add_argument("--shards", type=int, default=4,
                    help="output shards per kind")
    ap.add_argument("--seed", type=int, default=17309)
    ap.add_argument("--json-out", type=Path, default=None,
                    help="optional path for the timing JSON summary")
    args = ap.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="gen8-pack-bench-") as td:
        base = Path(td)
        traces = base / "traces.jsonl"
        corpus = build_corpus(args.rows, args.seed)
        traces.write_text("".join(json.dumps(r) + "\n" for r in corpus),
                          encoding="utf-8")
        size_mib = traces.stat().st_size / (1024 * 1024)
        print(f"corpus: {args.rows} rows, {size_mib:.1f} MiB, seed {args.seed}")

        print("before (workers=1):")
        t_serial, d_serial = run_case("serial", traces, base, 1, args.shards)
        print(f"after  (workers={args.workers}):")
        t_par, d_par = run_case(f"parallel w{args.workers}", traces, base,
                                args.workers, args.shards)

        if d_serial != d_par:
            differing = sorted(k for k in d_serial
                               if d_serial[k] != d_par.get(k))
            raise SystemExit("BYTE MISMATCH between serial and parallel "
                             f"runs: {differing}")
        assert set(d_serial) == set(d_par), "file sets differ"

        speedup = t_serial / t_par if t_par > 0 else float("inf")
        summary = {
            "rows": args.rows,
            "workers": args.workers,
            "shards": args.shards,
            "input_mib": round(size_mib, 2),
            "serial_s": round(t_serial, 3),
            "parallel_s": round(t_par, 3),
            "speedup": round(speedup, 2),
            "byte_identical": True,
        }
        print(f"speedup: {speedup:.2f}x  (outputs byte-identical)")
        if args.json_out:
            args.json_out.write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
