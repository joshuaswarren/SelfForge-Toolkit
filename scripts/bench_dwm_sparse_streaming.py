#!/usr/bin/env python3
"""Measure sparse DWM shard edits against the exact pre-change module.

The timed unit is bake_checkpoint() on one real safetensors shard holding
synthetic data. A fresh process per arm isolates peak RSS. Source generation,
imports, parity checks and cleanup are outside the timed interval. The same
local filesystem and page-cache policy apply to both arms; neither forces fsync.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = "model.layers.13.mlp.down_proj.weight"
BLOCK_MIB = 32


def peak_mib():
    if sys.platform == "linux":
        # VmHWM describes the worker's current address space. Linux ru_maxrss
        # can include the parent's high-water mark across fork + exec, which
        # here would count construction of the synthetic input in both arms.
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
        raise RuntimeError("Linux process high-water RSS unavailable")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**20 if sys.platform == "darwin" else 1024)


def worker(module_path, root, dest):
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("scripts._bench_dwm_checkpoint", module_path)
    checkpoint = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = checkpoint
    spec.loader.exec_module(checkpoint)
    before = peak_mib()
    start = time.perf_counter()
    report = checkpoint.bake_checkpoint(root, dest, alpha=0.75, rho=1.0, cap_pct=7.0,
                                        norm_restore="none", layer_window=None, backend="numpy",
                                        directions_json=None, hessian_json=None)
    ms = (time.perf_counter() - start) * 1000.0
    if report["changed_tensors"] != 1:
        raise RuntimeError("benchmark requires one actual deployed weight edit")
    after = peak_mib()
    print(json.dumps({"ms": ms, "peak_rss_mib": after, "initialized_peak_rss_mib": before,
                      "codec": report["codec"]}))


def make_shard(root, shard_mib):
    import numpy as np
    from safetensors.numpy import save_file

    root.mkdir()
    rng = np.random.default_rng(42013)
    # Dense nonzero bytes and separate expert storage. Both arms must
    # produce and carry the same full shard, not a deduplicated toy.
    expert = rng.random((4096, 4096), dtype=np.float32).astype(np.float16)
    tensors = {}
    for i in range(shard_mib // BLOCK_MIB):
        array = expert.copy()
        array[0, 0] = i + 1
        tensors[f"model.layers.13.mlp.experts.{i}.up_proj.weight"] = array
    tensors[TARGET] = rng.standard_normal((512, 256), dtype=np.float32).astype(np.float16)
    path = root / "model.safetensors"
    save_file(tensors, path, metadata={"source": "synthetic sparse MoE shard"})
    (root / "directions.json").write_text(json.dumps({TARGET: [1.0, -0.5] + [0.0] * 510}))
    (root / "hessian.json").write_text(json.dumps({TARGET: [1.0 + j * 0.001 for j in range(256)]}))
    nbytes = path.stat().st_size
    if nbytes < shard_mib * 2**20 + tensors[TARGET].nbytes:
        raise RuntimeError("synthetic checkpoint is smaller than its payload")
    return nbytes


def compare(a_dir, b_dir):
    from safetensors import safe_open

    receipt = "curvature_dwm_receipt.json"
    if (a_dir / receipt).read_bytes() != (b_dir / receipt).read_bytes():
        raise RuntimeError("baseline and streaming receipts differ")
    with safe_open(str(a_dir / "model.safetensors"), framework="np") as a, \
            safe_open(str(b_dir / "model.safetensors"), framework="np") as b:
        if a.keys() != b.keys() or a.metadata() != b.metadata():
            raise RuntimeError("baseline and streaming inventories differ")
        for key in a.keys():
            ta, tb = a.get_tensor(key), b.get_tensor(key)
            if (ta.dtype != tb.dtype or ta.shape != tb.shape
                    or memoryview(ta).cast("B") != memoryview(tb).cast("B")):
                raise RuntimeError(f"{key}: baseline and streaming bytes differ")


def measure(args):
    import numpy
    import safetensors

    scripts = Path(__file__).resolve().parent
    modules = {"base": args.baseline.resolve(), "head": scripts / "dwm_checkpoint.py"}
    if modules["base"].read_bytes() == modules["head"].read_bytes():
        raise ValueError("baseline and current projector source must differ")
    with tempfile.TemporaryDirectory(prefix="dwm-sparse-abba-") as temp:
        work = Path(temp)
        root = work / "input"
        nbytes = make_shard(root, args.shard_mib)

        def launch(arm, dest):
            cmd = [sys.executable, __file__, "--worker", str(modules[arm]), str(root), str(dest)]
            env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=90, check=False, env=env)
            if p.returncode:
                raise RuntimeError(f"{arm}: {p.stderr}\n{p.stdout}")
            return json.loads(p.stdout)

        # Warm both I/O paths, then verify the complete output (not a sample).
        a, b = work / "warm-base", work / "warm-head"
        launch("base", a)
        launch("head", b)
        compare(a, b)
        shutil.rmtree(a)
        shutil.rmtree(b)

        pairs = []
        for i in range(args.pairs):
            pair = {}
            order = ("base", "head") if i % 2 == 0 else ("head", "base")
            for arm in order:
                dest = work / f"{arm}-{i}"
                pair[arm] = launch(arm, dest)
                shutil.rmtree(dest)
            if pair["base"]["codec"] != pair["head"]["codec"]:
                raise RuntimeError("the two arms used different safetensors codecs")
            pairs.append(pair)

    summary = {}
    for key in ("ms", "peak_rss_mib"):
        a = statistics.median(row["base"][key] for row in pairs)
        b = statistics.median(row["head"][key] for row in pairs)
        ratios = [row["base"][key] / row["head"][key] for row in pairs if row["head"][key] > 0]
        summary[key] = {"base_median": a, "head_median": b,
                        "paired_ratio": statistics.median(ratios) if len(ratios) == len(pairs) else None}
    report = {"base_sha": args.base_sha, "head_sha": args.head_sha, "shard_bytes": nbytes,
              "edited_tensors": 1, "bit_parity": True, "codec": pairs[0]["base"]["codec"],
              "platform": platform.platform(), "numpy": numpy.__version__, "safetensors": safetensors.__version__,
              "pairs": pairs, "summary": summary}
    args.json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Sparse DWM {nbytes / 2**20:.1f} MiB shard; {args.pairs} pairs; exact tensor and receipt parity")
    for key in ("ms", "peak_rss_mib"):
        s = summary[key]
        ratio = f"{s['paired_ratio']:.2f}x" if s["paired_ratio"] is not None else "n/a"
        print(f"{key}: {s['base_median']:.2f} -> {s['head_median']:.2f} ({ratio} median paired ratio)")


def main():
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        worker(*(Path(arg) for arg in sys.argv[2:]))
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--base-sha", required=True)
    p.add_argument("--head-sha", required=True)
    p.add_argument("--shard-mib", type=int, default=384)
    p.add_argument("--pairs", type=int, default=6)
    p.add_argument("--json", type=Path, required=True)
    args = p.parse_args()
    if args.shard_mib < BLOCK_MIB or args.shard_mib % BLOCK_MIB or args.pairs < 2 or args.pairs % 2:
        p.error("shard size must be a positive multiple of 32 MiB and pairs must be positive and even")
    measure(args)


if __name__ == "__main__":
    main()
