#!/usr/bin/env python3
"""ABBA of indexed BF16 checkpoint merges, including mmap reads and shard writes."""
from __future__ import annotations

import argparse
import filecmp
import importlib.util
import io
import json
import platform
import shutil
import statistics
import sys
import tempfile
import time
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file

import moe_soup_merge


def make_model(path, args, generator):
    path.mkdir()
    weight_map = {}
    for i in range(args.shards):
        name = f"model-{i + 1:05d}-of-{args.shards:05d}.safetensors"
        tensors = {
            f"layers.{i}.experts.{j}.weight": torch.randn(
                (args.rows, args.cols), generator=generator, dtype=torch.bfloat16,
            ) for j in range(args.tensors_per_shard)
        }
        save_file(tensors, str(path / name), metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(tensors, name))
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return sorted(set(weight_map.values()))


def merge(module, hq, broad, out):
    argv = ["moe_soup_merge.py", "--hq", str(hq), "--broad", str(broad),
            "--out", str(out), "--w", "0.8"]
    with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
        start = time.perf_counter()
        result = module.main()
        elapsed = time.perf_counter() - start
    if result != 0:
        raise RuntimeError(f"merge failed: {result}")
    return elapsed * 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path, help="Original moe_soup_merge.py from git show")
    parser.add_argument("--work-dir", type=Path, help="Filesystem for temporary inputs and output")
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--cols", type=int, default=4096)
    parser.add_argument("--shards", type=int, default=2)
    parser.add_argument("--tensors-per-shard", type=int, default=4)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    spec = importlib.util.spec_from_file_location("baseline_moe_soup_merge", args.baseline)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)

    samples = [[], []]
    with tempfile.TemporaryDirectory(prefix="moe-soup-abba-", dir=args.work_dir) as temp:
        root = Path(temp)
        hq, broad, out = root / "hq", root / "broad", root / "out"
        generator = torch.Generator().manual_seed(42)
        shards = make_model(hq, args, generator)
        make_model(broad, args, generator)
        # Warm both paths; compare complete safetensors shards before timing.
        ref = root / "reference"
        merge(baseline, hq, broad, ref)
        merge(moe_soup_merge, hq, broad, out)
        for name in [*shards, "model.safetensors.index.json", "soup_receipt.json"]:
            if not filecmp.cmp(ref / name, out / name, shallow=False):
                raise RuntimeError(f"merge parity failed: {name}")
        shutil.rmtree(ref)
        shutil.rmtree(out)
        modules = (baseline, moe_soup_merge)
        for _ in range(args.rounds):
            for idx in (0, 1, 1, 0):
                samples[idx].append(merge(modules[idx], hq, broad, out))
                shutil.rmtree(out)
    before, after = map(statistics.median, samples)
    print(json.dumps({
        "platform": platform.platform(), "torch": torch.__version__, "numpy": np.__version__,
        "order": "ABBA", "rounds": args.rounds, "threads": args.threads, "bit_exact": True,
        "matrix_shape": [args.rows, args.cols], "shards": args.shards,
        "tensors_per_shard": args.tensors_per_shard,
        "checkpoint_mib": 2 * args.rows * args.cols * args.shards * args.tensors_per_shard / 2**20,
        "before_ms": before, "after_ms": after, "speedup": before / after,
        "before_samples_ms": samples[0], "after_samples_ms": samples[1],
    }, indent=2))


if __name__ == "__main__":
    main()
