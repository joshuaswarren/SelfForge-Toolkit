#!/usr/bin/env python3
"""Matched before/after benchmark for the parallel residual-pair fusion path.

Generates one deterministic synthetic 3-bit MLX-affine base — ``--modules``
quantized layers spread over ``--shards`` safetensors shards — plus a LoRA
adapter and an fp16 residual pair, then times ``fuse_checkpoint`` arms
interleaved ABBA:

  serial    — fuse_checkpoint(workers=1): serial base hashing (the frozen
              base is hashed twice per run — once at open, once after the
              fuse as the tamper check) and a serial per-module fuse loop.
  parallel  — fuse_checkpoint(workers=N): per-file hashing and the
              per-module QR/SVD pair fusion fan out across threads.

Both arms assert identical receipts and byte-identical fused tensors —
correctness is enforced, the timings are what differs.

Usage:
    python3 scripts/bench_residual_fusion.py --modules 16 --dim 4096 --workers 8
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors.numpy import save_file as save_np  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

import residual_pair_fusion as rpf  # noqa: E402

GROUP = 32


def _pack(codes, bits):
    planes = (codes[..., None] >> np.arange(bits)) & 1
    rows = planes.reshape(codes.shape[0], -1).astype(np.uint8)
    return np.packbits(rows, axis=-1, bitorder="little").view("<u4")


def _pair(shape, rank, size, seed, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    up = torch.randn(shape[0], rank, generator=g, dtype=torch.float64)
    down = torch.randn(rank, shape[1], generator=g, dtype=torch.float64)
    root = (size / torch.linalg.matrix_norm(up @ down)).sqrt()
    return rpf.Pair((up * root).to(dtype), (down * root).to(dtype))


def _write_base(root: Path, modules: list[str], dim: int, shards: int, seed: int):
    rng = np.random.default_rng(seed)
    per_shard = (len(modules) + shards - 1) // shards
    weight_map = {}
    config = {"model_type": "toy", "quantization": {"group_size": GROUP, "bits": 3, "mode": "affine"}}
    for s in range(shards):
        tensors = {}
        for module in modules[s * per_shard:(s + 1) * per_shard]:
            tensors[f"{module}.weight"] = _pack(
                rng.integers(0, 8, (dim, dim), dtype=np.uint8), 3)
            scales = rng.uniform(0.08, 0.12, (dim, dim // GROUP)).astype(np.float16)
            tensors[f"{module}.scales"] = scales
            tensors[f"{module}.biases"] = (-scales * 3.5).astype(np.float16)
            for name in tensors:
                weight_map[name] = f"model-{s:05d}-of-{shards:05d}.safetensors"
        if tensors:
            save_np(tensors, str(root / f"model-{s:05d}-of-{shards:05d}.safetensors"))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}))
    (root / "config.json").write_text(json.dumps(config))


def _write_adapter(path: Path, pairs: dict, lora_alpha: int):
    tensors = {}
    for module, pair in pairs.items():
        tensors[f"base_model.model.{module}.lora_A.weight"] = pair.down.contiguous()
        tensors[f"base_model.model.{module}.lora_B.weight"] = pair.up.contiguous()
    rank = next(iter(pairs.values())).rank
    config = {"peft_type": "LORA", "r": rank, "lora_alpha": lora_alpha, "bias": "none",
              "target_modules": ["q_proj"], "base_model_name_or_path": "org/base"}
    path.mkdir(parents=True)
    save_file(tensors, str(path / "adapter_model.safetensors"))
    (path / "adapter_config.json").write_text(json.dumps(config))
    return path


def _abba(fn_a, fn_b, reps: int):
    old_t, new_t = [], []
    for _ in range(reps):
        for fn, acc in ((fn_a, old_t), (fn_b, new_t), (fn_b, new_t), (fn_a, old_t)):
            t0 = time.perf_counter()
            fn()
            acc.append(time.perf_counter() - t0)
    return statistics.median(old_t), statistics.median(new_t)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modules", type=int, default=16)
    ap.add_argument("--dim", type=int, default=4096)
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--rank", type=int, default=None,
                    help="rank budget passed to fuse_checkpoint (SVD truncation path)")
    ap.add_argument("--adapter-rank", type=int, default=8)
    ap.add_argument("--residual-rank", type=int, default=16)
    ap.add_argument("--max-error", type=float, default=rpf.MAX_ERROR,
                    help="fuse_checkpoint max_error (raise it to time the truncation path)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=91121)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    modules = [f"model.layers.{i}.self_attn.q_proj" for i in range(args.modules)]
    results = {}
    with tempfile.TemporaryDirectory(prefix="sf-rpf-bench-") as tmp:
        tmp = Path(tmp)
        base = tmp / "base"
        base.mkdir()
        _write_base(base, modules, args.dim, args.shards, args.seed)
        adapter = _write_adapter(
            tmp / "adapter",
            {m: _pair((args.dim, args.dim), args.adapter_rank, 0.5, 200 + i)
             for i, m in enumerate(modules)}, lora_alpha=8)
        residual = _write_adapter(
            tmp / "residual",
            {m: _pair((args.dim, args.dim), args.residual_rank, 4.0, 300 + i, torch.float16)
             for i, m in enumerate(modules)}, lora_alpha=args.residual_rank)

        counter = iter(range(1000))

        def run(workers):
            # staged_grid demands a fresh out dir per run
            return rpf.fuse_checkpoint(base, adapter, tmp / f"o{next(counter)}",
                                       residual=residual, rank=args.rank,
                                       max_error=args.max_error,
                                       workers=workers)

        serial = run(1)
        parallel = run(args.workers)
        assert serial == parallel, "parallel fusion diverged from serial"
        old_s, new_s = _abba(lambda: run(1),
                             lambda: run(args.workers),
                             args.reps)
        results["fuse_checkpoint"] = {
            "modules": args.modules, "dim": args.dim, "shards": args.shards,
            "rank": args.rank, "workers": args.workers,
            "serial_s": old_s, "parallel_s": new_s,
            "speedup": old_s / new_s,
        }

    if args.json_out:
        args.json_out.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    r = results["fuse_checkpoint"]
    print(f"fuse_checkpoint: workers=1 {r['serial_s']:.3f}s -> "
          f"workers={r['workers']} {r['parallel_s']:.3f}s "
          f"({r['speedup']:.2f}x)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
