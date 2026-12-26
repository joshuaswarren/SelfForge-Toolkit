#!/usr/bin/env python3
"""w*hq + (1-w)*broad linear soup of two same-architecture HF model dirs.

Shard-wise: loads one hq safetensors shard at a time and pulls matching
broad tensors via safe_open mmap, so peak RAM is ~one shard, not the model.
Uses exact shape/dtype matching, a single cast back after accumulation, and
identical non-float buffers. Large BF16 weights are mixed in FP32 tiles.

  moe_soup_merge.py --hq DIR --broad DIR --w 0.80 --out DIR
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file


_BF16_TILE = 32 * 1024


def _merge_float(x: torch.Tensor, y: torch.Tensor, w: float, key: str) -> torch.Tensor:
    if x.dtype != torch.bfloat16 or x.numel() < 2 * _BF16_TILE:
        if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
            raise SystemExit(f"{key}: non-finite values in a branch")
        wide = torch.promote_types(x.dtype, torch.float32)
        return (x.to(wide) * w + y.to(wide) * (1.0 - w)).to(x.dtype)

    # safe_open supplies contiguous CPU tensors. Reuse two FP32 tiles; Torch
    # handles BF16 conversion and NumPy runs the three in-place FP32 operations
    # without dispatching work to a thread pool for each tile.
    out = torch.empty_like(x)
    flat_x, flat_y, flat_out = x.view(-1), y.view(-1), out.view(-1)
    wx = torch.empty(_BF16_TILE, dtype=torch.float32)
    wy = torch.empty_like(wx)
    ax, ay = wx.numpy(), wy.numpy()
    a, b = np.float32(w), np.float32(1.0 - w)
    with np.errstate(all="ignore"):
        for start in range(0, flat_x.numel(), _BF16_TILE):
            end = min(start + _BF16_TILE, flat_x.numel())
            n = end - start
            wx[:n].copy_(flat_x[start:end])
            wy[:n].copy_(flat_y[start:end])
            lhs, rhs = ax[:n], ay[:n]
            # Separate the multiplies and add: FMA would change BF16 tie cases.
            lhs *= a
            rhs *= b
            lhs += rhs
            # Finite BF16 inputs have enough FP32 headroom for this convex sum.
            # Inf/NaN inputs cannot yield a finite result, even at w=0 or w=1.
            if not np.isfinite(lhs).all():
                raise SystemExit(f"{key}: non-finite values in a branch")
            flat_out[start:end].copy_(wx[:n])
    return out


def key_map(model_dir: str) -> dict[str, str]:
    idx = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(idx):
        with open(idx, encoding="utf-8") as fh:
            m = dict(json.load(fh)["weight_map"])
    else:
        m = {}
        for f in sorted(os.listdir(model_dir)):
            if f.endswith(".safetensors"):
                with safe_open(os.path.join(model_dir, f), framework="pt") as sf:
                    for k in sf.keys():
                        m[k] = f
    for k, f in m.items():
        if os.path.basename(f) != f or not f.endswith(".safetensors"):
            raise SystemExit(f"{k}: index shard path escapes the model root: {f!r}")
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hq", required=True)
    ap.add_argument("--broad", required=True)
    ap.add_argument("--w", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not (0.0 <= a.w <= 1.0):
        raise SystemExit("--w must be in [0,1]")

    bmap = key_map(a.broad)
    amap = key_map(a.hq)
    only_a = sorted(set(amap) - set(bmap))
    only_b = sorted(set(bmap) - set(amap))
    if only_a or only_b:
        raise SystemExit(f"key sets differ: only-hq {only_a[:5]} only-broad {only_b[:5]}")

    out_path = os.path.abspath(a.out)
    if os.path.exists(out_path):
        raise SystemExit(f"--out already exists: {a.out}")
    parent = os.path.dirname(out_path)
    os.makedirs(parent, exist_ok=True)
    # Build the whole soup dir in a sibling staging dir and rename it into place
    # only after every shard, aux file and the receipt are written: a validation
    # failure on a late shard (or a crash mid-save) must never leave a partial
    # model dir at --out that looks like a finished soup.
    staging = tempfile.mkdtemp(prefix=f".{os.path.basename(out_path)}.staging-", dir=parent)
    # mkdtemp is 0700; the rename below must not leave the finished model dir
    # owner-only — chmod to what os.makedirs would have made under the umask
    umask = os.umask(0)
    os.umask(umask)
    os.chmod(staging, 0o777 & ~umask)
    try:
        bhandles: dict[str, safe_open] = {}

        def broad_tensor(k: str) -> torch.Tensor:
            f = bmap[k]
            h = bhandles.get(f)
            if h is None:
                h = safe_open(os.path.join(a.broad, f), framework="pt")
                bhandles[f] = h
            try:
                return h.get_tensor(k)
            except Exception:
                raise SystemExit(f"{k}: broad index names it in {f} but the shard does not hold it")

        n_files = 0
        n_tensors = 0
        for f in sorted(set(amap.values())):
            expected = {k for k, v in amap.items() if v == f}
            out_sd: dict[str, torch.Tensor] = {}
            with safe_open(os.path.join(a.hq, f), framework="pt") as sa:
                have = set(sa.keys())
                if have != expected:
                    raise SystemExit(
                        f"{f}: index names {len(expected)} tensors, shard holds {len(have)} "
                        f"(missing {sorted(expected - have)[:5]}, unindexed {sorted(have - expected)[:5]})")
                for k in sa.keys():
                    x = sa.get_tensor(k)
                    y = broad_tensor(k)
                    if x.shape != y.shape:
                        raise SystemExit(f"{k}: shape {tuple(x.shape)} vs {tuple(y.shape)}")
                    if x.dtype != y.dtype:
                        raise SystemExit(f"{k}: dtype {x.dtype} vs {y.dtype}")
                    if not x.is_floating_point():
                        if not torch.equal(x, y):
                            raise SystemExit(f"{k}: non-float tensor differs between branches")
                        out_sd[k] = x
                        continue
                    out_sd[k] = _merge_float(x, y, a.w, k)
                    n_tensors += 1
            save_file(out_sd, os.path.join(staging, f), metadata={"format": "pt"})
            n_files += 1
            print(f"[soup] {f}: {len(out_sd)} tensors", flush=True)

        for f in os.listdir(a.hq):
            src = os.path.join(a.hq, f)
            if f.endswith(".safetensors"):
                continue
            if os.path.isdir(src):
                shutil.copytree(src, os.path.join(staging, f))
            else:
                shutil.copy2(src, os.path.join(staging, f))
        receipt = {"hq": a.hq, "broad": a.broad, "w_hq": a.w, "shards": n_files,
                   "souped_tensors": n_tensors, "schema": "moe-soup-merge/1"}
        with open(os.path.join(staging, "soup_receipt.json"), "w", encoding="utf-8") as fh:
            json.dump(receipt, fh, indent=2)
        os.rename(staging, out_path)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(f"[soup] done: {n_files} shards, {n_tensors} tensors -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
