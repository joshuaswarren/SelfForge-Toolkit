#!/usr/bin/env python3
"""w*hq + (1-w)*broad linear soup of two same-architecture HF model dirs.

Shard-wise: loads one hq safetensors shard at a time and pulls matching
broad tensors via safe_open mmap, so peak RAM is ~one shard, not the model.
Implements the Toolkit moe_soup.py recipe (strict same-keys/shapes/dtypes,
float32 accumulation cast back once, non-float buffers must be identical).

  moe_soup_merge.py --hq DIR --broad DIR --w 0.80 --out DIR
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import save_file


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
                    if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
                        raise SystemExit(f"{k}: non-finite values in a branch")
                    wide = torch.promote_types(x.dtype, torch.float32)
                    out_sd[k] = (x.to(wide) * a.w + y.to(wide) * (1.0 - a.w)).to(x.dtype)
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
