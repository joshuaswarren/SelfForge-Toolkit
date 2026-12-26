#!/usr/bin/env python3
"""Streaming tensor-by-tensor sharded safetensors checkpoint souping (30B-35B+).

Merges multi-shard safetensors checkpoints (``model.safetensors.index.json`` or
single-file ``.safetensors``) using TIES, DARE-TIES, Breadcrumbs,
Breadcrumbs-TIES, SLERP, Linear, or Layer-Typed souping without ever loading
whole checkpoints into RAM.

Peak working memory drops from ~3-4x full model size (loading all input
checkpoints + full intermediate masked/dared dicts + full output dict) to
one output shard plus a single tensor's FP64 working set — enabling 30B-35B
TIES/DARE-TIES merges on 64-128 GB hosts (Mac Studio, DGX Spark) with
bit-exact parity against ``scripts/adapter_soup_lab.py``.

Usage:
    python3 scripts/streaming_checkpoint_soup.py \
        --checkpoints /path/to/sft /path/to/rl1 /path/to/rl2 \
        --weights 0.80 0.10 0.10 \
        --method ties --density 0.35 --base /path/to/sft \
        --out /path/to/souped-ckpt
"""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
import shutil
import sys
import tempfile
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapter_soup_lab as lab  # noqa: E402

INDEX_FILENAME = "model.safetensors.index.json"
RECEIPT_FILENAME = "streaming_soup_receipt.json"
SUPPORTED_METHODS: tuple[str, ...] = (
    "linear",
    "ties",
    "dare_ties",
    "breadcrumbs",
    "breadcrumbs_ties",
    "slerp",
    "layer_typed",
)

_SUPPORT_SKIP_NAMES = {INDEX_FILENAME, "pytorch_model.bin.index.json", RECEIPT_FILENAME}


class _ShardReader:
    """Lazy, bounded-handle safetensors reader for sharded or single-file checkpoints."""

    def __init__(self, path: Path, *, max_open_shards: int = 4) -> None:
        if max_open_shards < 1:
            raise ValueError(f"max_open_shards must be >= 1, got {max_open_shards}")
        self.source = Path(path)
        self.max_open_shards = int(max_open_shards)
        self._handles: OrderedDict[Path, Any] = OrderedDict()

        if self.source.is_file():
            if self.source.name.endswith(".safetensors.index.json"):
                self.root = self.source.parent
                self.index_path: Path | None = self.source
                self.shard_to_keys, self.key_to_shard = self._load_index(self.source)
            elif self.source.suffix == ".safetensors":
                self.root = self.source.parent
                self.index_path = None
                rel = Path(self.source.name)
                keys = self._read_shard_keys(self.source)
                self.shard_to_keys = {rel: keys}
                self.key_to_shard = {k: rel for k in keys}
            else:
                raise ValueError(f"Unsupported checkpoint file: {self.source}")
        elif self.source.is_dir():
            self.root = self.source
            idx = self.source / INDEX_FILENAME
            if idx.is_file():
                self.index_path = idx
                self.shard_to_keys, self.key_to_shard = self._load_index(idx)
            else:
                st_files = sorted(p for p in self.source.iterdir() if p.is_file() and p.suffix == ".safetensors")
                if len(st_files) != 1:
                    raise ValueError(
                        f"{self.source}: expected one .safetensors file or {INDEX_FILENAME}, found {len(st_files)}"
                    )
                self.index_path = None
                rel = Path(st_files[0].name)
                keys = self._read_shard_keys(st_files[0])
                self.shard_to_keys = {rel: keys}
                self.key_to_shard = {k: rel for k in keys}
        else:
            raise ValueError(f"Checkpoint path does not exist: {self.source}")

        self.keys: list[str] = [k for ks in self.shard_to_keys.values() for k in ks]

    @staticmethod
    def _read_shard_keys(shard_path: Path) -> list[str]:
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            keys = list(f.keys())
        if not keys or len(set(keys)) != len(keys):
            raise ValueError(f"{shard_path}: expected nonempty unique tensor keys")
        return keys

    def _load_index(self, index_path: Path) -> tuple[dict[Path, list[str]], dict[str, Path]]:
        raw = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = raw.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"{index_path}: expected nonempty weight_map")
        shard_to_keys: dict[Path, list[str]] = {}
        key_to_shard: dict[str, Path] = {}
        for key, filename in weight_map.items():
            if not isinstance(key, str) or not key or not isinstance(filename, str) or "\\" in filename:
                raise ValueError(f"{index_path}: invalid weight_map entry {key!r} -> {filename!r}")
            rel = Path(filename)
            if rel.is_absolute() or ".." in rel.parts or rel.suffix != ".safetensors":
                raise ValueError(f"{index_path}: invalid shard path {filename!r}")
            shard_path = index_path.parent / rel
            if not shard_path.is_file():
                raise ValueError(f"{index_path}: missing shard {rel}")
            shard_to_keys.setdefault(rel, []).append(key)
            key_to_shard[key] = rel
        return shard_to_keys, key_to_shard

    def _open_shard(self, rel: Path) -> Any:
        handle = self._handles.get(rel)
        if handle is not None:
            self._handles.move_to_end(rel)
            return handle
        while len(self._handles) >= self.max_open_shards:
            _, evicted = self._handles.popitem(last=False)
            evicted.__exit__(None, None, None)
        ctx = safe_open(str(self.root / rel), framework="pt", device="cpu")
        handle = ctx.__enter__()
        self._handles[rel] = handle
        return handle

    def get_meta(self, key: str) -> tuple[tuple[int, ...], str]:
        rel = self.key_to_shard[key]
        sl = self._open_shard(rel).get_slice(key)
        return tuple(sl.get_shape()), str(sl.get_dtype())

    def get_shard_metadata(self, rel: Path) -> dict[str, str] | None:
        meta = self._open_shard(rel).metadata()
        return dict(meta) if meta else None

    def get_tensor(self, key: str) -> torch.Tensor:
        rel = self.key_to_shard[key]
        return self._open_shard(rel).get_tensor(key)

    def close(self) -> None:
        while self._handles:
            _, handle = self._handles.popitem(last=False)
            handle.__exit__(None, None, None)

    def __enter__(self) -> _ShardReader:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _validate_reader_schemas(readers: Sequence[_ShardReader]) -> list[str]:
    """Validate key sets, shapes, and dtypes from safetensors headers without reading payloads."""
    if not readers:
        raise ValueError("Expected at least one checkpoint")
    ref = readers[0]
    keys = list(ref.keys)
    key_set = set(keys)
    ref_meta: dict[str, tuple[tuple[int, ...], str]] = {k: ref.get_meta(k) for k in keys}
    for idx, reader in enumerate(readers[1:], start=1):
        r_set = set(reader.keys)
        if r_set != key_set:
            only0 = sorted(key_set - r_set)[:5]
            onlyi = sorted(r_set - key_set)[:5]
            raise ValueError(f"checkpoint #{idx} keys differ: missing={only0}, extra={onlyi}")
        for k in keys:
            shape_i, dtype_i = reader.get_meta(k)
            shape_0, dtype_0 = ref_meta[k]
            if shape_i != shape_0:
                raise ValueError(f"{k}: shape mismatch {shape_0} vs {shape_i}")
            if dtype_i != dtype_0:
                raise ValueError(f"{k}: dtype mismatch {dtype_0} vs {dtype_i}")
    return keys


def _check_destination(out_dir: Path) -> None:
    if out_dir.is_symlink() or (out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir()))):
        raise ValueError(f"output must be a new or empty directory: {out_dir}")


def _copy_support_files(anchor_root: Path, stage: Path, weight_rels: set[Path]) -> list[str]:
    copied: list[str] = []
    if not anchor_root.is_dir():
        return copied
    weight_paths = {(anchor_root / rel).resolve() for rel in weight_rels}
    for src in sorted(anchor_root.iterdir()):
        if not src.is_file():
            continue
        if src.name in _SUPPORT_SKIP_NAMES or src.suffix == ".safetensors":
            continue
        if src.resolve() in weight_paths:
            continue
        if src.name.startswith("."):
            continue
        shutil.copy2(src, stage / src.name)
        copied.append(src.name)
    return copied


def _peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB, macOS reports bytes.
    if sys.platform == "darwin":
        return round(usage / (1024.0 * 1024.0), 2)
    return round(usage / 1024.0, 2)


def stream_soup_checkpoints(
    checkpoint_paths: Sequence[str | Path],
    out_dir: str | Path,
    *,
    method: str = "ties",
    weights: Sequence[float] | None = None,
    base_path: str | Path | None = None,
    density: float = 0.35,
    drop_rate: float = 0.50,
    beta: float = 0.20,
    gamma: float = 0.02,
    alpha: float = 0.20,
    slerp_t: float = 0.20,
    dot_threshold: float = 0.9995,
    scale: float = 1.0,
    seed: int = 42,
    anchor_idx: int = 0,
    preserve_anchor: bool = True,
    layer_indices: frozenset[int] | None = None,
    rl_weights_by_type: Mapping[str, float] | None = None,
    layer_alpha_overrides: Mapping[int, float] | None = None,
    use_ties_trim: bool = False,
    ties_density: float = 0.50,
    max_open_shards: int = 4,
) -> dict[str, Any]:
    """Stream-soup sharded safetensors checkpoints tensor-by-tensor and publish atomically.

    Output tensors are bit-exact with ``adapter_soup_lab`` in-memory merges while
    holding at most one output shard plus one tensor's FP64 working set in memory.
    """
    t0 = time.perf_counter()
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported method {method!r}; expected one of {SUPPORTED_METHODS}")
    if not checkpoint_paths:
        raise ValueError("Expected at least one checkpoint path")
    if method in ("breadcrumbs", "slerp", "layer_typed"):
        if len(checkpoint_paths) != 2:
            raise ValueError(f"method={method!r} requires exactly 2 checkpoints, got {len(checkpoint_paths)}")
        if anchor_idx != 0:
            raise ValueError(f"method={method!r} requires anchor_idx=0, got {anchor_idx!r}")
    if type(anchor_idx) is not int or anchor_idx not in range(len(checkpoint_paths)):
        raise ValueError(
            f"anchor_idx must name a checkpoint at index 0 to {len(checkpoint_paths) - 1}, got {anchor_idx!r}"
        )

    ws: list[float] | None = None
    if method in ("linear", "ties", "dare_ties", "breadcrumbs_ties"):
        raw_w = weights if weights is not None else [1.0] * len(checkpoint_paths)
        ws = lab._normalize_weights(raw_w, len(checkpoint_paths))
    if method in ("ties", "dare_ties", "breadcrumbs_ties"):
        density = lab._validate_density(density)
        scale = float(scale)
        if not math.isfinite(scale):
            raise ValueError("scale must be finite")
    if method == "dare_ties":
        if isinstance(drop_rate, bool) or not (0.0 <= drop_rate < 1.0):
            raise ValueError(f"drop_rate must be in [0, 1), got {drop_rate!r}")
    if method in ("breadcrumbs", "breadcrumbs_ties"):
        if not (0.0 <= beta < 1.0 and 0.0 <= gamma < 1.0 and beta + gamma < 1.0):
            raise ValueError(f"Need beta >= 0, gamma >= 0, beta + gamma < 1; got beta={beta}, gamma={gamma}")
    if method == "slerp":
        if not (0.0 <= slerp_t <= 1.0 and math.isfinite(slerp_t)):
            raise ValueError(f"slerp_t must be in [0, 1], got {slerp_t!r}")

    type_map = dict(lab.DEFAULT_LAYER_TYPE_RL_WEIGHTS)
    if method == "layer_typed" and rl_weights_by_type:
        for k_type, val in rl_weights_by_type.items():
            if k_type not in lab.LAYER_TYPES:
                raise ValueError(f"Unknown layer type {k_type!r}; expected one of {lab.LAYER_TYPES}")
            if not (0.0 <= float(val) <= 1.0 and math.isfinite(float(val))):
                raise ValueError(f"RL weight for {k_type!r} must be in [0, 1], got {val!r}")
            type_map[k_type] = float(val)

    out = Path(out_dir).absolute()
    _check_destination(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    readers = [_ShardReader(Path(p), max_open_shards=max_open_shards) for p in checkpoint_paths]
    base_reader = _ShardReader(Path(base_path), max_open_shards=max_open_shards) if base_path is not None else None
    try:
        all_for_schema = [*readers, base_reader] if base_reader is not None else readers
        _validate_reader_schemas(all_for_schema)
        anchor = readers[anchor_idx]

        dare_gen = torch.Generator(device="cpu").manual_seed(int(seed)) if method == "dare_ties" else None
        keep_prob = (1.0 - float(drop_rate)) if method == "dare_ties" else None

        merged_keys = 0
        copied_keys = 0
        agree_rates: list[float] = []
        nonzero_rates: list[float] = []
        kept_fracs: list[float] = []
        lerp_fallbacks = 0
        counts_by_type: dict[str, int] = {}
        weight_map_out: dict[str, str] = {}
        total_bytes_out = 0

        with tempfile.TemporaryDirectory(prefix=".soup-stream-", dir=out.parent) as tmp:
            stage = Path(tmp) / "checkpoint"
            stage.mkdir()

            for rel, shard_keys in anchor.shard_to_keys.items():
                shard_meta = anchor.get_shard_metadata(rel)
                shard_out: dict[str, torch.Tensor] = {}

                for key in shard_keys:
                    t_anchor = anchor.get_tensor(key)

                    if not t_anchor.is_floating_point():
                        # Verify integer buffers match across checkpoints (fail-closed)
                        for idx, rdr in enumerate(readers):
                            if idx == anchor_idx:
                                continue
                            other = rdr.get_tensor(key)
                            if not torch.equal(t_anchor, other):
                                raise ValueError(f"{key}: non-float tensor differs; refusing to average")
                        shard_out[key] = t_anchor
                        copied_keys += 1
                        continue

                    if not torch.isfinite(t_anchor).all():
                        raise ValueError(f"{key}: non-finite values in anchor checkpoint")

                    in_scope = lab._in_layer_scope(key, layer_indices)
                    if method == "layer_typed":
                        ltype = lab.classify_tensor_key(key)
                        lidx = lab.extract_layer_index(key)
                        counts_by_type[ltype] = counts_by_type.get(ltype, 0) + 1
                        if not in_scope:
                            t_alpha = 0.0
                        elif layer_alpha_overrides is not None and lidx is not None and lidx in layer_alpha_overrides:
                            t_alpha = float(layer_alpha_overrides[lidx])
                        else:
                            t_alpha = float(type_map.get(ltype, 0.0))
                        if t_alpha == 0.0:
                            shard_out[key] = t_anchor
                            copied_keys += 1
                            continue
                        t_rl = readers[1].get_tensor(key)
                        if not torch.isfinite(t_rl).all():
                            raise ValueError(f"{key}: non-finite values detected")
                        shard_out[key] = lab._merge_layer_typed_tensor(
                            t_anchor, t_rl, alpha=t_alpha,
                            use_ties_trim=use_ties_trim, ties_density=ties_density,
                        )
                        merged_keys += 1
                        continue

                    if not in_scope:
                        # Skip reading non-anchor checkpoints completely for out-of-scope layers!
                        shard_out[key] = t_anchor
                        copied_keys += 1
                        continue

                    tensors: list[torch.Tensor] = []
                    for idx, rdr in enumerate(readers):
                        t_i = t_anchor if idx == anchor_idx else rdr.get_tensor(key)
                        if idx != anchor_idx and not torch.isfinite(t_i).all():
                            raise ValueError(f"{key}: non-finite values detected in checkpoint #{idx}")
                        tensors.append(t_i)

                    base_t: torch.Tensor | None = None
                    if base_reader is not None:
                        base_t = base_reader.get_tensor(key)
                        if not torch.isfinite(base_t).all():
                            raise ValueError(f"{key}: non-finite values detected in base checkpoint")

                    if method == "linear":
                        assert ws is not None
                        shard_out[key] = lab._merge_linear_tensor(tensors, ws, t_anchor.dtype)
                    elif method == "ties":
                        assert ws is not None
                        merged_t, agreed, total_nz, active_frac = lab._merge_ties_tensor(
                            tensors, ws,
                            density=density, base_tensor=base_t, anchor_idx=anchor_idx,
                            scale=scale, out_dtype=t_anchor.dtype,
                        )
                        shard_out[key] = merged_t
                        if total_nz > 0:
                            agree_rates.append(agreed / total_nz)
                        nonzero_rates.append(active_frac)
                    elif method == "dare_ties":
                        assert ws is not None
                        merged_t, agreed, total_nz, active_frac = lab._merge_ties_tensor(
                            tensors, ws,
                            density=density, base_tensor=base_t, anchor_idx=anchor_idx,
                            scale=scale, out_dtype=t_anchor.dtype,
                            dare_keep_prob=keep_prob,
                            dare_preserve_anchor=preserve_anchor,
                            dare_gen=dare_gen,
                        )
                        shard_out[key] = merged_t
                        if total_nz > 0:
                            agree_rates.append(agreed / total_nz)
                        nonzero_rates.append(active_frac)
                    elif method == "breadcrumbs":
                        merged_t, kept_frac = lab._merge_breadcrumbs_tensor(
                            tensors[0], tensors[1], alpha=alpha, beta=beta, gamma=gamma,
                        )
                        shard_out[key] = merged_t
                        kept_fracs.append(kept_frac)
                    elif method == "breadcrumbs_ties":
                        assert ws is not None
                        merged_t, agreed, total_nz, active_frac = lab._merge_ties_tensor(
                            tensors, ws,
                            density=density, base_tensor=base_t, anchor_idx=anchor_idx,
                            scale=scale, out_dtype=t_anchor.dtype,
                            breadcrumbs_beta=beta, breadcrumbs_gamma=gamma,
                        )
                        shard_out[key] = merged_t
                        if total_nz > 0:
                            agree_rates.append(agreed / total_nz)
                        nonzero_rates.append(active_frac)
                    elif method == "slerp":
                        merged_t, fell_back = lab._merge_slerp_tensor(
                            tensors[0], tensors[1], t=slerp_t, dot_threshold=dot_threshold,
                        )
                        shard_out[key] = merged_t
                        if fell_back:
                            lerp_fallbacks += 1

                    merged_keys += 1
                    del tensors, base_t

                dest_shard = stage / rel
                dest_shard.parent.mkdir(parents=True, exist_ok=True)
                save_file(shard_out, str(dest_shard), metadata=shard_meta)
                for key, tensor in shard_out.items():
                    weight_map_out[key] = rel.as_posix()
                    total_bytes_out += tensor.numel() * tensor.element_size()
                del shard_out

            if anchor.index_path is not None:
                index_payload = {
                    "metadata": {"total_size": total_bytes_out},
                    "weight_map": weight_map_out,
                }
                (stage / INDEX_FILENAME).write_text(
                    json.dumps(index_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8",
                )

            copied_support = _copy_support_files(anchor.root, stage, set(anchor.shard_to_keys.keys()))
            elapsed_s = time.perf_counter() - t0
            receipt: dict[str, Any] = {
                "schema": "streaming-checkpoint-soup/1",
                "method": method,
                "checkpoints": [str(Path(p).absolute()) for p in checkpoint_paths],
                "base": str(Path(base_path).absolute()) if base_path is not None else None,
                "out_dir": str(out),
                "shards": len(anchor.shard_to_keys),
                "merged_keys": merged_keys,
                "copied_keys": copied_keys,
                "total_keys": merged_keys + copied_keys,
                "total_bytes": total_bytes_out,
                "support_files": copied_support,
                "elapsed_s": round(elapsed_s, 4),
                "peak_rss_mb": _peak_rss_mb(),
            }
            if ws is not None:
                receipt["weights"] = ws
            if method in ("ties", "dare_ties", "breadcrumbs_ties"):
                receipt["density"] = float(density)
                receipt["scale"] = float(scale)
                receipt["mean_sign_agreement"] = (
                    round(sum(agree_rates) / len(agree_rates), 4) if agree_rates else 1.0
                )
                receipt["mean_active_fraction"] = (
                    round(sum(nonzero_rates) / len(nonzero_rates), 4) if nonzero_rates else 0.0
                )
            if method == "dare_ties":
                receipt["drop_rate"] = float(drop_rate)
                receipt["seed"] = int(seed)
                receipt["preserve_anchor"] = bool(preserve_anchor)
            if method in ("breadcrumbs", "breadcrumbs_ties"):
                receipt["beta"] = float(beta)
                receipt["gamma"] = float(gamma)
            if method == "breadcrumbs":
                receipt["alpha"] = float(alpha)
                receipt["mean_kept_fraction"] = (
                    round(sum(kept_fracs) / len(kept_fracs), 4) if kept_fracs else 0.0
                )
            if method == "slerp":
                receipt["t"] = float(slerp_t)
                receipt["lerp_fallbacks"] = lerp_fallbacks
            if method == "layer_typed":
                receipt["counts_by_type"] = counts_by_type

            (stage / RECEIPT_FILENAME).write_text(
                json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8",
            )
            _check_destination(out)
            os.replace(stage, out)
        return receipt
    finally:
        for rdr in readers:
            rdr.close()
        if base_reader is not None:
            base_reader.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Streaming sharded safetensors checkpoint souping (30B-35B+)")
    ap.add_argument("--checkpoints", nargs="+", type=Path, required=True,
                    help="Input checkpoint directories or .safetensors files (anchor first by default)")
    ap.add_argument("--out", type=Path, required=True, help="New or empty output checkpoint directory")
    ap.add_argument("--method", choices=SUPPORTED_METHODS, default="ties")
    ap.add_argument("--weights", nargs="+", type=float, default=None,
                    help="Optional checkpoint weights (normalized automatically)")
    ap.add_argument("--base", type=Path, default=None,
                    help="Optional base checkpoint for task-vector TIES/DARE-TIES/Breadcrumbs-TIES")
    ap.add_argument("--density", type=float, default=0.35)
    ap.add_argument("--drop-rate", type=float, default=0.50)
    ap.add_argument("--beta", type=float, default=0.20)
    ap.add_argument("--gamma", type=float, default=0.02)
    ap.add_argument("--alpha", type=float, default=0.20)
    ap.add_argument("--slerp-t", type=float, default=0.20)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--anchor-idx", type=int, default=0)
    ap.add_argument("--full-attn-only", action="store_true",
                    help="Scope merging to Qwen4-35B-A3B 10 full-attention layers")
    ap.add_argument("--max-open-shards", type=int, default=4)
    args = ap.parse_args(argv)

    layer_scope = lab.QWEN4_FULL_ATTN_LAYERS if args.full_attn_only else None
    receipt = stream_soup_checkpoints(
        args.checkpoints,
        args.out,
        method=args.method,
        weights=args.weights,
        base_path=args.base,
        density=args.density,
        drop_rate=args.drop_rate,
        beta=args.beta,
        gamma=args.gamma,
        alpha=args.alpha,
        slerp_t=args.slerp_t,
        scale=args.scale,
        seed=args.seed,
        anchor_idx=args.anchor_idx,
        layer_indices=layer_scope,
        max_open_shards=args.max_open_shards,
    )
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
