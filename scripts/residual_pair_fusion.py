#!/usr/bin/env python3
"""Fuse an RL LoRA into the fp16 residual pair of a 2- or 3-bit model. The base stays frozen.

An RL adapter changes a weight far less than 2- or 3-bit quantization does, so merging it into the
weights and quantizing again rounds it away. Such a model often carries a small fp16 low-rank pair
beside each quantized matrix ``Q`` to correct its error. This tool puts the adapter there:

    before:  y = Q x + U (D x) + scale * B (A x)
    after:   y = Q x + U' (D' x)

By default ``U'`` is ``[U | B]`` and ``D'`` is ``[D ; A]``: the old pair is kept bit for bit and the
rank grows by the adapter's. ``--rank`` sets a smaller budget, and the best pair of that rank is
used. A fusion that loses more than ``--max-error`` of the adapter is refused, not written.

The output is a PEFT adapter with scale 1 and a receipt with the SHA-256 of every base file.

    python3 scripts/residual_pair_fusion.py --base model-3bit --residual pair --adapter rl-lora --out fused
    python3 scripts/residual_pair_fusion.py --verify --base model-3bit --out fused

The idea is from ANEMLL Forge 0.3 (docs/residual-pair-fusion.md). No code was copied.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dwm_checkpoint as ckpt  # noqa: E402
from adapter_soup_lab import _lora_pairs, load_adapter_dir, save_adapter_dir, staged_grid  # noqa: E402

SCHEMA = "residual-pair-fusion/1"
RECEIPT = "residual_pair_fusion.json"
ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json")
BITS = (2, 3)
MAX_ERROR = 0.1
PREFIX = "base_model.model."
# Settings that make a PEFT adapter more than ``scale * B @ A`` on a linear layer.
UNSUPPORTED = ("use_dora", "fan_in_fan_out", "modules_to_save", "layer_replication", "lora_bias",
               "trainable_token_indices", "alora_invocation_tokens")


# ---------------------------------------------------------------- one layer

@dataclass(frozen=True)
class Pair:
    """``up @ down``, added to a layer's weight: ``up`` is [out, rank], ``down`` is [rank, in]."""

    up: torch.Tensor
    down: torch.Tensor

    @property
    def rank(self) -> int:
        return int(self.down.shape[0])


def _core(up: torch.Tensor, down: torch.Tensor):
    """``(Qu, K, Qd)`` with ``up @ down == Qu @ K @ Qd.T`` and orthonormal ``Qu`` and ``Qd``.

    ``K`` is at most rank x rank and has the norm and the singular values of the product.
    """
    q_up, r_up = torch.linalg.qr(up)
    q_down, r_down = torch.linalg.qr(down.T)
    return q_up, r_up @ r_down.T, q_down


def _norm(up: torch.Tensor, down: torch.Tensor) -> float:
    return float(torch.linalg.matrix_norm(_core(up, down)[1]))


def _balanced(up: torch.Tensor, down: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Give both sides of each component about the same norm, by a power of two.

    fp16 has its full precision only above 6.1e-5, and a trained ``lora_B`` is often smaller than
    that. A power of two moves the values into range and changes none of their bits.
    """
    factors = []
    for n_up, n_down in zip(up.norm(dim=0).tolist(), down.norm(dim=1).tolist()):
        live = n_up > 0 and n_down > 0
        factors.append(math.ldexp(1.0, round(math.log2(n_down / n_up) / 2)) if live else 1.0)
    factor = torch.tensor(factors, dtype=torch.float64)
    return up * factor, down / factor[:, None]


def _half(x: torch.Tensor) -> torch.Tensor:
    y = x.to(torch.float16)
    if not torch.isfinite(y).all():
        raise ValueError("the fused pair does not fit in fp16")
    return y


def fuse_pair(lora: Pair, scale: float, residual: Pair | None = None, *, rank: int | None = None,
              max_error: float = MAX_ERROR) -> tuple[Pair, dict]:
    """One fp16 pair for ``residual + scale * lora``, and what the fusion did to the adapter.

    ``error`` is the size of everything the fused pair gets wrong, as a share of the size of the
    adapter's change (Frobenius norms). ``retention`` is how much of that change is left, measured
    along the change itself. It is never below ``1 - error``, so one limit covers both.
    """
    if rank is not None and (type(rank) is not int or rank < 1):
        raise ValueError(f"rank must be a positive whole number, got {rank!r}")
    if type(max_error) not in (int, float) or not 0 < max_error < 1:
        raise ValueError(f"max_error must be between 0 and 1, got {max_error!r}")
    up, down = lora.up.double() * scale, lora.down.double()
    size = _norm(up, down)
    if not 0 < size < math.inf:
        raise ValueError(f"the adapter's change has size {size}")

    old = [] if residual is None else [residual]
    total = lora.rank + sum(p.rank for p in old)
    if rank is None or rank >= total:
        new_up, new_down = _balanced(up, down)
        fused = Pair(torch.cat([*(p.up for p in old), _half(new_up)], dim=1),
                     torch.cat([*(p.down for p in old), _half(new_down)], dim=0))
    else:
        q_up, core, q_down = _core(torch.cat([*(p.up.double() for p in old), up], dim=1),
                                   torch.cat([*(p.down.double() for p in old), down], dim=0))
        u, s, vh = torch.linalg.svd(core, full_matrices=False)
        root = s[:rank].sqrt()
        fused = Pair(_half(q_up @ (u[:, :rank] * root)),
                     _half((root[:, None] * vh[:rank]) @ q_down.T))

    # fused - residual - scale * lora, as one pair, so that no dense matrix is built.
    off_up = torch.cat([fused.up.double(), *(-p.up.double() for p in old), -up], dim=1)
    off_down = torch.cat([fused.down.double(), *(p.down.double() for p in old), down], dim=0)
    error = _norm(off_up, off_down) / size
    retention = 1 + float(((up.T @ off_up) * (down @ off_down.T)).sum()) / size**2
    if not error <= max_error:
        raise ValueError(
            f"a rank-{fused.rank} pair keeps {retention:.1%} of the adapter with an error of "
            f"{error:.1%} of its size (limit {max_error:.1%}); rank {total} loses nothing but fp16 rounding")
    return fused, {"rank": fused.rank, "adapter_size": size, "error": error, "retention": retention}


# ---------------------------------------------------------------- adapters on disk

def _for_module(patterns: dict | None, module: str, default):
    """PEFT's lookup for rank_pattern and alpha_pattern: the first key that ends the module's name."""
    for key, value in (patterns or {}).items():
        if re.match(rf"(.*\.)?({key})$", module):
            return value
    return default


def _scale(config: dict, module: str, rank: int) -> float:
    r = _for_module(config.get("rank_pattern"), module, config.get("r"))
    if type(r) is not int or r != rank:
        raise ValueError(f"{module}: the config says rank {r!r}, the tensors have rank {rank}")
    alpha = _for_module(config.get("alpha_pattern"), module, config.get("lora_alpha"))
    try:
        if type(alpha) not in (int, float) or not 0 < float(alpha) < math.inf:
            raise ValueError
    except (OverflowError, ValueError):
        raise ValueError(f"{module}: lora_alpha must be finite and positive, got {alpha!r}") from None
    return float(alpha) / (math.sqrt(r) if config.get("use_rslora") else r)


def load_pairs(adapter_dir: Path, *, residual: bool = False) -> dict[str, tuple[Pair, float]]:
    """``{module: (pair, scale)}`` of a PEFT LoRA directory. A residual pair is fp16 with scale 1."""
    config = ckpt._json_object(adapter_dir / ADAPTER_FILES[1])
    if config.get("peft_type") != "LORA":
        raise ValueError(f"{adapter_dir}: peft_type is {config.get('peft_type')!r}, not LORA")
    used = [key for key in UNSUPPORTED if config.get(key)]
    if used or config.get("bias", "none") != "none":
        raise ValueError(f"{adapter_dir}: not a plain LoRA, it sets {used or 'bias'}")
    tensors, _ = load_adapter_dir(adapter_dir)
    dtypes = {torch.float16} if residual else {torch.float16, torch.bfloat16, torch.float32}
    pairs = {}
    for prefix, key_a, key_b in _lora_pairs(tensors):
        module = prefix.removeprefix(PREFIX)
        pair = Pair(up=tensors[key_b], down=tensors[key_a])
        for tensor in (pair.up, pair.down):
            if tensor.dtype not in dtypes:
                raise ValueError(f"{module}: {tensor.dtype} factors, expected "
                                 f"{'float16' if residual else 'float16, bfloat16 or float32'}")
            if not torch.isfinite(tensor).all():
                raise ValueError(f"{module}: non-finite factors")
        if pair.up.ndim != 2 or pair.down.ndim != 2 or not pair.rank or pair.up.shape[1] != pair.rank:
            raise ValueError(f"{module}: factors {tuple(pair.up.shape)} and {tuple(pair.down.shape)} do not multiply")
        scale = _scale(config, module, pair.rank)
        if residual and scale != 1:
            raise ValueError(f"{module}: a residual pair must have scale 1, got {scale}")
        pairs[module] = pair, scale
    return pairs


# ---------------------------------------------------------------- the frozen base

def _one_digest(path: Path) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _digests(root: Path, names: Iterable[str], *, workers: int | None = None) -> dict[str, str]:
    """``{name: sha256}`` for each file — ``workers`` hashes files in parallel
    (file_digest releases the GIL); output order is preserved either way."""
    names = list(names)
    n_workers = min(len(names), (workers or 0) or (os.cpu_count() or 4))
    if n_workers <= 1:
        return {name: _one_digest(root / name) for name in names}
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        hashes = list(pool.map(lambda n: _one_digest(root / n), names))
    return dict(zip(names, hashes))


def _canonical(name: str) -> str:
    """The name without ``language_model``, which only some model classes and exporters write."""
    return ".".join(part for part in name.split(".") if part != "language_model")


class FrozenBase:
    """A quantized checkpoint in the MLX affine layout. It is only ever read.

    ``weight`` holds the codes, packed into uint32 [out, in * bits / 32]. ``scales`` and ``biases``
    are [out, in / group_size]. config.json gives bits and group_size, also per layer.
    """

    def __init__(self, path: Path, *, workers: int | None = None):
        weights = ckpt._weight_path(path)
        if weights.suffix == ".npz":
            raise ValueError(f"{weights}: expected a safetensors checkpoint")
        shards, index = ckpt._inventory(weights)
        self.root = weights.parent
        self._workers = workers
        self.files = sorted({*(rel.as_posix() for rel in shards), "config.json",
                             *([index.name] if index else [])})
        self.digests = self.hash()
        self.quantization = ckpt._json_object(self.root / "config.json").get("quantization")
        if not isinstance(self.quantization, dict):
            raise ValueError(f"{self.root}/config.json has no quantization section")
        self.shard = {name: self.root / rel for rel, names in shards.items() for name in names}
        self.modules: dict[str, str] = {}
        for name in sorted(self.shard):
            if name.endswith(".scales"):
                module = name.removesuffix(".scales")
                if self.modules.setdefault(_canonical(module), module) != module:
                    raise ValueError(f"two quantized layers are called {_canonical(module)}")

    def hash(self) -> dict[str, str]:
        return _digests(self.root, self.files, workers=self._workers)

    def named(self, pairs: dict, label: str) -> dict:
        """``pairs`` under the base's own layer names. Every one of them must be a quantized layer."""
        out = {}
        for name, value in pairs.items():
            module = self.modules.get(_canonical(name))
            if module is None:
                raise ValueError(f"{label}: {name} is not a quantized layer of the base")
            if module in out:
                raise ValueError(f"{label}: more than one pair for {module}")
            out[module] = value
        return out

    def _open(self, name: str):
        if name not in self.shard:
            raise ValueError(f"the base has no {name}")
        return ckpt._safetensors().safe_open(str(self.shard[name]), framework="pt")

    def layer(self, module: str) -> tuple[int, int, int]:
        """``(out, in, bits)`` of a 2- or 3-bit layer whose tensors agree with the config."""
        spec = {"mode": "affine", **self.quantization}
        if isinstance(own := self.quantization.get(module), dict):
            spec.update(own)
        bits, group = spec.get("bits"), spec.get("group_size")
        if spec["mode"] != "affine" or type(bits) is not int or bits not in BITS:
            raise ValueError(f"expected 2- or 3-bit affine weights, the config says {bits!r}-bit {spec['mode']}")
        if type(group) is not int or group < 1:
            raise ValueError(f"group_size must be a positive whole number, got {group!r}")
        with self._open(f"{module}.weight") as shard:
            codes = shard.get_slice(f"{module}.weight")
            dtype, shape = codes.get_dtype(), codes.get_shape()
        if dtype != "U32" or len(shape) != 2:
            raise ValueError(f"packed codes must be a uint32 matrix, got {dtype} {shape}")
        width, spare = divmod(shape[1] * 32, bits)
        if spare or width % group:
            raise ValueError(f"{shape[1]} words per row do not hold {bits}-bit groups of {group}")
        for part in ("scales", "biases"):
            with self._open(f"{module}.{part}") as shard:
                values = shard.get_tensor(f"{module}.{part}")
            if tuple(values.shape) != (shape[0], width // group):
                raise ValueError(f"{part} are {tuple(values.shape)}, expected {(shape[0], width // group)}")
            if not values.is_floating_point() or not torch.isfinite(values).all():
                raise ValueError(f"{part} must be finite floating-point numbers")
        return shape[0], width, bits


# ---------------------------------------------------------------- the whole model

def _peft_config(ranks: dict[str, int], base_name: str) -> dict:
    """alpha equals the rank for every layer, so PEFT applies the pair with scale 1.

    The adapter's own config names the model it was trained on. The fused pair also corrects the
    error of this quantized base, so on any other model, that one included, it is wrong.
    """
    common = Counter(ranks.values()).most_common(1)[0][0]
    other = {module: rank for module, rank in sorted(ranks.items()) if rank != common}
    return {"peft_type": "LORA", "r": common, "lora_alpha": common, "rank_pattern": other,
            "alpha_pattern": dict(other), "target_modules": sorted(ranks), "use_rslora": False,
            "bias": "none", "lora_dropout": 0.0, "init_lora_weights": True, "inference_mode": True,
            "layers_to_transform": None, "layers_pattern": None, "exclude_modules": None,
            "base_model_name_or_path": base_name, "revision": None}


def fuse_checkpoint(base: str | Path, adapter: str | Path, out: str | Path, *,
                    residual: str | Path | None = None, rank: int | None = None,
                    max_error: float = MAX_ERROR, workers: int | None = None) -> dict:
    """Write the fused pairs of a whole model to ``out`` and return the receipt.

    Nothing is written unless every layer passes. ``rank`` limits the layers the adapter changes;
    a residual pair on any other layer is copied as it is. ``workers`` fans the per-module
    shape check + pair fusion across threads (the QR/SVD work releases the GIL) and hashes the
    base's files in parallel; the receipt and the written pair are identical either way.
    """
    adapter, out = Path(adapter), Path(out)
    frozen = FrozenBase(Path(base), workers=workers)
    if frozen.root.resolve() in (out.resolve(), *out.resolve().parents):
        raise ValueError(f"{out} is inside the base, which is never written to")
    lora = frozen.named(load_pairs(adapter), "adapter")
    pairs = frozen.named(load_pairs(Path(residual), residual=True), "residual pair") if residual else {}

    def work(module):
        try:
            height, width, bits = frozen.layer(module)
            for label, source in (("adapter", lora), ("residual pair", pairs)):
                if module in source:
                    pair = source[module][0]
                    if (pair.up.shape[0], pair.down.shape[1]) != (height, width):
                        raise ValueError(f"the {label} is for a {pair.up.shape[0]} x {pair.down.shape[1]} "
                                         f"layer, the base has {height} x {width}")
            old = pairs[module][0] if module in pairs else None
            if module in lora and lora[module][0].up.any() and lora[module][0].down.any():
                pair, row = fuse_pair(*lora[module], old, rank=rank, max_error=max_error)
                return module, pair, {"bits": bits, "residual_rank": old.rank if old else 0, **row}
            return module, old, None
        except ValueError as exc:
            raise ValueError(f"{module}: {exc}") from exc

    modules = sorted({*lora, *pairs})
    n_workers = min(len(modules), (workers or 0) or (os.cpu_count() or 4))
    # Every op under work() is a tall-skinny factor op (QR/SVD/matmul on
    # [dim, ~rank]) — BLAS intra-op threading only adds spin-wait overhead on
    # them (measured ~10-20x slower at the default thread count, catastrophic
    # under a pool), so the whole loop runs at 1 intra-op thread.
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        if n_workers <= 1:
            results = [work(module) for module in modules]
        else:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                results = list(pool.map(work, modules))
    finally:
        torch.set_num_threads(old_threads)
    fused: dict[str, Pair] = {}
    report: dict[str, dict] = {}
    for module, pair, row in results:
        if pair is not None:
            fused[module] = pair
        if row is not None:
            report[module] = row
    if not report:
        raise ValueError("the adapter changes no layer")
    if frozen.hash() != frozen.digests:
        raise ValueError("the base changed while its pairs were fused")

    tensors = {}
    for module, pair in fused.items():
        tensors[f"{PREFIX}{module}.lora_A.weight"] = pair.down.contiguous()
        tensors[f"{PREFIX}{module}.lora_B.weight"] = pair.up.contiguous()
    receipt = {
        "schema": SCHEMA, "base": frozen.digests,
        "adapter": _digests(adapter, ADAPTER_FILES, workers=workers),
        "residual": _digests(Path(residual), ADAPTER_FILES, workers=workers) if residual else None,
        "rank_limit": rank, "max_error": max_error, "layers": report,
        "copied_layers": sorted(set(fused) - set(report)),
        "pair_bytes": sum(tensor.nbytes for tensor in tensors.values()),
    }
    config = _peft_config({module: pair.rank for module, pair in fused.items()}, frozen.root.resolve().name)
    with staged_grid(out) as stage:
        save_adapter_dir(tensors, stage, template_dir=adapter, cfg_override=config)
        load_pairs(stage, residual=True)  # what was written reads back as fp16 pairs with scale 1
        receipt["output"] = _digests(stage, ADAPTER_FILES)
        (stage / RECEIPT).write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
                                     encoding="utf-8")
    return receipt


def verify_fusion(out: str | Path, base: str | Path, *, workers: int | None = None) -> dict:
    """The receipt of ``out``, if the base and the fused pair are still the files it names."""
    receipt = ckpt._json_object(Path(out) / RECEIPT)
    if receipt.get("schema") != SCHEMA:
        raise ValueError(f"unknown receipt schema {receipt.get('schema')!r}")
    # wR: verify against the inventory the directory selects *now*. Hashing the
    # receipt's old list under the parent passed a directory that had gained an
    # index and new shards while keeping its old single weights file, certifying
    # the pair against weights the receipt never named.
    weights = ckpt._weight_path(Path(base))
    shards, index = ckpt._inventory(weights)
    base_files = {*(rel.as_posix() for rel in shards), "config.json",
                  *([index.name] if index else [])}
    for key, root in (("base", weights.parent), ("output", Path(out))):
        want = receipt.get(key)
        if not isinstance(want, dict) or not want:
            raise ValueError(f"the receipt lists no {key} files")
        if key == "base" and set(want) != base_files:
            raise ValueError(
                "the base directory no longer holds the receipt's inventory: "
                f"receipt-only {sorted(set(want) - base_files)[:4]}, "
                f"dir-only {sorted(base_files - set(want))[:4]}")
        have = _digests(root, want, workers=workers)
        if changed := sorted(name for name in want if have[name] != want[name]):
            raise ValueError(f"{key} files differ from the receipt: {changed[:4]}")
    return receipt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", type=Path, required=True, help="2- or 3-bit checkpoint directory (read only)")
    ap.add_argument("--adapter", type=Path, help="the RL LoRA, a PEFT adapter directory")
    ap.add_argument("--residual", type=Path, help="the base's fp16 residual pair, a PEFT directory with scale 1")
    ap.add_argument("--out", type=Path, required=True, help="new directory for the fused pair")
    ap.add_argument("--rank", type=int, help="largest rank of a fused pair (default: no limit, no loss)")
    ap.add_argument("--max-error", type=float, default=MAX_ERROR,
                    help="refuse a layer that gets more than this share of the adapter wrong (default: %(default)s)")
    ap.add_argument("--verify", action="store_true", help="check --out and --base against the receipt in --out")
    ap.add_argument("--workers", type=int, default=None,
                    help="parallel hashing + per-module fusion threads (default: cpu count; 1 is serial)")
    args = ap.parse_args(argv)
    if not args.verify and args.adapter is None:
        ap.error("--adapter is required")
    try:
        if args.verify:
            receipt = verify_fusion(args.out, args.base, workers=args.workers)
        else:
            receipt = fuse_checkpoint(args.base, args.adapter, args.out, residual=args.residual,
                                      rank=args.rank, max_error=args.max_error, workers=args.workers)
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    layers = receipt["layers"].values()
    print(json.dumps({"ok": True, "layers": len(layers), "pair_bytes": receipt["pair_bytes"],
                      "worst_error": max(row["error"] for row in layers),
                      "lowest_retention": min(row["retention"] for row in layers)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
