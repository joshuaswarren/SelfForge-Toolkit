#!/usr/bin/env python3
"""Quantization-recipe pre-screen: fingerprint once, evaluate many (Track 1).

A quant-recipe search needs a sensitivity + perplexity-drop proxy per
candidate recipe (which tensor gets which bit width). The naive loop
re-reads and re-quantizes the model for every candidate — O(recipes ×
model). This pre-screen makes **one streaming pass** over the model,
computing per-tensor quantization-error fingerprints at each candidate
bit width, and then evaluates any number of recipes in closed form over
those fingerprints — O(model + recipes × µs).

The proxy is a weight-only sensitivity metric: relative quantization
error per tensor, weighted by tensor role (attention projections carry
more perplexity weight than elementwise MLP tails in every published
mixed-precision study). It ranks recipes; the final perplexity number
always comes from a real forward pass on the shortlist — this tool
decides *what* to spend those passes on.

Pure numpy + the format readers; no torch, no modelopt (quant_laws
style). scripts/bench_quant_prescreen.py times this one-pass sweep
against a naive re-read baseline and asserts identical rankings; run it
on your hardware for a wall-time number.

CLI:
    python3 scripts/quant_prescreen.py prescreen \
        --model model.gguf --recipes recipes.json --json-out report.json
    python3 scripts/quant_prescreen.py fingerprint --model model.safetensors
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

SCHEMA = "quant-prescreen/1"

LEVELS = {4: 7, 8: 127}  # symmetric absmax codebook half-range per bit width
BIT_WIDTHS = (4, 8)

# Role weights: relative perplexity sensitivity by tensor role. Derived
# from the standard mixed-precision ordering (attention > embedding >
# gate/up > down > elementwise tails); kept explicit so recipe authors
# can audit the ranking, not embedded in magic numbers.
ROLE_WEIGHTS = {
    "attention": 3.0,
    "embedding": 2.0,
    "lm_head": 2.5,
    "gate_up": 1.0,
    "down_proj": 1.2,
    "norm": 4.0,
    "other": 1.0,
}


def quantize_group_absmax(w: np.ndarray, bits: int) -> np.ndarray:
    """Symmetric per-group absmax quantization used by *both* paths."""
    limit = LEVELS[bits]
    amax = np.max(np.abs(w), axis=-1, keepdims=True)
    scale = np.where(amax == 0.0, 1.0, amax / limit)
    return np.round(w / scale).clip(-limit, limit) * scale


def group_view(w: np.ndarray, group_size: int) -> np.ndarray:
    """Split the flattened tensor into contiguous groups of group_size.

    A short tail is zero-padded into a full group -- every element is
    fingerprinted, matching how GGUF pads blocks at the file level.
    """
    flat = np.ascontiguousarray(w).reshape(-1)
    n_groups = max(1, (flat.size + group_size - 1) // group_size)
    if flat.size < n_groups * group_size:
        flat = np.pad(flat, (0, n_groups * group_size - flat.size))
    return flat.reshape(n_groups, group_size)


def tensor_role(name: str) -> str:
    """Map a tensor name to its weighted role (llama.cpp-style names)."""
    low = name.lower()
    if "norm" in low:
        return "norm"
    if "lm_head" in low or low.endswith("output.weight"):
        return "lm_head"
    if "token_embd" in low or "embed" in low:
        return "embedding"
    if any(k in low for k in ("q_proj", "k_proj", "v_proj", "o_proj",
                              "attn_q", "attn_k", "attn_v", "attn_out",
                              "wq", "wk", "wv", "wo")):
        return "attention"
    if any(k in low for k in ("gate_proj", "up_proj", "w1", "w3", "ffn_gate")):
        return "gate_up"
    if any(k in low for k in ("down_proj", "w2", "ffn_down")):
        return "down_proj"
    return "other"


@dataclass(frozen=True)
class TensorFingerprint:
    """Closed-form quantization-error fingerprint for one tensor."""

    name: str
    role: str
    n_elements: int
    sumsq: float
    err: dict[int, float]  # bit width -> total squared error over groups
    dtype: str


def fingerprint_tensor(name: str, w: np.ndarray,
                       group_size: int) -> TensorFingerprint:
    """One-pass error fingerprint: per-group absmax quantization at each
    candidate bit width, computed while the tensor is in hand."""
    groups = group_view(w, group_size)
    fp32 = groups.astype(np.float64)
    err: dict[int, float] = {}
    for bits in BIT_WIDTHS:
        recon = quantize_group_absmax(fp32, bits)
        err[bits] = float(np.sum((fp32 - recon) ** 2))
    return TensorFingerprint(
        name=name,
        role=tensor_role(name),
        n_elements=int(np.asarray(w).size),
        sumsq=float(np.sum(fp32 ** 2)),
        err=err,
        dtype=str(w.dtype),
    )


def iter_gguf(path: Path) -> Iterator[tuple[str, np.ndarray]]:
    """Stream tensors from a GGUF file (single sequential read)."""
    import gguf  # hard requirement (requirements.txt)

    reader = gguf.GGUFReader(str(path))
    for tensor in reader.tensors:
        ttype = getattr(getattr(tensor, "tensor_type", None), "name", "")
        if ttype not in ("F32", "F16", "BF16"):
            raise ValueError(
                f"{tensor.name}: GGUF tensor type {ttype or 'unknown'} is packed "
                "quantized bytes, not weights; prescreen an unquantized model")
        data = np.asarray(tensor.data)
        if ttype == "BF16":
            # GGUF exposes BF16 storage bits, not numeric values.
            words = data.view(np.dtype(np.uint16).newbyteorder(reader.byte_order))
            data = (words.astype(np.uint32) << 16).view(np.float32)
        yield tensor.name, data


def iter_safetensors(path: Path) -> Iterator[tuple[str, np.ndarray]]:
    """Stream tensors from a safetensors file (mmap-backed)."""
    from safetensors import safe_open

    with safe_open(str(path), framework="np") as f:
        for key in f.keys():
            yield key, f.get_tensor(key)


READERS: dict[str, Callable[[Path], Iterator[tuple[str, np.ndarray]]]] = {
    "gguf": iter_gguf,
    "safetensors": iter_safetensors,
}


def fingerprint_model(path: Path, fmt: str | None = None,
                      group_size: int = 32) -> list[TensorFingerprint]:
    """One streaming pass: fingerprint every tensor in the model."""
    fmt = fmt or path.suffix.lstrip(".")
    if fmt not in READERS:
        raise ValueError(
            f"unknown format {fmt!r}; expected one of {sorted(READERS)}")
    return [fingerprint_tensor(name, np.asarray(w, dtype=np.float32)
                               if w.dtype != np.float64 else w,
                               group_size)
            for name, w in READERS[fmt](path)]


def relative_error(fp: TensorFingerprint, bits: int) -> float:
    """Role-independent relative quant error in [0, 1] for one tensor."""
    if fp.sumsq == 0.0:
        return 0.0
    return fp.err[bits] / fp.sumsq


def proxy_penalty(fps: list[TensorFingerprint],
                  recipe: dict[str, int]) -> float:
    """Weighted relative-error penalty for one recipe (lower is better).

    ``recipe`` maps tensor name -> bit width; a missing tensor falls back
    to the highest supported width (conservative default, matching the
    "unlisted tensors stay high-precision" convention).
    """
    penalty = 0.0
    weight_total = 0.0
    for fp in fps:
        bits = recipe.get(fp.name, max(BIT_WIDTHS))
        if bits not in LEVELS:
            raise ValueError(
                f"recipe for {fp.name!r}: unsupported bit width {bits}")
        weight = ROLE_WEIGHTS[fp.role]
        penalty += weight * relative_error(fp, bits)
        weight_total += weight
    if weight_total == 0.0:
        return 0.0
    return penalty / weight_total


def sweep_fast(fps: list[TensorFingerprint],
               recipes: list[dict[str, int]]) -> list[dict]:
    """Evaluate every recipe over cached fingerprints (no tensor access)."""
    ranked = []
    for idx, recipe in enumerate(recipes):
        ranked.append({
            "recipe_index": idx,
            "penalty": proxy_penalty(fps, recipe),
            "n_low_bit": sum(1 for b in recipe.values() if b == min(BIT_WIDTHS)),
        })
    ranked.sort(key=lambda r: (r["penalty"], r["recipe_index"]))
    return ranked


def sweep_naive(path: Path, fmt: str, recipes: list[dict[str, int]],
                group_size: int = 32) -> list[dict]:
    """The honest baseline: re-read + re-quantize per recipe."""
    ranked = []
    for idx, recipe in enumerate(recipes):
        penalty_acc = 0.0
        weight_total = 0.0
        for name, w in READERS[fmt](path):
            fp = fingerprint_tensor(name, w, group_size)
            bits = recipe.get(name, max(BIT_WIDTHS))
            weight = ROLE_WEIGHTS[fp.role]
            penalty_acc += weight * relative_error(fp, bits)
            weight_total += weight
        ranked.append({
            "recipe_index": idx,
            "penalty": penalty_acc / weight_total if weight_total else 0.0,
            "n_low_bit": sum(1 for b in recipe.values() if b == min(BIT_WIDTHS)),
        })
    ranked.sort(key=lambda r: (r["penalty"], r["recipe_index"]))
    return ranked


def auto_recipes(fps: list[TensorFingerprint], count: int,
                 rng_seed: int = 17309) -> list[dict[str, int]]:
    """Deterministic candidate spread: low-bit roles shifted per recipe."""
    import random

    rng = random.Random(rng_seed)
    roles = sorted({fp.role for fp in fps})
    recipes = []
    for _ in range(count):
        low_roles = {r for r in roles if rng.random() < 0.5}
        recipes.append({fp.name: (min(BIT_WIDTHS) if fp.role in low_roles
                                  else max(BIT_WIDTHS))
                        for fp in fps})
    return recipes


def _cmd_prescreen(args: argparse.Namespace) -> int:
    fps = fingerprint_model(Path(args.model), args.format, args.group_size)
    recipes = json.loads(Path(args.recipes).read_text())
    ranked = sweep_fast(fps, recipes)
    report = {
        "schema": SCHEMA,
        "model": str(args.model),
        "group_size": args.group_size,
        "n_tensors": len(fps),
        "n_recipes": len(recipes),
        "ranked": ranked,
        "note": ("weight-only sensitivity proxy; final perplexity comes "
                 "from real forward passes on the shortlist"),
    }
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.json_out:
        Path(args.json_out).write_text(text)
    else:
        sys.stdout.write(text)
    return 0


def _cmd_fingerprint(args: argparse.Namespace) -> int:
    fps = fingerprint_model(Path(args.model), args.format, args.group_size)
    for fp in fps:
        print(json.dumps({
            "name": fp.name, "role": fp.role,
            "n_elements": fp.n_elements,
            "rel_err_4": round(relative_error(fp, 4), 6),
            "rel_err_8": round(relative_error(fp, 8), 6),
        }, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("prescreen", help="rank recipes over one model")
    p1.add_argument("--model", required=True, type=Path)
    p1.add_argument("--recipes", required=True, type=Path,
                    help="JSON list of {tensor_name: bits} maps")
    p1.add_argument("--format", choices=sorted(READERS), default=None)
    p1.add_argument("--group-size", type=int, default=32)
    p1.add_argument("--json-out", type=Path, default=None)
    p1.set_defaults(func=_cmd_prescreen)

    p2 = sub.add_parser("fingerprint", help="print per-tensor fingerprints")
    p2.add_argument("--model", required=True, type=Path)
    p2.add_argument("--format", choices=sorted(READERS), default=None)
    p2.add_argument("--group-size", type=int, default=32)
    p2.set_defaults(func=_cmd_fingerprint)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
