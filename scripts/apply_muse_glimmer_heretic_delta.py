#!/usr/bin/env python3
"""Apply a verified Run 6 / 6b Heretic rank-1 or rank-2 directional abliteration delta to Muse-Glimmer-1.5-30B (#14229).

Applies exact closed-form orthogonalization to bias-free residual writers (`o_proj`, `down_proj`):
    Rank 1: W_new = W - a1 * outer(r1, r1 @ W)
    Rank 2: W1 = W - a1 * outer(r1, r1 @ W); W_new = W1 - a2 * outer(r2, r2 @ W1)
For Muse-Glimmer-1.5-30B, restore each edited matrix's RMS after the last direction.
All math runs in FP32 before casting back to original weight dtype.

Usage:
    python3 scripts/apply_muse_glimmer_heretic_delta.py \
        --model meta-models/Muse-Glimmer-1.5-30B \
        --delta muse_glimmer_heretic_delta_r6b.safetensors \
        --recipe muse_glimmer_heretic_recipe_r6b.json \
        --out out/Muse-Glimmer-1.5-30B-Heretic-Abliterated
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from muse_fro import MUSE_RMS, is_muse_30b, reproject_muse_


def apply_rank1_orthogonalization_(weight: torch.Tensor, unit_vec: torch.Tensor, alpha: float) -> float:
    return apply_rank_k_orthogonalization_(weight, [(unit_vec, alpha)])


@torch.no_grad()
def apply_rank_k_orthogonalization_(
    weight: torch.Tensor,
    steps: list[tuple[torch.Tensor, float]],
    *,
    reproject: bool = False,
) -> float:
    """Apply every direction in FP32 before the optional Muse scale correction and final cast."""
    if not any(alpha for _, alpha in steps):
        return 0.0
    w = weight.to(dtype=torch.float32, copy=True)
    for unit_vec, alpha in steps:
        if alpha == 0.0:
            continue
        r = unit_vec.to(device=weight.device, dtype=torch.float32)
        r = r / (r.norm() + 1e-12)
        w.addr_(r, torch.mv(w.t(), r), alpha=-alpha)
    if reproject:
        reproject_muse_(w)
    updated = w.to(weight.dtype)
    delta = (updated.float() - weight).abs().max().item()
    weight.copy_(updated)
    return delta


def find_layers(model):
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) == 52:
            return name, mod
    raise RuntimeError("Could not locate 52-layer ModuleList")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--delta", type=Path, required=True)
    ap.add_argument("--recipe", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    from safetensors.torch import load_file

    recipe = json.loads(args.recipe.read_text())
    tensors = load_file(str(args.delta))
    is_v2 = any(k.endswith(".unit_vec_1") for k in tensors)
    suffix = ".unit_vec_1" if is_v2 else ".unit_vec"
    active_layers = sorted({int(k.split(".")[1]) for k in tensors if k.startswith("layers.") and k.endswith(suffix)})
    rank = 2 if any(k.endswith(".unit_vec_2") for k in tensors) else 1
    if args.dry_run:
        print(json.dumps({
            "ok": True,
            "mode": recipe["winner"]["mode"],
            "rank": rank,
            "active_layers": active_layers,
            "n_tensors": len(tensors),
        }, indent=2))
        return 0

    from transformers import AutoModelForImageTextToText, AutoTokenizer

    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    _, layers = find_layers(model)
    reproject = is_muse_30b(model.config)

    mode = recipe["winner"]["mode"]
    if mode != "od":
        raise ValueError(f"Only weight-space mode='od' supports permanent weight merging (got {mode!r})")

    applied = []
    for li in active_layers:
        r1 = tensors[f"layers.{li}.unit_vec_1"] if is_v2 else tensors[f"layers.{li}.unit_vec"]
        ao1 = float(tensors[f"layers.{li}.alpha1_o_proj" if is_v2 else f"layers.{li}.alpha_o_proj"].item())
        ad1 = float(tensors[f"layers.{li}.alpha1_down_proj" if is_v2 else f"layers.{li}.alpha_down_proj"].item())
        r2 = tensors.get(f"layers.{li}.unit_vec_2")
        ao2 = float(tensors[f"layers.{li}.alpha2_o_proj"].item()) if f"layers.{li}.alpha2_o_proj" in tensors else 0.0
        ad2 = float(tensors[f"layers.{li}.alpha2_down_proj"].item()) if f"layers.{li}.alpha2_down_proj" in tensors else 0.0
        for tag, a1, a2 in (("o_proj", ao1, ao2), ("down_proj", ad1, ad2)):
            steps = []
            if a1 > 0.0:
                steps.append((r1, a1))
            if r2 is not None and a2 > 0.0:
                steps.append((r2, a2))
            if not steps:
                continue
            target = None
            for n, m in layers[li].named_modules():
                if n.endswith(tag):
                    target = m
                    break
            if target is None:
                raise RuntimeError(f"Layer {li} missing {tag}")
            if getattr(target, "bias", None) is not None:
                raise RuntimeError(f"Layer {li} {tag} has bias; exact rank-k equivalence violated")
            md = apply_rank_k_orthogonalization_(target.weight, steps, reproject=reproject)
            applied.append({"layer": li, "module": tag, "alphas": [s[1] for s in steps], "max_abs_delta": round(md, 6)})

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.out), safe_serialization=True)
    tok.save_pretrained(str(args.out))
    log = {"applied": applied, "recipe": recipe, "target_rms": MUSE_RMS if reproject else None}
    (args.out / "heretic_apply_log.json").write_text(json.dumps(log, indent=2) + "\n")
    print(f"Applied {len(applied)} rank-{rank} orthogonalized weight updates -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
