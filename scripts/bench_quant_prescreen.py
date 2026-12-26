#!/usr/bin/env python3
"""Matched before/after benchmark for the quant-recipe pre-screen.

Builds one synthetic GGUF model, then ranks the same deterministic recipe
set two ways:

  naive — sweep_naive(): re-read + re-quantize every tensor per recipe
  fast  — fingerprint_model() once, then sweep_fast() over the cache

Correctness gate: the ranked lists must be **identical** (same penalties,
same order, same winner) — the fingerprints are only valid if they
reproduce the naive path's numbers exactly. Timing evidence is printed;
equality is what this script enforces.

Usage:
    python3 scripts/bench_quant_prescreen.py --tensors 64 --recipes 24
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quant_prescreen as qp  # noqa: E402

_ROLES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "down_proj",
          "token_embd", "lm_head")


def build_gguf(path: Path, n_tensors: int, dim: int, seed: int) -> list[str]:
    """Write a synthetic transformer-shaped GGUF (deterministic)."""
    import gguf

    rng = np.random.default_rng(seed)
    writer = gguf.GGUFWriter(str(path), "synthetic-prescreen")
    names = []
    for i in range(n_tensors):
        role = _ROLES[i % len(_ROLES)]
        layer = i // len(_ROLES)
        name = f"blk.{layer}.{role}.weight"
        if role == "token_embd":
            w = rng.normal(0.0, 0.02, (dim, dim)).astype(np.float32)
        elif role == "norm":
            w = rng.normal(1.0, 0.05, (64,)).astype(np.float32)
        else:
            w = rng.normal(0.0, 0.03, (dim, dim)).astype(np.float32)
        writer.add_tensor(name, w)
        names.append(name)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return names


def _digest(ranked: list[dict]) -> list:
    return [(r["recipe_index"], round(r["penalty"], 12)) for r in ranked]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tensors", type=int, default=64)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--recipes", type=int, default=24)
    ap.add_argument("--seed", type=int, default=17309)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="quant-prescreen-bench-") as td:
        base = Path(td)
        model = base / "synthetic.gguf"
        build_gguf(model, args.tensors, args.dim, args.seed)
        size_mib = model.stat().st_size / (1024 * 1024)

        fps = qp.fingerprint_model(model, "gguf")
        recipes = qp.auto_recipes(fps, args.recipes, args.seed)
        (base / "recipes.json").write_text(json.dumps(recipes))
        print(f"model: {args.tensors} tensors @{args.dim}x{args.dim} "
              f"({size_mib:.1f} MiB), {args.recipes} recipes")

        t0 = time.perf_counter()
        naive = qp.sweep_naive(model, "gguf", recipes)
        t_naive = time.perf_counter() - t0
        print(f"  naive (re-read per recipe):  {t_naive:.2f}s")

        t0 = time.perf_counter()
        fps2 = qp.fingerprint_model(model, "gguf")  # the one paid pass
        fast = qp.sweep_fast(fps2, recipes)
        t_fast = time.perf_counter() - t0
        print(f"  fast  (fingerprint + eval):  {t_fast:.2f}s")

        if _digest(naive) != _digest(fast):
            raise SystemExit(
                "RANKING MISMATCH between naive and fast paths")
        winner = naive[0]["recipe_index"]
        speedup = t_naive / t_fast if t_fast > 0 else float("inf")
        summary = {
            "tensors": args.tensors,
            "dim": args.dim,
            "recipes": args.recipes,
            "model_mib": round(size_mib, 2),
            "naive_s": round(t_naive, 3),
            "fast_s": round(t_fast, 3),
            "speedup": round(speedup, 2),
            "winner_recipe_index": winner,
            "ranking_identical": True,
        }
        print(f"winner: recipe {winner}   speedup: {speedup:.2f}x  "
              "(ranking identical)")
        if args.json_out:
            args.json_out.write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
