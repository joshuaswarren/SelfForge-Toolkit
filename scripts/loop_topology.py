"""The locked loop topology for HelixLoop / CrossDLM ablations.

Trajectory collapse across scales (arXiv:2611.35517v2) was validated for loop
transformers built as (k, k, k) layers, prelude : core : coda, with the core
run twice. Ablations hold that loop count and ratio fixed and vary only the
scale k (and width), so their loss curves stay comparable.
"""
from __future__ import annotations

import math

N_LOOPS = 2
RATIO = (1, 1, 1)  # prelude : core : coda


def layers(k: int = 1) -> dict:
    """Constructor kwargs for a looped hybrid at scale k."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    prelude, core, coda = (k * r for r in RATIO)
    return {"n_loops": N_LOOPS, "prelude_layers": prelude,
            "core_layers": core, "coda_layers": coda}


def signature(n_loops: int, prelude_layers: int, core_layers: int, coda_layers: int) -> dict:
    """Scale-free description, written into receipts and run logs."""
    g = math.gcd(prelude_layers, core_layers, coda_layers) or 1
    return {"n_loops": n_loops,
            "ratio": [prelude_layers // g, core_layers // g, coda_layers // g]}


def unrolled_layers(k: int = 1) -> int:
    """Layers executed per forward pass: what run compute counts."""
    t = layers(k)
    return t["prelude_layers"] + t["n_loops"] * t["core_layers"] + t["coda_layers"]


def ablation_pair(vocab_size: int, d_model: int, n_heads: int = 4, k: int = 1,
                  max_len: int = 512):
    """(plain looped, HelixLoop-gated) models that differ only in the gate."""
    from helixloop_ltb import HelixLoopedTransformerHybrid
    from lt2 import LoopedTransformerHybrid

    kw = dict(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads,
              max_len=max_len, **layers(k))
    return LoopedTransformerHybrid(**kw), HelixLoopedTransformerHybrid(**kw)
