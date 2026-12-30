#!/usr/bin/env python3
"""Matched ABBA microbenchmark: fused in-place & streaming checkpoint souping.

Compares the pre-PR un-fused reference implementations (which allocate multiple
FP64 copies per tensor, full-model intermediate ``dared_sds``/``masked_sds``,
and load all shards into RAM at once) against the fused in-place kernels in
``scripts/adapter_soup_lab.py`` and shard-by-shard streaming in
``scripts/streaming_checkpoint_soup.py``.

Reports matched ABBA median wall-time speedup, peak ``tracemalloc`` memory
reduction, and verifies bit-exact parity on every arm against FP64
intended-semantics references.

Two deliberate deviations from the literal pre-PR code path, both kept
because the pre-PR behaviour was a numerics artifact, not the intended
result:
* ``merge_dare_ties`` / ``merge_breadcrumbs_ties`` keep the FP64 delta
  through the merge; pre-PR cast the masked tensor back to checkpoint
  dtype before re-taking the delta (a lossy round-trip). The reference
  ``ref_merge_dare_ties_fp64`` encodes the intended semantics, so these
  arms are bit-exact vs the reference -- not vs literal pre-PR output.
* ``_merge_slerp_tensor`` computes the cosine as ``dot(v0,v1)/(n0*n1)``
  on the raw vectors and folds the interpolated norm into the
  coefficients, rather than forming unit vectors first -- same math,
  last-ULP differences possible vs the pre-PR form.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import sys
import tempfile
import time
import tracemalloc
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapter_soup_lab as lab  # noqa: E402
import streaming_checkpoint_soup as stream_soup  # noqa: E402


# ---------------------------------------------------------------------------
# Pre-PR un-fused reference baselines (exact pre-optimization algorithms)
# ---------------------------------------------------------------------------

def _ref_trim_tensor(delta: torch.Tensor, density: float) -> torch.Tensor:
    if density >= 1.0 or delta.numel() == 0:
        return delta.clone()
    flat_abs = delta.abs().reshape(-1)
    k = max(1, int(math.ceil(flat_abs.numel() * density)))
    if k >= flat_abs.numel():
        return delta.clone()
    thresh = torch.kthvalue(flat_abs, flat_abs.numel() - k + 1).values
    return torch.where(delta.abs() >= thresh, delta, torch.zeros_like(delta))


def ref_merge_ties(
    state_dicts: Sequence[Mapping[str, torch.Tensor]],
    weights: Sequence[float],
    *,
    density: float = 0.35,
    base_sd: Mapping[str, torch.Tensor] | None = None,
    anchor_idx: int = 0,
    scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    ws = lab._normalize_weights(weights, len(state_dicts))
    keys = list(state_dicts[0].keys())
    out: dict[str, torch.Tensor] = {}
    for k in keys:
        t_anchor = state_dicts[anchor_idx][k]
        if not t_anchor.is_floating_point():
            out[k] = t_anchor.clone()
            continue
        base = base_sd[k].to(torch.float64) if base_sd is not None else torch.zeros_like(t_anchor, dtype=torch.float64)
        trimmed = [_ref_trim_tensor(sd[k].to(torch.float64) - base, density) for sd in state_dicts]
        mass = torch.zeros_like(base)
        for tr, w in zip(trimmed, ws):
            mass = mass + tr * w
        anchor_sign = torch.sign(trimmed[anchor_idx])
        elected_sign = torch.where(mass != 0, torch.sign(mass), anchor_sign)
        num = torch.zeros_like(base)
        den = torch.zeros_like(base)
        for tr, w in zip(trimmed, ws):
            nz = tr != 0
            same_sign = nz & (torch.sign(tr) == elected_sign) & (elected_sign != 0)
            num = num + torch.where(same_sign, tr * w, torch.zeros_like(base))
            den = den + torch.where(same_sign, torch.full_like(base, w), torch.zeros_like(base))
        active = den > 0
        merged_delta = num / den.masked_fill(~active, 1.0)
        out[k] = (base + scale * merged_delta).to(dtype=t_anchor.dtype)
    return out


def ref_merge_dare_ties_fp64(
    state_dicts: Sequence[Mapping[str, torch.Tensor]],
    weights: Sequence[float],
    *,
    drop_rate: float = 0.50,
    density: float = 0.40,
    base_sd: Mapping[str, torch.Tensor] | None = None,
    anchor_idx: int = 0,
    preserve_anchor: bool = True,
    seed: int = 42,
    scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Un-fused reference that materializes full intermediate ``dared_sds``."""
    keys = list(state_dicts[0].keys())
    keep_prob = 1.0 - float(drop_rate)
    inv_keep = 1.0 / keep_prob
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    dared_deltas: list[dict[str, torch.Tensor]] = [{} for _ in state_dicts]
    for k in keys:
        for i, sd in enumerate(state_dicts):
            t = sd[k]
            if not t.is_floating_point():
                dared_deltas[i][k] = t.clone()
                continue
            base = base_sd[k].to(torch.float64) if base_sd is not None else torch.zeros_like(t, dtype=torch.float64)
            delta = t.to(torch.float64) - base
            if (preserve_anchor and i == anchor_idx) or drop_rate == 0.0:
                dared_deltas[i][k] = delta
            else:
                mask = (torch.rand(delta.shape, generator=gen) < keep_prob).to(torch.float64)
                dared_deltas[i][k] = delta * mask * inv_keep
    merged_deltas = ref_merge_ties(
        dared_deltas, weights, density=density, base_sd=None, anchor_idx=anchor_idx, scale=scale,
    )
    out: dict[str, torch.Tensor] = {}
    for k, v in merged_deltas.items():
        t_anchor = state_dicts[anchor_idx][k]
        if not t_anchor.is_floating_point():
            out[k] = t_anchor.clone()
        elif base_sd is not None:
            out[k] = (base_sd[k].to(torch.float64) + v).to(dtype=t_anchor.dtype)
        else:
            out[k] = v.to(dtype=t_anchor.dtype)
    return out


def ref_merge_breadcrumbs(
    sft_sd: Mapping[str, torch.Tensor],
    rl_sd: Mapping[str, torch.Tensor],
    *,
    alpha: float = 0.20,
    beta: float = 0.20,
    gamma: float = 0.02,
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, a in sft_sd.items():
        b = rl_sd[k]
        if not a.is_floating_point():
            out[k] = a.clone()
            continue
        delta = b.to(torch.float64) - a.to(torch.float64)
        abs_d = delta.abs().reshape(-1)
        if abs_d.numel() > 2:
            lo = float(torch.quantile(abs_d, beta).item()) if beta > 0.0 else -1.0
            hi = float(torch.quantile(abs_d, 1.0 - gamma).item()) if gamma > 0.0 else float("inf")
            mask = (delta.abs() >= lo) & (delta.abs() <= hi)
        else:
            mask = torch.ones_like(delta, dtype=torch.bool)
        kept = torch.where(mask, delta, torch.zeros_like(delta))
        out[k] = (a.to(torch.float64) + float(alpha) * kept).to(dtype=a.dtype)
    return out


# ---------------------------------------------------------------------------
# ABBA timing & memory harness
# ---------------------------------------------------------------------------

def _abba_time(fn_a: Callable[[], Any], fn_b: Callable[[], Any], rounds: int) -> dict[str, float]:
    times_a: list[float] = []
    times_b: list[float] = []
    for _ in range(rounds):
        for label, fn in (("A", fn_a), ("B", fn_b), ("B", fn_b), ("A", fn_a)):
            gc.collect()
            t0 = time.perf_counter()
            fn()
            dt = time.perf_counter() - t0
            if label == "A":
                times_a.append(dt)
            else:
                times_b.append(dt)
    med_a = statistics.median(times_a)
    med_b = statistics.median(times_b)
    return {
        "baseline_median_ms": round(med_a * 1e3, 3),
        "optimized_median_ms": round(med_b * 1e3, 3),
        "wall_speedup_x": round(med_a / max(med_b, 1e-12), 3),
    }


def _peak_traced_bytes(fn: Callable[[], Any]) -> int:
    gc.collect()
    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        fn()
        return max(0, tracemalloc.get_traced_memory()[1] - base)
    finally:
        tracemalloc.stop()


def _make_synthetic_checkpoints(
    n_ckpts: int,
    n_shards: int,
    tensors_per_shard: int,
    dim: int,
    dtype: torch.dtype,
    root: Path,
) -> tuple[list[Path], list[dict[str, torch.Tensor]]]:
    ckpt_dirs: list[Path] = []
    state_dicts: list[dict[str, torch.Tensor]] = []
    for c in range(n_ckpts):
        g = torch.Generator().manual_seed(100 + c)
        cdir = root / f"ckpt_{c}"
        cdir.mkdir(parents=True, exist_ok=True)
        full_sd: dict[str, torch.Tensor] = {}
        weight_map: dict[str, str] = {}
        for s in range(n_shards):
            shard_name = f"model-{s + 1:05d}-of-{n_shards:05d}.safetensors"
            shard_sd: dict[str, torch.Tensor] = {}
            for t in range(tensors_per_shard):
                key = f"model.layers.{s * tensors_per_shard + t}.self_attn.v_proj.weight"
                tensor = (torch.randn(dim, dim, generator=g) * 0.05).to(dtype=dtype)
                shard_sd[key] = tensor
                full_sd[key] = tensor
                weight_map[key] = shard_name
            save_file(shard_sd, str(cdir / shard_name))
        (cdir / stream_soup.INDEX_FILENAME).write_text(
            json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2), encoding="utf-8",
        )
        ckpt_dirs.append(cdir)
        state_dicts.append(full_sd)
    return ckpt_dirs, state_dicts


def _full_load_and_save_ties(ckpt_dirs: Sequence[Path], weights: Sequence[float], out_dir: Path) -> None:
    sds: list[dict[str, torch.Tensor]] = []
    for cdir in ckpt_dirs:
        idx = json.loads((cdir / stream_soup.INDEX_FILENAME).read_text(encoding="utf-8"))
        sd: dict[str, torch.Tensor] = {}
        for shard_name in sorted(set(idx["weight_map"].values())):
            sd.update(load_file(str(cdir / shard_name)))
        sds.append(sd)
    merged = ref_merge_ties(sds, weights, density=0.35, base_sd=sds[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(merged, str(out_dir / "model.safetensors"))


def run_benchmark(
    *,
    n_ckpts: int = 3,
    n_shards: int = 4,
    tensors_per_shard: int = 2,
    dim: int = 256,
    rounds: int = 2,
) -> dict[str, Any]:
    weights = [0.6, 0.2, 0.2] if n_ckpts == 3 else [1.0 / n_ckpts] * n_ckpts
    with tempfile.TemporaryDirectory(prefix="bench-soup-") as tmp:
        root = Path(tmp)
        ckpt_dirs, sds = _make_synthetic_checkpoints(
            n_ckpts=n_ckpts, n_shards=n_shards, tensors_per_shard=tensors_per_shard,
            dim=dim, dtype=torch.bfloat16, root=root,
        )

        # 1. In-memory TIES kernel ABBA
        ref_ties_out = ref_merge_ties(sds, weights, density=0.35, base_sd=sds[0])
        opt_ties_out, _ = lab.merge_ties(sds, weights, density=0.35, base_sd=sds[0])
        ties_bit_exact = all(torch.equal(ref_ties_out[k], opt_ties_out[k]) for k in ref_ties_out)
        ties_abba = _abba_time(
            lambda: ref_merge_ties(sds, weights, density=0.35, base_sd=sds[0]),
            lambda: lab.merge_ties(sds, weights, density=0.35, base_sd=sds[0]),
            rounds=rounds,
        )

        # 2. In-memory Breadcrumbs (O(N) kthvalue quantile vs O(N log N) torch.quantile)
        ref_bc_out = ref_merge_breadcrumbs(sds[0], sds[1], alpha=0.20, beta=0.20, gamma=0.02)
        opt_bc_out, _ = lab.merge_breadcrumbs(sds[0], sds[1], alpha=0.20, beta=0.20, gamma=0.02)
        bc_bit_exact = all(torch.equal(ref_bc_out[k], opt_bc_out[k]) for k in ref_bc_out)
        bc_abba = _abba_time(
            lambda: ref_merge_breadcrumbs(sds[0], sds[1], alpha=0.20, beta=0.20, gamma=0.02),
            lambda: lab.merge_breadcrumbs(sds[0], sds[1], alpha=0.20, beta=0.20, gamma=0.02),
            rounds=rounds,
        )

        # 3. In-memory DARE-TIES (fused per-tensor vs full-model dared_sds)
        ref_dare_out = ref_merge_dare_ties_fp64(sds, weights, drop_rate=0.50, density=0.40, base_sd=sds[0], seed=42)
        opt_dare_out, _ = lab.merge_dare_ties(sds, weights, drop_rate=0.50, density=0.40, base_sd=sds[0], seed=42)
        dare_bit_exact = all(torch.equal(ref_dare_out[k], opt_dare_out[k]) for k in ref_dare_out)
        dare_abba = _abba_time(
            lambda: ref_merge_dare_ties_fp64(sds, weights, drop_rate=0.50, density=0.40, base_sd=sds[0], seed=42),
            lambda: lab.merge_dare_ties(sds, weights, drop_rate=0.50, density=0.40, base_sd=sds[0], seed=42),
            rounds=rounds,
        )

        # 4. End-to-end sharded disk soup (full-load vs shard-by-shard streaming)
        counter = {"n": 0}

        def run_full_disk() -> None:
            counter["n"] += 1
            _full_load_and_save_ties(ckpt_dirs, weights, root / f"full_out_{counter['n']}")

        def run_stream_disk() -> None:
            counter["n"] += 1
            stream_soup.stream_soup_checkpoints(
                ckpt_dirs, root / f"stream_out_{counter['n']}",
                method="ties", weights=weights, base_path=ckpt_dirs[0], density=0.35,
            )

        stream_dir = root / "parity_stream"
        stream_soup.stream_soup_checkpoints(
            ckpt_dirs, stream_dir,
            method="ties", weights=weights, base_path=ckpt_dirs[0], density=0.35,
        )
        stream_loaded: dict[str, torch.Tensor] = {}
        idx_out = json.loads((stream_dir / stream_soup.INDEX_FILENAME).read_text(encoding="utf-8"))
        for shard_name in sorted(set(idx_out["weight_map"].values())):
            stream_loaded.update(load_file(str(stream_dir / shard_name)))
        stream_bit_exact = all(torch.equal(ref_ties_out[k], stream_loaded[k]) for k in ref_ties_out)

        disk_abba = _abba_time(run_full_disk, run_stream_disk, rounds=rounds)
        peak_full = _peak_traced_bytes(run_full_disk)
        peak_stream = _peak_traced_bytes(run_stream_disk)

    return {
        "schema": "streaming-soup-bench/1",
        "config": {
            "n_ckpts": n_ckpts,
            "n_shards": n_shards,
            "tensors_per_shard": tensors_per_shard,
            "dim": dim,
            "rounds": rounds,
        },
        "ties_in_memory": {**ties_abba, "bit_exact": ties_bit_exact},
        "breadcrumbs_in_memory": {**bc_abba, "bit_exact": bc_bit_exact},
        "dare_ties_in_memory": {**dare_abba, "bit_exact": dare_bit_exact},
        "sharded_disk_ties": {
            **disk_abba,
            "bit_exact": stream_bit_exact,
            "full_peak_traced_bytes": peak_full,
            "stream_peak_traced_bytes": peak_stream,
        },
        "all_bit_exact": bool(ties_bit_exact and bc_bit_exact and dare_bit_exact and stream_bit_exact),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Matched ABBA benchmark for streaming checkpoint souping")
    ap.add_argument("--ckpts", type=int, default=3)
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--tensors-per-shard", type=int, default=2)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args(argv)
    report = run_benchmark(
        n_ckpts=args.ckpts,
        n_shards=args.shards,
        tensors_per_shard=args.tensors_per_shard,
        dim=args.dim,
        rounds=args.rounds,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["all_bit_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
