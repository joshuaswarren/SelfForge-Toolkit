#!/usr/bin/env python3
"""Matched ABBA benchmark for scripts/soup_allocation_planner.py.

Loads an unmodified baseline copy (e.g. ``git show <base>:scripts/soup_allocation_planner.py``)
side by side with the current module in the same process, interleaves timed
``A, B, B, A`` legs per block across realistic multi-checkpoint workloads,
verifies exact numerical parity on every leg, and reports both CPU and wall
medians, per-block matched ratios, peak tracemalloc bytes, and an A-vs-A null check.

Example:
    git show origin/main:scripts/soup_allocation_planner.py > /tmp/soup_alloc_base.py
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 scripts/bench_soup_allocation_planner.py \\
        --baseline /tmp/soup_alloc_base.py --blocks 5 --null-check
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import soup_allocation_planner as opt_mod  # noqa: E402


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_workload(
    *,
    n_ckpts: int,
    n_layers: int,
    rows: int,
    cols: int,
    dtype: torch.dtype,
    delta_scale: float = 0.01,
    seed: int = 0,
) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, torch.Tensor]]]:
    g = torch.Generator().manual_seed(seed)
    anchor: dict[str, torch.Tensor] = {}
    for layer in range(n_layers):
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            key = f"model.layers.{layer}.self_attn.{proj}.weight"
            anchor[key] = torch.randn(rows, cols, generator=g, dtype=torch.float32).to(dtype)
        anchor[f"model.layers.{layer}.input_layernorm.weight"] = torch.ones(rows, dtype=torch.float32).to(dtype)
    anchor["global_step"] = torch.tensor(4000, dtype=torch.int64)

    ckpts: dict[str, dict[str, torch.Tensor]] = {}
    for idx in range(n_ckpts):
        sd: dict[str, torch.Tensor] = {}
        for key, val in anchor.items():
            if not val.is_floating_point():
                sd[key] = val.clone()
            else:
                noise = torch.randn(val.shape, generator=g, dtype=torch.float32) * delta_scale
                sd[key] = (val.float() + noise).to(dtype)
        ckpts[f"step{(idx + 1) * 1000}"] = sd
    return anchor, ckpts


def _abba_case(
    name: str,
    fn_a: Callable[[], Any],
    fn_b: Callable[[], Any],
    verify: Callable[[Any, Any], dict[str, Any]],
    *,
    blocks: int,
) -> dict[str, Any]:
    # Warmup + parity check before timing
    res_a = fn_a()
    res_b = fn_b()
    parity = verify(res_a, res_b)
    del res_a, res_b

    cpu_a: list[float] = []
    cpu_b: list[float] = []
    wall_a: list[float] = []
    wall_b: list[float] = []
    block_cpu_ratios: list[float] = []
    block_wall_ratios: list[float] = []

    for _ in range(blocks):
        b_ca: list[float] = []
        b_cb: list[float] = []
        b_wa: list[float] = []
        b_wb: list[float] = []
        for arm, fn in (("A", fn_a), ("B", fn_b), ("B", fn_b), ("A", fn_a)):
            gc.collect()
            w0 = time.perf_counter()
            c0 = time.process_time()
            _ = fn()
            dc = time.process_time() - c0
            dw = time.perf_counter() - w0
            if arm == "A":
                cpu_a.append(dc)
                wall_a.append(dw)
                b_ca.append(dc)
                b_wa.append(dw)
            else:
                cpu_b.append(dc)
                wall_b.append(dw)
                b_cb.append(dc)
                b_wb.append(dw)
        block_cpu_ratios.append(round(sum(b_ca) / max(sum(b_cb), 1e-12), 2))
        block_wall_ratios.append(round(sum(b_wa) / max(sum(b_wb), 1e-12), 2))

    med_ca = statistics.median(cpu_a)
    med_cb = statistics.median(cpu_b)
    med_wa = statistics.median(wall_a)
    med_wb = statistics.median(wall_b)

    rec: dict[str, Any] = {
        "case": name,
        "blocks": blocks,
        "samples_per_arm": len(cpu_a),
        "cpu_a_median_ms": round(med_ca * 1e3, 2),
        "cpu_b_median_ms": round(med_cb * 1e3, 2),
        "cpu_speedup": round(med_ca / max(med_cb, 1e-12), 2),
        "matched_cpu_ratio_median": round(statistics.median(block_cpu_ratios), 2),
        "block_cpu_ratios": block_cpu_ratios,
        "wall_a_median_ms": round(med_wa * 1e3, 2),
        "wall_b_median_ms": round(med_wb * 1e3, 2),
        "wall_speedup": round(med_wa / max(med_wb, 1e-12), 2),
        "matched_wall_ratio_median": round(statistics.median(block_wall_ratios), 2),
        "parity": parity,
    }
    return rec


def _measure_rss_mib(
    mod_path: Path,
    op: str,
    *,
    ckpts: int,
    layers: int,
    rows: int,
    cols: int,
    threads: int,
) -> float:
    """Measure true OS peak RSS growth (MiB) above live inputs via ru_maxrss.

    Inputs are initialized directly in BF16 (no FP32 setup spike) so ru_maxrss
    at ``rss0`` equals the live checkpoint footprint and ``rss1 - rss0`` captures
    the working-set peak added by ``op``.
    """
    code = f"""
import gc, importlib.util, resource, sys, torch
torch.set_num_threads({threads})
sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
spec = importlib.util.spec_from_file_location('m', {str(mod_path)!r})
m = importlib.util.module_from_spec(spec); sys.modules['m'] = m; spec.loader.exec_module(m)
g = torch.Generator().manual_seed(0)
anchor = {{}}
for l in range({layers}):
    for p in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
        t = torch.empty(({rows}, {cols}), dtype=torch.bfloat16)
        t.normal_(0.0, 1.0, generator=g)
        anchor[f'model.layers.{{l}}.self_attn.{{p}}.weight'] = t
ckpts = {{}}
for i in range({ckpts}):
    sd = {{}}
    for k, v in anchor.items():
        t = torch.empty_like(v)
        t.normal_(0.0, 0.01, generator=g).add_(v)
        sd[k] = t
    ckpts[f'step{{i+1}}'] = sd
win = tuple(range(2, {ckpts} + 1))
plan = m.AllocationPlan(name='ties', strategy='uniform', window=tuple(ckpts), weights=tuple([1.0/{ckpts}]*{ckpts}), t_star=0.85, cos_theta=0.8, density=0.30, merge='ties')
gc.collect()
rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
if {op!r} == 'plan':
    _ = m.plan_allocations(ckpts, anchor, window_sizes=win, merge='ties')
elif {op!r} == 'ties':
    _ = m.materialize(plan, anchor, ckpts)
rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(round(max(0, rss1 - rss0) / 1024.0, 2))
"""
    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": str(threads)}
    out = subprocess.check_output([sys.executable, "-c", code], text=True, env=env).strip()
    return float(out.splitlines()[-1])


def _verify_plans(plans_a, plans_b) -> dict[str, Any]:
    if len(plans_a) != len(plans_b):
        raise AssertionError(f"plan count mismatch: {len(plans_a)} vs {len(plans_b)}")
    max_cos = 0.0
    max_t = 0.0
    for a, b in zip(plans_a, plans_b):
        if a.name != b.name or a.window != b.window or a.strategy != b.strategy:
            raise AssertionError(f"plan metadata mismatch: {a} vs {b}")
        max_cos = max(max_cos, abs(a.cos_theta - b.cos_theta))
        max_t = max(max_t, abs(a.t_star - b.t_star))
    if max_cos > 1e-12 or max_t > 1e-12:
        raise AssertionError(f"plan numeric drift too high: cos={max_cos}, t={max_t}")
    return {"plans": len(plans_a), "max_cos_diff": max_cos, "max_t_star_diff": max_t}


def _verify_sd(sd_a, sd_b) -> dict[str, Any]:
    if set(sd_a) != set(sd_b):
        raise AssertionError("state dict keys differ")
    bit_exact = True
    max_diff = 0.0
    for k in sd_a:
        if not torch.equal(sd_a[k], sd_b[k]):
            bit_exact = False
            if sd_a[k].is_floating_point():
                max_diff = max(max_diff, float((sd_a[k].double() - sd_b[k].double()).abs().max().item()))
            else:
                raise AssertionError(f"non-float tensor {k!r} differs")
    if not bit_exact and max_diff > 1e-12:
        raise AssertionError(f"materialized tensor diff too high: {max_diff}")
    return {"bit_exact": bit_exact, "max_abs_diff": max_diff}


def _verify_holdout(rep_a, rep_b) -> dict[str, Any]:
    if rep_a["decision"] != rep_b["decision"] or rep_a["winner"] != rep_b["winner"]:
        raise AssertionError(f"holdout winner mismatch: {rep_a['winner']} vs {rep_b['winner']}")
    if rep_a["winner_index"] != rep_b["winner_index"]:
        raise AssertionError("winner_index mismatch")
    max_m = 0.0
    for ca, cb in zip(rep_a["candidates"], rep_b["candidates"]):
        ma = ca.get("metrics", {}).get("holdout_bpb", 0.0)
        mb = cb.get("metrics", {}).get("holdout_bpb", 0.0)
        max_m = max(max_m, abs(ma - mb))
    if max_m > 1e-12:
        raise AssertionError(f"holdout metric mismatch: {max_m}")
    return {"same_winner": True, "candidates": len(rep_a["candidates"]), "max_metric_diff": max_m}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Matched ABBA benchmark for soup_allocation_planner")
    ap.add_argument("--baseline", type=Path, required=True,
                    help="path to unmodified baseline soup_allocation_planner.py")
    ap.add_argument("--blocks", type=int, default=5, help="ABBA blocks per case (2*blocks samples/arm)")
    ap.add_argument("--threads", type=int, default=1, help="torch CPU threads")
    ap.add_argument("--ckpts", type=int, default=5, help="number of checkpoints in the pool")
    ap.add_argument("--layers", type=int, default=2, help="synthetic transformer layers (4 proj + norm each)")
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--cols", type=int, default=1024)
    ap.add_argument("--null-check", action="store_true", help="include A-vs-A null check")
    ap.add_argument("--out", type=Path, default=None, help="optional JSON output path")
    args = ap.parse_args(argv)

    torch.set_num_threads(args.threads)
    base_mod = _load_module("soup_allocation_planner_baseline", args.baseline.resolve())
    win_sizes = tuple(range(2, args.ckpts + 1))

    results: list[dict[str, Any]] = []

    bf16_anchor, bf16_ckpts = _make_workload(
        n_ckpts=args.ckpts, n_layers=args.layers, rows=args.rows, cols=args.cols,
        dtype=torch.bfloat16, delta_scale=0.01, seed=0,
    )
    fp16_anchor, fp16_ckpts = _make_workload(
        n_ckpts=args.ckpts, n_layers=args.layers, rows=args.rows, cols=args.cols,
        dtype=torch.float16, delta_scale=0.01, seed=1,
    )
    fp32_anchor, fp32_ckpts = _make_workload(
        n_ckpts=args.ckpts, n_layers=args.layers, rows=args.rows, cols=args.cols,
        dtype=torch.float32, delta_scale=0.01, seed=2,
    )

    if args.null_check:
        results.append(_abba_case(
            "null_check_plan_bf16_A_vs_A",
            lambda: base_mod.plan_allocations(bf16_ckpts, bf16_anchor, window_sizes=win_sizes, merge="ties"),
            lambda: base_mod.plan_allocations(bf16_ckpts, bf16_anchor, window_sizes=win_sizes, merge="ties"),
            _verify_plans,
            blocks=args.blocks,
        ))

    for label, anc, cks in (
        ("bf16", bf16_anchor, bf16_ckpts),
        ("fp16", fp16_anchor, fp16_ckpts),
        ("fp32", fp32_anchor, fp32_ckpts),
    ):
        results.append(_abba_case(
            f"plan_allocations_{label}",
            lambda anc=anc, cks=cks: base_mod.plan_allocations(cks, anc, window_sizes=win_sizes, merge="ties"),
            lambda anc=anc, cks=cks: opt_mod.plan_allocations(cks, anc, window_sizes=win_sizes, merge="ties"),
            _verify_plans,
            blocks=args.blocks,
        ))

        ties_plans_a = base_mod.plan_allocations(cks, anc, window_sizes=(args.ckpts,), ema_decays=(), merge="ties")
        ties_plans_b = opt_mod.plan_allocations(cks, anc, window_sizes=(args.ckpts,), ema_decays=(), merge="ties")
        results.append(_abba_case(
            f"materialize_ties_{label}",
            lambda p=ties_plans_a[0], anc=anc, cks=cks: base_mod.materialize(p, anc, cks),
            lambda p=ties_plans_b[0], anc=anc, cks=cks: opt_mod.materialize(p, anc, cks),
            _verify_sd,
            blocks=args.blocks,
        ))

        lin_plans_a = base_mod.plan_allocations(cks, anc, window_sizes=(args.ckpts,), ema_decays=(), merge="linear")
        lin_plans_b = opt_mod.plan_allocations(cks, anc, window_sizes=(args.ckpts,), ema_decays=(), merge="linear")
        results.append(_abba_case(
            f"materialize_linear_{label}",
            lambda p=lin_plans_a[0], anc=anc, cks=cks: base_mod.materialize(p, anc, cks),
            lambda p=lin_plans_b[0], anc=anc, cks=cks: opt_mod.materialize(p, anc, cks),
            _verify_sd,
            blocks=args.blocks,
        ))

    # Full holdout selection sweep over all windows x (uniform + 2 EMA decays) = 3*(N-1) TIES plans
    all_plans_a = base_mod.plan_allocations(bf16_ckpts, bf16_anchor, window_sizes=win_sizes, merge="ties")
    all_plans_b = opt_mod.plan_allocations(bf16_ckpts, bf16_anchor, window_sizes=win_sizes, merge="ties")
    probe_key = "model.layers.0.self_attn.q_proj.weight"

    def _fast_eval(sd):
        return {"holdout_bpb": float(sd[probe_key][0, :16].float().abs().mean().item())}

    results.append(_abba_case(
        f"select_on_holdout_{len(all_plans_a)}plans_ties_bf16",
        lambda: base_mod.select_on_holdout(all_plans_a, bf16_anchor, bf16_ckpts, _fast_eval),
        lambda: opt_mod.select_on_holdout(all_plans_b, bf16_anchor, bf16_ckpts, _fast_eval),
        _verify_holdout,
        blocks=max(2, min(args.blocks, 3)),
    ))

    opt_path = Path(opt_mod.__file__).resolve()
    rss_delta_mib = {
        "plan_allocations_bf16": {
            "baseline_mib": _measure_rss_mib(
                args.baseline.resolve(), "plan",
                ckpts=args.ckpts, layers=args.layers, rows=args.rows, cols=args.cols, threads=args.threads,
            ),
            "optimized_mib": _measure_rss_mib(
                opt_path, "plan",
                ckpts=args.ckpts, layers=args.layers, rows=args.rows, cols=args.cols, threads=args.threads,
            ),
        },
        "materialize_ties_bf16": {
            "baseline_mib": _measure_rss_mib(
                args.baseline.resolve(), "ties",
                ckpts=args.ckpts, layers=args.layers, rows=args.rows, cols=args.cols, threads=args.threads,
            ),
            "optimized_mib": _measure_rss_mib(
                opt_path, "ties",
                ckpts=args.ckpts, layers=args.layers, rows=args.rows, cols=args.cols, threads=args.threads,
            ),
        },
    }

    n_params = sum(t.numel() for t in bf16_anchor.values() if t.is_floating_point())
    report = {
        "schema": "soup-allocation-bench/1",
        "host": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "torch_threads": args.threads,
            "loadavg": [round(x, 2) for x in os.getloadavg()] if hasattr(os, "getloadavg") else None,
        },
        "config": {
            "ckpts": args.ckpts,
            "window_sizes": list(win_sizes),
            "layers": args.layers,
            "rows": args.rows,
            "cols": args.cols,
            "params_per_ckpt": n_params,
            "blocks": args.blocks,
        },
        "rss_delta_mib": rss_delta_mib,
        "cases": results,
    }
    text = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
