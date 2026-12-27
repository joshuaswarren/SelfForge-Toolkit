#!/usr/bin/env python3
"""Matched ABBA benchmark for QR-core LoRA subspace souping and dual SWUDI."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapter_soup_lab as soup_new


def load_baseline(path: Path):
    spec = importlib.util.spec_from_file_location("adapter_soup_lab_before", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load baseline module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def abba(before, after, rounds: int) -> dict:
    calls, samples = (before, after), ([], [])
    for call in calls:
        call()
    for _ in range(rounds):
        for idx in (0, 1, 1, 0):
            start = perf_counter_ns()
            calls[idx]()
            samples[idx].append((perf_counter_ns() - start) / 1e6)
    b_med, a_med = map(statistics.median, samples)
    return {
        "before_ms": b_med,
        "after_ms": a_med,
        "speedup": b_med / a_med,
        "before_samples_ms": samples[0],
        "after_samples_ms": samples[1],
    }


def _make_lora_pair(
    d_out: int,
    d_in: int,
    rank: int,
    n_modules: int,
    seed: int,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    g = torch.Generator().manual_seed(seed)
    projs = ("q_proj", "v_proj", "k_proj", "o_proj")
    sft: dict[str, torch.Tensor] = {}
    rl: dict[str, torch.Tensor] = {}
    hess_diag: dict[str, torch.Tensor] = {}
    for idx in range(n_modules):
        layer = 3 + 4 * (idx // len(projs))
        proj = projs[idx % len(projs)]
        prefix = f"base_model.model.model.layers.{layer}.self_attn.{proj}"
        sft[f"{prefix}.lora_A.weight"] = torch.randn(rank, d_in, generator=g, dtype=torch.float32) * 0.05
        sft[f"{prefix}.lora_B.weight"] = torch.randn(d_out, rank, generator=g, dtype=torch.float32) * 0.05
        rl[f"{prefix}.lora_A.weight"] = torch.randn(rank, d_in, generator=g, dtype=torch.float32) * 0.05
        rl[f"{prefix}.lora_B.weight"] = torch.randn(d_out, rank, generator=g, dtype=torch.float32) * 0.05
        hess_diag[prefix] = torch.rand(d_in, generator=g, dtype=torch.float64) + 0.1
    return sft, rl, hess_diag


def _check_lora_parity(
    base_mod,
    new_mod,
    out_b: dict[str, torch.Tensor],
    info_b: dict,
    out_n: dict[str, torch.Tensor],
    info_n: dict,
    lora_alpha: float,
    tol: float = 1e-6,
) -> dict:
    db, _ = base_mod.lora_to_effective_deltas(out_b, lora_alpha=lora_alpha)
    dn, _ = new_mod.lora_to_effective_deltas(out_n, lora_alpha=lora_alpha)
    assert set(db.keys()) == set(dn.keys())
    max_abs = max(float((db[k] - dn[k]).abs().max().item()) for k in db)
    max_norm = max(float(db[k].norm().item()) for k in db)
    rel = max_abs / max(max_norm, 1.0)
    assert rel < tol, f"LoRA effective-delta parity failed: max_abs={max_abs}, rel={rel}"
    assert info_b == info_n, f"info mismatch: {info_b} vs {info_n}"
    return {
        "effective_delta_max_abs_diff": max_abs,
        "effective_delta_rel_diff": rel,
        "info_exact_match": True,
    }


def _check_dense_parity(
    merged_b: torch.Tensor,
    info_b: dict,
    merged_n: torch.Tensor,
    info_n: dict,
    tol: float = 1e-11,
) -> dict:
    max_abs = float((merged_b - merged_n).abs().max().item())
    rel = max_abs / max(float(merged_b.norm().item()), 1.0)
    assert rel < tol, f"Dense SWUDI parity failed: max_abs={max_abs}, rel={rel}"
    assert info_b["kept_rank"] == info_n["kept_rank"]
    assert abs(info_b["eig_max"] - info_n["eig_max"]) < 1e-11
    assert abs(info_b["filter_sum"] - info_n["filter_sum"]) < 1e-11
    return {
        "max_abs_diff": max_abs,
        "rel_diff": rel,
        "kept_rank": int(info_n["kept_rank"]),
        "eig_max_abs_diff": abs(info_b["eig_max"] - info_n["eig_max"]),
        "filter_sum_abs_diff": abs(info_b["filter_sum"] - info_n["filter_sum"]),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True,
                    help="Base SHA scripts/adapter_soup_lab.py")
    ap.add_argument("--lora-dim", type=int, default=1024)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-modules", type=int, default=2)
    ap.add_argument("--wide-out", type=int, default=192)
    ap.add_argument("--wide-in", type=int, default=1536)
    ap.add_argument("--square-dim", type=int, default=512)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    soup_base = load_baseline(args.baseline)

    sft, rl, hess_diag = _make_lora_pair(
        args.lora_dim, args.lora_dim, args.lora_rank, args.lora_modules, seed=20261226
    )
    lora_alpha = 64.0

    lora_specs = [
        ("lora_swudi", "swudi", {"exp_time": 1300.0, "rank_ratio": 0.65}, None),
        ("lora_aswudi", "aswudi", {}, None),
        ("lora_linear", "linear", {"w_sft": 0.80}, None),
        ("lora_slerp", "slerp", {"t": 0.20}, None),
        ("lora_curvature_dwm_diag", "curvature_dwm", {"alpha": 0.25, "rho": 10.0}, hess_diag),
    ]

    cases: dict[str, dict] = {}
    for case_name, method, params, hess in lora_specs:
        sp_b = soup_base.SoupSpec(case_name, method, dict(params))
        sp_n = soup_new.SoupSpec(case_name, method, dict(params))
        out_b, info_b = soup_base.build_soup_candidate(
            sp_b, sft, rl, lora_alpha=lora_alpha, target_rank=args.lora_rank, hessians=hess
        )
        out_n, info_n = soup_new.build_soup_candidate(
            sp_n, sft, rl, lora_alpha=lora_alpha, target_rank=args.lora_rank, hessians=hess
        )
        parity = _check_lora_parity(
            soup_base, soup_new, out_b, info_b, out_n, info_n, lora_alpha=lora_alpha
        )
        cases[case_name] = {
            "modules": args.lora_modules,
            "shape": [args.lora_dim, args.lora_dim],
            "rank": args.lora_rank,
            "parity": parity,
            "timing": abba(
                lambda sb=sp_b, h=hess: soup_base.build_soup_candidate(
                    sb, sft, rl, lora_alpha=lora_alpha, target_rank=args.lora_rank, hessians=h
                ),
                lambda sn=sp_n, h=hess: soup_new.build_soup_candidate(
                    sn, sft, rl, lora_alpha=lora_alpha, target_rank=args.lora_rank, hessians=h
                ),
                args.rounds,
            ),
        }

    g = torch.Generator().manual_seed(20261227)
    wide_tasks = [
        torch.randn(args.wide_out, args.wide_in, generator=g, dtype=torch.float64) * 0.05
        for _ in range(2)
    ]
    wb, wib = soup_base.swudi_solve_2d(wide_tasks, exp_time=1300.0, rank_ratio=0.65)
    wn, win = soup_new.swudi_solve_2d(wide_tasks, exp_time=1300.0, rank_ratio=0.65)
    cases["dense_gqa_wide_swudi"] = {
        "shape": [args.wide_out, args.wide_in],
        "n_tasks": 2,
        "parity": _check_dense_parity(wb, wib, wn, win),
        "timing": abba(
            lambda: soup_base.swudi_solve_2d(wide_tasks, exp_time=1300.0, rank_ratio=0.65),
            lambda: soup_new.swudi_solve_2d(wide_tasks, exp_time=1300.0, rank_ratio=0.65),
            args.rounds,
        ),
    }

    sq_tasks = [
        torch.randn(args.square_dim, args.square_dim, generator=g, dtype=torch.float64) * 0.05
        for _ in range(2)
    ]
    sb, sib = soup_base.swudi_solve_2d(sq_tasks, exp_time=None, rank_ratio=None)
    sn, sin = soup_new.swudi_solve_2d(sq_tasks, exp_time=None, rank_ratio=None)
    cases["dense_square_aswudi"] = {
        "shape": [args.square_dim, args.square_dim],
        "n_tasks": 2,
        "parity": _check_dense_parity(sb, sib, sn, sin),
        "timing": abba(
            lambda: soup_base.swudi_solve_2d(sq_tasks, exp_time=None, rank_ratio=None),
            lambda: soup_new.swudi_solve_2d(sq_tasks, exp_time=None, rank_ratio=None),
            args.rounds,
        ),
    }

    results = {
        "scope": "QR-core LoRA subspace souping & dual/spectral SWUDI solver (PyTorch CPU)",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "threads": args.threads,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "order": "ABBA",
        "rounds": args.rounds,
        "cases": cases,
    }
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
