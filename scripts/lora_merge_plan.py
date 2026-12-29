#!/usr/bin/env python3
"""Plan TIES and DARE-TIES over local PEFT checkpoints, optionally build the grid on CPU.

    python3 scripts/lora_merge_plan.py --sft runs/sft --rl-root runs/grpo
    python3 scripts/lora_merge_plan.py --sft runs/sft --rl runs/step20 --rl runs/step40 --build-dir grid

Select on practice data. Freeze one candidate before running optbench_v5h_guard.py.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapter_soup_lab import default_soup_grid, validate_plain_lora_config  # noqa: E402
from eval_artifacts import require_distinct_paths  # noqa: E402
from lora_merge_build import build_grid, config_digest  # noqa: E402
from gen83_compare_and_promote import _object  # noqa: E402
from soup_allocation_planner import enforce_density_floor  # noqa: E402


def discover(root: Path) -> list[Path]:
    """Trainer checkpoint steps determine which parent receives each seeded DARE mask."""
    steps = []
    for path in root.glob("checkpoint-*"):
        step = path.name.removeprefix("checkpoint-")
        if step.isdecimal() and path.is_dir():
            steps.append((int(step), path))
    if not steps:
        raise ValueError(f"{root}: no checkpoint-N directories")
    return [path for _, path in sorted(steps)]


def _parent(path: Path) -> dict:
    config = path / "adapter_config.json"
    try:
        cfg = _object(config.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{config}: {exc}") from exc
    validate_plain_lora_config(cfg, source=str(path))
    rank, alpha = cfg.get("r"), cfg.get("lora_alpha")
    if type(rank) is not int or rank <= 0:
        raise ValueError(f"{config}: rank r must be a positive integer")
    if type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError(f"{config}: lora_alpha must be finite and positive")
    base = cfg.get("base_model_name_or_path")
    if not isinstance(base, str) or not base.strip():
        raise ValueError(f"{config}: missing base_model_name_or_path")
    revision = cfg.get("revision")
    if revision is not None and (not isinstance(revision, str) or not revision.strip()):
        raise ValueError(f"{config}: revision must be a nonempty string or null")
    if cfg.get("fan_in_fan_out") or cfg.get("modules_to_save"):
        raise ValueError(f"{config}: fan_in_fan_out and modules_to_save are unsupported")
    weights = path / "adapter_model.safetensors"
    if not weights.is_file() or not weights.stat().st_size:
        raise ValueError(f"missing or empty {weights}")
    return {"path": str(path), "r": rank, "lora_alpha": alpha, "base_model_name_or_path": base,
            "revision": revision, "config_sha256": config_digest(cfg)}


def _recipes(args: argparse.Namespace, n_rl: int) -> list[dict]:
    if any(not 0 < w < 1 for w in args.w_sft or []):
        raise ValueError("--w-sft must be in (0, 1)")
    if any(not 0 < d <= 1 for d in args.density or []):
        raise ValueError("--density must be in (0, 1]")
    if any(not 0 <= p < 1 for p in args.drop_rate or []):
        raise ValueError("--drop-rate must be in [0, 1)")
    if not 0 <= args.seed < 2**64:
        raise ValueError("--seed must be an unsigned 64-bit integer")

    recipes = []
    for spec in default_soup_grid():
        if spec.method not in ("ties", "dare_ties"):
            continue
        weights = sorted(set(args.w_sft or [spec.params["w_sft"]]))
        densities = sorted({enforce_density_floor(d) for d in args.density or [spec.params["density"]]})
        drops = sorted(set(args.drop_rate or [spec.params["drop_rate"]])) if spec.method == "dare_ties" else [None]
        for w, density, drop in product(weights, densities, drops):
            name = f"{spec.method}_w{w}_d{density}"
            params = {"w_sft": w, "density": density}
            if drop is not None:
                name += f"_p{drop}_s{args.seed}"
                params.update(drop_rate=drop, seed=args.seed)
            recipes.append({"name": name, "method": spec.method, "params": params,
                            "weights": [w] + [(1 - w) / n_rl] * n_rl})
    return recipes


def make_plan(args: argparse.Namespace) -> dict:
    rl = args.rl or discover(args.rl_root)
    paths = [path.resolve() for path in [args.sft, *rl]]
    require_distinct_paths({f"parent {i}": p / "adapter_model.safetensors" for i, p in enumerate(paths)})
    parents = [_parent(p) for p in paths]
    if any(p[k] != parents[0][k] for p in parents[1:] for k in ("base_model_name_or_path", "revision")):
        raise ValueError("all parents must use the same base model and revision")
    return {"schema": "lora-merge-plan/1", "parents": parents, "requested_densities": args.density,
            "candidates": _recipes(args, len(rl))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sft", required=True, type=Path, help="anchor adapter directory")
    pool = parser.add_mutually_exclusive_group(required=True)
    pool.add_argument("--rl", type=Path, action="append", help="RL adapter directory, repeat in checkpoint order")
    pool.add_argument("--rl-root", type=Path, help="discover checkpoint-N directories in numeric order")
    parser.add_argument("--w-sft", type=float, action="append", help="anchor weight (repeatable; default 0.8)")
    parser.add_argument("--density", type=float, action="append", help="trim density for both methods (repeatable)")
    parser.add_argument("--drop-rate", type=float, action="append", help="DARE drop probability (repeatable)")
    parser.add_argument("--seed", type=int, default=42, help="DARE seed (default 42)")
    parser.add_argument("--build-dir", type=Path, help="also build the adapters in a new or empty directory")
    args = parser.parse_args(argv)
    try:
        plan = make_plan(args)
        if args.build_dir:
            build_grid(plan, args.build_dir)
    except (ValueError, OSError, OverflowError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(plan, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
