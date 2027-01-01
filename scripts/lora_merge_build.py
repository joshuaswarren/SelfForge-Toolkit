"""Build the planner's PEFT grid on CPU. Only expand one projection at a time."""
from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import torch

import adapter_soup_lab as lab


def config_digest(cfg: dict) -> str:
    return sha256(json.dumps(cfg, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _check_config(parent: dict, cfg: dict) -> None:
    if config_digest(cfg) != parent["config_sha256"]:
        raise ValueError(f"{parent['path']}: adapter config changed after planning")


def _load(parent: dict) -> dict:
    from safetensors import SafetensorError

    path = Path(parent["path"])
    try:
        state, cfg = lab.load_adapter_dir(path)
    except SafetensorError as exc:
        raise ValueError(f"{path}: corrupt adapter tensors: {exc}") from exc
    _check_config(parent, cfg)
    modules = {}
    for prefix, ka, kb in lab._lora_pairs(state):
        for key in (ka, kb):
            tensor = state[key]
            if tensor.ndim != 2 or not tensor.numel() or not tensor.is_floating_point():
                raise ValueError(f"{path}: {key} must be a nonempty floating-point matrix")
        modules[prefix] = {ka: state[ka], kb: state[kb]}
    return modules


def _projection(prefix, parents, modules, params, weights, generator):
    deltas = []
    for parent, state in zip(parents, modules, strict=True):
        delta, meta = lab.lora_to_effective_deltas(
            state[prefix], r=parent["r"], lora_alpha=parent["lora_alpha"])
        if not deltas:
            anchor_meta = meta
        deltas.append(delta)
    lab._validate_same_schema(deltas)
    merged, *_ = lab._merge_ties_tensor(
        [delta[prefix] for delta in deltas], weights,
        density=params["density"], base_tensor=None, anchor_idx=0, scale=1.0, out_dtype=torch.float64,
        dare_keep_prob=1 - params["drop_rate"] if generator is not None else None, dare_gen=generator)
    factors, _ = lab.effective_deltas_to_lora(
        {prefix: merged}, anchor_meta, target_rank=parents[0]["r"], lora_alpha=parents[0]["lora_alpha"])
    if any(not torch.isfinite(t).all() for t in factors.values()):
        raise ValueError(f"{prefix}: non-finite merged factors")
    return factors


def build_grid(plan: dict, out_dir: Path) -> None:
    """Publish only complete grids from the validated recipes in lora_merge_plan."""
    parents = plan["parents"]
    with lab.staged_grid(out_dir) as stage:
        modules = [_load(parent) for parent in parents]
        if any(state.keys() != modules[0].keys() for state in modules[1:]):
            raise ValueError("LoRA target modules differ across parents")
        manifest = []
        for recipe in plan["candidates"]:
            name = recipe["name"]
            params = recipe["params"]
            weights = lab._normalize_weights(recipe["weights"], len(parents))
            generator = None
            if recipe["method"] == "dare_ties":
                generator = torch.Generator(device="cpu").manual_seed(params["seed"])
            state = {}
            for prefix in modules[0]:
                state.update(_projection(prefix, parents, modules, params, weights, generator))
            lab.save_adapter_dir(state, stage / name, template_dir=Path(parents[0]["path"]))
            _check_config(parents[0], json.loads((stage / name / "adapter_config.json").read_text()))
            manifest.append({"name": name, "method": recipe["method"], "adapter_dir": name})
        (stage / "sweep_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (stage / "merge_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
