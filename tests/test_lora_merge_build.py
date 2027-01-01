"""CPU checks for grid construction with local, heterogeneous PEFT adapters."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import adapter_soup_lab as lab  # noqa: E402
from lora_merge_build import build_grid  # noqa: E402
from lora_merge_plan import make_plan  # noqa: E402


def adapter(path, rank, alpha, *, size=4, dtype=torch.float32):
    path.mkdir()
    cfg = {"peft_type": "LORA", "r": rank, "lora_alpha": alpha,
           "base_model_name_or_path": "tiny", "target_modules": ["q", "k"]}
    (path / "adapter_config.json").write_text(json.dumps(cfg))
    tensors = {}
    for module in ("q", "k"):
        tensors[f"{module}.lora_A.weight"] = torch.ones(rank, size, dtype=dtype)
        tensors[f"{module}.lora_B.weight"] = torch.ones(size, rank, dtype=dtype)
    save_file(tensors, path / "adapter_model.safetensors")
    return path


@pytest.fixture
def plan(tmp_path):
    sft = adapter(tmp_path / "sft", 1, 2)
    rl = [adapter(tmp_path / "early", 2, 4), adapter(tmp_path / "late", 1, 3, dtype=torch.float16)]
    return make_plan(argparse.Namespace(sft=sft, rl=rl, seed=19, density=None, drop_rate=None, w_sft=None))


def test_module_at_a_time_matches_whole_adapter_reference(plan, tmp_path):
    deltas = []
    for parent in plan["parents"]:
        sd, cfg = lab.load_adapter_dir(Path(parent["path"]))
        delta, meta = lab.lora_to_effective_deltas(sd, r=cfg["r"], lora_alpha=cfg["lora_alpha"])
        if not deltas:
            anchor_meta = meta
        deltas.append(delta)
    grid = tmp_path / "grid"
    build_grid(plan, grid)
    for recipe, merge in zip(plan["candidates"], (lab.merge_ties, lab.merge_dare_ties), strict=True):
        params = dict(recipe["params"])
        params.pop("w_sft")
        merged, _ = merge(deltas, recipe["weights"], **params)
        expected, _ = lab.effective_deltas_to_lora(merged, anchor_meta, target_rank=1, lora_alpha=2)
        actual, cfg = lab.load_adapter_dir(grid / recipe["name"])
        assert (cfg["r"], cfg["lora_alpha"], cfg["target_modules"]) == (1, 2, ["q", "k"])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_seeded_rebuild_is_bit_identical(plan, tmp_path):
    for path in (tmp_path / "a", tmp_path / "b"):
        build_grid(plan, path)
    for recipe in plan["candidates"]:
        weights = Path(recipe["name"]) / "adapter_model.safetensors"
        torch.testing.assert_close(load_file(tmp_path / "a" / weights), load_file(tmp_path / "b" / weights),
                                   rtol=0, atol=0)


@pytest.mark.parametrize("fault,reason", [
    ("rank", "does not match A rank"), ("shape", "shape mismatch"), ("nan", "non-finite"),
    ("integer", "floating"), ("vector", "matrix"), ("empty", "matrix"), ("missing", "modules"),
    ("corrupt", "corrupt"), ("orphan", "matching"),
])
def test_bad_tensor_inputs_leave_no_partial_grid(plan, tmp_path, fault, reason):
    path = Path(plan["parents"][-1]["path"]) / "adapter_model.safetensors"
    sd = load_file(path)
    key = "q.lora_A.weight"
    if fault == "missing":
        sd = {k: t for k, t in sd.items() if not k.startswith("q.")}
    elif fault == "orphan":
        del sd["q.lora_B.weight"]
    elif fault == "nan":
        sd[key][0, 0] = float("nan")
    elif fault != "corrupt":
        sd[key] = {"rank": torch.ones(2, 4), "shape": torch.ones(1, 8), "integer": torch.ones(1, 4, dtype=torch.int32),
                   "vector": torch.ones(1), "empty": torch.ones(1, 0)}[fault]
    if fault == "corrupt":
        path.write_bytes(b"not safetensors")
    else:
        lab.save_adapter_dir(sd, path.parent)
    grid = tmp_path / "grid"
    with pytest.raises(ValueError, match=reason):
        build_grid(plan, grid)
    assert not grid.exists() or not any(grid.iterdir())


@pytest.mark.parametrize("idx,change", [
    (0, {"lora_alpha": 999}), (1, {"use_dora": True}), (2, {"use_rslora": True}),
    (0, {"target_modules": ["v"]}), (2, {"fan_in_fan_out": True}),
])
def test_rejects_stale_config(plan, tmp_path, idx, change):
    config = Path(plan["parents"][idx]["path"]) / "adapter_config.json"
    config.write_text(json.dumps({**json.loads(config.read_text()), **change}))
    with pytest.raises(ValueError, match="config changed"):
        build_grid(plan, tmp_path / "grid")
    assert not (tmp_path / "grid" / "sweep_manifest.json").exists()


def test_rejects_existing_nonempty_out_dir(plan, tmp_path):
    out = tmp_path / "grid"
    out.mkdir()
    (out / "stale.txt").write_text("keep me")
    with pytest.raises(ValueError, match="new or empty"):
        build_grid(plan, out)
    assert (out / "stale.txt").read_text() == "keep me"
