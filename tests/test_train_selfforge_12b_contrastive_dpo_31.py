"""Tests for Goal G44 31-pair contrastive DPO training config and script."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "g44-selfforge-12b-contrastive-dpo-31.yaml"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _make_public_pairs(count: int = 31) -> list[dict]:
    rows = []
    for idx in range(1, count + 1):
        rows.append({
            "pair_id": f"g44-pub-{idx:03d}",
            "task_id": f"v5-pub-{idx:03d}",
            "split": "public",
            "family": f"op_{idx % 8}",
            "messages": [
                {"role": "user", "content": f"Optimize kernel {idx}: fuse relu+add safely."}
            ],
            "chosen": [
                {"role": "assistant", "content": f"def kernel_{idx}(x, y): return (x + y).clamp_min(0)"}
            ],
            "rejected": [
                {"role": "assistant", "content": f"def kernel_{idx}(x, y): return x - y"}
            ],
        })
    return rows


def test_default_config_validates_cleanly():
    import train_selfforge_12b_contrastive_dpo_31 as mod

    cfg = mod.load_config(DEFAULT_CONFIG)
    assert cfg["schema"] == mod.CONFIG_SCHEMA
    assert cfg["goal"] == "G44"
    assert cfg["dataset"]["target_pair_count"] == 31
    assert cfg["lora"]["r"] == 6
    assert cfg["lora"]["target_modules"] == ["q_proj", "o_proj"]
    assert "k_proj" not in cfg["lora"]["target_modules"]
    assert cfg["training"]["objective"] == "dpo"
    assert mod.main(["--validate-config", str(DEFAULT_CONFIG)]) == 0


@pytest.mark.parametrize("mutation", [
    lambda c: c["dataset"].__setitem__("target_pair_count", 30),
    lambda c: c["lora"]["target_modules"].append("k_proj"),
    lambda c: c["training"].__setitem__("objective", "simpo"),
    lambda c: c["training"].__setitem__("beta", 0.0),
    lambda c: c["training"].__setitem__("lr", -1e-5),
])
def test_config_validation_fails_closed(tmp_path, mutation):
    import train_selfforge_12b_contrastive_dpo_31 as mod

    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    mutation(raw)
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValueError):
        mod.load_config(bad_cfg)
    assert mod.main(["--validate-config", str(bad_cfg)]) == mod.GATE_REFUSAL_EXIT


def test_dataset_loader_supports_jsonl_json_and_yaml_bundles(tmp_path):
    import train_selfforge_12b_contrastive_dpo_31 as mod

    cfg = mod.load_config(DEFAULT_CONFIG)
    rows = _make_public_pairs(31)

    jsonl_path = tmp_path / "pairs.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    loaded_jsonl, meta_jsonl = mod.load_contrastive_31(jsonl_path, cfg)
    assert len(loaded_jsonl) == 31
    assert meta_jsonl["pair_count"] == 31

    json_bundle = tmp_path / "pairs.json"
    json_bundle.write_text(json.dumps({"pairs": rows}), encoding="utf-8")
    loaded_json, _ = mod.load_contrastive_31(json_bundle, cfg)
    assert len(loaded_json) == 31

    yaml_bundle = tmp_path / "pairs.yaml"
    yaml_bundle.write_text(yaml.safe_dump({"pairs": rows}), encoding="utf-8")
    loaded_yaml, _ = mod.load_contrastive_31(yaml_bundle, cfg)
    assert len(loaded_yaml) == 31


@pytest.mark.parametrize("bad_count", [0, 30, 32])
def test_dataset_loader_refuses_wrong_pair_count(tmp_path, bad_count):
    import train_selfforge_12b_contrastive_dpo_31 as mod

    cfg = mod.load_config(DEFAULT_CONFIG)
    p = tmp_path / f"pairs_{bad_count}.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in _make_public_pairs(bad_count)) + "\n", encoding="utf-8")

    with pytest.raises(mod.GateRefusalError):
        mod.load_contrastive_31(p, cfg)


@pytest.mark.parametrize("bad_field,bad_value", [
    ("task_id", "v5-hld-001"),
    ("task_id", "apl-hld-007"),
    ("task_id", "canary-012"),
    ("split", "heldout"),
    ("split", "coding_canary_50"),
])
def test_dataset_loader_refuses_holdout_contamination(tmp_path, bad_field, bad_value):
    import train_selfforge_12b_contrastive_dpo_31 as mod

    cfg = mod.load_config(DEFAULT_CONFIG)
    rows = _make_public_pairs(31)
    rows[10][bad_field] = bad_value
    p = tmp_path / "contaminated.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    with pytest.raises(mod.GateRefusalError):
        mod.load_contrastive_31(p, cfg)


def test_dataset_loader_refuses_identical_completions_and_duplicate_pair_id(tmp_path):
    import train_selfforge_12b_contrastive_dpo_31 as mod

    cfg = mod.load_config(DEFAULT_CONFIG)

    rows_same = _make_public_pairs(31)
    rows_same[0]["rejected"] = rows_same[0]["chosen"]
    p_same = tmp_path / "same.jsonl"
    p_same.write_text("\n".join(json.dumps(r) for r in rows_same) + "\n", encoding="utf-8")
    with pytest.raises(mod.GateRefusalError):
        mod.load_contrastive_31(p_same, cfg)

    rows_dup = _make_public_pairs(31)
    rows_dup[1]["pair_id"] = rows_dup[0]["pair_id"]
    p_dup = tmp_path / "dup.jsonl"
    p_dup.write_text("\n".join(json.dumps(r) for r in rows_dup) + "\n", encoding="utf-8")
    with pytest.raises(mod.GateRefusalError):
        mod.load_contrastive_31(p_dup, cfg)


def test_smoke_stub_cli_runs_31_pair_dpo_and_verifies_cleanly(tmp_path):
    import train_selfforge_12b_contrastive_dpo_31 as mod

    out_dir = tmp_path / "dpo31-smoke"
    rc = mod.main([
        "--config", str(DEFAULT_CONFIG),
        "--smoke-stub",
        "--out", str(out_dir),
    ])
    assert rc == 0

    receipt = json.loads((out_dir / "train_receipt.json").read_text(encoding="utf-8"))
    assert receipt["schema"] == mod.RECEIPT_SCHEMA
    assert receipt["goal"] == "G44"
    assert receipt["is_mock_stub"] is True
    assert receipt["dataset"]["pair_count"] == 31
    assert receipt["dataset"]["encoded_count"] == 31
    assert receipt["lora"]["r"] == 6
    assert receipt["lora"]["target_modules"] == ["q_proj", "o_proj"]
    assert receipt["lora"]["k_proj_excluded"] is True
    assert receipt["frozen_weights_verified"] is True
    assert receipt["optbench_pass_at_1"]["status"] == "pending"
    assert receipt["training"]["final_loss"] < receipt["training"]["initial_loss"]
    assert receipt["post_eval"]["avg_margin"] > receipt["pre_eval"]["avg_margin"]

    assert (out_dir / "adapter_config.json").is_file()
    assert (out_dir / "adapter_model.safetensors").is_file()
    assert (out_dir / "SHA256SUMS").is_file()

    assert mod.main(["--verify", str(out_dir)]) == 0


def test_smoke_stub_with_custom_31_pair_dataset_and_verify_tamper_detection(tmp_path):
    import train_selfforge_12b_contrastive_dpo_31 as mod
    from safetensors.torch import load_file, save_file
    import torch

    dataset_path = tmp_path / "custom_31.jsonl"
    dataset_path.write_text(
        "\n".join(json.dumps(r) for r in _make_public_pairs(31)) + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "dpo31-custom"
    rc = mod.main([
        "--config", str(DEFAULT_CONFIG),
        "--smoke-stub",
        "--dataset", str(dataset_path),
        "--out", str(out_dir),
    ])
    assert rc == 0
    receipt = json.loads((out_dir / "train_receipt.json").read_text(encoding="utf-8"))
    assert receipt["dataset"]["sha256"] == mod.sha256_file(dataset_path)
    assert mod.main(["--verify", str(out_dir)]) == 0

    # Tampering adapter weights with a forbidden k_proj tensor fails --verify.
    adapter_path = out_dir / "adapter_model.safetensors"
    tensors = load_file(str(adapter_path))
    tensors["base_model.model.layers.0.self_attn.k_proj.lora_A.weight"] = torch.zeros(6, 64)
    save_file(tensors, str(adapter_path))
    assert mod.main(["--verify", str(out_dir)]) == mod.GATE_REFUSAL_EXIT
