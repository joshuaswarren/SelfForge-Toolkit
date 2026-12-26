"""Hy4.1-Flash registry, LoRA targets, NVFP4 exclusion and eval tests
(wave part 3, Joshua #17384).

Run: python3 -m pytest tests/test_hy4_flash.py
"""
import fnmatch
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import hy4_flash as h

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "configs/hy4-flash-nvfp4-exclude.json"


def _config(num_layers: int = 42) -> dict:
    """The released schedule (revision e0835510), rebuilt synthetic:
    DSA at {0,1,5,9,13,17,21,25,29,33,37,41}, dense MLP on layer 0,
    engram on one-based {2,12,22,32}."""
    if num_layers == 42:
        dsa = set(h.DSA_LAYERS)
        engram = [2, 12, 22, 32]
    else:
        dsa = {0}
        engram = [2]
    text = {
        "model_type": h.MODEL_TYPE,
        "num_hidden_layers": num_layers,
        "layer_types": [h.DEEPSEEK_SPARSE_ATTENTION if i in dsa
                        else h.SLIDING_ATTENTION for i in range(num_layers)],
        "mlp_layer_types": [h.DENSE_MLP] + [h.SPARSE_MLP] * (num_layers - 1),
        "first_k_dense_replace": 1,
        "engram_layer_ids": engram,
    }
    return {"model_type": h.MODEL_TYPE, "text_config": text}


CONFIG = _config()


# ---- model registry -------------------------------------------------------

def test_registry_entry_is_the_released_checkpoint():
    e = h.registry_entry()
    assert e["schema"] == h.SCHEMA
    assert e["repo"] == "tencent/Hy4.1-flash"
    assert e["revision"] == "e08355106a4203e212bc512c809912a28d2509ff"
    assert e["family"] == "hunyuan"
    assert e["model_type"] == "hy_v4_flash"
    assert e["weights_bytes"] == 440_533_691_524
    assert e["num_hidden_layers"] == 42
    assert e["dsa_layers"] == [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41]
    assert e["dense_mlp_layers"] == [0]
    assert e["engram_layers"] == [1, 11, 21, 31]  # zero-based
    assert e["routed_experts"] == 512 and e["experts_per_tok"] == 16
    # a returned row is a copy: mutating it must not leak into the table
    e["revision"] = "mutated"
    assert h.registry_entry()["revision"].startswith("e0835510")


# ---- config parsing / validation ------------------------------------------

def test_layer_kinds_read_the_nested_trunk():
    attn, mlp = h.layer_kinds(CONFIG)
    assert len(attn) == len(mlp) == 42
    assert [i for i, k in enumerate(attn) if k == h.DEEPSEEK_SPARSE_ATTENTION] \
        == list(h.DSA_LAYERS)
    assert [i for i, k in enumerate(mlp) if k == h.DENSE_MLP] == [0]


def test_engram_ids_map_one_based_to_zero_based():
    assert h.engram_zero_based(CONFIG) == (1, 11, 21, 31)


def test_trunk_also_accepts_a_text_only_config():
    text_only = _config(2)["text_config"]
    attn, _ = h.layer_kinds(text_only)
    assert attn == [h.DEEPSEEK_SPARSE_ATTENTION, h.SLIDING_ATTENTION]


def test_wrong_family_and_bad_schedules_refuse():
    with pytest.raises(ValueError):
        h.layer_kinds({"model_type": "qwen4_moe"})
    bad = _config(2)
    bad["text_config"]["first_k_dense_replace"] = 2  # layer 1 stays sparse
    with pytest.raises(ValueError):
        h.layer_kinds(bad)
    bad2 = _config(2)
    bad2["text_config"]["engram_layer_ids"] = [7]  # out of range
    with pytest.raises(ValueError):
        h.engram_zero_based(bad2)


# ---- QLoRA target modules ---------------------------------------------------

def test_lora_targets_cover_every_attention_projection():
    targets = h.lora_targets(CONFIG)
    attn = {f"model.layers.{i}.self_attn.{p}"
            for i in range(42) for p in h.ATTN_PROJ}
    assert attn <= set(targets)


def test_lora_targets_take_dense_and_shared_mlp_only():
    targets = set(h.lora_targets(CONFIG))
    assert {f"model.layers.0.mlp.{p}" for p in h.MLP_PROJ} <= targets
    for i in range(1, 42):
        assert {f"model.layers.{i}.mlp.{p}" for p in h.SHARED_PROJ} <= targets
    # 42*6 attention + 3 dense + 41*3 shared
    assert len(targets) == 42 * 6 + 3 + 41 * 3


def test_lora_targets_never_touch_frozen_blocks():
    targets = h.lora_targets(CONFIG)
    banned = ("mlp.experts.", "routed_expert_", "engram_layer",
              "compressed_indexer", "learnable_sink", "dfly", "vit.",
              "embed_tokens", "lm_head")
    assert not [t for t in targets if any(b in t for b in banned)]


# ---- Engram-safe NVFP4 exclusion recipe ------------------------------------

def _covers(pattern: str, name: str) -> bool:
    return fnmatch.fnmatch(name, pattern)


def test_exclude_leaves_only_the_routed_experts_to_quant():
    excl = h.nvfp4_exclude_modules()
    quantized = ["model.layers.7.mlp.experts.gate_up_proj",
                 "model.layers.7.mlp.experts.down_proj",
                 "model.layers.7.mlp.routed_expert_down_proj.weight",
                 "model.layers.7.mlp.routed_expert_up_proj.weight"]
    for q in quantized:
        assert not any(_covers(p, q) for p in excl), q


def test_exclude_keeps_engram_tables_and_dense_paths_bf16():
    excl = h.nvfp4_exclude_modules()
    kept = [
        "lm_head", "model.embed_tokens.weight", "model.norm.weight",
        "model.hc_head.hc_head_fn",
        "model.layers.3.self_attn.q_a_proj.weight",
        "model.layers.3.self_attn.kv_a_proj_with_mqa.weight",
        "model.layers.3.self_attn.linear_gate.weight",
        "model.layers.0.self_attn.compressed_indexer.token_key_projection.weight",
        "model.layers.9.hc_attn_layer.hc_pre.hc_fn",
        "model.layers.9.mlp.gate.weight",
        "model.layers.9.mlp.gate.e_score_correction_bias",
        "model.layers.9.mlp.shared_experts.gate_proj.weight",
        "model.layers.9.mlp.combine_output_norm.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.post_fc2_norm.weight",
        "model.layers.1.engram_layer.lookup_table",
        "model.layers.11.engram_layer.key_projs.2.weight",
        "model.layers.31.engram_layer.lookup_per_head_norms.7.weight",
        "vit.layers.0.input_layernorm.weight",
        "model.dfly_layers.2.self_attn.o_proj.weight",
        "model.dfly_layers.mtp_fusion.eh_proj.weight",
    ]
    for k in kept:
        assert any(_covers(p, k) for p in excl), k


def test_exclude_rejects_bad_geometry():
    with pytest.raises(ValueError):
        h.nvfp4_exclude_modules(num_layers=0)
    with pytest.raises(ValueError):
        h.nvfp4_exclude_modules(engram_layers=(42,))


def test_shipped_recipe_matches_the_generator():
    on_disk = json.loads(RECIPE.read_text())
    assert on_disk == h.exclusion_plan()
    assert on_disk["quant_algo"] == "NVFP4"
    assert on_disk["quantized"] == "routed experts only"
    assert on_disk["excluded_count"] == len(on_disk["exclude_modules"])


# ---- eval family config -----------------------------------------------------

def test_eval_family_config_names_the_reasoning_contract():
    cfg = h.eval_family_config()
    assert cfg["family"] == "hunyuan"
    assert cfg["model_type"] == h.MODEL_TYPE
    assert cfg["judge_family_exclude"] == "hunyuan"
    assert cfg["reasoning"]["effort_kwarg"] == "reasoning_effort"
    assert cfg["reasoning"]["no_think_kwargs"] == \
        {"chat_template_kwargs": {"reasoning_effort": "no_think"}}
    assert cfg["reasoning"]["think_tags"] == \
        ("<think:opensource>", "</think:opensource>")


# ---- CLI --------------------------------------------------------------------

def test_cli_targets_and_registry(capsys, tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(CONFIG))
    assert h.main(["targets", "--config", str(cfg)]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 378
    assert h.main(["registry"]) == 0
    assert json.loads(capsys.readouterr().out)["model_type"] == h.MODEL_TYPE
