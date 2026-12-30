"""Frozen-trunk MTP retraining recipe tests (workbook #188, Tegiwa-JA transfer).

Run: python3 -m pytest tests/test_mtp_retrain_recipe.py
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import mtp_retrain_recipe as m

WM = {
    "model.language_model.embed_tokens.weight": "model-00001-of-00003.safetensors",
    "model.language_model.layers.0.self_attn.q_proj.weight": "model-00001-of-00003.safetensors",
    "model.language_model.layers.39.mlp.experts.7.gate_proj.weight": "model-00002-of-00003.safetensors",
    "mtp.fc_hidden.weight": "model-00002-of-00003.safetensors",
    "mtp.fc_embedding.weight": "model-00003-of-00003.safetensors",
    "mtp.layers.0.self_attn.q_proj.weight": "model-00003-of-00003.safetensors",
    "lm_head.weight": "model-00003-of-00003.safetensors",
}


def test_is_mtp_is_prefix_strict():
    assert m.is_mtp("mtp.fc_hidden.weight")
    assert m.is_mtp("mtp.layers.0.mlp.gate.weight")
    assert m.is_mtp("model.mtp.layers.0.self_attn.k_proj.weight")
    for bad in ("model.language_model.layers.0.mlp.gate.weight",
                "tokenizer.mtp_rules.json", "mtp_extra.weight"):
        assert not m.is_mtp(bad)


def test_mtp_parameters_and_shard_plan():
    assert m.mtp_parameters(WM) == [
        "mtp.fc_embedding.weight", "mtp.fc_hidden.weight",
        "mtp.layers.0.self_attn.q_proj.weight",
    ]
    assert m.shard_plan(WM) == {
        "model-00002-of-00003.safetensors": ["mtp.fc_hidden.weight"],
        "model-00003-of-00003.safetensors": [
            "mtp.fc_embedding.weight", "mtp.layers.0.self_attn.q_proj.weight"],
    }
    with pytest.raises(ValueError):
        m.mtp_parameters({"model.layers.0.self_attn.q_proj.weight": "s1"})


def test_recipe_freezes_everything_but_mtp_and_pins_evidence():
    plan = m.recipe("SelfForge-35B", WM, 6500)
    assert plan["schema"] == m.SCHEMA
    assert plan["freeze"] == {"mode": "all_except", "trainable": "mtp.*"}
    assert plan["trainable_parameters"] == 3
    assert set(plan["shard_plan"]) == {"model-00002-of-00003.safetensors",
                                       "model-00003-of-00003.safetensors"}
    assert plan["expected_tps_gain_pct"] == [4.4, 10.1]
    assert plan["init_from"].startswith("latest upstream MTP")
    assert plan["checkpointing"]["keep"] == "best-heldout-draft-acceptance"
    with pytest.raises(ValueError):
        m.recipe("SelfForge-35B", WM, 100)


def test_verify_refuses_trunk_shard_and_dropped_mtp():
    after = dict(WM)
    after["model.language_model.layers.0.self_attn.q_proj.weight"] = "model-00002-of-00003.safetensors"
    problems = m.verify(WM, after)
    assert any("non-mtp tensor" in p for p in problems)
    dropped = {k: v for k, v in WM.items() if k != "mtp.fc_hidden.weight"}
    assert any("dropped" in p for p in m.verify(WM, dropped))
    clean = dict(WM)
    assert m.verify(WM, clean) == []


def test_cli_plan_and_shards(tmp_path):
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"metadata": {"total_size": 1}, "weight_map": WM}))
    out = tmp_path / "recipe.json"
    assert m.main(["plan", "--index", str(index), "--model", "SelfForge-35B",
                   "--out", str(out)]) == 0
    plan = json.loads(out.read_text())
    assert plan["trainable_parameters"] == 3 and len(plan["shard_plan"]) == 2
    assert m.main(["shards", "--index", str(index)]) == 0


def test_cli_verify_exit_codes(tmp_path):
    before = tmp_path / "before.json"
    after = tmp_path / "after.json"
    before.write_text(json.dumps({"weight_map": WM}))
    after.write_text(json.dumps({"weight_map": WM}))
    assert m.main(["verify", "--index", str(before), "--after", str(after)]) == 0
    dirty = dict(WM)
    dirty["model.language_model.embed_tokens.weight"] = "model-00002-of-00003.safetensors"
    after.write_text(json.dumps({"weight_map": dirty}))
    assert m.main(["verify", "--index", str(before), "--after", str(after)]) == 1


def test_load_index_rejects_garbage(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"weight_map": {}}))
    with pytest.raises(ValueError):
        m.load_index(bad)
