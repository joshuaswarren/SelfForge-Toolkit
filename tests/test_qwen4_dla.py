"""Qwen4 DLA-window LoRA targets + NVFP4 exclusion tests (workbook #188).

Run: python3 -m pytest tests/test_qwen4_dla.py
"""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import qwen4_dla as d

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/qwen4-35b-a3b-nvfp4-exclude.json"

SCHEDULE = (["linear_attention"] * 3 + ["full_attention"]) * 10
TEXT = {"model_type": "qwen4_moe_text", "num_hidden_layers": 40, "layer_types": SCHEDULE}
MODEL = {"model_type": "qwen4_moe", "text_config": TEXT}


def test_dla_window_covers_upper_layers_only():
    got = d.dla_targets(MODEL)
    # window 28..38: full attention at 31,35 (i%4==3); GDN elsewhere; + lm_head
    gdn = [i for i in range(28, 39) if i % 4 != 3]
    full = [i for i in range(28, 39) if i % 4 == 3]
    expected = {f"model.language_model.layers.{i}.linear_attn.{p}"
                for i in gdn for p in d.GDN_PROJ}
    expected |= {f"model.language_model.layers.{i}.self_attn.{p}_proj"
                 for i in full for p in "qkvo"}
    expected.add("lm_head")
    assert set(got) == expected and len(got) == len(expected)
    assert all(28 <= int(t.split("layers.")[1].split(".")[0]) < 39
               for t in got if t != "lm_head")


def test_dla_window_validation_and_lm_head_off():
    assert "lm_head" not in d.dla_targets(MODEL, (28, 39), lm_head=False)
    small = d.dla_targets(TEXT, (0, 4), lm_head=False)
    assert small == sorted({f"model.layers.{i}.linear_attn.{p}"
                            for i in range(0, 4) if i != 3 for p in d.GDN_PROJ} |
                           {f"model.layers.3.self_attn.{p}_proj" for p in "qkvo"})
    for bad in ((39, 28), (-1, 10), (28, 41)):
        with pytest.raises(ValueError):
            d.dla_targets(MODEL, bad)
    with pytest.raises(ValueError):
        d.dla_targets(dict(TEXT, layer_types=["unknown"] * 40))


def test_dla_qsa_plan_pins_the_deterministic_backward():
    plan = d.dla_qsa_plan(MODEL)
    assert plan["schema"] == d.QSA_SCHEMA
    assert plan["layers"] == [31, 35]  # full attention inside the DLA window
    assert plan["modules"] == [f"model.language_model.layers.{i}.self_attn" for i in (31, 35)]
    assert plan["backward"] == "key_tile_major"
    assert plan["writer"] == "(key_tile, kv_head)"
    assert plan["atomics"] == "none"
    assert plan["routing_window"] == d.QSA_ROUTING_WINDOW == 2048
    assert [m.split(".self_attn")[0] for m in plan["modules"]] == \
        [f"{d.root_prefix(MODEL)}.layers.{i}" for i in plan["layers"]]
    with pytest.raises(ValueError):
        d.dla_qsa_plan(MODEL, (39, 28))


def test_qsa_window_constant_matches_the_backward_module():
    sys.path.insert(0, str(ROOT / "scripts"))
    import qsa_ordered_bwd as qb
    assert d.QSA_ROUTING_WINDOW == qb.QSA_ROUTING_WINDOW == 2048


def test_nvfp4_exclusion_matches_published_275():
    exc = d.nvfp4_exclude_modules()
    assert len(exc) == 275 and len(set(exc)) == 275
    # Golden digest of the sorted published Chiseled-NVFP4 exclude_modules
    # (hf_quant_config.json, WarCollarIndustries/Qwen4-35B-A3B-Chiseled-NVFP4).
    digest = hashlib.sha256("\n".join(sorted(exc)).encode()).hexdigest()
    assert digest == "5f30ed1c3f74e42fed83e594762b2a4e841198c97ac9f4f838b66678f08ece89"


def test_nvfp4_exclusion_structure():
    exc = set(d.nvfp4_exclude_modules())
    base = "model.language_model"
    # every layer keeps its hyper-connections, router, shared expert and MLP hc
    for i in range(40):
        for tail in ("attn_hyper_connection*", "mlp.gate", "mlp.shared_expert*",
                     "mlp.shared_expert_gate", "mlp_hyper_connection*"):
            assert f"{base}.layers.{i}.{tail}" in exc
        attn = "self_attn*" if i % 4 == 3 else "linear_attn*"
        assert f"{base}.layers.{i}.{attn}" in exc
    assert f"{base}.layers.1.ple*" in exc
    assert {f"{base}.layers.{i}.ple*" for i in range(40)} & exc == {f"{base}.layers.1.ple*"}
    for keep in ("lm_head", f"{base}.embed_tokens", f"{base}.hyper_connection_mixer*",
                 "model.visual*"):
        assert keep in exc
    assert len([e for e in exc if e.startswith("mtp")]) == 30
    # routed experts are the quantized remainder — never excluded on the trunk
    assert not any("mlp.experts" in e and not e.startswith("mtp") for e in exc)
    assert "mtp.layers.0.mlp.experts" in exc


def test_nvfp4_exclusion_switches():
    e = d.nvfp4_exclude_modules(visual=False, mtp=False)
    assert len(e) == 275 - 1 - 30
    e2 = d.nvfp4_exclude_modules(num_layers=48)
    assert len(e2) == 275 + 8 * 6  # 8 more layers, 6 exclusions each
    with pytest.raises(ValueError):
        d.nvfp4_exclude_modules(num_layers=0)
    with pytest.raises(ValueError):
        d.nvfp4_exclude_modules(full_attention_period=1)


def test_shipped_config_matches_generator():
    plan = json.loads(CONFIG.read_text())
    assert plan["schema"] == d.SCHEMA and plan["excluded_count"] == 275
    assert plan["exclude_modules"] == d.nvfp4_exclude_modules()
    assert plan["quantized"] == "routed experts only"


def test_cli(tmp_path, capsys):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(MODEL))
    assert d.main(["targets", "--config", str(cfg)]) == 0
    assert "layers.28.linear_attn.in_proj_qkv" in capsys.readouterr().out
    out = tmp_path / "exclude.json"
    assert d.main(["exclude", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["excluded_count"] == 275
    capsys.readouterr()
    assert d.main(["qsa", "--config", str(cfg)]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["layers"] == [31, 35] and plan["routing_window"] == 2048
