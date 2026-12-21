"""Unit tests for scripts/dflash2_speculator_recipe.py (Workbook #76)."""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import dflash2_speculator_recipe as d2


def test_dpace_divisibility():
    ce = torch.zeros(1, 7)
    mask = torch.ones(1, 7)
    with pytest.raises(ValueError, match="divisible"):
        d2.dpace_position_weights(ce, mask, block_size=8)


def test_dpace_ce_loss_masks_out_of_range_targets_before_ce():
    """Masked slots may carry -1 padding; CE must not index them (w71 #49)."""
    logits = torch.randn(1, 8, 10)
    target_ids = torch.full((1, 8), -1, dtype=torch.long)
    loss_mask = torch.zeros(1, 8, dtype=torch.float32)
    pos_idx = torch.arange(8).unsqueeze(0)
    loss, _stats = d2.dflash2_dpace_ce_loss(logits, target_ids, loss_mask, pos_idx)
    assert torch.isfinite(loss).item()


def test_dpace_monotone_under_high_confidence():
    ce = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]])
    mask = torch.ones(1, 8)
    w = d2.dpace_position_weights(ce, mask, block_size=8, dpace_alpha=0.5)
    assert w.shape == ce.shape
    assert (w[:, 0] > w[:, -1]).all()


def test_default_tap_layers_include_last_when_requested():
    ids = d2.resolve_tap_layer_ids(None, 48, include_last_layer=True)
    assert 48 in ids
    assert ids == sorted(ids)


def test_explicit_tap_layers_emit_verbatim_for_speculators_cli():
    ids = d2.resolve_tap_layer_ids([4, 24, 44], 48, include_last_layer=True)
    assert ids == [4, 24, 44]
    r = d2.DFlash2TrainRecipe(
        tap_layer_ids=[4, 24, 44], verifier_num_hidden_layers=48
    )
    argv = r.speculators_cli_argv(data_path="/data", save_path="/out")
    i = argv.index("--target-layer-ids")
    assert argv[i + 1 : i + 4] == ["4", "24", "44"]


def test_fp8_ignore_covers_dflash2_modules():
    names = [
        "model.layers.0.attention_conv.kernel_projection.weight",
        "model.layers.1.mlp_conv.kernel_projection.weight",
        "selector.hidden_projection.weight",
        "selector.predecessor_codebook",
        "model.norm.weight",
        "model.layers.0.self_attn.q_proj.weight",
    ]
    keep = {n: d2.module_keeps_bf16(n) for n in names}
    assert keep[names[0]] and keep[names[1]] and keep[names[2]]
    assert keep[names[3]] and keep[names[4]]
    assert not keep[names[5]]


def test_muon_groups_split_dim():
    mod = nn.Sequential(nn.Linear(4, 4), nn.LayerNorm(4))
    groups = d2.muon_param_groups(mod.named_parameters())
    algos = {g["algorithm"] for g in groups}
    assert algos == {"muon", "adamw"}
    assert groups[0]["lr"] == pytest.approx(d2.DEFAULT_MUON_LR)


def test_recipe_validate_and_cli():
    r = d2.DFlash2TrainRecipe(tap_layer_ids=[2, 18, 33], verifier_num_hidden_layers=36)
    r.validate()
    argv = r.speculators_cli_argv(data_path="/data", save_path="/out")
    assert "--muon-lr" in argv and argv[argv.index("--muon-lr") + 1] == str(d2.DEFAULT_MUON_LR)
    assert "--per-position-loss-weight" in argv
    ti = argv.index("--target-layer-ids")
    assert argv[ti + 1 : ti + 4] == ["2", "18", "33"]


def test_recipe_rejects_kl_with_dpace():
    r = d2.DFlash2TrainRecipe(loss_fn="kl_div")
    with pytest.raises(ValueError, match="ce"):
        r.validate()


def test_preset_selfforge_3_layers():
    r = d2._recipe_for_target("selfforge-35b")
    assert r.draft_num_layers == 3
    assert r.muon_lr == 3e-3
    assert r.draft_param_budget == 385_000_000
    assert r.verifier_num_hidden_layers == 40
    assert r.resolved_tap_layers() == [4, 20, 36]
    r.validate()


def test_selfforge_35b_yaml_and_gen6_preset_match_40_layer_qwen4():
    import ast

    cfg_path = Path(__file__).parent.parent / "configs" / "dflash2-selfforge-35b-3l.yaml"
    cfg: dict[str, object] = {}
    for raw in cfg_path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        k, v = line.split(":", 1)
        try:
            cfg[k.strip()] = ast.literal_eval(v.strip())
        except (SyntaxError, ValueError):
            cfg[k.strip()] = v.strip()

    assert cfg["verifier_num_hidden_layers"] == 40
    assert cfg["tap_layer_ids"] == [4, 20, 36]
    assert all(0 <= t < 40 for t in cfg["tap_layer_ids"])

    for recipe in (d2.DFlash2TrainRecipe(), d2._recipe_for_target("selfforge-35b"), d2._recipe_for_target("gen6")):
        assert recipe.verifier_num_hidden_layers == 40
        if recipe.tap_layer_ids is not None:
            assert recipe.resolved_tap_layers() == [4, 20, 36]
            assert all(0 <= t < 40 for t in recipe.resolved_tap_layers())


def test_mtp_draft_inventory_is_31_tensors():
    names = d2.mtp_draft_tensor_names()
    assert len(names) == d2.MTP_DRAFT_TENSOR_COUNT == 31
    assert len(set(names)) == 31
    # Muon-trained draft: every 2D projection is a muon-group param, while
    # norms/embeddings stay in the adamw group or the BF16 ignore list
    assert "mtp.hidden_projection.weight" in names
    assert "mtp.0.attn_norm.weight" in names
    # HF-side BF16 keep-list covers the same draft surfaces (RC-Muon trained)
    assert d2.module_keeps_bf16("draft.layers.0.input_layernorm.weight")
    assert d2.module_keeps_bf16("draft.hidden_norm.weight")
    assert d2.module_keeps_bf16("draft.hidden_projection.weight")
    assert not d2.module_keeps_bf16("draft.layers.0.self_attn.q_proj.weight")


def test_mtp_draft_inventory_scales_with_depth():
    assert len(d2.mtp_draft_tensor_names(1)) == 13
    assert len(d2.mtp_draft_tensor_names(4)) == 40


def test_recipe_rc_muon_flag_emits_optimizer_block_and_cli():
    """Workbook #190: optimizer="rc_muon" validates, emits its knobs, and
    reaches the speculators argv."""
    r = d2.DFlash2TrainRecipe(
        optimizer="rc_muon", rc_muon_mu="one", rc_muon_m_ref=4096.0,
        tap_layer_ids=[2, 18, 33], verifier_num_hidden_layers=36,
    )
    r.validate()
    opt = r.to_speculators_yaml_dict()["optimizer"]
    assert opt["optimizer"] == "rc_muon"
    assert opt["rc_muon"] == {"m_ref": 4096.0, "mu": "one"}
    argv = r.speculators_cli_argv(data_path="/data", save_path="/out")
    assert argv[argv.index("--optimizer") + 1] == "rc_muon"
    assert argv[argv.index("--rc-muon-mu") + 1] == "one"
    assert argv[argv.index("--rc-muon-m-ref") + 1] == "4096.0"


def test_recipe_rc_muon_defaults_to_first_batch_anchor_and_sqrt_clock():
    r = d2.DFlash2TrainRecipe(optimizer="rc_muon")
    r.validate()
    opt = r.to_speculators_yaml_dict()["optimizer"]
    assert opt["rc_muon"] == {"m_ref": None, "mu": "sqrt"}
    argv = r.speculators_cli_argv(data_path="/data", save_path="/out")
    assert "--rc-muon-m-ref" not in argv  # deferred anchor emits no flag
    assert argv[argv.index("--rc-muon-mu") + 1] == "sqrt"


def test_recipe_rejects_bad_optimizer_and_rc_muon_knobs():
    with pytest.raises(ValueError, match="muon or rc_muon"):
        d2.DFlash2TrainRecipe(optimizer="sgd").validate()
    with pytest.raises(ValueError, match="rc_muon_mu"):
        d2.DFlash2TrainRecipe(optimizer="rc_muon", rc_muon_mu="bogus").validate()
    with pytest.raises(ValueError, match="rc_muon_m_ref"):
        d2.DFlash2TrainRecipe(optimizer="rc_muon", rc_muon_m_ref=0.0).validate()
    # muon stays valid and emits no rc_muon block
    r = d2.DFlash2TrainRecipe()
    r.validate()
    assert "rc_muon" not in r.to_speculators_yaml_dict()["optimizer"]
