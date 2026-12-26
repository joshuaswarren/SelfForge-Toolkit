"""Unit tests for scripts/dflash2_speculator_recipe.py (Workbook #76)."""
import math
import re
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


# --- KV bridge (Halo winner transfer #5) --------------------------------


def test_normalized_kv_mse_is_scale_free():
    t = torch.randn(5, 8)
    assert d2.normalized_kv_mse(3 * t, t) < 1e-10
    assert d2.normalized_kv_mse(-t, t) > 0.4


def test_forward_kl_zero_at_teacher_and_masked():
    z = torch.randn(6, 7)
    p = torch.softmax(z, dim=-1)
    assert float(d2.forward_kl(p, z)) < 1e-5
    mask = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    q = torch.log_softmax(z, dim=-1)
    rows = (p * (torch.log(p.clamp_min(1e-12)) - q)).sum(dim=-1)
    assert float(d2.forward_kl(p, z, loss_mask=mask)) == pytest.approx(float(rows[:3].mean()))


def test_kv_bridge_loss_combines_terms_with_mask():
    torch.manual_seed(0)
    t_len, vocab, d = 8, 12, 6
    p = torch.softmax(torch.randn(t_len, vocab), dim=-1)
    logits = torch.randn(t_len, vocab)
    k_target = torch.randn(t_len, d)
    v_target = torch.randn(t_len, d)
    k_hat = k_target + 0.05 * torch.randn(t_len, d)
    v_hat = v_target + 0.05 * torch.randn(t_len, d)
    mask = torch.ones(t_len)
    mask[0] = 0
    loss, stats = d2.dflash2_kv_bridge_loss(
        p, logits, k_hat, k_target, v_hat, v_target, mask
    )
    assert stats["token_count"] == t_len - 1
    assert stats["loss"] == pytest.approx(stats["kl"] + stats["kv_mse"])
    assert float(loss) == pytest.approx(stats["loss"])
    # weights shift the total but not the per-term stats
    loss2, _ = d2.dflash2_kv_bridge_loss(
        p, logits, k_hat, k_target, v_hat, v_target, mask,
        kl_weight=2.0, kv_mse_weight=0.0,
    )
    assert float(loss2) == pytest.approx(2 * stats["kl"])


def test_kv_bridge_off_by_default_and_yaml_clean():
    r = d2.DFlash2TrainRecipe()
    r.validate()
    assert not r.kv_bridge
    assert "kv_bridge" not in r.to_speculators_yaml_dict()["selfforge_extensions"]
    argv = r.speculators_cli_argv(data_path="/d", save_path="/o")
    assert "--kv-bridge-rank" not in argv
    assert "resolved_kv_bridge_tap_layer_ids" not in r.to_dict()


def test_kv_bridge_recipe_emits_yaml_dict_and_argv():
    r = d2.DFlash2TrainRecipe(
        kv_bridge=True,
        tap_layer_ids=[4, 20, 36],
        verifier_num_hidden_layers=40,
    )
    r.validate()
    ext = r.to_speculators_yaml_dict()["selfforge_extensions"]["kv_bridge"]
    assert ext["rank"] == d2.DEFAULT_KV_BRIDGE_RANK == 64
    assert ext["tap_layer_ids"] == ["4", "20", "36"]
    assert r.to_dict()["resolved_kv_bridge_tap_layer_ids"] == [4, 20, 36]
    argv = r.speculators_cli_argv(data_path="/d", save_path="/o")
    assert argv[argv.index("--kv-bridge-rank") + 1] == "64"
    i = argv.index("--kv-bridge-tap-layer-ids")
    assert argv[i + 1 : i + 4] == ["4", "20", "36"]


def test_kv_bridge_custom_taps_and_validation():
    r = d2.DFlash2TrainRecipe(
        kv_bridge=True,
        kv_bridge_tap_layer_ids=[8, 16],
        verifier_num_hidden_layers=40,
    )
    assert r.resolved_kv_bridge_tap_layers() == [8, 16]
    r.validate()
    with pytest.raises(ValueError, match="rank"):
        d2.DFlash2TrainRecipe(kv_bridge=True, kv_bridge_rank=0).validate()
    with pytest.raises(ValueError, match="> 0"):
        d2.DFlash2TrainRecipe(
            kv_bridge=True, kv_bridge_kl_weight=0.0, kv_bridge_mse_weight=0.0
        ).validate()
    with pytest.raises(ValueError):
        d2.DFlash2TrainRecipe(
            kv_bridge=True,
            kv_bridge_tap_layer_ids=[99],
            verifier_num_hidden_layers=40,
        ).validate()


def test_kv_bridge_tensor_names_auxiliary_not_draft():
    names = d2.kv_bridge_tensor_names([(0, 4), (2, 36)])
    assert names == [
        "mtp.kv_bridge.0.4.k_down.weight",
        "mtp.kv_bridge.0.4.k_up.weight",
        "mtp.kv_bridge.0.4.v_down.weight",
        "mtp.kv_bridge.0.4.v_up.weight",
        "mtp.kv_bridge.2.36.k_down.weight",
        "mtp.kv_bridge.2.36.k_up.weight",
        "mtp.kv_bridge.2.36.v_down.weight",
        "mtp.kv_bridge.2.36.v_up.weight",
    ]
    draft_names = set(d2.mtp_draft_tensor_names())
    assert not draft_names.intersection(names)


def test_fusespec_replaces_dpace_and_keeps_the_head_out_of_fp8():
    r = d2._recipe_for_target("selfforge-35b")
    r.fusespec = d2.fusespec_lib.FuseSpecOptions()
    y = r.to_speculators_yaml_dict()
    assert y["loss"] == {"loss_fn": "fusespec"}
    ext = y["selfforge_extensions"]
    assert ext["fusespec"]["bigram_head"]["dtype"] == "float32"
    patterns = [re.compile(p) for p in ext["fp8_block_bf16_ignore"]]
    assert d2.module_keeps_bf16("bigram_head.proj_out.weight", patterns)
    assert not d2.module_keeps_bf16("bigram_head.proj_out.weight")
    argv = r.speculators_cli_argv(data_path="d", save_path="s")
    assert argv[argv.index("--loss-fn") + 1] == "fusespec"
    assert not {"--dpace-alpha", "--per-position-loss-weight"} & set(argv)


def test_fusespec_options_are_validated_by_the_recipe():
    r = d2._recipe_for_target("selfforge-35b")
    r.fusespec = d2.fusespec_lib.FuseSpecOptions(draft_lora_rank=512)
    with pytest.raises(ValueError, match="draft_lora_rank"):
        r.validate()


def test_fusespec_demo_skips_the_anchor_slot(capsys):
    assert d2.main(["--fusespec", "--demo-loss"]) == 0
    assert "'supervised_slots': 56.0" in capsys.readouterr().out  # 8-wide blocks, 7 drafts


# ------------------------------------------------------- looped-verifier taps

GLM_54 = dict(loop_prelude_layers=26, loop_layers=28, loop_cycles=2, loop_coda_layers=24)


def _looped(**kw):
    r = d2.DFlash2TrainRecipe(verifier_num_hidden_layers=78, tap_layer_ids=[82, 88, 94, 100, 106], **kw)
    r.validate()
    return r


def test_glm_54_taps_are_execution_slots():
    r = _looped(**GLM_54)
    assert r.effective_layers == 82
    assert r.resolved_tap_layers() == [82, 88, 94, 100, 106]
    assert r.to_dict()["resolved_tap_layer_ids"] == [82, 88, 94, 100, 106]


def test_glm_loop_taps_span_coda_to_pre_norm():
    assert d2.glm_loop_taps(82, 24) == [82, 88, 94, 100, 106]
    with pytest.raises(ValueError, match="4 coda layers"):
        d2.glm_loop_taps(82, 3)


def test_glm_loop_taps_single_count():
    # count=1 has no intervals to space over; it must not divide by
    # count - 1 = 0. The single tap sits at the committed loop output.
    assert d2.glm_loop_taps(82, 24, count=1) == [82]
    assert d2.glm_loop_taps(82, 0, count=1) == [82]


@pytest.mark.parametrize("count", [0, -1, -5])
def test_glm_loop_taps_count_below_one_refused(count):
    # count <= 0 used to fall through to `coda_layers / (count - 1)`
    # and either crash (ZeroDivisionError at count=1) or silently
    # return an empty tap list (count <= 0).
    with pytest.raises(ValueError, match="tap count"):
        d2.glm_loop_taps(82, 24, count=count)


@pytest.mark.parametrize("tap", [81, 107])
def test_a_tap_outside_the_coda_is_refused(tap):
    r = d2.DFlash2TrainRecipe(verifier_num_hidden_layers=78, tap_layer_ids=[82, tap], **GLM_54)
    with pytest.raises(ValueError, match="must run from"):
        r.validate()


def test_looped_regions_must_add_up_to_the_physical_layers():
    r = d2.DFlash2TrainRecipe(verifier_num_hidden_layers=77, tap_layer_ids=[82], **GLM_54)
    with pytest.raises(ValueError, match="add up"):
        r.validate()


def test_partial_loop_regions_are_refused():
    r = d2.DFlash2TrainRecipe(verifier_num_hidden_layers=78, tap_layer_ids=[82], loop_cycles=2)
    with pytest.raises(ValueError, match="or none"):
        r.effective_layers


def test_a_looped_verifier_needs_explicit_taps():
    r = d2.DFlash2TrainRecipe(verifier_num_hidden_layers=78, **GLM_54)
    with pytest.raises(ValueError, match="82, 88, 94, 100, 106"):
        r.resolved_tap_layers()


def test_physical_taps_are_unchanged_when_no_loop_is_declared():
    r = d2._recipe_for_target("selfforge-35b")
    r.validate()
    assert r.effective_layers is None
    assert r.resolved_tap_layers() == [4, 20, 36]


# ---------------------------------------------------------------- OmegaLoop
def test_mtp_position_weights_decay_front_loaded():
    w = d2.mtp_position_weights(8)
    assert len(w) == 8
    assert w[0] == 1.0
    assert w[0] > w[-1]
    assert w[1] == pytest.approx(math.exp(-1 / 7.0))


@pytest.mark.parametrize("bad", [0, -1, 2.5, True, "8"])
def test_mtp_position_weights_refuses_bad_block(bad):
    with pytest.raises(ValueError):
        d2.mtp_position_weights(bad)


def test_mtp_position_weights_refuses_bad_decay():
    for bad in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            d2.mtp_position_weights(8, decay=bad)


def test_omegaloop_mtp_loss_finite_and_front_weighted():
    torch.manual_seed(0)
    b, m, v = 4, 8, 32
    logits = torch.randn(b, m, v)
    targets = torch.randint(0, v, (b, m))
    teacher = torch.softmax(torch.randn(b, m, v), dim=-1)
    loss, stats = d2.omegaloop_mtp_loss(logits, targets, teacher)
    assert torch.isfinite(loss).item()
    assert stats["weight_sum"] == pytest.approx(sum(math.exp(-j / 7.0) for j in range(m)))
    # matching the teacher is the loss floor: q=p zeroes the L1 term, and a
    # teacher concentrated on the targets keeps the CE term near zero, while
    # a uniform drafter pays both
    teacher = torch.full((b, m, v), 1e-3)
    teacher.scatter_(-1, targets.unsqueeze(-1), 0.9)
    teacher = teacher / teacher.sum(-1, keepdim=True)
    loss_perfect, stats_perfect = d2.omegaloop_mtp_loss(teacher.log(), targets, teacher)
    assert stats_perfect["l1_mean"] == pytest.approx(0.0, abs=1e-5)
    loss_uniform, _ = d2.omegaloop_mtp_loss(torch.zeros(b, m, v), targets, teacher)
    assert loss_perfect.item() < loss_uniform.item()


def test_omegaloop_mtp_loss_refuses_grad_teacher():
    """Stop-gradient: a teacher that still tracks grad leaks MTP loss into the
    backbone — refuse instead of silently corrupting the frozen trunk."""
    logits = torch.randn(2, 4, 8)
    targets = torch.randint(0, 8, (2, 4))
    teacher = torch.softmax(torch.randn(2, 4, 8), dim=-1).requires_grad_()
    with pytest.raises(ValueError, match="stop-gradient|detach"):
        d2.omegaloop_mtp_loss(logits, targets, teacher)


def test_omegaloop_mtp_loss_shape_guards():
    logits = torch.randn(2, 4, 8)
    targets = torch.randint(0, 8, (2, 4))
    teacher = torch.softmax(torch.randn(2, 4, 8), dim=-1)
    with pytest.raises(ValueError):
        d2.omegaloop_mtp_loss(torch.randn(4, 8), targets, teacher)
    with pytest.raises(ValueError):
        d2.omegaloop_mtp_loss(logits, torch.randint(0, 8, (2, 3)), teacher)
    with pytest.raises(ValueError):
        d2.omegaloop_mtp_loss(logits, targets, torch.softmax(torch.randn(2, 5, 8), -1))


@pytest.mark.parametrize("bad_target", [-100, -1, 8, 99])
def test_omegaloop_mtp_loss_refuses_negative_and_oob_targets(bad_target):
    """Negative target IDs (such as -100 ignore tokens) must fail closed instead
    of being clamped to token 0 and training CE on token 0."""
    logits = torch.randn(2, 4, 8)
    targets = torch.randint(0, 8, (2, 4))
    targets[1, 2] = bad_target
    teacher = torch.softmax(torch.randn(2, 4, 8), dim=-1)
    with pytest.raises(ValueError, match="target_ids must lie in"):
        d2.omegaloop_mtp_loss(logits, targets, teacher)


def test_omegaloop_mtp_loss_target_dtype_guards():
    logits = torch.randn(2, 4, 8)
    teacher = torch.softmax(torch.randn(2, 4, 8), dim=-1)
    targets_i64 = torch.randint(0, 8, (2, 4), dtype=torch.int64)
    loss_i64, _ = d2.omegaloop_mtp_loss(logits, targets_i64, teacher)
    loss_i32, _ = d2.omegaloop_mtp_loss(logits, targets_i64.to(torch.int32), teacher)
    assert torch.allclose(loss_i64, loss_i32)
    for bad in (torch.zeros((2, 4), dtype=torch.bool), torch.zeros((2, 4), dtype=torch.float32)):
        with pytest.raises(ValueError, match="integer tensor"):
            d2.omegaloop_mtp_loss(logits, bad, teacher)


@pytest.mark.parametrize("shape", [(0, 4, 8), (2, 0, 8), (2, 4, 0)])
def test_omegaloop_mtp_loss_refuses_empty_dims(shape):
    b, m, _ = shape
    logits = torch.zeros(shape)
    targets = torch.zeros((b, m), dtype=torch.int64)
    teacher = torch.zeros(shape)
    with pytest.raises(ValueError, match="must all be >= 1"):
        d2.omegaloop_mtp_loss(logits, targets, teacher)


def test_omegaloop_mtp_loss_refuses_nonfinite_unnormalized_and_bool_scalars():
    logits = torch.randn(2, 4, 8)
    targets = torch.randint(0, 8, (2, 4))
    teacher = torch.softmax(torch.randn(2, 4, 8), dim=-1)

    bad_logits = logits.clone()
    bad_logits[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="draft_logits must be a finite"):
        d2.omegaloop_mtp_loss(bad_logits, targets, teacher)

    bad_teacher = teacher.clone()
    bad_teacher[0, 0, 0] = float("inf")
    with pytest.raises(ValueError, match="teacher_probs must be a finite"):
        d2.omegaloop_mtp_loss(logits, targets, bad_teacher)

    # Raw teacher logits (negative or unnormalized) must not slip into L1 silently
    with pytest.raises(ValueError, match="non-negative"):
        d2.omegaloop_mtp_loss(logits, targets, torch.full((2, 4, 8), -0.5))
    with pytest.raises(ValueError, match="sum to 1"):
        d2.omegaloop_mtp_loss(logits, targets, torch.full((2, 4, 8), 0.5))

    with pytest.raises(ValueError, match="mtp lambda"):
        d2.omegaloop_mtp_loss(logits, targets, teacher, lam=True)
    with pytest.raises(ValueError, match="mtp weight decay"):
        d2.omegaloop_mtp_loss(logits, targets, teacher, decay=True)


def test_first_pass_kv_context_is_enforced():
    assert d2.assert_first_pass_kv(1) == 0
    for bad in (0, 2, 4):
        with pytest.raises(ValueError, match="first-pass"):
            d2.assert_first_pass_kv(bad)


def test_default_depth_counts_are_flops_aligned():
    counts = d2.validate_loop_depth_counts((28, 16, 12, 8), 64, 2)
    assert counts == (28, 16, 12, 8)
    # 28 + 16 + 12 + 8 = 64 sequences; 28*1 + 16*2 + 12*3 + 8*4 = 128 passes
    assert sum(counts) == 64
    assert sum((k + 1) * n for k, n in enumerate(counts)) == 128


def test_depth_counts_refuse_misalignment():
    # wrong batch total
    with pytest.raises(ValueError, match="sum"):
        d2.validate_loop_depth_counts((27, 16, 12, 8), 64, 2)
    # sums to 64 but spends 124 passes, not 128
    with pytest.raises(ValueError, match="FLOPs"):
        d2.validate_loop_depth_counts((32, 16, 12, 4), 64, 2)
    # non-positive / non-int entries
    with pytest.raises(ValueError):
        d2.validate_loop_depth_counts((28, 0, 12, 8), 64, 2)
    with pytest.raises(ValueError):
        d2.validate_loop_depth_counts((28.5, 16, 12, 8), 64, 2)


def test_loop_depth_assignments_shuffles_but_keeps_counts():
    for seed in (0, 1, 2):
        depths = d2.loop_depth_assignments((28, 16, 12, 8), 64, 2, seed=seed)
        assert len(depths) == 64
        assert depths.count(1) == 28 and depths.count(2) == 16
        assert depths.count(3) == 12 and depths.count(4) == 8
    # same seed -> same shuffle; different seeds -> (almost surely) different order
    a = d2.loop_depth_assignments((28, 16, 12, 8), 64, 2, seed=7)
    b = d2.loop_depth_assignments((28, 16, 12, 8), 64, 2, seed=7)
    c = d2.loop_depth_assignments((28, 16, 12, 8), 64, 2, seed=8)
    assert a == b and a != c


def test_drafter_param_budget_and_check():
    budget = d2.mtp_drafter_param_budget(4_786_000_000)
    assert budget == int(4_786_000_000 * 0.007)
    d2.check_drafter_param_budget(33_500_000, 4_786_000_000)
    with pytest.raises(ValueError, match="budget|attention-only"):
        d2.check_drafter_param_budget(60_000_000, 4_786_000_000)
    with pytest.raises(ValueError):
        d2.mtp_drafter_param_budget(0)
    with pytest.raises(ValueError):
        d2.mtp_drafter_param_budget(1000, fraction=1.5)


def test_omegaloop_options_validate_and_yaml():
    opts = d2.OmegaLoopOptions()
    opts.validate()
    y = opts.to_yaml_dict()
    assert y["drafter"]["kv_context"] == "first-pass"
    assert y["drafter"]["stop_gradient"] is True
    assert y["drafter"]["param_fraction"] == 0.007
    assert y["drafter"]["mask_embeddings"] == 7
    assert y["stochastic_loop_training"]["depth_counts"] == [28, 16, 12, 8]


def test_omegaloop_options_refuse_deep_kv_and_disabled_stopgrad():
    with pytest.raises(ValueError):
        d2.OmegaLoopOptions(kv_context_pass=2).validate()
    with pytest.raises(ValueError):
        d2.OmegaLoopOptions(stop_gradient=False).validate()
    with pytest.raises(ValueError):
        d2.OmegaLoopOptions(loop_depth_counts=(64, 0, 0, 0)).validate()
    with pytest.raises(ValueError):
        d2.OmegaLoopOptions(mtp_lambda=1.5).validate()


def test_recipe_omegaloop_integrates_yaml_and_cli():
    recipe = d2.DFlash2TrainRecipe(tap_layer_ids=[4, 20, 36])
    recipe.omegaloop = d2.OmegaLoopOptions()
    recipe.validate()
    y = recipe.to_speculators_yaml_dict()
    assert y["selfforge_extensions"]["omegaloop"]["drafter"]["kv_context"] == "first-pass"
    argv = recipe.speculators_cli_argv(data_path="d", save_path="s")
    assert "--omegaloop-loop-depth-counts" in argv
    assert "28" in argv and "16" in argv and "12" in argv and "8" in argv
    d = recipe.to_dict()
    assert "omegaloop" in d


def test_recipe_without_omegaloop_keeps_yaml_clean():
    recipe = d2.DFlash2TrainRecipe(tap_layer_ids=[4, 20, 36])
    y = recipe.to_speculators_yaml_dict()
    assert "omegaloop" not in y["selfforge_extensions"]
    assert "omegaloop" not in recipe.to_dict()
