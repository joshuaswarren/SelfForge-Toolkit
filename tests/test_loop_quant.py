"""Tests for scripts/loop_quant.py and the loop-aware RCO plan (WB #322)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import loop_quant as lq

DORY = {"n_input_layers": 14, "n_recurrent_layers": 24, "n_output_layers": 14,
        "n_recurrent_loops": 4}
LAYOUT = lq.LoopLayout.from_config(DORY)


# --------------------------------------------------------------------- layout

@pytest.mark.parametrize("name, block", [
    ("blk.0.attn_q.weight", "input"), ("blk.13.attn_q.weight", "input"),
    ("blk.14.attn_q.weight", "recurrent"), ("model.layers.37.mixer.q_proj.weight", "recurrent"),
    ("blk.38.ffn_up.weight", "output"), ("blk.51.ffn_up.weight", "output"),
    ("output.weight", None), ("state_update.weight", None),
])
def test_block_of_a_tensor(name, block):
    assert LAYOUT.block(name) == block


def test_layout_refuses_a_config_that_does_not_fit():
    with pytest.raises(ValueError, match="layer 52"):
        LAYOUT.block("blk.52.attn_q.weight")
    with pytest.raises(ValueError, match="n_recurrent_loops"):
        lq.LoopLayout.from_config({k: v for k, v in DORY.items() if k != "n_recurrent_loops"})
    for key in ("n_recurrent_layers", "n_recurrent_loops"):
        with pytest.raises(ValueError, match="at least 1"):
            lq.LoopLayout.from_config({**DORY, key: 0})


# ----------------------------------------------------------------- protection

@pytest.mark.parametrize("name, role", [
    # recurrent query and output projections: llama.cpp and Hugging Face names
    ("blk.14.attn_q.weight", "recurrent"), ("blk.20.attn_output.weight", "recurrent"),
    ("blk.20.ssm_out.weight", "recurrent"),
    ("model.layers.20.mixer.q_proj.weight", "recurrent"),
    ("model.layers.20.mixer.o_proj.weight", "recurrent"),
    ("model.layers.20.mixer.out_proj.weight", "recurrent"),
    ("model.layers.20.self_attn.q_proj.weight", "recurrent"),
    # the same projections outside the loop
    ("blk.13.attn_q.weight", None), ("blk.38.attn_output.weight", None),
    # recurrent tensors NVIDIA's search left mostly at 4-bit
    ("blk.20.attn_v.weight", None), ("blk.20.ffn_down.weight", None),
    ("model.layers.20.mixer.v_proj.weight", None),
    # tensors that steer the loop, wherever they live
    ("blk.20.loop_gate.weight", "control"), ("blk.40.loop_adapter_up.weight", "control"),
    ("model.layers.40.loop_conditioning.up_proj.weight", "control"),
    ("loop_input_mix.weight", "control"), ("state_update.weight", "control"),
    ("model.loop_seam.exit_gate.weight", "control"),
    ("model.loop_conditioner.mlp.0.weight", "control"),
    ("model.state_update.proj.weight", "control"),
    # near misses
    ("blk.20.attn_q_norm.weight", None), ("output.weight", None),
])
def test_protection_roles(name, role):
    assert lq.protection(name, LAYOUT) == role


# -------------------------------------------------------------------- imatrix

def counts(recurrent=4.0, layers=range(52)):
    return {f"blk.{i}.{leaf}.weight": 1000.0 * (recurrent if 14 <= i < 38 else 1)
            for i in layers for leaf in ("attn_q", "ffn_down")}


def test_imatrix_collected_at_full_depth_passes():
    assert lq.imatrix_problems(counts(), LAYOUT) == []


def test_imatrix_collected_at_one_loop_is_refused():
    problems = lq.imatrix_problems(counts(recurrent=1.0), LAYOUT)
    assert len(problems) == 1 and "1.00 passes" in problems[0] and "expected 4.00" in problems[0]


def test_mixed_depth_calibration_states_its_average():
    mixed = counts(recurrent=2.5)
    assert lq.imatrix_problems(mixed, LAYOUT, passes=2.5) == []
    assert lq.imatrix_problems(mixed, LAYOUT)


def test_one_short_layer_is_named():
    data = counts()
    data["blk.20.attn_q.weight"] = 1000.0
    problems = lq.imatrix_problems(data, LAYOUT)
    assert len(problems) == 1 and "blk.20.attn_q.weight" in problems[0]


def test_missing_layers_and_missing_reference_are_refused():
    gap = lq.imatrix_problems(counts(layers=[i for i in range(52) if i != 30]), LAYOUT)
    assert gap == ["no imatrix data for recurrent layers [30]"]
    only_loop = lq.imatrix_problems(counts(layers=range(14, 38)), LAYOUT)
    assert only_loop == ["no imatrix data outside the recurrent block to compare with"]


def test_expert_and_control_counts_are_not_compared():
    data = counts()
    data["blk.20.ffn_down_exps.weight"] = 7.0   # experts see only their routed tokens
    data["blk.20.loop_gate.weight"] = 3.0       # runs once per loop, not per token
    assert lq.imatrix_problems(data, LAYOUT) == []


def test_reads_counts_from_a_gguf_imatrix_and_the_cli_exit_codes(tmp_path, capsys):
    gguf = pytest.importorskip("gguf")
    np = pytest.importorskip("numpy")
    config = tmp_path / "config.json"
    config.write_text(json.dumps(DORY))

    def write(path, data):
        writer = gguf.GGUFWriter(str(path), "imatrix")
        for name, value in data.items():
            writer.add_tensor(f"{name}.in_sum2", np.ones(4, dtype=np.float32))
            writer.add_tensor(f"{name}.counts", np.array([value], dtype=np.float32))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

    good, shallow = tmp_path / "good.gguf", tmp_path / "shallow.gguf"
    write(good, counts())
    write(shallow, counts(recurrent=1.0))
    assert lq.load_imatrix_counts(good) == counts()
    args = ["--config", str(config), "--imatrix"]
    assert lq.main([*args, str(good)]) == 0
    assert lq.main([*args, str(shallow)]) == 1
    assert "expected 4.00" in capsys.readouterr().out


# -------------------------------------------------------------------- planner

def manifest():
    rows = [{"name": "output.weight", "numel": 256 * 64, "shape": [256, 64]}]
    for i in range(52):
        for leaf, rows_ in (("attn_q", 16), ("attn_v", 16), ("ffn_down", 128)):
            rows.append({"name": f"blk.{i}.{leaf}.weight", "numel": 256 * rows_,
                         "shape": [256, rows_]})
        rows.append({"name": f"blk.{i}.attn_norm.weight", "numel": 256, "shape": [256]})
    return rows


def test_plan_without_a_layout_is_unchanged():
    pytest.importorskip("torch")
    import rco_recipe
    plan = rco_recipe.make_plan(manifest(), 3.0)
    assert "loop_protected" not in plan
    assert "Q8_0" not in plan["counts"]


def test_plan_protects_the_loop_inside_the_same_size_budget():
    pytest.importorskip("torch")
    import rco_recipe
    plain = rco_recipe.make_plan(manifest(), 3.0)
    plan = rco_recipe.make_plan(manifest(), 3.0, layout=LAYOUT)
    protected = {f"blk.{i}.attn_q.weight" for i in range(14, 38)}
    assert set(plan["loop_protected"]) == protected
    assert {plan["assignment"][n] for n in protected} == {"Q8_0"}
    assert plan["counts"]["Q8_0"] == 24
    assert plan["quantizable_tensors"] == plain["quantizable_tensors"]
    assert plan["bpw_actual"] == pytest.approx(3.0, abs=0.01)
    assert plan["estimated_tensor_bytes"] == pytest.approx(plain["estimated_tensor_bytes"], rel=0.01)
    assert not protected & set(plan["imatrix_required"])
    lines = rco_recipe.tensor_type_lines(plan)
    assert r"^blk\.20\.attn_q\.weight$=q8_0" in lines


def test_plan_leaves_conv1d_alone_because_llama_quantize_does():
    """llama-quant.cpp skips every ssm_conv1d tensor, so a planned type would be ignored
    and its bits would be missing from the budget."""
    pytest.importorskip("torch")
    import rco_recipe
    conv = {"name": "blk.20.ssm_conv1d.weight", "numel": 4 * 3072, "shape": [4, 1, 3072]}
    plan = rco_recipe.make_plan([*manifest(), conv], 3.0, layout=LAYOUT)
    assert plan["pinned"][conv["name"]] == "F16"
    assert conv["name"] not in plan["assignment"]


def test_plan_says_when_protection_does_not_fit():
    pytest.importorskip("torch")
    import rco_recipe
    with pytest.raises(ValueError, match="24 loop tensors at Q8_0"):
        rco_recipe.make_plan(manifest(), 2.1, layout=LAYOUT)


def test_plan_refuses_a_layout_that_protects_nothing():
    pytest.importorskip("torch")
    import rco_recipe
    rows = [r for r in manifest() if "attn_q" not in r["name"]]
    with pytest.raises(ValueError, match="no loop tensors"):
        rco_recipe.make_plan(rows, 3.0, layout=LAYOUT)


def test_cli_reads_the_model_config(tmp_path):
    pytest.importorskip("torch")
    import rco_recipe
    (tmp_path / "m.json").write_text(json.dumps(manifest()))
    (tmp_path / "config.json").write_text(json.dumps(DORY))
    out = tmp_path / "plan.json"
    assert rco_recipe.main(["plan", "--manifest", str(tmp_path / "m.json"), "--bpw", "3.0",
                            "--loop-config", str(tmp_path / "config.json"),
                            "--plan-json", str(out)]) == 0
    assert len(json.loads(out.read_text())["loop_protected"]) == 24


# ------------------------------------------------------------------ glm_loop

GLM = {"model_type": "glm_loop", "text_config": {
    "model_type": "glm_loop_text", "num_hidden_layers": 78,
    "loop_prelude_layers": 26, "loop_layers": 28, "loop_cycles": 2,
    "loop_coda_layers": 24}}
GLM_LAYOUT = lq.LoopLayout.from_config(GLM)


def test_glm_loop_config_names_the_regions():
    assert GLM_LAYOUT.input_layers == 26 and GLM_LAYOUT.recurrent_layers == 28
    assert GLM_LAYOUT.output_layers == 24 and GLM_LAYOUT.loops == 2
    assert GLM_LAYOUT.block("model.language_model.layers.25.input_layernorm.weight") == "input"
    assert GLM_LAYOUT.block("model.language_model.layers.26.input_layernorm.weight") == "recurrent"
    assert GLM_LAYOUT.block("model.language_model.layers.53.mlp.experts.0.down_proj.weight") == "recurrent"
    assert GLM_LAYOUT.block("model.language_model.layers.54.input_layernorm.weight") == "output"


@pytest.mark.parametrize("config", [
    {"model_type": "glm_loop", "text_config": {k: v for k, v in GLM["text_config"].items() if k != "loop_cycles"}},
    {"model_type": "glm_loop", "text_config": {**GLM["text_config"], "loop_cycles": 0}},
    {"model_type": "glm_loop", "text_config": {**GLM["text_config"], "num_hidden_layers": 77}},
    {"model_type": "glm_loop", "text_config": {k: v for k, v in GLM["text_config"].items() if k != "loop_layers"}},
])
def test_glm_loop_config_is_validated(config):
    with pytest.raises(ValueError):
        lq.LoopLayout.from_config(config)


def test_gate_names_with_digits_are_control():
    # zai-org/GLM-5.4 model.safetensors.index.json; loop_[a-z_]+ missed these
    for name in ("loop_region_gate_1_0.weight", "loop_region_gate_1_1.bias",
                 "model.language_model.loop_damp_gates.0.weight"):
        assert lq.protection(name, GLM_LAYOUT) == "control"


def test_indexer_norm_and_router_bias_are_control():
    steer = [
        "model.language_model.layers.30.self_attn.indexer.k_norm.weight",
        "model.language_model.layers.30.self_attn.indexer.k_norm.bias",
        "model.language_model.layers.30.self_attn.indexer.weights_proj.weight",
        "model.language_model.layers.30.mlp.gate.e_score_correction_bias",
        "model.language_model.layers.30.mlp.gate.weight",
        "model.language_model.layers.0.mlp.gate.e_score_correction_bias",  # prelude too
    ]
    for name in steer:
        assert lq.protection(name, GLM_LAYOUT) == "control", name
    # the experts' own projections stay with the planner
    assert lq.protection("model.language_model.layers.30.mlp.experts.0.gate_proj.weight", GLM_LAYOUT) is None
    assert lq.protection("model.language_model.layers.30.mlp.shared_experts.gate_proj.weight", GLM_LAYOUT) is None


def test_control_counts_leave_the_depth_comparison():
    data = {f"model.language_model.layers.{i}.self_attn.q_a_proj.weight": 2.0 * 1000
            for i in range(26, 54)}
    data.update({f"model.language_model.layers.{i}.self_attn.q_a_proj.weight": 1000.0
                 for i in (*range(26), *range(54, 78))})
    data["model.language_model.layers.30.mlp.gate.e_score_correction_bias"] = 5.0
    data["loop_region_gate_1_0.weight"] = 6.0
    assert lq.imatrix_problems(data, GLM_LAYOUT) == []


def test_dory_layout_still_works():
    assert lq.LoopLayout.from_config(DORY).block("blk.20.attn_q.weight") == "recurrent"
