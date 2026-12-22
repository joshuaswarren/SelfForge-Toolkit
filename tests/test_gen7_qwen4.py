"""Qwen4 Gen-7 selection, effort sampling and gradients."""
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gen7_qwen4 as qwen  # noqa: E402
import gen7_recipe as recipe  # noqa: E402
from gen7_dryrun import load_config, validate_config  # noqa: E402

CFG = load_config(ROOT / "configs/gen7-selfforge-35b.yaml")["qwen4_lora"]
TEXT = {"model_type": "qwen4_moe_text", "num_hidden_layers": 40,
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 10}
MODEL = {"model_type": "qwen4_moe", "text_config": TEXT}


def test_language_only_full_schedule_and_bad_layouts():
    assert set(qwen.targets(MODEL)) == {
        f"model.language_model.layers.{i}.self_attn.{p}_proj"
        for i in range(3, 40, 4) for p in "qkvo"
    }
    assert qwen.targets(TEXT)[0] == "model.layers.3.self_attn.q_proj"
    for bad in ([], ["linear_attention"] * 40, ["unknown"] * 40):
        with pytest.raises(ValueError):
            qwen.targets(dict(TEXT, layer_types=bad))


def test_qsa_geometry_certifies_the_deterministic_backward_shape():
    # The Qwen4-35B-A3B trunk: 40 q heads grouped onto 8 kv heads.
    text = dict(TEXT, num_attention_heads=40, num_key_value_heads=8, hidden_size=2560)
    geom = qwen.qsa_geometry({"model_type": "qwen4_moe", "text_config": text})
    assert geom == {"q_heads": 40, "kv_heads": 8, "kv_group": 5, "head_dim": 64,
                    "routing_window": 2048}
    # head_dim is taken over hidden_size // heads when present, and a missing
    # num_key_value_heads is multi-head attention.
    geom = qwen.qsa_geometry(dict(TEXT, num_attention_heads=4, head_dim=32))
    assert geom["kv_heads"] == 4 and geom["kv_group"] == 1 and geom["head_dim"] == 32
    geom = qwen.qsa_geometry(dict(TEXT, num_attention_heads=4, hidden_size=64))
    assert geom["head_dim"] == 16
    for bad in (dict(TEXT, num_attention_heads=6, num_key_value_heads=4, hidden_size=96),
                dict(TEXT, num_attention_heads=4, hidden_size=72),   # head_dim 18, not a power of two
                dict(TEXT),                                          # no head shape at all
                dict(TEXT, num_attention_heads=4, hidden_size=65),   # 65 // 4 is 16, but 65 / 4 is not
                dict(TEXT, num_attention_heads=True, hidden_size=64),
                dict(TEXT, num_attention_heads=4, num_key_value_heads=True, hidden_size=64),
                dict(TEXT, num_attention_heads=4, head_dim=True),
                dict(TEXT, num_attention_heads=1, hidden_size=True),
                dict(TEXT, num_attention_heads=4, num_key_value_heads=8, hidden_size=64)):
        with pytest.raises(ValueError, match="deterministic QSA backward"):
            qwen.qsa_geometry(bad)


def test_qsa_window_constant_matches_the_backward_module():
    import qsa_ordered_bwd as qb
    assert qwen.QSA_ROUTING_WINDOW == qb.QSA_ROUTING_WINDOW == 2048


@pytest.mark.parametrize("key,change", [("qwen4_lora", {"rank": 64}), ("muse_route8", {"steps": 7})])
def test_dryrun_rejects_preset_drift(key, change):
    config = load_config(ROOT / "configs/gen7-selfforge-35b.yaml")
    config[key].update(change)
    failures = []
    validate_config(config, failures)
    assert len(failures) == 1 and key in failures[0]


def test_real_peft_no_router_expert_indexer_gdn_or_vision_gradients(tmp_path):
    peft = pytest.importorskip("peft")
    from transformers import (AutoModelForImageTextToText, Qwen4MoeConfig,
                              Qwen4MoeTextConfig, Qwen4MoeVisionConfig)

    text = Qwen4MoeTextConfig(
        hidden_size=128, intermediate_size=256, moe_intermediate_size=64,
        shared_expert_intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, num_experts=4, num_experts_per_tok=2,
        vocab_size=512, max_position_embeddings=256, linear_num_key_heads=2,
        linear_num_value_heads=2, linear_key_head_dim=32, linear_value_head_dim=32,
    )
    vision = Qwen4MoeVisionConfig(depth=1, hidden_size=64, out_hidden_size=128)
    model = AutoModelForImageTextToText.from_config(Qwen4MoeConfig(text_config=text, vision_config=vision))
    layer = model.model.language_model.layers[3]
    model.save_pretrained(tmp_path)
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text('{"task_id":"build"}\n')
    out = tmp_path / "lora"
    assert recipe.main(["--qwen4", "compression", "--model", str(tmp_path),
                        "--tasks", str(tasks), "--out", str(out)]) == 0
    reloaded = peft.PeftModel.from_pretrained(AutoModelForImageTextToText.from_config(model.config), out,
                                              is_trainable=True)
    model.decoy = torch.nn.Module()
    model.decoy.model = torch.nn.Module()
    model.decoy.model.language_model = torch.nn.Module()
    model.decoy.model.language_model.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(4)])
    model.decoy.model.language_model.layers[3].self_attn = torch.nn.Module()
    model.decoy.model.language_model.layers[3].self_attn.q_proj = torch.nn.Linear(128, 128)
    policy = qwen.attach(model, CFG)
    trainable = {name for name, p in policy.named_parameters() if p.requires_grad}
    assert trainable == {
        f"base_model.model.model.language_model.layers.3.self_attn.{p}_proj.lora_{ab}.default.weight"
        for p in "qkvo" for ab in "AB"
    }
    assert {n for n, p in reloaded.named_parameters() if p.requires_grad} == trainable
    assert layer.self_attn.q_proj.lora_A.default.weight.shape == (32, 128)
    layer.self_attn.q_proj(torch.randn(2, 128)).sum().backward()
    assert layer.self_attn.q_proj.lora_B.default.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in policy.parameters() if not p.requires_grad)


@pytest.mark.parametrize("mode", ["capability", "compression"])
def test_effort_plan_filters_on_prior_results_only(mode, tmp_path, capsys):
    (tmp_path / "config.json").write_text(json.dumps(MODEL))
    rows = [{"task_id": str(i), "base_passes": {"low": 3, "high": 0, "xhigh": 2}} for i in range(20)]
    rows.append({"task_id": "mixed", "base_passes": dict.fromkeys(qwen.EFFORTS, 1)})
    data = tmp_path / "tasks.jsonl"
    data.write_text("\n".join(map(json.dumps, rows)))
    assert recipe.main(["--qwen4", mode, "--model", str(tmp_path), "--tasks", str(data)]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["targets"] == list(qwen.targets(MODEL))
    pools = plan["rollouts"]
    assert [p["chat_template_kwargs"]["reasoning_effort"] for p in pools] == list(qwen.EFFORTS)
    assert [len(p["task_ids"]) for p in pools] == ([1, 3, 21] if mode == "capability" else [21] * 3)
    assert all("mixed" in p["task_ids"] for p in pools)
    assert pools == qwen.rollout_plan(CFG, mode, rows[::-1], seed=14189)
    if mode == "capability":
        with pytest.raises(ValueError, match="base_passes"):
            qwen.rollout_plan(CFG, mode, [{"task_id": "missing"}], seed=42)


@pytest.mark.parametrize("mode,budgets", [
    ("capability", [(8192, 14), (12288, 15), (24576, 21)]),
    ("compression", [(8192, 30), (16384, 30), (32768, 30)]),
])
def test_solved_only_reward_and_equal_effort_gradients(mode, budgets):
    tokens, tools = torch.tensor(budgets).T.unsqueeze(-1).unbind()
    passed = torch.tensor([[True, True, False]] * 3)
    rewards = qwen.rewards(CFG, mode, passed, tokens * torch.tensor([0.5, 2, 1]),
                           tools * torch.tensor([0.5, 2, 0]))
    torch.testing.assert_close(rewards, torch.tensor([[1., 0.8, 0.]] * 3))
    mask = torch.arange(4) < torch.tensor([1, 2, 4])[:, None, None]
    mask = mask.expand(3, 8, 4)
    policy = torch.zeros_like(mask, dtype=torch.float32, requires_grad=True)
    old = torch.zeros_like(policy, requires_grad=True)
    solved = (torch.arange(8) < 4).expand(3, 8)
    loss = qwen.grpo_loss(CFG, mode, policy, old, mask, solved, torch.zeros_like(solved, dtype=torch.long))
    loss.backward()
    assert old.grad is None
    assert policy.grad[~mask].count_nonzero() == 0
    assert (policy.grad[:, :4, 0] < 0).all() and (policy.grad[:, 4:, 0] > 0).all()
    torch.testing.assert_close(policy.grad.abs().sum((1, 2)), torch.full((3,), 1 / 3))
