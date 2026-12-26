"""Qwen4 Gen-7 selection, effort sampling and gradients."""
import json
import sys
from pathlib import Path

import pytest
import torch
import yaml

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
    resumed = qwen.load(AutoModelForImageTextToText.from_config(model.config), CFG, out)
    assert {n for n, p in resumed.named_parameters() if p.requires_grad} == {
        n for n, p in reloaded.named_parameters() if p.requires_grad}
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


def _batch(lengths, seed=0):
    """Random clipped log-ratios, mixed passes and tool counts for [3, 8] rollout lengths."""
    rng = torch.Generator().manual_seed(seed)
    lengths = torch.as_tensor(lengths).expand(3, 8)
    mask = torch.arange(int(lengths.max())) < lengths.unsqueeze(-1)
    old = -torch.rand(mask.shape, generator=rng)
    logp = (old + 0.6 * torch.rand(mask.shape, generator=rng) - 0.3).requires_grad_()
    passed = (torch.arange(8) + torch.arange(3)[:, None]) % 3 > 0
    tools = torch.randint(0, 40, (3, 8), generator=rng)
    return logp, old, mask, passed, tools


def _token_losses(batch, effort):
    """Every generated token's clipped loss at one effort, from the textbook formula."""
    logp, old, mask, passed, tools = batch
    reward = qwen.rewards(CFG, "compression", passed, mask.sum(-1), tools)[effort]
    adv = (reward - reward.mean()) / (reward.std(unbiased=False) + 1e-6)
    out = []
    for i in range(8):
        ratio = (logp[effort, i] - old[effort, i])[mask[effort, i]].exp()
        out.append(-torch.minimum(ratio * adv[i], ratio.clamp(0.8, 1.2) * adv[i]))
    return torch.cat(out)


UNEVEN = [[1, 2, 3, 4, 5, 6, 7, 9], [8, 3, 12, 5, 9, 4, 10, 6], [30, 11, 25, 8, 40, 19, 13, 22]]


def test_effort_weights_balance_cap_and_skip_absent_efforts():
    w = qwen.effort_weights
    torch.testing.assert_close(w(torch.tensor([10, 10, 10]), 3), torch.ones(3))
    # 100 tokens, 3 efforts: 100/270, 100/27 = 3.7 and 100/3 = 33.3, the last two capped.
    torch.testing.assert_close(w(torch.tensor([90, 9, 1]), 3), torch.tensor([100 / 270, 3., 3.]))
    torch.testing.assert_close(w(torch.tensor([90, 9, 1]), 1e9), torch.tensor([100 / 270, 100 / 27, 100 / 3]))
    # K counts only the efforts present in the step.
    torch.testing.assert_close(w(torch.tensor([10, 0, 30]), 3), torch.tensor([2., 0., 40 / 60]))
    for bad in ([0, 0, 0], [5, -1, 5]):
        with pytest.raises(ValueError, match="trained tokens"):
            w(torch.tensor(bad), 3)


def test_loss_is_the_mean_of_one_token_mean_per_effort():
    batch = _batch(UNEVEN)
    loss = qwen.grpo_loss(CFG, "compression", *batch)
    means = torch.stack([_token_losses(batch, e).mean() for e in range(3)])
    torch.testing.assert_close(loss, means.mean())
    # Not the step's token mean, which xhigh would dominate, nor the mean over rollouts.
    step_mean = torch.cat([_token_losses(batch, e) for e in range(3)]).mean()
    assert abs(loss - step_mean) > 1e-3


def test_cap_limits_a_thin_effort_and_leaves_the_others_alone():
    lengths = torch.tensor([1, 40, 60])[:, None]  # low has 8 of 808 tokens: 808 / 24 = 33.7, capped at 3
    batch = _batch(lengths)
    loss = qwen.grpo_loss(CFG, "compression", *batch)
    means = [_token_losses(batch, e).mean() for e in range(3)]
    torch.testing.assert_close(loss, 3 * 8 / 808 * means[0] + (means[1] + means[2]) / 3)
    capped, = torch.autograd.grad(loss, batch[0])
    uncapped, = torch.autograd.grad(
        qwen.grpo_loss({**CFG, "effort_weight_cap": 1e9}, "compression", *batch), batch[0])
    torch.testing.assert_close(capped[1:], uncapped[1:])
    torch.testing.assert_close(capped[0], uncapped[0] * 3 / (808 / 24))
    assert capped[0].abs().sum() > 0


def test_accumulated_micro_batches_sum_to_the_step_loss():
    batches = [_batch(UNEVEN, seed=1), _batch(torch.tensor([6, 20, 7])[:, None], seed=2)]
    step = sum(b[2].sum((1, 2)) for b in batches)  # 85, 217, 224: no effort reaches the cap
    total = sum(qwen.grpo_loss(CFG, "compression", *b, step_tokens=step) for b in batches)
    expected = torch.stack([torch.cat([_token_losses(b, e) for b in batches]).mean() for e in range(3)]).mean()
    torch.testing.assert_close(total, expected)
    for bad in (step[:2], batches[0][2].sum((1, 2)) - 1):
        with pytest.raises(ValueError, match="step_tokens"):
            qwen.grpo_loss(CFG, "compression", *batches[0], step_tokens=bad)


@pytest.mark.parametrize("cap", [None, True, "3", 0.5, float("inf"), float("nan")])
def test_validate_rejects_a_bad_effort_weight_cap(cap):
    assert CFG["effort_weight_cap"] == 3
    with pytest.raises(ValueError, match="effort_weight_cap"):
        qwen.validate({**CFG, "effort_weight_cap": cap})


def test_omp_preset_serves_every_trained_effort():
    preset = ROOT / "configs/omp-qwen4-multi-effort"
    (provider, spec), = yaml.safe_load((preset / "models.yml").read_text())["providers"].items()
    model, = spec["models"]
    # type vllm is what makes omp send chat_template_kwargs.reasoning_effort, the training channel.
    assert (spec["type"], spec["api"]) == ("vllm", "openai-completions")
    assert tuple(model["thinking"]["efforts"]) == qwen.EFFORTS
    assert model["reasoning"] and model["compat"]["replayReasoningContent"]
    (name, roles), = yaml.safe_load((preset / "config.yml").read_text())["modelPresets"].items()
    assert name == "qwen4-multi-effort"
    selectors = {role: selector.rsplit(":", 1) for role, selector in roles["modelRoles"].items()}
    assert {target for target, _ in selectors.values()} == {f"{provider}/{model['id']}"}
    assert [selectors[role][1] for role in ("smol", "default", "slow")] == list(qwen.EFFORTS)
    assert roles["defaultThinkingLevel"] == model["thinking"]["defaultLevel"] == selectors["default"][1]
