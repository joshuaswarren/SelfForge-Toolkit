"""Wiring and numerical parity for the default hybrid LoRA policy."""

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import adapter_soup_lab  # noqa: E402
import gen81_train  # noqa: E402
import online_rlvr  # noqa: E402
import train_qlora  # noqa: E402
from lora_target_scope import peft_targets  # noqa: E402


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.ModuleDict({f"{q}_proj": nn.Linear(3, 3, bias=False) for q in "qkvo"})
        self.linear_attn = nn.ModuleDict({"in_proj_qkv": nn.Linear(3, 3, bias=False)})
        self.mlp = nn.ModuleDict({"gate_proj": nn.Linear(3, 3, bias=False)})


class _Hybrid(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(text_config=SimpleNamespace(
            model_type="qwen4_moe_text", num_hidden_layers=3,
            layer_types=["linear_attention", "indexed_attention", "full_attention"],
        ))
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([_Block() for _ in range(3)])
        self.model.language_model.mtp = nn.Module()
        self.model.language_model.mtp.layers = nn.ModuleList([_Block() for _ in range(3)])
        self.model.visual = nn.Module()
        self.model.visual.layers = nn.ModuleList([_Block() for _ in range(3)])

    def print_trainable_parameters(self):
        pass

    def gradient_checkpointing_enable(self):
        pass

    def enable_input_require_grads(self):
        pass

    def save_pretrained(self, path):
        path.mkdir()


_EXPECTED = {f"model.language_model.layers.{i}.self_attn.{p}_proj" for i in (1, 2) for p in "qkvo"}


def test_hybrid_auto_targets_only_declared_text_attention():
    model = _Hybrid()
    auto = peft_targets(model, "auto", "original")
    assert {name for name, _ in model.named_modules() if re.fullmatch(auto, name)} == _EXPECTED
    assert peft_targets(model, "all", "original") == "original"
    model.config = SimpleNamespace(model_type="llama", num_hidden_layers=3)
    assert peft_targets(model, "auto", "original") == "original"
    model.config = SimpleNamespace(model_type="jamba", num_hidden_layers=3,
                                   layers_block_type=["mamba", "attention", "attention"])
    jamba = peft_targets(model, "auto", "original")
    assert {name for name, _ in model.named_modules() if re.fullmatch(jamba, name)} == _EXPECTED
    model.config = SimpleNamespace(model_type="qwen3_5_text", num_hidden_layers=3)
    with pytest.raises(ValueError, match="checkpoint-declared"):
        peft_targets(model, "auto", "original")


def test_surgical_target_pattern_does_not_cross_match_projections_between_layers():
    model = _Hybrid()
    layers = model.model.language_model.layers
    layers[1].self_attn = nn.ModuleDict({"qkv_proj": nn.Linear(3, 9)})
    layers[2].self_attn["dense"] = nn.Linear(3, 3)
    match = re.compile(peft_targets(model, "auto", "original")).fullmatch
    first, second = (f"model.language_model.layers.{i}.self_attn." for i in (1, 2))
    assert match(first + "qkv_proj") and match(second + "dense")
    assert not match(first + "dense") and not match(second + "qkv_proj")


def test_surgical_hook_matches_weight_delta_and_preserves_unselected_modules():
    torch.manual_seed(819)
    model = _Hybrid()
    selected = "model.language_model.layers.1.self_attn.q_proj"
    excluded = "model.language_model.layers.0.self_attn.q_proj"
    a_module, b_module = model.get_submodule(selected), model.get_submodule(excluded)
    x = torch.randn(4, 3)
    frozen = b_module(x).detach().clone()
    before_weight = a_module.weight.detach().clone()
    adapter = gen81_train.attach_lora(model, rank=2, alpha=4, seed=23,
                                      target_modules=peft_targets(model, "auto", "original"))
    assert set(adapter.wraps) == _EXPECTED
    wrap = adapter.wraps[selected]
    with torch.no_grad():
        wrap.b.copy_(torch.arange(6).reshape(3, 2) / 10)
    got = a_module(x)
    expected = F.linear(x, before_weight + 2 * (wrap.b @ wrap.a))
    torch.testing.assert_close(got, expected, rtol=1e-6, atol=1e-6)
    got.square().sum().backward()
    assert wrap.a.grad is not None and wrap.b.grad is not None
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    assert torch.equal(before_weight, a_module.weight) and torch.equal(frozen, b_module(x))


def test_qlora_online_route_uses_surgical_scope_and_multiturn_defaults(monkeypatch, tmp_path):
    model, lora, online = _Hybrid(), {}, {}
    tok = SimpleNamespace(pad_token="<pad>", save_pretrained=lambda _: None)

    def rank_adapter(raw_model, cfg):
        lora.update(cfg)
        return raw_model

    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(LoraConfig=lambda **kw: kw, get_peft_model=rank_adapter))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModelForImageTextToText=SimpleNamespace(from_pretrained=lambda *a, **kw: model),
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: tok),
        BitsAndBytesConfig=lambda **kw: kw,
    ))

    def train(model_in, tok_in, tasks, config):
        online.update(model=model_in, tok=tok_in, tasks=tasks, config=config)
        return {"optimizer_steps": 1}

    monkeypatch.setattr(online_rlvr, "train_online", train)
    corpus = tmp_path / "tasks.jsonl"
    corpus.write_text('{"prompt":"One plus one?","answer":"2"}\n', encoding="utf-8")
    out = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["train_qlora.py", "--online-rlvr", "--model", "local",
                                      "--corpus", str(corpus), "--out", str(out)])
    assert train_qlora.main() == 0
    assert online["model"] is model and online["tok"] is tok and len(online["tasks"]) == 1
    assert online["config"].max_turns == 3 and online["config"].group_size == 4
    assert lora["lora_dropout"] == 0
    assert {name for name, _ in model.named_modules() if re.fullmatch(lora["target_modules"], name)} == _EXPECTED
    assert (out / "adapter").is_dir()
    assert json.loads((out / "rlvr_receipt.json").read_text()) == {"optimizer_steps": 1}


def test_default_exact_soup_loads_in_peft_and_matches_weighted_logits(tmp_path, monkeypatch):
    peft = pytest.importorskip("peft")
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(vocab_size=17, hidden_size=12, intermediate_size=16, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=2, pad_token_id=0)
    torch.manual_seed(18040)
    base = LlamaForCausalLM(cfg).eval()
    weights = {name: p.detach().clone() for name, p in base.state_dict().items()}

    def fresh():
        model = LlamaForCausalLM(cfg)
        model.load_state_dict(weights)
        return model.eval()

    ids = torch.tensor([[1, 3, 6]])
    with torch.no_grad():
        unadapted = base(ids).logits
    # Select only the final head, where linear interpolation also holds in
    # logit space. Use unequal ranks and alphas to exercise the saved scale.
    logits = []
    parents = [tmp_path / "sft", tmp_path / "rl"]
    for path, rank, alpha in zip(parents, (2, 3), (3, 9), strict=True):
        policy = peft.get_peft_model(fresh(), peft.LoraConfig(
            r=rank, lora_alpha=alpha, task_type="CAUSAL_LM", target_modules=["lm_head"],
        )).eval()
        with torch.no_grad():
            policy.base_model.model.lm_head.lora_B["default"].weight.normal_(std=0.2)
            logits.append(policy(ids).logits)
        policy.save_pretrained(path)

    def no_svd(*args, **kwargs):
        raise AssertionError("default exact merge must not call SVD")

    monkeypatch.setattr(torch.linalg, "svd", no_svd)
    out = tmp_path / "soup"
    assert adapter_soup_lab.main(["--sft", str(parents[0]), "--rl", str(parents[1]),
                                  "--out-dir", str(out), "--build-grid-only"]) == 0
    policy = peft.PeftModel.from_pretrained(fresh(), out / "concat_80_20").eval()
    config = policy.peft_config["default"]
    assert config.r == 5 and config.lora_alpha == 7.5
    with torch.no_grad():
        merged = policy(ids).logits
    assert not torch.equal(merged, unadapted)
    torch.testing.assert_close(merged, 0.8 * logits[0] + 0.2 * logits[1], rtol=1e-5, atol=1e-6)


def test_tensor_xray_surgical_and_rank_concat_match_training_contracts():
    from selfforge import tensor_xray as tx
    from selfforge.lora_scope import audit_lora_surgical_scope

    model = _Hybrid()
    auto = peft_targets(model, "auto", "original")
    selected = sorted(name for name, _ in model.named_modules() if re.fullmatch(auto, name))
    peft_names = [f"base_model.model.{name}" for name in selected]
    audit = audit_lora_surgical_scope(peft_names, base_config=model.config)
    assert audit["surgical_compliant"] is True
    assert audit["declared_full_attention_layers"] == [1, 2]
    assert audit["out_of_scope_modules"] == []

    hdr_a = {"tensors": [
        {"name": f"{m}.lora_A.weight", "dtype": "BF16", "shape": [2, 3]} for m in peft_names
    ] + [
        {"name": f"{m}.lora_B.weight", "dtype": "BF16", "shape": [3, 2]} for m in peft_names
    ]}
    hdr_b = {"tensors": [
        {"name": f"{m}.lora_A.weight", "dtype": "BF16", "shape": [3, 3]} for m in peft_names
    ] + [
        {"name": f"{m}.lora_B.weight", "dtype": "BF16", "shape": [3, 3]} for m in peft_names
    ]}
    compat = tx.lora_rank_concat_compat(
        hdr_a, {"r": 2, "lora_alpha": 3},
        hdr_b, {"r": 3, "lora_alpha": 9},
    )
    exp_r, exp_alpha = adapter_soup_lab.concat_lora_output_config([2, 3], [3, 9])
    assert compat["compatible"] is True
    assert compat["output_r"] == exp_r == 5
    assert compat["output_lora_alpha"] == pytest.approx(exp_alpha)
