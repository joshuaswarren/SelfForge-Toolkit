"""WB #387 contract fixtures from the pinned config/index fields, no model downloads."""
from __future__ import annotations

import json
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import ling33_flash_recipe as recipe
import ling33_flash_train as training


@pytest.fixture
def target():
    csa = (7, 15, 23, 31, 39, 47, 55, 63, 71)
    blocks = [0 if i in csa else 1 for i in range(72)]
    skips = ["model.visual", "linear_proj", "lm_head", "model.word_embeddings",
             r"^model\.layers\.[0-9]+\.mlp\.experts$"]
    skips += [f"model.layers.{i}.attention.{p}" for i in range(72)
              for p in (("indexer", "g_proj", "kv_b_proj") if i in csa else ("b_proj",))]
    skips += [f"model.layers.{i}.mlp.gate" for i in range(4, 72)]
    return {
        "model_type": "bailing_moe_v3_vl", "architectures": ["BailingMoeV3VLForConditionalGeneration"],
        "vision_config": {"depth": 27}, "dtype": "bfloat16",
        "text_config": {
            "model_type": "bailing_hybrid", "layer_group_size": blocks, "num_hidden_layers": 72,
            "hidden_size": 4096, "num_attention_heads": 64, "num_key_value_heads": 64, "head_dim": 128,
            "first_k_dense_replace": 4, "num_experts": 512, "num_experts_per_tok": 8, "num_shared_experts": 1,
            "moe_intermediate_size": 1280, "max_position_embeddings": 1048576, "vocab_size": 157184,
            "q_lora_rank": 1536, "kv_lora_rank": 512, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64,
            "v_head_dim": 128, "no_kda_lora": True, "kda_safe_gate": True, "kda_lower_bound": -5.0,
            "short_conv_kernel_size": 4, "num_nextn_predict_layers": 0, "index_compress_ratio": 4,
            "index_n_heads": 32, "index_topk": 2048,
        },
        "quantization_config": {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic",
                                "weight_block_size": [128, 128], "modules_to_not_convert": skips},
    }


@pytest.fixture
def draft(target):
    return {**target, "dspark_bundle_format": "namespaced_safetensors", "dspark_bundle_version": 1,
            "dspark_config": {
                "architectures": ["LingV3ForCausalLMDSparkMLA"], "num_target_layers": 72, "num_hidden_layers": 3,
                "target_layer_ids": [55, 63, 71], "attention_type": "mla", "swa_window_size": 2048,
                "num_experts": 128, "num_experts_per_tok": 4, "block_size": 5, "mask_token_id": 156894,
                "markov_rank": 256, "markov_head_type": "vanilla", "confidence_head_with_markov": True,
                "confidence_head_pre_norm": True, "quantization_config": None, "first_k_dense_replace": 0,
                "layer_group_size": 1, "num_nextn_predict_layers": 0, "num_attention_heads": 64,
                "num_key_value_heads": 64, "q_lora_rank": 1536, "kv_lora_rank": 512,
                "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128,
            }}


def target_index(target):
    modules = list(recipe.attention_targets(target))
    modules += [f"model.layers.{i}.mlp.experts.{j}.{p}" for i in range(4, 72) for j in (0, 511)
                for p in ("gate_proj", "up_proj", "down_proj")]
    names = [f"{m}.{suffix}" for m in modules for suffix in ("weight", "weight_scale_inv")]
    for module in target["quantization_config"]["modules_to_not_convert"]:
        if module.endswith((".b_proj", ".g_proj", ".gate")):
            names.append(module + ".weight")
    for i in (7, 15, 23, 31, 39, 47, 55, 63, 71):
        names.extend(f"model.layers.{i}.attention.{p}" for p in ("w_kc", "w_vc", "indexer.wk.weight"))
    return dict.fromkeys(names, "test.safetensors")


def draft_index():
    names = [f"dspark.{p}.weight" for p in ("target_proj", "target_norm", "final_layernorm",
                                            "markov_head.markov_w1", "markov_head.markov_w2", "confidence_head.proj")]
    names += [f"dspark.layers.{i}.attention.{p}.weight" for i in range(3)
              for p in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "dense")]
    return dict.fromkeys(names, "draft.safetensors")


def test_release_plan_keeps_exact_hybrid_and_precision(target, draft):
    plan = recipe.make_plan(target, draft=draft, target_index=target_index(target), draft_index=draft_index(),
                            target_path="/local/ling", draft_path="/local/draft", tp=4, gb300=True)
    assert len(plan["target"]["kda_layers"]) == 63
    assert plan["target"]["csa_layers"] == [7, 15, 23, 31, 39, 47, 55, 63, 71]
    assert plan["target"]["kda_safe_gate"] and plan["target"]["kda_lower_bound"] == -5.0
    assert plan["precision"]["target"] == target["quantization_config"]
    assert plan["precision"]["target"] is not target["quantization_config"]
    assert plan["precision"]["csa_cache_dtype"] == "bfloat16"
    assert plan["draft"]["window_tokens"] == 2048 and plan["draft"]["layers"] == 3
    assert plan["draft"]["target_layer_ids"] == [55, 63, 71]
    assert plan["draft"]["hf_hidden_state_indices"] == [56, 64, 72]
    assert plan["draft"]["markov_rank"] == 256 and plan["draft"]["confidence_head"]
    assert plan["precision"]["draft"]["quantization_config"] is None  # outer draft config is FP8
    assert "--bf16-gemm-backend" in plan["baseline_argv"]
    assert "--speculative-algorithm" not in plan["baseline_argv"]
    args = plan["dspark_argv"]
    assert args[args.index("--speculative-dspark-block-size") + 1] == "4"
    assert args[args.index("--speculative-num-draft-tokens") + 1] == "5"
    assert not any("--repac" in a for a in args)


def test_vllm_routes_to_native_dspark_not_generic_draft(target, draft):
    plan = recipe.make_plan(target, draft=draft, target_path="target", draft_path="draft", engine="vllm")
    args = plan["dspark_argv"]
    assert args[:3] == ["vllm", "serve", "target"]
    assert json.loads(args[args.index("--speculative-config") + 1]) == dict(
        method="dspark", model="draft", num_speculative_tokens=5, attention_backend="TRITON_MLA", moe_backend="triton",
    )


def test_same_layer_counts_in_wrong_order_and_unbounded_gate_are_wrong_model(target):
    schedule = target["text_config"]["layer_group_size"]
    schedule[6], schedule[7] = schedule[7], schedule[6]
    with pytest.raises(ValueError, match="7 KDA then 1 CSA"):
        recipe.target_text(target)
    schedule[6], schedule[7] = schedule[7], schedule[6]
    target["text_config"]["kda_safe_gate"] = False
    with pytest.raises(ValueError, match="kda_safe_gate"):
        recipe.target_text(target)


def test_precision_review_detects_protected_router_scale_and_missing_routed_expert(target):
    index = target_index(target)
    index["model.layers.7.attention.indexer.wk.weight_scale_inv"] = "wrong.safetensors"
    with pytest.raises(ValueError, match="sensitive FP8 scales"):
        recipe.precision_plan(target, index)
    del index["model.layers.7.attention.indexer.wk.weight_scale_inv"]
    del index["model.layers.71.mlp.experts.511.down_proj.weight_scale_inv"]
    with pytest.raises(ValueError, match="511.down_proj"):
        recipe.precision_plan(target, index)
    target["quantization_config"]["modules_to_not_convert"].remove("model.layers.7.attention.indexer")
    with pytest.raises(ValueError, match="release precision exclusions missing"):
        recipe.precision_plan(target)


def test_draft_requires_last_three_csa_taps_and_namespaced_bf16(target, draft):
    index = draft_index()
    index["model.embed_tokens.weight"] = "wrong.safetensors"
    with pytest.raises(ValueError, match="native BF16 DSpARK"):
        recipe.draft_plan(draft, target, index)
    draft["dspark_config"]["target_layer_ids"] = [54, 63, 71]
    with pytest.raises(ValueError, match="target_layer_ids"):
        recipe.draft_plan(draft, target)


def test_lora_paths_do_not_target_gates_indexer_experts_or_heads(target):
    hp = recipe.read_json(recipe.PRESET)["lora_npo"]
    plan = recipe.lora_plan(target, hp)
    expression = plan["peft"]["target_modules"]
    assert len(plan["target_paths"]) == 72 * 4
    for name in ("model.layers.0.attention.o_proj", "model.layers.7.attention.dense",
                 "model.layers.71.attention.kv_a_proj_with_mqa"):
        assert re.fullmatch(expression, name)
    for name in ("model.layers.7.attention.indexer.wq_b", "model.layers.7.attention.kv_b_proj",
                 "model.layers.0.attention.b_proj", "model.layers.0.attention.dt_bias",
                 "model.layers.7.mlp.experts.0.up_proj", "model.layers.71.mlp.gate", "lm_head"):
        assert not re.fullmatch(expression, name)
    with pytest.raises(ValueError, match="BF16 training export"):
        training.validate_training_base(target)


def test_peft_attaches_only_to_declared_bf16_projections(target):
    pytest.importorskip("peft")
    from transformers import GPT2Config, GPT2LMHeadModel

    target.pop("quantization_config")
    model = GPT2LMHeadModel(GPT2Config(vocab_size=16, n_layer=1, n_head=1, n_embd=4))
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList()
    for i in range(72):
        layer = torch.nn.Module()
        layer.attention = torch.nn.Module()
        for path in (recipe.CSA_LORA if i in recipe.CSA else recipe.KDA_LORA):
            layer.attention.add_module(path, torch.nn.Linear(4, 4, dtype=torch.bfloat16))
        layer.attention.g_proj = torch.nn.Linear(4, 4, dtype=torch.bfloat16)
        model.model.layers.append(layer)
    policy = training.attach_lora(model, target, dict(rank=2, alpha=4, beta=0.1, retain_weight=1.0))
    leaves = [name for name, p in policy.named_parameters() if p.requires_grad]
    assert len(leaves) == 576 and all("g_proj" not in name and "lora_" in name for name in leaves)


def test_npo_gradient_pushes_forget_log_probability_down_and_reference_is_frozen():
    policy = torch.tensor(-3.0, requires_grad=True)
    reference = torch.tensor(-3.0, requires_grad=True)
    loss = training.npo_loss(policy, reference, beta=0.1)
    loss.backward()
    assert policy.grad.item() == pytest.approx(1.0)
    assert reference.grad is None
    assert training.npo_loss(policy - 2, reference, beta=0.1) < loss


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(3))
        self.embeddings = torch.nn.Embedding(3, 1).requires_grad_(False)
        self.disabled = False
        self.calls = []

    def get_input_embeddings(self):
        return self.embeddings

    @contextmanager
    def disable_adapter(self):
        self.disabled = True
        try:
            yield
        finally:
            self.disabled = False

    def forward(self, *, input_ids, use_cache, logits_to_keep):
        self.calls.append((input_ids.tolist(), use_cache, logits_to_keep, self.disabled, self.training))
        bias = torch.zeros_like(self.bias) if self.disabled else self.bias
        return SimpleNamespace(logits=bias.expand(1, logits_to_keep, 3))


def test_completion_span_frozen_reference_and_real_optimizer_update():
    model = TinyPolicy()
    forget = [{"id": "f", "prompt_ids": [0, 1], "completion_ids": [1, 1]}]
    retain = [{"id": "r", "prompt_ids": [0, 1], "completion_ids": [2]}]
    result = training.train(model, forget, retain, dict(seed=387, lr=0.1, grad_accum=8, beta=0.1, retain_weight=1.0))
    assert model.calls == [([[0, 1, 1]], False, 2, True, False), ([[0, 1, 1]], False, 2, False, True),
                           ([[0, 1]], False, 1, False, True)]
    assert model.bias[1] < 0 and model.bias[2] > 0
    assert result["optimizer_steps"] == 1


def test_dspark_teacher_indices_and_masked_draft_loss():
    states = [torch.tensor(float(i), requires_grad=True) for i in range(73)]
    assert [float(x) for x in training.draft_teacher_features(states)] == [56.0, 64.0, 72.0]
    assert not any(x.requires_grad for x in training.draft_teacher_features(states))
    student = torch.zeros(1, 2, 5, 3, requires_grad=True)
    teacher = torch.zeros_like(student, requires_grad=True)
    confidence = torch.zeros(1, 2, 5, requires_grad=True)
    live = torch.tensor([[[True] * 5, [True, True, False, False, False]]])
    gold = torch.zeros_like(live, dtype=torch.long).masked_fill(~live, 999)
    loss = training.draft_loss(student, teacher, gold, live, confidence)
    loss.backward()
    assert torch.isfinite(loss) and teacher.grad is None
    assert student.grad[live].abs().sum() > 0 and confidence.grad[live].abs().sum() > 0
    assert not student.grad[~live].any() and not confidence.grad[~live].any()
    live[0, 1, 4] = True
    with pytest.raises(ValueError, match="contiguous prefix"):
        training.draft_loss(student, teacher, gold, live, confidence)


def run_receipts(*, repac=False):
    provenance = {"target": "ling33-fp8", "engine": "engine@commit", "hardware": "4xGB300", "concurrency": 1}
    sampling = {"temperature": 0, "seed": 387}
    keys = {"provenance": provenance, "sampling": sampling}
    x = dict(id="a", input_digest="request-a", modality="image", passed=True, output_digest="output-a",
             ttft_ms=100, tpot_ms=20, visual_tokens=100)
    y = dict(id="b", input_digest="request-b", modality="video", passed=True, output_digest="output-b",
             ttft_ms=200, tpot_ms=30, visual_tokens=200)
    base = dict(**keys, dspark=False, repac=False, rows=[x, y])
    candidate = dict(**keys, dspark=not repac, repac=repac, rows=[
        dict(y, ttft_ms=100, tpot_ms=15, visual_tokens=120, verify_rounds=6, verified_output_tokens=16),
        dict(x, ttft_ms=50, tpot_ms=10, visual_tokens=60, verify_rounds=2, verified_output_tokens=8),
    ])
    if repac:
        candidate["repac_implementation"] = "instrumented-image-compression-test"
    else:
        candidate["draft_checkpoint"] = "ling33-dspark@revision"
    return base, candidate


def test_dspark_uses_token_micro_and_measured_timings():
    base, candidate = run_receipts()
    result = recipe.compare("dspark", base, candidate)
    assert result["acceptance_length_micro"] == 3.0  # (16 + 8) / (6 + 2), not mean of per-request ALs
    assert result["summary"]["ttft_ms"] == {"baseline_mean": 150, "candidate_mean": 75, "reduction_pct": 50}
    assert result["summary"]["tpot_ms"]["reduction_pct"] == 50
    assert result["greedy_mismatch_ids"] == [] and result["quality_nonregression_by_modality"]
    candidate["rows"][0]["output_digest"] = "different tokens"
    candidate["rows"][0]["passed"] = False
    result = recipe.compare("dspark", base, candidate)
    assert result["greedy_mismatch_ids"] == ["b"] and not result["quality_nonregression_by_modality"]
    assert result["by_modality"]["video"]["regression_ids"] == ["b"]


def test_repac_needs_real_visual_token_measurement_and_no_dspark():
    base, candidate = run_receipts(repac=True)
    result = recipe.compare("repac", base, candidate)
    assert result["visual_tokens_before"] == 300 and result["visual_tokens_after"] == 180
    assert result["visual_tokens_saved_pct"] == 40 and "acceptance_length_micro" not in result
    candidate["dspark"] = True
    with pytest.raises(ValueError, match="change only the named feature"):
        recipe.compare("repac", base, candidate)
    candidate["dspark"] = False
    candidate["rows"][0]["visual_tokens"] = 200
    candidate["rows"][1]["visual_tokens"] = 100
    with pytest.raises(ValueError, match="no visual-token compression"):
        recipe.compare("repac", base, candidate)


def test_paired_eval_refuses_changed_request_runtime_or_missing_verify_stats():
    base, candidate = run_receipts()
    candidate["rows"][0]["input_digest"] = "changed media"
    with pytest.raises(ValueError, match="matched input input_digest"):
        recipe.compare("dspark", base, candidate)
    candidate["rows"][0]["input_digest"] = "request-b"
    candidate["rows"][0]["verify_rounds"] = 0
    with pytest.raises(ValueError, match="measured verification rounds"):
        recipe.compare("dspark", base, candidate)
    candidate["provenance"] = {**candidate["provenance"], "engine": "different commit"}
    with pytest.raises(ValueError, match="same checkpoint/engine/hardware"):
        recipe.compare("dspark", base, candidate)


def test_plan_cli_renders_from_only_local_metadata(target, draft, tmp_path, capsys):
    base, aux = tmp_path / "target.json", tmp_path / "draft.json"
    base.write_text(json.dumps(target))
    aux.write_text(json.dumps(draft))
    assert recipe.main(["plan", str(base), "--target-path", "local-target", "--draft-config", str(aux),
                        "--draft-path", "local-draft", "--engine", "vllm"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["source_pins"]["target"]["repo"] == "inclusionAI/Ling-3.3-flash"
    assert report["source_pins"]["draft"]["repo"] == "inclusionAI/Ling-3.3-flash-dspark"
    assert report["draft"]["target_layer_ids"] == [55, 63, 71]
