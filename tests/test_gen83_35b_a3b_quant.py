"""Fail-closed checks for the Gen-8.3 quant build inputs (no model downloads).

The merge-equivalence test builds a synthetic qwen4_moe fixture (a few MiB,
same tensor naming as the real snapshot, n-gram PLE table stored as shard
slices), runs the streaming fuse and a real PEFT ``merge_and_unload`` side by
side, and requires every fused tensor to match PEFT bit for bit. It is skipped
where torch is not installed.
"""

import hashlib
import json
from pathlib import Path

import pytest

from scripts.gen83_35b_a3b_merge import verify_inputs

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def inputs(tmp_path):
    receipt = json.loads((ROOT / "data/receipts/gen83_35b_a3b_forge_receipt.json").read_text())
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    base.mkdir()
    adapter.mkdir()
    (base / "config.json").write_bytes(b"base config fixture")
    receipt["base_model"]["config_sha256"] = hashlib.sha256(b"base config fixture").hexdigest()
    checkpoint = receipt["checkpoint"]
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        (adapter / name).write_text(name)
        checkpoint["files_sha256"][f"adapter/{name}"] = hashlib.sha256(name.encode()).hexdigest()
    checkpoint["adapter_model_safetensors_sha256"] = checkpoint["files_sha256"][
        "adapter/adapter_model.safetensors"
    ]
    return receipt, base, adapter


def test_pinned_inputs_match(inputs):
    verify_inputs(*inputs)


@pytest.mark.parametrize("path", ["base/config.json", "adapter/adapter_config.json",
                                  "adapter/adapter_model.safetensors"])
def test_modified_input_is_rejected(inputs, path, tmp_path):
    (tmp_path / path).write_bytes(b"different file")
    with pytest.raises(ValueError, match="base config differs|checkpoint hash mismatch"):
        verify_inputs(*inputs)


def test_unsuccessful_forge_job_is_rejected(inputs):
    receipt, *_ = inputs
    receipt["forge_job"]["state"] = "failed"
    with pytest.raises(ValueError, match="expected a successful"):
        verify_inputs(*inputs)


def test_conflicting_adapter_digest_is_rejected(inputs):
    receipt, *_ = inputs
    receipt["checkpoint"]["adapter_model_safetensors_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="inconsistent adapter hashes"):
        verify_inputs(*inputs)


# A shrunken copy of the pinned Qwen4-35B-A3B config: 8 hybrid layers (3, 4 and
# 7 full-attention), 8 routed experts, a 2-slice PLE n-gram table at layer 1,
# and a one-block vision tower. Only the shapes matter; from_config derives
# them so the fixture tensors always fit the architecture.
TINY_CONFIG = {
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "image_token_id": 3,
    "language_model_only": False,
    "model_type": "qwen4_moe",
    "tie_word_embeddings": False,
    "text_config": {
        "attention_bias": False, "attention_dropout": 0.0, "bos_token_id": 1,
        "dtype": "bfloat16", "eos_token_id": 1, "full_attention_interval": 4,
        "hc_count": 2, "hc_lowrank": 8, "head_dim": 8, "heads_per_ngram": 1,
        "hidden_act": "silu", "hidden_size": 32, "indexer_budget": 64,
        "indexer_compress_ratio": 4, "indexer_head_dim": 16, "indexer_kv_heads": 1,
        "indexer_n_heads": 2, "initializer_range": 0.02,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention",
                        "full_attention", "full_attention", "linear_attention",
                        "linear_attention", "full_attention"],
        # linear-attention dims stay at the real values so the fused model
        # instantiates the same Metal gated-delta-net kernel specializations
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16,
        "linear_num_value_heads": 32, "linear_value_head_dim": 128,
        "make_ngram_vocab_size_divisible_by": 512, "mamba_ssm_dtype": "float32",
        "max_position_embeddings": 512, "model_type": "qwen4_moe_text",
        "moe_intermediate_size": 32, "mtp": {"hybrid": True, "layer_types": ["full_attention"],
                                             "num_hidden_layers": 1},
        "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": False, "ngram_size": 3,
        "ngram_vocab_size_base": 2048, "num_attention_heads": 4, "num_experts": 8,
        "num_experts_per_tok": 2, "num_hidden_layers": 8, "num_key_value_heads": 2,
        "output_gate_type": "sigmoid", "output_router_logits": False, "pad_token_id": None,
        # ple_embed_dim equals hidden_size, as in the real snapshot (the PLE
        # key projection must map hidden -> heads*head_dim)
        "partial_rotary_factor": 0.25, "ple_conv_kernel_size": 4, "ple_embed_dim": 32,
        "ple_layer_ids": [2], "rms_norm_eps": 1e-06,
        "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10],
                            "partial_rotary_factor": 0.25, "rope_theta": 10000000,
                            "rope_type": "default"},
        "router_aux_loss_coef": 0.001, "shared_expert_intermediate_size": 32,
        "split_ngram_parts": 2, "tie_word_embeddings": False, "use_cache": True,
        "vocab_size": 256,
    },
    "video_token_id": 4,
    "vision_config": {"deepstack_visual_indexes": [], "depth": 1, "hidden_act": "gelu_pytorch_tanh",
                      "hidden_size": 16, "in_channels": 3, "initializer_range": 0.02,
                      "intermediate_size": 32, "model_type": "qwen4_moe_vision", "num_heads": 2,
                      "num_position_embeddings": 16, "out_hidden_size": 32, "patch_size": 2,
                      "spatial_merge_size": 1, "temporal_patch_size": 1},
    "vision_end_token_id": 6,
    "vision_start_token_id": 5,
}

# PLE bookkeeping buffers the HF loader recomputes deterministically instead of
# reading from the snapshot; they are not weights and PEFT does not carry them.
RECOMPUTED_BUFFERS = ("ngram_heads_offsets", "layer_multipliers", "ngram_heads_vocab_sizes")


def _build_fixture(tmp_path):
    """Random qwen4_moe shards with the real tensor naming plus a matching
    synthetic adapter over the q/k/v/o projections of layers 3 and 7."""
    import torch
    from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration
    from safetensors.torch import save_file

    config = Qwen4MoeConfig(**TINY_CONFIG)
    with torch.device("meta"):
        model = Qwen4MoeForConditionalGeneration._from_config(config)
    shapes = {name: tuple(tensor.shape) for name, tensor in model.state_dict().items()}

    root = tmp_path
    base, adapter = root / "fixture-base", root / "fixture-adapter"
    base.mkdir()
    adapter.mkdir()
    generator = torch.Generator().manual_seed(10815)
    names = sorted(shapes)
    shard_of = {name: f"model-{i % 3 + 1:05d}-of-00003.safetensors" for i, name in enumerate(names)}
    shards: dict[str, dict] = {}
    for name in names:
        if name.endswith(RECOMPUTED_BUFFERS):
            # the real checkpoint carries these as int64 (45-bit multipliers and
            # friends); the GGUF writer packs them as UINT64 arrays
            shards.setdefault(shard_of[name], {})[name] = torch.arange(
                shapes[name][0], dtype=torch.int64) + 1
            continue
        shards.setdefault(shard_of[name], {})[name] = torch.randn(
            shapes[name], dtype=torch.bfloat16, generator=generator)
    ngram_key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    ngram_shard = shard_of[ngram_key]
    ngram = shards[ngram_shard].pop(ngram_key)
    shard_of.pop(ngram_key)
    halves = ngram.shape[0] // 2
    for part in (0, 1):
        sliced = (f"{ngram_key[:-len('.weight')]}.shard_{part}.weight")
        shards[ngram_shard][sliced] = ngram[part * halves:(part + 1) * halves].clone()
        shard_of[sliced] = ngram_shard
    for shard, tensors in shards.items():
        save_file(tensors, base / shard, metadata={"format": "pt"})
    weight_map = {name: shard for shard, tensor in shards.items() for name in tensor}
    (base / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": 0}, "weight_map": weight_map}))
    (base / "config.json").write_text(json.dumps(TINY_CONFIG))
    (base / "generation_config.json").write_text("{}")

    adapter_tensors = {}
    for layer in (3, 7):
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            out_dim, in_dim = shapes[f"model.language_model.layers.{layer}.self_attn.{proj}.weight"]
            stem = f"base_model.model.model.language_model.layers.{layer}.self_attn.{proj}"
            adapter_tensors[f"{stem}.lora_A.weight"] = torch.randn(
                4, in_dim, dtype=torch.float32, generator=generator) / 8
            adapter_tensors[f"{stem}.lora_B.weight"] = torch.randn(
                out_dim, 4, dtype=torch.float32, generator=generator) / 8
    save_file(adapter_tensors, adapter / "adapter_model.safetensors", metadata={"format": "pt"})
    (adapter / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "r": 4, "lora_alpha": 8, "use_dora": False, "use_rslora": False,
        "lora_bias": False, "modules_to_save": None, "fan_in_fan_out": False,
        "task_type": "CAUSAL_LM",
        "target_modules": r"model\.language_model\.layers\.(?:3|7)\.self_attn\.(?:q|k|v|o)_proj",
    }))
    (adapter / "tokenizer.json").write_text("{}")
    (adapter / "tokenizer_config.json").write_text("{}")
    (adapter / "chat_template.jinja").write_text("{{ prompt }}")
    return base, adapter, adapter_tensors


def test_streaming_fuse_is_bit_exact_against_peft(tmp_path):
    pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    torch = pytest.importorskip("torch")
    from transformers import Qwen4MoeForConditionalGeneration
    from safetensors.torch import load_file

    from scripts.gen83_35b_a3b_merge import load_adapter, merge_streaming

    base, adapter, adapter_tensors = _build_fixture(tmp_path)
    modules, parsed = load_adapter(adapter)
    assert len(modules) == 8
    fused = tmp_path / "fused"
    assert merge_streaming(modules, parsed, base, fused) == 8

    reference = Qwen4MoeForConditionalGeneration.from_pretrained(
        base, dtype=torch.bfloat16, local_files_only=True,
    )
    merged = peft.PeftModel.from_pretrained(
        reference, adapter, local_files_only=True).merge_and_unload(safe_merge=True)
    state = merged.state_dict()

    weight_map = json.loads((fused / "model.safetensors.index.json").read_text())["weight_map"]
    assert weight_map == json.loads(
        (base / "model.safetensors.index.json").read_text())["weight_map"]
    ngram_slices: dict[str, dict[int, "torch.Tensor"]] = {}
    for shard in sorted(set(weight_map.values())):
        for name, tensor in load_file(fused / shard).items():
            if name.endswith(RECOMPUTED_BUFFERS):
                continue
            if ".ngram_embedding.shard_" in name:
                stem = name[: name.rindex(".shard_")] + ".weight"
                ngram_slices.setdefault(stem, {})[int(name[name.rindex("shard_") + 6])] = tensor
                continue
            assert tensor.dtype == torch.bfloat16
            assert torch.equal(tensor, state[name].to(torch.bfloat16)), name
    for key, slices in ngram_slices.items():
        whole = torch.cat([slices[i] for i in sorted(slices)])
        assert torch.equal(whole, state[key].to(torch.bfloat16)), key
    for key in adapter_tensors:
        assert key[len("base_model.model."):-len(".lora_A.weight")] in modules


def test_fuse_rejects_non_float32_adapter(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    from scripts.gen83_35b_a3b_merge import load_adapter

    _base, adapter, adapter_tensors = _build_fixture(tmp_path)
    first = sorted(adapter_tensors)[0]
    save_file({**adapter_tensors, first: adapter_tensors[first].to(torch.bfloat16)},
              adapter / "adapter_model.safetensors", metadata={"format": "pt"})
    with pytest.raises(ValueError, match="must be float32"):
        load_adapter(adapter)


def test_fuse_rejects_module_missing_from_base(tmp_path):
    pytest.importorskip("torch")
    from scripts.gen83_35b_a3b_merge import load_adapter, target_modules_in_base

    base, adapter, *_ = _build_fixture(tmp_path)
    modules, _config = load_adapter(adapter)
    modules["model.language_model.layers.99.self_attn.q_proj"] = modules.pop(
        "model.language_model.layers.3.self_attn.q_proj")
    with pytest.raises(ValueError, match="target module missing from the base index"):
        target_modules_in_base(modules, base / "model.safetensors.index.json")
