"""Unit tests for scripts/merge_adapter.py remap_adapter_keys.

w7Z 2026-12-18: an adapter trained under AutoModelForCausalLM stores keys
at base_model.model.model.layers.N.*.lora_A.weight while the
ImageTextToText composite holds them at
base_model.model.model.language_model.layers.N.*.lora_A.default.weight —
TWO differing segments (language_model insert AND the .default. adapter
name). PeftModel.from_pretrained dropped all 1211 trained tensors and
merged the base unchanged — a silent no-op merge. The remap + unmapped
hard-fail is the fix; these tests pin both segments without torch.

Run: python3 -m pytest tests/test_merge_adapter_remap.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from merge_adapter import remap_adapter_keys

# Composite-tree names as named_parameters()/named_buffers() report them:
# language_model insert AND the .default. adapter-name segment.
COMPOSITE = {
    f"base_model.model.model.language_model.layers.{i}.self_attn."
    f"q_proj.lora_A.default.weight" for i in range(3)
} | {
    f"base_model.model.model.language_model.layers.{i}.self_attn."
    f"q_proj.lora_B.default.weight" for i in range(3)
}


def _causallm_sd(n=3):
    # Checkpoint shape: no language_model, no .default. adapter segment.
    return {
        f"base_model.model.model.layers.{i}.self_attn.q_proj."
        f"lora_A.weight": f"a{i}" for i in range(n)
    } | {
        f"base_model.model.model.layers.{i}.self_attn.q_proj."
        f"lora_B.weight": f"b{i}" for i in range(n)
    }


def test_causallm_keys_remap_both_segments():
    sd = _causallm_sd()
    new_sd, unmapped = remap_adapter_keys(sd, COMPOSITE)
    assert not unmapped
    assert len(new_sd) == len(sd)
    for k in new_sd:
        assert k in COMPOSITE
        assert ".language_model." in k and ".default." in k


def test_language_model_only_remap_is_insufficient():
    # Regression for the first fix attempt: inserting language_model alone
    # still leaves lora_A.weight != lora_A.default.weight.
    sd = _causallm_sd()
    naive = {k.replace("base_model.model.model.",
                      "base_model.model.model.language_model.", 1)
             for k in sd}
    assert not (naive & COMPOSITE), "fixture must model the second bug"


def test_matching_keys_pass_through_unchanged():
    sd = {k: "v" for k in COMPOSITE}
    new_sd, unmapped = remap_adapter_keys(sd, COMPOSITE)
    assert new_sd == sd and not unmapped


def test_partial_segment_keys_still_map():
    # Keys that carry .default. but lack language_model must still map.
    sd = {"base_model.model.model.layers.0.self_attn.q_proj."
          "lora_A.default.weight": "w"}
    new_sd, unmapped = remap_adapter_keys(sd, COMPOSITE)
    assert not unmapped
    assert list(new_sd) == [
        "base_model.model.model.language_model.layers.0.self_attn.q_proj."
        "lora_A.default.weight"]


def test_unknown_keys_reported_unmapped_not_dropped():
    sd = _causallm_sd()
    sd["base_model.model.model.layers.99.self_attn.q_proj.lora_A.weight"] = "x"
    new_sd, unmapped = remap_adapter_keys(sd, COMPOSITE)
    assert unmapped == [
        "base_model.model.model.layers.99.self_attn.q_proj.lora_A.weight"]
    assert len(new_sd) == 6


def test_remap_does_not_invent_names():
    # A CausalLM key for a layer the composite lacks must not map.
    sd = {"base_model.model.model.layers.7.self_attn.q_proj.lora_A.weight": "w"}
    new_sd, unmapped = remap_adapter_keys(sd, COMPOSITE)
    assert not new_sd
    assert len(unmapped) == 1


def test_empty_adapter_maps_nothing():
    new_sd, unmapped = remap_adapter_keys({}, COMPOSITE)
    assert not new_sd and not unmapped


def test_remap_never_produces_double_adapter_name():
    # The feared failure: a remap that yields lora_A.default.default.weight
    # loads nowhere and silently merges the base unchanged.
    sd = _causallm_sd()
    new_sd, _ = remap_adapter_keys(sd, COMPOSITE)
    assert new_sd and not any(".default.default." in k for k in new_sd)


def test_end_to_end_merge_changes_weights():
    """Real peft round-trip on a tiny Qwen4-MoE composite: inject on the
    ImageTextToText class, remap a CausalLM-shaped checkpoint, load via
    set_peft_model_state_dict, merge, assert merged weight != base.

    This is the check that failed silently in production: the remap's
    output must survive the actual peft load path (tuner key remap +
    transformers-v5 conversion + load_state_dict), not just name-match.
    """
    pytest = __import__("pytest")
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    if int(transformers.__version__.split(".")[0]) < 5:
        pytest.skip("composite-class layout is transformers v5")
    from transformers import (AutoModelForImageTextToText, Qwen4MoeConfig,
                              Qwen4MoeTextConfig, Qwen4MoeVisionConfig)
    from peft import LoraConfig, get_peft_model
    from peft.utils.save_and_load import set_peft_model_state_dict

    torch.manual_seed(0)
    tc = Qwen4MoeTextConfig(
        hidden_size=128, intermediate_size=256, moe_intermediate_size=64,
        shared_expert_intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        num_experts=4, num_experts_per_tok=2, decoder_sparse_step=1,
        vocab_size=512, max_position_embeddings=256,
        linear_num_key_heads=2, linear_num_value_heads=2,
        linear_key_head_dim=32, linear_value_head_dim=32)
    cfg = Qwen4MoeConfig(
        text_config=tc,
        vision_config=Qwen4MoeVisionConfig(
            depth=1, hidden_size=64, out_hidden_size=128))
    model = AutoModelForImageTextToText.from_config(cfg)

    layer = model.model.language_model.layers[1]
    base_w = layer.linear_attn.out_proj.weight.detach().clone()

    pm = get_peft_model(model, LoraConfig(
        r=4, lora_alpha=8, target_modules=["out_proj"]))
    have = {n for n, _ in pm.named_parameters()}
    have |= {n for n, _ in pm.named_buffers()}

    tgt = ("base_model.model.model.language_model.layers.1."
           "linear_attn.out_proj")
    a_key, b_key = f"{tgt}.lora_A.default.weight", f"{tgt}.lora_B.default.weight"
    assert a_key in have and b_key in have
    params = dict(pm.named_parameters())
    A = torch.randn_like(params[a_key])
    B = torch.randn_like(params[b_key])

    # A checkpoint as a CausalLM-trained adapter writes it: model.model.X
    # path, lora_[AB].weight without the adapter-name segment.
    sd = {
        "base_model.model.model.layers.1.linear_attn.out_proj."
        "lora_A.weight": A,
        "base_model.model.model.layers.1.linear_attn.out_proj."
        "lora_B.weight": B,
    }
    new_sd, unmapped = remap_adapter_keys(sd, have)
    assert not unmapped and len(new_sd) == 2

    res = set_peft_model_state_dict(pm, new_sd)
    # Other injected targets legitimately have no checkpoint entry (zero-
    # init lora_B => zero merge delta); the provided keys must not land
    # in missing/unexpected — that is what a .default.default. mangling
    # would produce.
    assert a_key not in res.missing_keys and b_key not in res.missing_keys
    assert a_key not in res.unexpected_keys and b_key not in res.unexpected_keys
    merged = pm.merge_and_unload()
    merged_w = merged.model.language_model.layers[1].linear_attn.out_proj.weight
    assert not torch.equal(merged_w, base_w)
