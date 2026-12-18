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
