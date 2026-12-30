"""Use real LoRA layers on small local weights. No checkpoint needs to be loaded."""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from apply_muse_glimmer_heretic_delta import apply_rank_k_orthogonalization_
from muse_fro import is_muse_30b, merge_lora, reproject_muse_

RMS = 1 / (2 * math.sqrt(6656))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_per_matrix_reprojection_preserves_direction_and_dtype(dtype):
    for shape, scale in [((7, 3), 0.0001), ((2, 5), 2)]:
        w = torch.arange(math.prod(shape)).view(shape).mul(scale).to(dtype)
        expected = w.double() * (RMS * math.sqrt(w.numel()) / w.double().norm())
        reproject_muse_(w)
        assert w.dtype == dtype
        torch.testing.assert_close(w, expected.to(dtype))
        assert float(w.double().square().mean().sqrt()) == pytest.approx(RMS, rel=0.002)


@pytest.mark.parametrize("bad", [torch.zeros(2, 2), torch.ones(4), torch.ones(2, 2, dtype=torch.int64),
                                  torch.full((2, 2), float("nan")), torch.full((2, 2), float("inf"))])
def test_invalid_projection_fails_before_write(bad):
    original = bad.clone()
    with pytest.raises(ValueError):
        reproject_muse_(bad)
    torch.testing.assert_close(bad, original, equal_nan=True)


def test_heretic_projects_only_after_all_directions_and_reports_final_delta():
    w = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    old = w.clone()
    a, b = torch.eye(4)[:2]
    delta = apply_rank_k_orthogonalization_(w, [(a, 1.), (b, 0.5)], reproject=True)
    expected = old.clone()
    expected[0].zero_()
    expected[1].mul_(0.5)
    torch.testing.assert_close(w, expected / expected.square().mean().sqrt() * RMS)
    assert delta == pytest.approx((old - w).abs().max().item())
    assert apply_rank_k_orthogonalization_(old, [(a, 0.)], reproject=True) == 0
    assert torch.equal(old, torch.arange(12).reshape(4, 3))


def test_same_width_other_family_does_not_opt_in():
    assert not is_muse_30b(SimpleNamespace(model_type="qwen4", text_config=SimpleNamespace(hidden_size=6656)))


@pytest.mark.parametrize("width", [6656, 16])
def test_only_adapted_muse_text_projections_change_scale(width):
    peft = pytest.importorskip("peft")
    pytest.importorskip("torchvision")
    from transformers import (MuseGlimmerConfig, MuseGlimmerForConditionalGeneration,
                              MuseGlimmerTextConfig, MuseGlimmerVisionConfig)

    text = MuseGlimmerTextConfig(vocab_size=16, hidden_size=width, intermediate_size=32, num_hidden_layers=1,
                                 num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                                 eos_token_id=2, bos_token_id=None, pad_token_id=0)
    vision = MuseGlimmerVisionConfig(hidden_size=16, intermediate_size=32, num_attention_heads=2, num_hidden_layers=1)
    config = MuseGlimmerConfig(text_config=text, vision_config=vision, tie_word_embeddings=False,
                               out_hidden_size=vision.hidden_size * vision.merge_size**2, projector_hidden_size=16)
    model = MuseGlimmerForConditionalGeneration(config)
    model.register_buffer("prime", torch.tensor(10000019))
    layer = model.model.language_model.layers[0].self_attn
    with torch.no_grad():
        layer.q_proj.weight.fill_(0.5)
    untouched = layer.o_proj.weight.detach().clone()
    visual = model.model.vision_projection.weight.detach().clone()
    lora = peft.LoraConfig(r=1, lora_alpha=1, target_modules=["q_proj", "o_proj"], task_type="CAUSAL_LM")
    adapter = peft.get_peft_model(model, lora)
    with torch.no_grad():
        layer.q_proj.lora_A.default.weight.fill_(1)
        layer.q_proj.lora_B.default.weight.fill_(0.25)
    merged = merge_lora(adapter)
    torch.testing.assert_close(layer.q_proj.weight, torch.full((16, width), RMS if width == 6656 else 0.75))
    assert torch.equal(untouched, layer.o_proj.weight)
    assert torch.equal(visual, merged.model.vision_projection.weight)
    assert merged.prime.item() == 10000019
