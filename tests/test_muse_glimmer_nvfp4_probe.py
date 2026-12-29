"""Check the streamed scorer and the memory-bounded ModelOpt round trip."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "scripts"))
import muse_glimmer_nvfp4_probe as probe


def test_next_token_ppl_uses_softcap_and_excludes_last_logit():
    logits = torch.tensor([[8.0, -8.0], [-8.0, 8.0], [100.0, -100.0]])
    ids = torch.tensor([1, 0, 1])
    capped = 2 * torch.tanh(torch.tensor(8.0 * 0.25 / 2))
    assert probe.perplexity(logits, ids, 0.25, 2) == pytest.approx(
        1 + torch.exp(-2 * capped).item()
    )


def test_tiled_matches_whole_projection():
    qt = pytest.importorskip(probe.MODEL_OPT).NVFP4QTensor
    w = torch.randn(513, 64, generator=torch.Generator().manual_seed(0)).bfloat16()
    w[-1] *= 16
    packed, scales, global_scale = qt.quantize(w, 16)
    expected = packed.dequantize(
        scale=scales, double_scale=global_scale, block_sizes={-1: 16}
    )
    assert not torch.equal(w, expected)
    assert torch.equal(probe.round_trip(w), expected)


def test_streamed_baseline_matches_transformers():
    pytest.importorskip(probe.MODEL_OPT)
    mg = pytest.importorskip("transformers.models.muse_glimmer.modeling_muse_glimmer")
    cfg = mg.MuseGlimmerTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        head_dim=16,
        num_key_value_heads=1,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    cfg._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(7)
        model = mg.MuseGlimmerTextModel(cfg).eval()
        # Cast only checkpoint tensors, not the nonpersistent FP32 RoPE frequencies.
        state = {k: v.bfloat16() for k, v in model.state_dict().items()}
        model.load_state_dict(state, assign=True)
        head = torch.randn(64, 32).bfloat16()
        weights = {"model.language_model." + k: v for k, v in state.items()}
        weights["lm_head.weight"] = head
        ids = torch.arange(1, 13)
        logits = model(ids[None], use_cache=False).last_hidden_state[0] @ head.T
        expected = probe.perplexity(
            logits, ids, cfg.output_multiplier, cfg.final_logit_softcapping
        )
        result = probe.score(cfg, ids, weights.__getitem__)
    assert result["bf16_ppl"] == pytest.approx(expected)
    assert result["mlp_nvfp4_ppl"] != result["bf16_ppl"]
    rate, seconds = result["paired_input_tokens_s"], result["paired_wall_s"]
    assert isinstance(rate, float) and isinstance(seconds, float)
    assert rate * seconds == pytest.approx(24)
