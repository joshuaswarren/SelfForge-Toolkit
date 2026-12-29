#!/usr/bin/env python3
"""Paired CPU quality probe for a local sharded BF16 Muse Glimmer 1.5 checkpoint.

    OMP_NUM_THREADS=6 python scripts/muse_glimmer_nvfp4_probe.py MODEL_DIR

Tested with torch 2.14.1, transformers 5.23.0 and nvidia-modelopt 0.49.0.
Stream one decoder layer at a time. Pack only the three MLP projections as
NVFP4 (E2M1, E4M3 per 16, one FP32 scale per matrix), then unpack to BF16
for scoring. No export, activation calibration or native FP4 speed claim.
"""

import argparse
import json
import resource
import time
from importlib import import_module
from pathlib import Path

import torch

MODEL_OPT = "modelopt.torch.quantization.qtensor.nvfp4_tensor"
TEXT = (
    "At sunrise the ferry left the harbor with twelve passengers and three bicycles. "
    "The crossing usually took twenty minutes, but a strong current slowed the boat. "
    "When the captain reached the island, she tied a rope to the pier and lowered the ramp. "
    "Two passengers stepped ashore to buy bread at the bakery. The others walked up "
    "the hill to the lighthouse, where they could see the mountains across the bay."
)


def round_trip(weight):
    qt = import_module(MODEL_OPT).NVFP4QTensor
    scale = qt.get_weights_scaling_factor_2(weight)
    result = torch.empty_like(weight)
    for src, dst in zip(weight.split(256), result.split(256), strict=True):
        packed, blocks, tensor = qt.quantize(src, 16, weights_scaling_factor_2=scale)
        dst.copy_(
            packed.dequantize(scale=blocks, double_scale=tensor, block_sizes={-1: 16})
        )
    return result


def perplexity(logits, ids, multiplier, cap):
    scores = torch.tanh(logits[:-1] * multiplier / cap) * cap
    return torch.nn.functional.cross_entropy(scores.float(), ids[1:]).exp().item()


def decoder_step(cfg, i, load, states, mask, rope):
    from transformers.models.muse_glimmer.modeling_muse_glimmer import (
        MuseGlimmerTextDecoderLayer,
    )

    with torch.device("meta"):
        layer = MuseGlimmerTextDecoderLayer(cfg, i).eval()
    prefix = f"model.language_model.layers.{i}."
    layer.load_state_dict(
        {k: load(prefix + k) for k in layer.state_dict()}, assign=True
    )
    pos = rope if cfg.layer_rope_theta[i] else None
    baseline = layer(states[0], attention_mask=mask, position_embeddings=pos)
    for projection in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj):
        projection.weight = torch.nn.Parameter(
            round_trip(projection.weight), requires_grad=False
        )
    candidate = layer(states[1], attention_mask=mask, position_embeddings=pos)
    return baseline, candidate


@torch.inference_mode()
def score(cfg, ids, load):
    from transformers.models.muse_glimmer import modeling_muse_glimmer as mg

    n = len(ids)
    if cfg.sliding_window is not None and n > cfg.sliding_window:
        raise ValueError("probe exceeds local attention window")
    started = time.perf_counter()
    embeddings = load("model.language_model.embed_tokens.weight")[ids]
    x = mg.MuseGlimmerRMSNorm(eps=cfg.rms_norm_eps, with_scale=False)(embeddings)[None]
    mask = torch.full((1, 1, n, n), -torch.inf, dtype=x.dtype).triu(1)
    rope = mg.MuseGlimmerTextRotaryEmbedding(cfg)(x, torch.arange(n)[None])
    states = x, x
    for i in range(cfg.num_hidden_layers):
        states = decoder_step(cfg, i, load, states, mask, rope)
    norm = mg.MuseGlimmerRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    norm.load_state_dict(
        {"weight": load("model.language_model.norm.weight")}, assign=True
    )
    hidden = norm(torch.cat(states))
    head = load("lm_head.weight")
    logits = torch.cat([hidden @ w.T for w in head.split(8192)], dim=-1)
    ppl = [
        perplexity(row, ids, cfg.output_multiplier, cfg.final_logit_softcapping)
        for row in logits
    ]
    elapsed = time.perf_counter() - started
    return dict(
        bf16_ppl=ppl[0],
        mlp_nvfp4_ppl=ppl[1],
        layers=cfg.num_hidden_layers,
        input_tokens_per_arm=n,
        paired_wall_s=elapsed,
        paired_input_tokens_s=2 * n / elapsed,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        device="cpu",
        torch=torch.__version__,
        threads=torch.get_num_threads(),
    )


def probe(root):
    from safetensors import safe_open
    from tokenizers import Tokenizer
    from transformers.models.muse_glimmer.configuration_muse_glimmer import (
        MuseGlimmerTextConfig,
    )

    config = json.loads((root / "config.json").read_text())
    if config["model_type"] != "muse_glimmer":
        raise ValueError("expected a Muse Glimmer checkpoint")
    cfg = MuseGlimmerTextConfig(**config["text_config"])
    cfg._attn_implementation = "eager"
    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def load(name):
        filename = index[name]
        if Path(filename).name != filename:
            raise ValueError("expected flat shard filenames")
        with safe_open(root / filename, framework="pt") as shard:
            tensor = shard.get_tensor(name)
        if tensor.dtype != torch.bfloat16:
            raise ValueError(f"expected BF16 for {name}")
        return tensor

    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    ids = torch.tensor(
        [cfg.bos_token_id] + tokenizer.encode(TEXT, add_special_tokens=False).ids
    )
    # Exclude ModelOpt initialization from scoring time.
    import_module(MODEL_OPT)
    return score(cfg, ids, load)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    print(json.dumps(probe(parser.parse_args().model), allow_nan=False))
