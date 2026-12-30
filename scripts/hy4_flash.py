#!/usr/bin/env python3
"""Hy4.1-Flash (tencent/Hy4.1-flash, model_type ``hy_v4_flash``) support —
wave part 3 (Joshua #17384).

Four config-level surfaces, zero weights read:

  * MODEL_REGISTRY — the family entry the training, quant and eval tools
    share: repo, revision, licence, weights, the 42-layer attention/MLP
    schedule, the engram layers and the DFly2.1 draft head.
  * lora_targets(config) — the exact QLoRA module paths: the gated-MLA
    projections on every trunk layer, the dense MLP on layer 0 and the
    shared-expert projections on the sparse layers. Routed experts,
    engram tables, the compressed indexer, the ViT and the DFly head
    carry no LoRA.
  * nvfp4_exclude_modules() — the Engram-safe exclusion list shipped as
    configs/hy4-flash-nvfp4-exclude.json: only the routed experts take
    NVFP4; engram tables, embeddings, attention, the indexer, the iHC
    mixers, shared experts, vision and the whole DFly head stay BF16.
  * eval_family_config() — the eval row: hunyuan family attribution and
    the reasoning-mode contract a held-out eval applies.

    hy4_flash.py registry
    hy4_flash.py targets --config model/config.json
    hy4_flash.py exclude --out configs/hy4-flash-nvfp4-exclude.json
    hy4_flash.py eval-family
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SCHEMA = "selfforge-hy4-flash/1"
EVAL_SCHEMA = "selfforge-hy4-flash-eval/1"
MODEL_TYPE = "hy_v4_flash"
FAMILY = "hunyuan"
REPO = "tencent/Hy4.1-flash"
REVISION = "e08355106a4203e212bc512c809912a28d2509ff"
# model.safetensors.index.json total_size at the pinned revision.
WEIGHTS_BYTES = 440_533_691_524

DEEPSEEK_SPARSE_ATTENTION = "deepseek_sparse_attention"
SLIDING_ATTENTION = "sliding_attention"
ATTENTION_KINDS = (DEEPSEEK_SPARSE_ATTENTION, SLIDING_ATTENTION)
DENSE_MLP = "dense"
SPARSE_MLP = "sparse"
MLP_KINDS = (DENSE_MLP, SPARSE_MLP)

# The gated-MLA projections both attention kinds share. The SWA and DSA
# kinds differ only in head counts and the sliding window; the
# compressed_indexer.*, the layernorms and learnable_sink_param are
# structural and never take LoRA.
ATTN_PROJ = ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj",
             "o_proj", "linear_gate")
MLP_PROJ = ("gate_proj", "up_proj", "down_proj")
SHARED_PROJ = ("shared_experts.gate_proj", "shared_experts.up_proj",
               "shared_experts.down_proj")

# The released checkpoint's schedule (text_config.layer_types /
# mlp_layer_types, revision e0835510): DSA every fourth layer from 0
# plus layer 1, sparse MLP on every layer but the first.
DSA_LAYERS = (0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41)
DENSE_LAYERS = (0,)
# engram_layer_ids are one-based; the tensors sit at zero-based
# model.layers.{1,11,21,31}.engram_layer.*.
ENGRAM_LAYERS = (1, 11, 21, 31)
NUM_LAYERS = 42

MODEL_REGISTRY = {
    MODEL_TYPE: {
        "schema": SCHEMA,
        "model_type": MODEL_TYPE,
        "repo": REPO,
        "revision": REVISION,
        "family": FAMILY,
        "architectures": ("HYV4FlashForConditionalGeneration",),
        "licence": "tencent-hy-1.0",
        "weights_bytes": WEIGHTS_BYTES,
        "context_tokens": 1048576,
        "multimodal": True,
        "num_hidden_layers": NUM_LAYERS,
        "dsa_layers": DSA_LAYERS,
        "dense_mlp_layers": DENSE_LAYERS,
        "engram_layers": ENGRAM_LAYERS,          # zero-based tensor ids
        "routed_experts": 512,
        "experts_per_tok": 16,
        "shared_experts": 1,
        "draft": "DFly2.1, 5 layers, mtp_fusion fuse012",
        "lora_targets": "hy4_flash.lora_targets",
        "quant_recipe": "configs/hy4-flash-nvfp4-exclude.json",
        "eval_family": "hy4_flash.eval_family_config",
    }
}


def trunk(config: dict) -> dict:
    """The text trunk: a released composite config nests it as
    text_config; a text-only config is already the trunk."""
    if config.get("model_type") != MODEL_TYPE:
        raise ValueError(f"expected model_type {MODEL_TYPE!r}, "
                         f"got {config.get('model_type')!r}")
    return config.get("text_config") or config


def layer_kinds(config: dict) -> tuple[list[str], list[str]]:
    """(attention kinds, mlp kinds) per trunk layer, both validated."""
    text = trunk(config)
    n = text.get("num_hidden_layers")
    attn = text.get("layer_types") or []
    mlp = text.get("mlp_layer_types") or []
    if (not isinstance(n, int) or n <= 0 or len(attn) != n
            or len(mlp) != n or set(attn) - set(ATTENTION_KINDS)
            or set(mlp) - set(MLP_KINDS)):
        raise ValueError("expected a Hy4.1-Flash schedule: layer_types and "
                         "mlp_layer_types over num_hidden_layers")
    dense = text.get("first_k_dense_replace")
    if (not isinstance(dense, int) or dense < 0 or dense > n
            or any(k != DENSE_MLP for k in mlp[:dense])
            or any(k != SPARSE_MLP for k in mlp[dense:])):
        raise ValueError("mlp_layer_types disagree with first_k_dense_replace")
    return list(attn), list(mlp)


def engram_zero_based(config: dict) -> tuple[int, ...]:
    """engram_layer_ids (one-based) -> the zero-based layer indices that
    carry model.layers.{i}.engram_layer.*."""
    text = trunk(config)
    _, mlp = layer_kinds(config)
    ids = text.get("engram_layer_ids") or []
    if not ids or not all(isinstance(i, int) and not isinstance(i, bool)
                          for i in ids):
        raise ValueError("engram_layer_ids must be a list of one-based ids")
    out = tuple(i - 1 for i in ids)
    if any(i < 0 or i >= len(mlp) for i in out):
        raise ValueError("engram_layer_ids out of range")
    return out


def registry_entry() -> dict:
    """The MODEL_REGISTRY row for hy_v4_flash (a fresh dict per call)."""
    return json.loads(json.dumps(MODEL_REGISTRY[MODEL_TYPE]))


def lora_targets(config: dict) -> list[str]:
    """Exact QLoRA module paths: the gated-MLA projections on every layer
    (the SWA and DSA kinds share the same q_a/q_b/kv_a/kv_b/o_proj +
    linear_gate block), the dense MLP's three projections on dense
    layers, and the shared-expert trio on sparse layers. PEFT substring
    targeting would also match routed-expert and indexer suffixes, so the
    list is explicit: mlp.experts.*, mlp.routed_expert_*,
    compressed_indexer.*, engram_layer.*, vit.*, model.dfly_layers.* and
    the embeddings never appear."""
    _, mlp = layer_kinds(config)
    out = []
    for i, kind in enumerate(mlp):
        base = f"model.layers.{i}"
        out += [f"{base}.self_attn.{p}" for p in ATTN_PROJ]
        out += ([f"{base}.mlp.{p}" for p in MLP_PROJ] if kind == DENSE_MLP
                else [f"{base}.mlp.{p}" for p in SHARED_PROJ])
    return sorted(out)


def nvfp4_exclude_modules(num_layers: int = NUM_LAYERS,
                          dense_layers: tuple[int, ...] = DENSE_LAYERS,
                          engram_layers: tuple[int, ...] = ENGRAM_LAYERS,
                          visual: bool = True, dfly: bool = True,
                          root: str = "model") -> list[str]:
    """The modules ModelOpt must leave in BF16: everything except the
    routed experts (mlp.experts.* + mlp.routed_expert_*). The engram
    lookup tables and their key projections stay full-precision on
    layers {1,11,21,31} — quantizing them rehashes every n-gram lookup.
    Matches the released checkpoint's shape (42 layers, dense MLP on 0,
    5-layer DFly head, root-level vit.* tower)."""
    if num_layers <= 0:
        raise ValueError("need positive layers")
    if any(i < 0 or i >= num_layers for i in dense_layers + tuple(engram_layers)):
        raise ValueError("dense/engram layer out of range")
    out = ["lm_head*", f"{root}.embed_tokens*", f"{root}.norm*",
           f"{root}.hc_head*"]
    for i in range(num_layers):
        base = f"{root}.layers.{i}"
        out += [f"{base}.input_layernorm*",
                f"{base}.post_attention_layernorm*",
                f"{base}.self_attn*",
                f"{base}.hc_attn_layer*",
                f"{base}.hc_mlp_layer*",
                f"{base}.mlp.gate*"]
        if i in dense_layers:
            out += [f"{base}.mlp.gate_proj*", f"{base}.mlp.up_proj*",
                    f"{base}.mlp.down_proj*", f"{base}.mlp.post_fc2_norm*"]
        else:
            out += [f"{base}.mlp.shared_experts*",
                    f"{base}.mlp.combine_output_norm*"]
        if i in engram_layers:
            out.append(f"{base}.engram_layer*")
    if visual:
        out.append("vit*")
    if dfly:
        out.append(f"{root}.dfly_layers*")
    return out


def exclusion_plan(**kwargs) -> dict:
    modules = nvfp4_exclude_modules(**kwargs)
    return {"schema": SCHEMA, "quant_algo": "NVFP4", "group_size": 16,
            "quantized": "routed experts only", "exclude_modules": modules,
            "excluded_count": len(modules)}


def eval_family_config() -> dict:
    """The held-out eval row for the family.

    Hunyuan family attribution: a same-family judge saturates
    (eval_heldout cycle-1 scored 0.9913), and the crew review gate's
    family table names a hunyuan leaf by it. The released chat template
    wraps reasoning in <think:opensource>/</think:opensource> tokens
    (HYTK=':opensource') and its reasoning_effort knob accepts only
    "no_think" and "high" (default) — the eval's no-think path maps to
    reasoning_effort "no_think", not enable_thinking."""
    return {
        "schema": EVAL_SCHEMA,
        "family": FAMILY,
        "model_type": MODEL_TYPE,
        "repo": REPO,
        "reasoning": {
            "effort_kwarg": "reasoning_effort",
            "default_effort": "high",
            "no_think_kwargs": {"chat_template_kwargs":
                                {"reasoning_effort": "no_think"}},
            "think_tags": ("<think:opensource>", "</think:opensource>"),
        },
        "judge_family_exclude": FAMILY,
        "gate_protocol": "selfforge",
    }


def _load_config(path: str) -> dict:
    return json.loads(Path(path).read_text())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("registry", help="the MODEL_REGISTRY row (JSON)")
    t = sub.add_parser("targets", help="the QLoRA module path list")
    t.add_argument("--config", required=True, help="released config.json")
    e = sub.add_parser("exclude", help="the NVFP4 BF16-keep exclusion list")
    e.add_argument("--out", help="write the plan JSON here")
    sub.add_parser("eval-family", help="the eval family config (JSON)")
    args = ap.parse_args(argv)

    if args.cmd == "registry":
        out = registry_entry()
    elif args.cmd == "targets":
        out = lora_targets(_load_config(args.config))
    elif args.cmd == "exclude":
        out = exclusion_plan()
    else:
        out = eval_family_config()
    text = json.dumps(out, indent=2)
    if args.cmd == "exclude" and args.out:
        Path(args.out).write_text(text + "\n")
        print(f"{args.out}: {out['excluded_count']} exclusions")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
