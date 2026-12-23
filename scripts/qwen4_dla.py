#!/usr/bin/env python3
"""Qwen4 DLA-window LoRA targets + the NVFP4 exclusion list (workbook #188).

Two verified transfers from rSalone's Tegiwa-JA and
WarCollarIndustries/Qwen4-35B-A3B-Chiseled:

  * Tegiwa's LoRA trained only the layers its directional ablation (DLA)
    touched — the upper window, layers 28..38 of 40 — the five GDN
    projections on linear_attention layers, qkvo on full_attention
    layers, plus lm_head. dla_targets() emits exactly those exact module
    paths for any [lo, hi) window; PEFT substring targeting would also
    match suffixes, so the list is explicit.
  * Chiseled's NVFP4 checkpoint quantizes only routed experts; its
    hf_quant_config.json excludes exactly 275 modules — dense paths,
    full attention, the shared expert, per-layer embeddings, vision and
    the whole MTP head stay BF16. nvfp4_exclude_modules() regenerates
    that list; configs/qwen4-35b-a3b-nvfp4-exclude.json ships it.

    qwen4_dla.py targets --config model/config.json --lo 28 --hi 39
    qwen4_dla.py exclude --out configs/qwen4-35b-a3b-nvfp4-exclude.json
    qwen4_dla.py qsa --config model/config.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SCHEMA = "selfforge-qwen4-dla/1"
QSA_SCHEMA = "selfforge-qwen4-qsa/1"
# Gen-8 routing window of the deterministic key-tile-major QSA backward
# (scripts/qsa_ordered_bwd.py): one writer per (key tile, kv head), no
# atomics; a key tile never holds contributors from outside one
# 2048-token span.
QSA_ROUTING_WINDOW = 2048
GDN_PROJ = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")
ATTN_PROJ = ("q_proj", "k_proj", "v_proj", "o_proj")
# Tegiwa's measured window on the 40-layer trunk.
DLA_WINDOW = (28, 39)

FULL_ATTENTION = {"full_attention", "indexed_attention"}
LINEAR_ATTENTION = {"linear_attention"}


def layer_types(config: dict) -> list[str]:
    """The checkpoint's per-layer schedule, same contract as gen7_qwen4.targets."""
    composite = config.get("model_type") == "qwen4_moe"
    text = config.get("text_config", {}) if composite else config
    layers = text.get("layer_types") or []
    if (len(layers) != text.get("num_hidden_layers")
            or set(layers) - FULL_ATTENTION - LINEAR_ATTENTION
            or not FULL_ATTENTION.intersection(layers)):
        raise ValueError("expected a Qwen4 schedule with full and linear attention layers")
    return layers


def root_prefix(config: dict) -> str:
    return "model.language_model" if config.get("model_type") == "qwen4_moe" else "model"


def dla_targets(config: dict, window: tuple[int, int] = DLA_WINDOW,
                lm_head: bool = True) -> list[str]:
    """Exact module paths inside the DLA window [lo, hi): every GDN
    projection on linear-attention layers, qkvo on full-attention layers.
    Layers outside the window get nothing — the ablation's refusal
    direction never touched them, so LoRA capacity there is wasted."""
    layers = layer_types(config)
    lo, hi = window
    if not (0 <= lo < hi <= len(layers)):
        raise ValueError(f"window {window} outside the {len(layers)}-layer trunk")
    root = root_prefix(config)
    out = []
    for i in range(lo, hi):
        kind = layers[i]
        base = f"{root}.layers.{i}"
        out += ([f"{base}.self_attn.{p}" for p in ATTN_PROJ] if kind in FULL_ATTENTION
                else [f"{base}.linear_attn.{p}" for p in GDN_PROJ])
    if lm_head:
        out.append("lm_head")
    return sorted(out)


# The MTP head stays BF16 wholesale. These are the 30 tensor names
# Chiseled's hf_quant_config.json lists individually (they carry no glob).
MTP_EXCLUDE = (
    "mtp.fc_embedding", "mtp.fc_hidden",
    "mtp.hyper_connection_mixer.hc_norm",
    "mtp.hyper_connection_mixer.input_mix_weight_down",
    "mtp.hyper_connection_mixer.input_mix_weight_up",
    "mtp.layers.0.attn_hyper_connection.block_inject_weight",
    "mtp.layers.0.attn_hyper_connection.hc_norm",
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_down",
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_up",
    "mtp.layers.0.mlp.experts", "mtp.layers.0.mlp.gate",
    "mtp.layers.0.mlp.shared_expert.down_proj",
    "mtp.layers.0.mlp.shared_expert.gate_proj",
    "mtp.layers.0.mlp.shared_expert.up_proj",
    "mtp.layers.0.mlp.shared_expert_gate",
    "mtp.layers.0.mlp_hyper_connection.block_inject_weight",
    "mtp.layers.0.mlp_hyper_connection.hc_norm",
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down",
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up",
    "mtp.layers.0.self_attn.indexer.index_qk_proj",
    "mtp.layers.0.self_attn.indexer.k_layernorm",
    "mtp.layers.0.self_attn.indexer.q_layernorm",
    "mtp.layers.0.self_attn.k_norm", "mtp.layers.0.self_attn.k_proj",
    "mtp.layers.0.self_attn.o_proj", "mtp.layers.0.self_attn.q_norm",
    "mtp.layers.0.self_attn.q_proj", "mtp.layers.0.self_attn.v_proj",
    "mtp.pre_fc_norm_embedding", "mtp.pre_fc_norm_hidden",
)


def nvfp4_exclude_modules(num_layers: int = 40, full_attention_period: int = 4,
                          ple_layers=(1,), visual: bool = True,
                          mtp: bool = True,
                          root: str = "model.language_model") -> list[str]:
    """The modules ModelOpt must leave in BF16: everything except the
    routed experts. Matches Chiseled's published hf_quant_config.json for
    the canonical Qwen4-35B-A3B shape (40 layers, full attention every
    4th from layer 3, per-layer embedding on layer 1) — 275 entries."""
    if num_layers <= 0 or full_attention_period < 2:
        raise ValueError("need positive layers and a period >= 2")
    out = ["lm_head", f"{root}.embed_tokens", f"{root}.hyper_connection_mixer*"]
    for i in range(num_layers):
        base = f"{root}.layers.{i}"
        out += [f"{base}.attn_hyper_connection*",
                f"{base}.self_attn*" if (i + 1) % full_attention_period == 0
                else f"{base}.linear_attn*",
                f"{base}.mlp.gate", f"{base}.mlp.shared_expert*",
                f"{base}.mlp.shared_expert_gate", f"{base}.mlp_hyper_connection*"]
        if i in ple_layers:
            out.append(f"{base}.ple*")
    if visual:
        out.append("model.visual*")
    if mtp:
        out += MTP_EXCLUDE
    return out


def dla_qsa_plan(config: dict, window: tuple[int, int] = DLA_WINDOW) -> dict:
    """The deterministic QSA backward contract for the DLA window.

    Every full-attention layer inside [lo, hi) takes LoRA on qkvo, so its
    gradients must come from the key-tile-major backward: one writer per
    (key tile, kv head) for the 40 q-heads / 8 kv-heads grouped-query
    shape, no atomics, the Gen-8 routing window."""
    layers = layer_types(config)
    lo, hi = window
    if not (0 <= lo < hi <= len(layers)):
        raise ValueError(f"window {window} outside the {len(layers)}-layer trunk")
    attn = [i for i in range(lo, hi) if layers[i] in FULL_ATTENTION]
    root = root_prefix(config)
    return {"schema": QSA_SCHEMA, "layers": attn,
            "modules": [f"{root}.layers.{i}.self_attn" for i in attn],
            "backward": "key_tile_major", "writer": "(key_tile, kv_head)",
            "atomics": "none", "routing_window": QSA_ROUTING_WINDOW}


def exclusion_plan(**kwargs) -> dict:
    modules = nvfp4_exclude_modules(**kwargs)
    return {"schema": SCHEMA, "quant_algo": "NVFP4", "group_size": 16,
            "quantized": "routed experts only",
            "exclude_modules": modules, "excluded_count": len(modules)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("targets", help="exact DLA-window LoRA target paths")
    t.add_argument("--config", type=Path, required=True, help="model config.json")
    t.add_argument("--lo", type=int, default=DLA_WINDOW[0])
    t.add_argument("--hi", type=int, default=DLA_WINDOW[1])
    t.add_argument("--no-lm-head", action="store_true")
    e = sub.add_parser("exclude", help="the NVFP4 BF16-keep exclusion list")
    e.add_argument("--layers", type=int, default=40)
    e.add_argument("--out", type=Path)
    s = sub.add_parser("qsa", help="the deterministic QSA backward contract for the window")
    s.add_argument("--config", type=Path, required=True, help="model config.json")
    s.add_argument("--lo", type=int, default=DLA_WINDOW[0])
    s.add_argument("--hi", type=int, default=DLA_WINDOW[1])
    args = ap.parse_args(argv)

    if args.cmd == "targets":
        cfg = json.loads(args.config.read_text())
        print("\n".join(dla_targets(cfg, (args.lo, args.hi), not args.no_lm_head)))
    elif args.cmd == "qsa":
        cfg = json.loads(args.config.read_text())
        print(json.dumps(dla_qsa_plan(cfg, (args.lo, args.hi)), indent=2))
    else:
        plan = exclusion_plan(num_layers=args.layers)
        text = json.dumps(plan, indent=2) + "\n"
        if args.out:
            args.out.write_text(text)
        print(text if not args.out else f"{args.out}: {plan['excluded_count']} exclusions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
