#!/usr/bin/env python3
"""Goal G44 CI gate: Gen-8.3 configs exclude k_proj and the r=6 model graph loads cleanly.

Checks:
1. Every ``configs/gen83-*.json`` file parses and contains zero ``k_proj``
   (or ``q/k/v/o``) weight targets, and ``configs/gen83-12b-dense-run.json``
   pins ``lora_r == 6`` on ``q_proj`` and ``o_proj`` only.
2. The 35B-A3B standalone trainer's ``select_targets`` excludes ``k_proj``.
3. A real ``Gemma4UnifiedForConditionalGeneration`` tiny model graph (matching
   ``google/gemma-4-12B-it``'s ``gemma4_unified`` architecture, offline)
   attaches the ``r=6`` LoRA adapter from ``configs/gen83-12b-dense-run.json``,
   contains zero ``k_proj`` tensors, passes a finite forward pass, saves to
   safetensors, reloads fresh via ``PeftModel.from_pretrained``, matches
   bit-for-bit, and merges cleanly with ``merge_and_unload(safe_merge=True)``.

Usage:
    python3 scripts/gen83_kproj_graph_gate.py negative-control
    python3 scripts/gen83_kproj_graph_gate.py check
    python3 scripts/gen83_kproj_graph_gate.py check --skip-graph
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIGS = ROOT / "configs"
REQUIRED_GEN83_CONFIGS = (
    "gen83-12b-dense-run.json",
    "gen83-30b-dense-run.json",
    "gen83-35b-a3b-run.json",
)
R6_CONFIG_NAME = "gen83-12b-dense-run.json"
DENSE_30B_CONFIG_NAME = "gen83-30b-dense-run.json"
EXPECTED_R6_RANK = 6
EXPECTED_R6_BASE_REPO = "google/gemma-4-12B-it"
EXPECTED_30B_BASE_REPO = "meta-models/Muse-Glimmer-1.5-30B"
EXPECTED_30B_ALLOWED_SUFFIXES = ("q_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
# Pinned google/gemma-4-12B-it text architecture: 40 sliding + 8 full = 48 layers.
EXPECTED_12B_NUM_LAYERS = 48
# Pinned meta-models/Muse-Glimmer-1.5-30B text architecture: 52 decoder layers.
EXPECTED_30B_NUM_LAYERS = 52
# Pinned Qwen/Qwen4-35B-A3B full-attention layers (10 of 40).
EXPECTED_35B_FULL_ATTN_LAYERS = frozenset({3, 7, 11, 15, 19, 23, 27, 31, 35, 39})
EXPECTED_CONFIG_LAYERS = {
    "gen83-12b-dense-run.json": EXPECTED_12B_NUM_LAYERS,
    "gen83-30b-dense-run.json": EXPECTED_30B_NUM_LAYERS,
}
EXPECTED_12B_LAYER_TYPES = tuple(
    "full_attention" if (idx + 1) % 6 == 0 else "sliding_attention"
    for idx in range(EXPECTED_12B_NUM_LAYERS)
)

FORBIDDEN_PATTERNS = (
    re.compile(r"\bk_proj\b", re.IGNORECASE),
    re.compile(r"\bq/k/v/o\b", re.IGNORECASE),
    re.compile(r"\bq/k\b", re.IGNORECASE),
)

CANONICAL_LM_MODULES = (
    "model.language_model.layers.0.self_attn.q_proj",
    "model.language_model.layers.0.self_attn.k_proj",
    "model.language_model.layers.0.self_attn.v_proj",
    "model.language_model.layers.0.self_attn.o_proj",
    "model.language_model.layers.0.mlp.gate_proj",
    "model.language_model.layers.0.mlp.up_proj",
    "model.language_model.layers.0.mlp.down_proj",
    "model.visual.blocks.0.attn.q_proj",
    "model.visual.blocks.0.attn.k_proj",
    "model.visual.blocks.0.attn.o_proj",
)


def find_kproj_references(obj: Any, prefix: str = "") -> list[str]:
    """Return every JSON path whose key or string value references k_proj."""
    hits: list[str] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if any(rx.search(str(key)) for rx in FORBIDDEN_PATTERNS):
                hits.append(f"{path} (key)")
            hits.extend(find_kproj_references(value, path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(find_kproj_references(item, f"{prefix}[{idx}]"))
    elif isinstance(obj, str):
        for rx in FORBIDDEN_PATTERNS:
            if rx.search(obj):
                hits.append(f"{prefix}: {obj!r}")
                break
    return hits


def _canonical_modules_for_layers(num_layers: int) -> list[str]:
    modules: list[str] = []
    for layer in range(num_layers):
        modules.extend((
            f"model.language_model.layers.{layer}.self_attn.q_proj",
            f"model.language_model.layers.{layer}.self_attn.k_proj",
            f"model.language_model.layers.{layer}.self_attn.v_proj",
            f"model.language_model.layers.{layer}.self_attn.o_proj",
            f"model.language_model.layers.{layer}.self_attn.gate_proj",
            f"model.language_model.layers.{layer}.mlp.gate_proj",
            f"model.language_model.layers.{layer}.mlp.up_proj",
            f"model.language_model.layers.{layer}.mlp.down_proj",
        ))
    # Non-language-model modules across all three Gen-8.3 base architectures
    # (Gemma-4 12B embed_vision, Muse-Glimmer 30B vision_tower/adapter/projection,
    # Qwen4 35B visual blocks/merger, and lm_head) must never match target_modules.
    for block in range(27):
        modules.extend((
            f"model.visual.blocks.{block}.attn.q_proj",
            f"model.visual.blocks.{block}.attn.k_proj",
            f"model.visual.blocks.{block}.attn.v_proj",
            f"model.visual.blocks.{block}.attn.o_proj",
            f"model.visual.blocks.{block}.attn.qkv",
            f"model.visual.blocks.{block}.attn.proj",
        ))
    for vlayer in range(50):
        modules.extend((
            f"model.vision_tower.layers.{vlayer}.attn.q_proj",
            f"model.vision_tower.layers.{vlayer}.attn.k_proj",
            f"model.vision_tower.layers.{vlayer}.attn.v_proj",
            f"model.vision_tower.layers.{vlayer}.attn.o_proj",
            f"model.vision_tower.layers.{vlayer}.attn.proj",
            f"model.vision_tower.layers.{vlayer}.mlp.fc1",
            f"model.vision_tower.layers.{vlayer}.mlp.fc2",
        ))
    modules.extend((
        "model.vision_tower.patch_embedder.patch_embedding",
        "model.vision_adapter.fc1",
        "model.vision_adapter.fc2",
        "model.vision_projection",
        "model.visual.merger.linear_fc1",
        "model.visual.merger.linear_fc2",
        "model.embed_vision.patch_dense",
        "model.embed_vision.multimodal_embedder.embedding_projection",
        "lm_head",
    ))
    return modules


def validate_target_regex(
    pattern: str,
    *,
    label: str,
    required_suffixes: tuple[str, ...] = ("q_proj", "o_proj"),
    forbidden_suffixes: tuple[str, ...] = ("k_proj",),
    num_layers: int = EXPECTED_12B_NUM_LAYERS,
) -> list[str]:
    """Compile a target_modules regex and verify all layers match required targets and never k_proj/vision."""
    if not isinstance(pattern, str) or not pattern.strip():
        raise ValueError(f"{label}: target_modules must be a non-empty regex string")
    try:
        rx = re.compile(pattern)
    except re.error as exc:
        raise ValueError(f"{label}: invalid target_modules regex: {exc}") from exc

    all_candidates = _canonical_modules_for_layers(num_layers)
    all_matched = [name for name in all_candidates if rx.fullmatch(name)]
    if not all_matched:
        raise ValueError(f"{label}: target_modules matches zero canonical language_model modules")
    non_lm_hits = [name for name in all_matched if ".language_model." not in name]
    if non_lm_hits:
        raise ValueError(f"{label}: target_modules must not match vision or non-language_model modules: {non_lm_hits[:6]}")
    for suffix in forbidden_suffixes:
        bad = [name for name in all_matched if name.endswith(f".{suffix}")]
        if bad:
            raise ValueError(f"{label}: target_modules must not match {suffix}: {bad}")
    matched_set = set(all_matched)
    for layer in range(num_layers):
        for suffix in required_suffixes:
            expected = f"model.language_model.layers.{layer}.self_attn.{suffix}"
            if expected not in matched_set:
                raise ValueError(
                    f"{label}: target_modules must match {expected} across all {num_layers} layers"
                )
    return [name for name in CANONICAL_LM_MODULES if rx.fullmatch(name)]


def _check_35b_trainer_excludes_kproj(repo_root: Path) -> None:
    trainer_path = repo_root / "scripts" / "gen83_35b_a3b_forge_train.py"
    if not trainer_path.is_file():
        return
    spec = importlib.util.spec_from_file_location("_gen83_35b_trainer", trainer_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load {trainer_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    linear = SimpleNamespace(weight=SimpleNamespace(ndim=2))
    modules = [
        (f"model.language_model.layers.{layer}.self_attn.{p}", linear)
        for layer in sorted(EXPECTED_35B_FULL_ATTN_LAYERS)
        for p in ("q_proj", "k_proj", "v_proj", "o_proj")
    ]
    paths = mod.select_targets(modules, set(EXPECTED_35B_FULL_ATTN_LAYERS))
    if any("k_proj" in p for p in paths):
        raise ValueError(f"gen83_35b_a3b_forge_train.select_targets still selects k_proj: {paths}")
    expected_35b = {
        f"model.language_model.layers.{layer}.self_attn.{p}"
        for layer in EXPECTED_35B_FULL_ATTN_LAYERS
        for p in ("q_proj", "v_proj", "o_proj")
    }
    if set(paths) != expected_35b:
        raise ValueError(f"gen83_35b_a3b_forge_train.select_targets unexpected targets: {paths}")


def validate_gen83_configs(configs_dir: Path, *, repo_root: Path | None = None) -> dict[str, Any]:
    """Validate all Gen-8.3 configs contain no k_proj weights and 12B pins r=6 q/o."""
    found = sorted(configs_dir.glob("gen83-*.json"))
    found_names = {p.name for p in found}
    missing = [name for name in REQUIRED_GEN83_CONFIGS if name not in found_names]
    if missing:
        raise ValueError(f"missing required Gen-8.3 config(s): {missing}")

    r6_summary: dict[str, Any] = {}
    for path in found:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not data:
            raise ValueError(f"{path.name}: config must be a non-empty JSON object")

        hits = find_kproj_references(data)
        if hits:
            raise ValueError(f"{path.name}: forbidden k_proj reference(s): {hits}")

        training = data.get("training")
        if path.name == R6_CONFIG_NAME:
            if not isinstance(training, dict):
                raise ValueError(f"{path.name}: missing training block")
            lora_r = training.get("lora_r")
            lora_alpha = training.get("lora_alpha")
            if type(lora_r) is not int or lora_r != EXPECTED_R6_RANK:
                raise ValueError(f"{path.name}: training.lora_r must be {EXPECTED_R6_RANK}, got {lora_r!r}")
            if type(lora_alpha) is not int or lora_alpha <= 0:
                raise ValueError(f"{path.name}: training.lora_alpha must be a positive int, got {lora_alpha!r}")
            matched = validate_target_regex(
                training.get("target_modules", ""),
                label=path.name,
                required_suffixes=("q_proj", "o_proj"),
                forbidden_suffixes=("k_proj", "v_proj", "gate_proj", "up_proj", "down_proj"),
                num_layers=EXPECTED_12B_NUM_LAYERS,
            )
            r6_summary = {
                "path": path.name,
                "lora_r": lora_r,
                "lora_alpha": lora_alpha,
                "target_modules": training["target_modules"],
                "matched_canonical_modules": matched,
            }
        elif isinstance(training, dict) and "target_modules" in training:
            validate_target_regex(
                training["target_modules"],
                label=path.name,
                required_suffixes=("q_proj", "o_proj"),
                forbidden_suffixes=("k_proj",),
                num_layers=EXPECTED_CONFIG_LAYERS.get(path.name, max(EXPECTED_CONFIG_LAYERS.values())),
            )

    if repo_root is not None:
        _check_35b_trainer_excludes_kproj(repo_root)

    return {
        "configs_checked": [p.name for p in found],
        "r6_config": r6_summary,
    }


def build_tiny_gemma4_unified(seed: int = 44):
    """Instantiate an offline tiny Gemma4UnifiedForConditionalGeneration matching 12B layout."""
    import torch
    from transformers import (
        Gemma4UnifiedConfig,
        Gemma4UnifiedForConditionalGeneration,
        Gemma4UnifiedTextConfig,
        Gemma4UnifiedVisionConfig,
    )

    torch.manual_seed(seed)
    text_cfg = Gemma4UnifiedTextConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=16,
        num_global_key_value_heads=1,
        vocab_size=256,
        max_position_embeddings=128,
        layer_types=["sliding_attention", "full_attention"],
        attention_k_eq_v=True,
    )
    vision_cfg = Gemma4UnifiedVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
    )
    model = Gemma4UnifiedForConditionalGeneration(
        Gemma4UnifiedConfig(text_config=text_cfg, vision_config=vision_cfg)
    )
    model.eval()
    return model


def build_meta_gemma4_12b_48layer():
    """Instantiate a zero-memory 48-layer meta Gemma4UnifiedForConditionalGeneration matching 12B depth."""
    import torch
    from transformers import (
        Gemma4UnifiedConfig,
        Gemma4UnifiedForConditionalGeneration,
        Gemma4UnifiedTextConfig,
        Gemma4UnifiedVisionConfig,
    )

    text_cfg = Gemma4UnifiedTextConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=EXPECTED_12B_NUM_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=16,
        num_global_key_value_heads=1,
        vocab_size=256,
        max_position_embeddings=128,
        layer_types=list(EXPECTED_12B_LAYER_TYPES),
        attention_k_eq_v=True,
    )
    vision_cfg = Gemma4UnifiedVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
    )
    with torch.device("meta"):
        model = Gemma4UnifiedForConditionalGeneration(
            Gemma4UnifiedConfig(text_config=text_cfg, vision_config=vision_cfg)
        )
    model.eval()
    return model


def validate_adapter_tensors(
    state_dict: Mapping[str, Any],
    *,
    expected_rank: int = EXPECTED_R6_RANK,
    allowed_suffixes: tuple[str, ...] = ("q_proj", "o_proj"),
    check_finite: bool = True,
) -> dict[str, Any]:
    """Verify an adapter state dict targets only allowed language_model modules at exact rank."""
    import torch

    if not state_dict:
        raise ValueError("adapter state dict is empty")
    k_keys = [k for k in state_dict if "k_proj" in k.lower()]
    if k_keys:
        raise ValueError(f"adapter contains forbidden k_proj tensors: {k_keys}")

    sides: dict[str, set[str]] = {}
    for key, tensor in state_dict.items():
        if check_finite and tensor.device.type != "meta" and not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"non-finite values in adapter tensor: {key}")
        if ".lora_A." in key:
            if tensor.ndim != 2 or tensor.shape[0] != expected_rank:
                raise ValueError(f"{key}: expected rank {expected_rank} on dim 0, got shape {tuple(tensor.shape)}")
            sides.setdefault(key.split(".lora_A.", 1)[0], set()).add("A")
        elif ".lora_B." in key:
            if tensor.ndim != 2 or tensor.shape[1] != expected_rank:
                raise ValueError(f"{key}: expected rank {expected_rank} on dim 1, got shape {tuple(tensor.shape)}")
            sides.setdefault(key.split(".lora_B.", 1)[0], set()).add("B")
        else:
            raise ValueError(f"unexpected non-LoRA adapter tensor key: {key}")

    incomplete = [m for m, s in sides.items() if s != {"A", "B"}]
    if incomplete:
        raise ValueError(f"adapter modules missing lora_A or lora_B: {incomplete}")
    disallowed = [
        m for m in sorted(sides)
        if ".language_model." not in m
        or ".visual." in m
        or ".vision_tower." in m
        or ".vision_adapter." in m
        or ".vision_projection" in m
        or ".embed_vision." in m
        or not any(m.endswith(f".{suffix}") for suffix in allowed_suffixes)
    ]
    if disallowed:
        raise ValueError(f"adapter targets disallowed modules outside {allowed_suffixes}: {disallowed}")
    for suffix in allowed_suffixes:
        if not any(m.endswith(f".{suffix}") for m in sides):
            raise ValueError(f"adapter must cover {suffix}; got {sorted(sides)}")

    return {
        "rank": expected_rank,
        "tensor_count": len(state_dict),
        "adapted_modules": sorted(sides),
    }


def validate_r6_model_graph(config_path: Path) -> dict[str, Any]:
    """Build, attach, save, reload, forward-pass, and merge the Gen-8.3 r=6 model graph."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict
    from safetensors.torch import load_file

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    base_repo = cfg.get("base_model", {}).get("repo")
    if base_repo != EXPECTED_R6_BASE_REPO:
        raise ValueError(f"{config_path.name}: expected base_model.repo {EXPECTED_R6_BASE_REPO!r}, got {base_repo!r}")

    training = cfg["training"]
    lora_r = training.get("lora_r")
    lora_alpha = training.get("lora_alpha")
    if type(lora_r) is not int or lora_r != EXPECTED_R6_RANK:
        raise ValueError(f"{config_path.name}: expected lora_r == {EXPECTED_R6_RANK}, got {lora_r!r}")
    if type(lora_alpha) is not int or lora_alpha <= 0:
        raise ValueError(f"{config_path.name}: expected positive int lora_alpha, got {lora_alpha!r}")
    lora_dropout = float(training["lora_dropout"])
    target_modules = str(training["target_modules"])

    def _expected_qo_modules(model) -> list[str]:
        return sorted(
            f"base_model.model.{name}"
            for name, mod in model.named_modules()
            if isinstance(mod, torch.nn.Linear)
            and ".language_model." in name
            and ".visual." not in name
            and name.endswith((".q_proj", ".o_proj"))
        )

    # First verify the exact target set across all 48 layers of the pinned 12B architecture on meta device
    # so regexes that admit k_proj or drop q_proj/o_proj on layers 10..47 fail closed before the tiny round-trip.
    meta_base = build_meta_gemma4_12b_48layer()
    expected_48_modules = _expected_qo_modules(meta_base)
    if len(expected_48_modules) != EXPECTED_12B_NUM_LAYERS * 2:
        raise ValueError(
            f"48-layer meta Gemma4 graph has {len(expected_48_modules)} q/o modules, "
            f"expected {EXPECTED_12B_NUM_LAYERS * 2}"
        )
    meta_lora = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    meta_peft = get_peft_model(meta_base, meta_lora)
    meta_trainable = [n for n, p in meta_peft.named_parameters() if p.requires_grad]
    if not meta_trainable:
        raise ValueError("48-layer r=6 PEFT meta graph has zero trainable parameters")
    meta_k_trainable = [n for n in meta_trainable if "k_proj" in n.lower()]
    if meta_k_trainable:
        raise ValueError(f"48-layer r=6 PEFT meta graph has trainable k_proj parameters: {meta_k_trainable}")
    meta_sd = get_peft_model_state_dict(meta_peft)
    meta_info = validate_adapter_tensors(meta_sd, expected_rank=EXPECTED_R6_RANK, check_finite=False)
    if meta_info["adapted_modules"] != expected_48_modules:
        missing = sorted(set(expected_48_modules) - set(meta_info["adapted_modules"]))
        extra = sorted(set(meta_info["adapted_modules"]) - set(expected_48_modules))
        raise ValueError(
            f"48-layer r=6 PEFT meta graph adapted modules mismatch: missing={missing[:4]} extra={extra[:4]}"
        )
    del meta_peft, meta_base

    base = build_tiny_gemma4_unified(seed=44)
    expected_modules = _expected_qo_modules(base)
    torch.manual_seed(44)
    input_ids = torch.randint(0, 256, (1, 8))
    with torch.no_grad():
        base_logits = base(input_ids=input_ids).logits

    lora = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    peft_model = get_peft_model(base, lora)
    peft_model.eval()

    # Give lora_B deterministic non-zero weights so save/reload/merge cannot pass as a no-op.
    gen = torch.Generator().manual_seed(44)
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if param.requires_grad and ".lora_B." in name:
                param.copy_(torch.randn(param.shape, generator=gen, dtype=param.dtype) * 0.05)

    trainable_names = [n for n, p in peft_model.named_parameters() if p.requires_grad]
    if not trainable_names:
        raise ValueError("r=6 PEFT graph has zero trainable parameters")
    k_trainable = [n for n in trainable_names if "k_proj" in n.lower()]
    if k_trainable:
        raise ValueError(f"r=6 PEFT graph has trainable k_proj parameters: {k_trainable}")

    live_sd = get_peft_model_state_dict(peft_model)
    live_info = validate_adapter_tensors(live_sd, expected_rank=EXPECTED_R6_RANK)
    if live_info["adapted_modules"] != expected_modules:
        raise ValueError(
            f"r=6 PEFT graph adapted modules {live_info['adapted_modules']} != expected {expected_modules}"
        )

    with torch.no_grad():
        logits_before = peft_model(input_ids=input_ids).logits
    if tuple(logits_before.shape) != (1, 8, 256) or not bool(torch.isfinite(logits_before).all()):
        raise ValueError("r=6 PEFT graph forward pass produced invalid logits")
    if bool(torch.equal(logits_before, base_logits)):
        raise ValueError("r=6 PEFT graph forward pass was a no-op (identical to base logits)")

    with tempfile.TemporaryDirectory(prefix="gen83-r6-graph-") as tmp:
        adapter_dir = Path(tmp) / "adapter"
        peft_model.save_pretrained(adapter_dir)

        saved_cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
        if saved_cfg.get("r") != EXPECTED_R6_RANK:
            raise ValueError(f"saved adapter_config.json has r={saved_cfg.get('r')!r}, expected {EXPECTED_R6_RANK}")
        if find_kproj_references(saved_cfg):
            raise ValueError(f"saved adapter_config.json references k_proj: {saved_cfg}")

        saved_sd = load_file(str(adapter_dir / "adapter_model.safetensors"))
        saved_info = validate_adapter_tensors(saved_sd, expected_rank=EXPECTED_R6_RANK)
        if saved_info["adapted_modules"] != expected_modules:
            raise ValueError(
                f"saved r=6 adapter modules {saved_info['adapted_modules']} != expected {expected_modules}"
            )

        fresh_base = build_tiny_gemma4_unified(seed=44)
        reloaded = PeftModel.from_pretrained(fresh_base, adapter_dir, local_files_only=True)
        reloaded.eval()
        reloaded_sd = get_peft_model_state_dict(reloaded)
        if reloaded_sd.keys() != saved_sd.keys() or not all(
            torch.equal(saved_sd[k], reloaded_sd[k]) for k in saved_sd
        ):
            raise ValueError("reloaded r=6 adapter tensors differ from saved safetensors")

        with torch.no_grad():
            logits_reloaded = reloaded(input_ids=input_ids).logits
        if not bool(torch.allclose(logits_before, logits_reloaded, atol=1e-5)):
            raise ValueError("reloaded r=6 model graph logits diverge from pre-save logits")

        merged = reloaded.merge_and_unload(safe_merge=True)
        merged.eval()
        with torch.no_grad():
            logits_merged = merged(input_ids=input_ids).logits
        if tuple(logits_merged.shape) != (1, 8, 256) or not bool(torch.isfinite(logits_merged).all()):
            raise ValueError("merged r=6 model graph forward pass produced invalid logits")
        if not bool(torch.allclose(logits_before, logits_merged, atol=1e-4)):
            raise ValueError("merged r=6 model graph logits diverge from pre-merge logits")

    return {
        "base_model": base_repo,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "k_proj_tensors": 0,
        "meta_48layer_adapted_module_count": len(meta_info["adapted_modules"]),
        "meta_48layer_tensor_count": meta_info["tensor_count"],
        "adapter_tensor_count": live_info["tensor_count"],
        "adapted_module_count": len(live_info["adapted_modules"]),
        "adapted_modules": live_info["adapted_modules"],
        "reloaded_bit_exact": True,
        "merged_forward_finite": True,
    }


def validate_30b_meta_graph(config_path: Path) -> dict[str, Any]:
    """Attach the 30B-Dense LoRA config to MuseGlimmerForConditionalGeneration on meta device and verify zero k_proj/vision."""
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
    from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    base_repo = cfg.get("base_model", {}).get("repo")
    if base_repo != EXPECTED_30B_BASE_REPO:
        raise ValueError(f"{config_path.name}: expected base_model.repo {EXPECTED_30B_BASE_REPO!r}, got {base_repo!r}")

    training = cfg["training"]
    lora_r = training.get("lora_r")
    lora_alpha = training.get("lora_alpha")
    if type(lora_r) is not int or lora_r <= 0:
        raise ValueError(f"{config_path.name}: expected positive int lora_r, got {lora_r!r}")
    if type(lora_alpha) is not int or lora_alpha <= 0:
        raise ValueError(f"{config_path.name}: expected positive int lora_alpha, got {lora_alpha!r}")
    lora_dropout = float(training["lora_dropout"])
    target_modules = str(training["target_modules"])

    with torch.device("meta"):
        meta_base = MuseGlimmerForConditionalGeneration(MuseGlimmerConfig())
    expected_modules = sorted(
        f"base_model.model.{name}"
        for name, mod in meta_base.named_modules()
        if isinstance(mod, torch.nn.Linear)
        and ".language_model." in name
        and not name.endswith(".k_proj")
        and any(name.endswith(f".{suffix}") for suffix in EXPECTED_30B_ALLOWED_SUFFIXES)
    )
    if len(expected_modules) != EXPECTED_30B_NUM_LAYERS * 7:
        raise ValueError(
            f"30B MuseGlimmer meta graph has {len(expected_modules)} expected modules, "
            f"expected {EXPECTED_30B_NUM_LAYERS * 7}"
        )
    lora = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    meta_peft = get_peft_model(meta_base, lora)
    trainable_names = [n for n, p in meta_peft.named_parameters() if p.requires_grad]
    if not trainable_names:
        raise ValueError("30B MuseGlimmer PEFT meta graph has zero trainable parameters")
    k_trainable = [n for n in trainable_names if "k_proj" in n.lower()]
    if k_trainable:
        raise ValueError(f"30B MuseGlimmer PEFT meta graph has trainable k_proj parameters: {k_trainable[:6]}")
    meta_sd = get_peft_model_state_dict(meta_peft)
    meta_info = validate_adapter_tensors(
        meta_sd,
        expected_rank=lora_r,
        allowed_suffixes=EXPECTED_30B_ALLOWED_SUFFIXES,
        check_finite=False,
    )
    if meta_info["adapted_modules"] != expected_modules:
        missing = sorted(set(expected_modules) - set(meta_info["adapted_modules"]))
        extra = sorted(set(meta_info["adapted_modules"]) - set(expected_modules))
        raise ValueError(
            f"30B MuseGlimmer PEFT meta graph adapted modules mismatch: missing={missing[:4]} extra={extra[:4]}"
        )
    return {
        "base_model": base_repo,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "k_proj_tensors": 0,
        "adapted_module_count": len(meta_info["adapted_modules"]),
        "adapter_tensor_count": meta_info["tensor_count"],
    }


def _expect_failure(label: str, fn) -> str:
    try:
        fn()
    except ValueError as exc:
        return f"PASS ({label}): rejected with {exc}"
    raise AssertionError(f"negative control {label!r} unexpectedly passed")


def run_negative_controls(configs_dir: Path) -> list[str]:
    """Prove every planted k_proj or rank regression is rejected."""
    results: list[str] = []
    with tempfile.TemporaryDirectory(prefix="gen83-kproj-neg-") as tmp:
        base_dir = Path(tmp) / "base"
        base_dir.mkdir()
        for src in sorted(configs_dir.glob("gen83-*.json")):
            (base_dir / src.name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

        def mutated_dir(name: str, file_name: str, mutator):
            d = Path(tmp) / name
            d.mkdir()
            for src in sorted(base_dir.glob("gen83-*.json")):
                data = json.loads(src.read_text(encoding="utf-8"))
                if src.name == file_name:
                    mutator(data)
                (d / src.name).write_text(json.dumps(data, indent=2), encoding="utf-8")
            return d

        results.append(_expect_failure(
            "12b-reintroduce-k_proj",
            lambda: validate_gen83_configs(mutated_dir(
                "c1", "gen83-12b-dense-run.json",
                lambda d: d["training"].__setitem__("target_modules", r".*language_model.*\.(q_proj|k_proj|o_proj)$"),
            )),
        ))
        results.append(_expect_failure(
            "30b-reintroduce-k_proj",
            lambda: validate_gen83_configs(mutated_dir(
                "c2", "gen83-30b-dense-run.json",
                lambda d: d["training"].__setitem__(
                    "target_modules",
                    r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
                ),
            )),
        ))
        results.append(_expect_failure(
            "35b-reintroduce-qkvo",
            lambda: validate_gen83_configs(mutated_dir(
                "c3", "gen83-35b-a3b-run.json",
                lambda d: d["training"].__setitem__("lora_targets", "q/k/v/o projections only"),
            )),
        ))
        results.append(_expect_failure(
            "12b-rank-drift-r64",
            lambda: validate_gen83_configs(mutated_dir(
                "c4", "gen83-12b-dense-run.json",
                lambda d: d["training"].__setitem__("lora_r", 64),
            )),
        ))
        results.append(_expect_failure(
            "12b-target-drift-v_proj",
            lambda: validate_gen83_configs(mutated_dir(
                "c5", "gen83-12b-dense-run.json",
                lambda d: d["training"].__setitem__("target_modules", r".*language_model.*\.(q_proj|v_proj|o_proj)$"),
            )),
        ))
        results.append(_expect_failure(
            "12b-vision-leak",
            lambda: validate_gen83_configs(mutated_dir(
                "c6", "gen83-12b-dense-run.json",
                lambda d: d["training"].__setitem__("target_modules", r".*\.(q_proj|o_proj)$"),
            )),
        ))
        missing_dir = Path(tmp) / "c7"
        missing_dir.mkdir()
        results.append(_expect_failure(
            "missing-required-configs",
            lambda: validate_gen83_configs(missing_dir),
        ))
        results.append(_expect_failure(
            "regex-wildcard-matching-k_proj",
            lambda: validate_target_regex(r".*language_model.*_proj$", label="wildcard"),
        ))
        results.append(_expect_failure(
            "regex-unanchored-fails-peft-fullmatch",
            lambda: validate_target_regex(r"language_model\..*\.(q_proj|o_proj)$", label="unanchored"),
        ))
        results.append(_expect_failure(
            "12b-late-layer-k_proj",
            lambda: validate_gen83_configs(mutated_dir(
                "c9", "gen83-12b-dense-run.json",
                lambda d: d["training"].__setitem__(
                    "target_modules",
                    r".*language_model\.layers\.(?:\d+\.self_attn\.[qo]|\d{2}\.self_attn\.[qko])_proj$",
                ),
            )),
        ))
        results.append(_expect_failure(
            "12b-single-digit-layer-drops-10-47",
            lambda: validate_gen83_configs(mutated_dir(
                "c10", "gen83-12b-dense-run.json",
                lambda d: d["training"].__setitem__(
                    "target_modules",
                    r".*language_model\.layers\.\d\.self_attn\.(q_proj|o_proj)$",
                ),
            )),
        ))
        results.append(_expect_failure(
            "30b-late-layer-48-51-k_proj",
            lambda: validate_gen83_configs(mutated_dir(
                "c11", "gen83-30b-dense-run.json",
                lambda d: d["training"].__setitem__(
                    "target_modules",
                    r".*language_model.*\.(q_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
                    r"|.*language_model\.layers\.(?:4[89]|5[01])\.self_attn\.[k]_proj$",
                ),
            )),
        ))
        results.append(_expect_failure(
            "30b-vision-tower-k_proj",
            lambda: validate_gen83_configs(mutated_dir(
                "c12", "gen83-30b-dense-run.json",
                lambda d: d["training"].__setitem__(
                    "target_modules",
                    r".*language_model.*\.(q_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
                    r"|.*\.layers\.\d+\.attn\.[qkv]_proj$",
                ),
            )),
        ))

    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("check", "negative-control"):
        p = sub.add_parser(name)
        p.add_argument("--configs-dir", type=Path, default=DEFAULT_CONFIGS)
        if name == "check":
            p.add_argument(
                "--skip-graph",
                action="store_true",
                help="Validate configs only (skip live torch/transformers/peft r=6 model graph load).",
            )
    args = parser.parse_args(argv)

    try:
        if args.cmd == "negative-control":
            controls = run_negative_controls(args.configs_dir)
            for line in controls:
                print(line)
            print(f"negative-control: {len(controls)}/{len(controls)} ok")
            return 0

        config_report = validate_gen83_configs(args.configs_dir, repo_root=ROOT)
        report: dict[str, Any] = {"configs": config_report}
        if not args.skip_graph:
            report["r6_model_graph"] = validate_r6_model_graph(args.configs_dir / R6_CONFIG_NAME)
            report["dense_30b_meta_graph"] = validate_30b_meta_graph(args.configs_dir / DENSE_30B_CONFIG_NAME)
        print(json.dumps(report, indent=2))
        return 0
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
