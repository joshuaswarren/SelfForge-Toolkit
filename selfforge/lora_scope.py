"""Pure-metadata #18040 surgical full-attention LoRA scope and compliance audit.

Shared single source of truth used by both training launchers
(``scripts/lora_target_scope.py``) and zero-download release inspection
(``selfforge/tensor_xray.py``). Depends only on the Python standard library.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

LORA_MODES = ("auto", "attention", "all")

# Qwen4 calls its full text attention indexed_attention. In a Jamba-style
# schedule the same slot is named attention, with mamba in recurrent slots.
_FULL = frozenset({"full_attention", "indexed_attention", "attention", "attn"})
_RECURRENT = frozenset({
    "linear_attention", "ssm", "mamba", "mamba2", "gated_delta_net",
    "gated_deltanet", "deltanet", "recurrent", "recurrent_attention",
})
_HYBRID_TYPES = (
    "qwen3_5", "qwen3_next", "qwen4_moe", "jamba", "bamba", "zamba",
    "nemotron_h", "granite_moe_hybrid", "falcon_h1",
)
# Only direct children of text-stack attention modules. This deliberately
# cannot select a vision tower, MTP layer, MLP, indexer or SSM projection.
_TEXT_PROJECTION = re.compile(
    r"(?:(?:model\.)?(?:language_model|text_model)\.(?:model\.)?|model\.|transformer\.)?"
    r"layers\.(\d+)\.(?:self_attn|attention|attn)\."
    r"(?:q_proj|k_proj|v_proj|o_proj|qkv_proj|qkv|query_key_value|out_proj|dense|Wqkv)"
)


def _field(config: Any, name: str, default: Any = None) -> Any:
    return config.get(name, default) if isinstance(config, Mapping) else getattr(config, name, default)


def text_layer_schedule(config: Any) -> tuple[bool, set[int] | None]:
    """Return ``(is_hybrid, full_attention_layer_indices_or_None)`` from config."""
    text = _field(config, "text_config") or config
    kinds = _field(text, "layer_types") or _field(text, "layers_block_type")
    depth = _field(text, "num_hidden_layers")
    indices = _field(text, "attn_layer_indices")
    if kinds is not None and (
        not isinstance(kinds, (list, tuple))
        or not all(isinstance(k, str) for k in kinds)
    ):
        raise ValueError("layer_types/layers_block_type must be a list of strings")
    if indices is not None and (
        not isinstance(indices, (list, tuple))
        or not all(isinstance(i, int) and not isinstance(i, bool) for i in indices)
    ):
        raise ValueError("attn_layer_indices must be a list of ints")
    families = (str(_field(text, "model_type", "")), str(_field(config, "model_type", "")))
    hybrid = (
        bool(kinds and _RECURRENT.intersection(kinds))
        or indices is not None
        or any(family.startswith(_HYBRID_TYPES) for family in families)
    )
    if kinds:
        # Some configs expose a schedule as a computed property; never
        # infer Qwen's alternating pattern from the model name or count.
        if depth is not None and len(kinds) != depth:
            raise ValueError("text layer schedule does not match num_hidden_layers")
        return hybrid, {i for i, kind in enumerate(kinds) if kind in _FULL}
    if indices is not None:
        return True, set(indices)
    return hybrid, None


def normalize_peft_module(name: str) -> str:
    """Strip PEFT's outer ``base_model.model.`` wrapper prefix if present."""
    if name.startswith("base_model.model."):
        return name[len("base_model.model."):]
    return name


def classify_lora_module(name: str) -> tuple[bool, int | None]:
    """Return ``(is_text_attention_projection, layer_index_or_None)``."""
    hit = _TEXT_PROJECTION.fullmatch(normalize_peft_module(name))
    if hit is None:
        return False, None
    return True, int(hit[1])


def _expected_dense_layers(config: Any) -> set[int] | None:
    text = _field(config, "text_config") or config
    depth = _field(text, "num_hidden_layers")
    if isinstance(depth, int) and not isinstance(depth, bool) and depth > 0:
        return set(range(depth))
    return None


def _resolve_expected_layers(
    base_config: Any,
) -> tuple[bool, set[int] | None, bool, str | None]:
    try:
        hybrid, declared = text_layer_schedule(base_config)
    except ValueError as exc:
        return False, None, False, str(exc)
    if hybrid and declared is None:
        return True, None, True, None
    expected = declared if declared is not None else _expected_dense_layers(base_config)
    return hybrid, expected, False, None


def _audit_against_config(
    attn_modules: list[tuple[str, int]],
    non_attn: list[str],
    covered: list[int],
    base_config: Any,
) -> dict[str, Any]:
    hybrid, expected, schedule_missing, schedule_error = _resolve_expected_layers(base_config)
    non_full = (
        [name for name, layer in attn_modules if layer not in expected]
        if expected is not None
        else []
    )
    missing = sorted(expected - set(covered)) if expected is not None else []
    out_of_scope = sorted(set(non_attn) | set(non_full))
    compliant = (
        schedule_error is None
        and not schedule_missing
        and bool(attn_modules)
        and not out_of_scope
        and not missing
    )
    return {
        "hybrid": hybrid,
        "schedule_missing": schedule_missing,
        "schedule_error": schedule_error,
        "declared_full_attention_layers": sorted(expected) if expected is not None else None,
        "covered_full_attention_layers": (
            sorted(set(covered) & expected) if expected is not None else covered
        ),
        "missing_full_attention_layers": missing,
        "non_full_attention_modules": non_full,
        "out_of_scope_modules": out_of_scope,
        "surgical_compliant": compliant,
    }


def audit_lora_surgical_scope(
    module_names: Iterable[str],
    base_config: Any = None,
) -> dict[str, Any]:
    """Audit LoRA module paths against the #18040 full-attention surgical scope.

    Works structurally when ``base_config`` is ``None`` (classifying text
    attention vs non-attention modules) and enforces the checkpoint-declared
    full-attention layer schedule when ``base_config`` is supplied.
    """
    names = sorted(module_names)
    attn_modules: list[tuple[str, int]] = []
    non_attn: list[str] = []
    for name in names:
        is_attn, layer = classify_lora_module(name)
        if is_attn and layer is not None:
            attn_modules.append((name, layer))
        else:
            non_attn.append(name)

    covered = sorted({layer for _, layer in attn_modules})
    report: dict[str, Any] = {
        "module_count": len(names),
        "text_attention_module_count": len(attn_modules),
        "text_attention_layers": covered,
        "non_attention_modules": non_attn,
        "attention_only": bool(attn_modules) and not non_attn,
        "config_checked": base_config is not None,
    }
    if base_config is not None:
        report.update(_audit_against_config(attn_modules, non_attn, covered, base_config))
    return report
