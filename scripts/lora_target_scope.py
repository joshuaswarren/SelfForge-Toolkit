"""Resolve surgical LoRA targets from the actual text-layer schedule."""

from __future__ import annotations

import re
from collections.abc import Mapping
from os.path import commonprefix

LORA_MODES = ("auto", "attention", "all")

# Qwen4 calls its full text attention indexed_attention. In a Jamba-style
# schedule the same slot is named attention, with mamba in recurrent slots.
_FULL = frozenset({"full_attention", "indexed_attention", "attention", "attn"})
_RECURRENT = frozenset({"linear_attention", "ssm", "mamba", "mamba2", "gated_delta_net",
                        "gated_deltanet", "deltanet", "recurrent", "recurrent_attention"})
_HYBRID_TYPES = ("qwen3_5", "qwen3_next", "qwen4_moe", "jamba", "bamba", "zamba",
                 "nemotron_h", "granite_moe_hybrid", "falcon_h1")
# Only direct children of text-stack attention modules. This deliberately
# cannot select a vision tower, MTP layer, MLP, indexer or SSM projection.
_TEXT_PROJECTION = re.compile(
    r"(?:(?:model\.)?(?:language_model|text_model)\.(?:model\.)?|model\.|transformer\.)?"
    r"layers\.(\d+)\.(?:self_attn|attention|attn)\."
    r"(?:q_proj|k_proj|v_proj|o_proj|qkv_proj|qkv|query_key_value|out_proj|dense|Wqkv)"
)


def _field(config, name, default=None):
    return config.get(name, default) if isinstance(config, Mapping) else getattr(config, name, default)


def _schedule(config):
    text = _field(config, "text_config") or config
    kinds = _field(text, "layer_types") or _field(text, "layers_block_type")
    depth = _field(text, "num_hidden_layers")
    indices = _field(text, "attn_layer_indices")
    families = (str(_field(text, "model_type", "")), str(_field(config, "model_type", "")))
    hybrid = (bool(kinds and _RECURRENT.intersection(kinds)) or indices is not None
              or any(family.startswith(_HYBRID_TYPES) for family in families))
    if kinds:
        # Some configs expose a schedule as a computed property; never
        # infer Qwen's alternating pattern from the model name or count.
        if depth is not None and len(kinds) != depth:
            raise ValueError("text layer schedule does not match num_hidden_layers")
        return hybrid, {i for i, kind in enumerate(kinds) if kind in _FULL}
    if indices is not None:
        return True, set(indices)
    return hybrid, None


def peft_targets(model, mode: str, legacy: str) -> str:
    """Exact PEFT/Hook regex for full-attention targets, or the legacy policy.

    ``auto`` selects the surgical policy only for declared hybrid layouts;
    ``attention`` explicitly requests it, also on dense text models.
    ``all`` is an explicit escape hatch to the trainer's legacy scope.
    """
    if mode == "all":
        return legacy
    if mode not in LORA_MODES:
        raise ValueError(f"unknown LoRA mode: {mode}")
    hybrid, layers = _schedule(model.config)
    if mode == "auto" and not hybrid:
        return legacy
    if hybrid and layers is None:
        raise ValueError("hybrid LoRA requires a checkpoint-declared full-attention schedule; "
                         "use --lora-mode all for the legacy scope")
    return target_regex(projection_paths(model, layers))


def projection_paths(model, layers):
    paths = []
    found = set()
    for name, module in model.named_modules():
        hit = _TEXT_PROJECTION.fullmatch(name)
        if hit is None or getattr(getattr(module, "weight", None), "ndim", None) != 2:
            continue
        layer = int(hit[1])
        if layers is None or layer in layers:
            paths.append(name)
            found.add(layer)
    if not paths or (layers is not None and found != layers):
        raise ValueError(f"no supported full-attention LoRA projections for text layers {sorted((layers or set()) - found)}")
    return paths


def target_regex(paths):
    # Match the shared text path once, then reject each attention parent only once.
    grouped: dict[str, list[str]] = {}
    atoms = []
    for path in paths:
        parent, sep, name = path.rpartition(".")
        if sep:
            grouped.setdefault(parent, []).append(name)
        else:
            atoms.append(path)
    alts = [re.escape(a) for a in atoms]
    if grouped:
        # commonprefix is a character-level prefix (layers.1 vs layers.10 split
        # mid-segment); correct only because escaped prefix + escaped remainder
        # reconstitute each parent exactly under the \A..\Z anchoring below.
        prefix = commonprefix(list(grouped))
        groups = "|".join(
            re.escape(parent[len(prefix):]) + r"\.(?:" + "|".join(map(re.escape, names)) + ")"
            for parent, names in grouped.items())
        alts.append(re.escape(prefix) + "(?:" + groups + ")")
    return r"\A(?:" + "|".join(alts) + r")\Z"
