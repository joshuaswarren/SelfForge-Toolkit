"""Resolve surgical LoRA targets from the actual text-layer schedule."""

from __future__ import annotations

import re
import sys
from os.path import commonprefix
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from selfforge.lora_scope import (  # noqa: E402
    LORA_MODES,
    _FULL,
    _HYBRID_TYPES,
    _RECURRENT,
    _TEXT_PROJECTION,
    _field,
    audit_lora_surgical_scope,
    classify_lora_module,
    normalize_peft_module,
    text_layer_schedule as _schedule,
)

__all__ = [
    "LORA_MODES",
    "_FULL",
    "_HYBRID_TYPES",
    "_RECURRENT",
    "_TEXT_PROJECTION",
    "_field",
    "_schedule",
    "audit_lora_surgical_scope",
    "classify_lora_module",
    "normalize_peft_module",
    "peft_targets",
]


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
