"""Frobenius scale of Muse-Glimmer-1.5-30B text projections after weight edits."""
import math

import torch

MUSE_WIDTH = 6656
MUSE_RMS = 1 / (2 * math.sqrt(MUSE_WIDTH))


def is_muse_30b(config):
    return (config.model_type == "muse_glimmer"
            and config.text_config.hidden_size == MUSE_WIDTH)


@torch.no_grad()
def reproject_muse_(weight: torch.Tensor) -> None:
    """Rescale the entire matrix once, with the same target RMS for every fan-in."""
    if weight.ndim != 2 or not weight.is_floating_point():
        raise ValueError("expected a floating-point projection matrix")
    dtype = torch.promote_types(weight.dtype, torch.float32)
    norm = torch.linalg.vector_norm(weight, dtype=dtype)
    if not (torch.isfinite(norm) & (norm > 0)):
        raise ValueError("cannot project a matrix with zero or nonfinite Frobenius norm")
    weight.mul_(MUSE_RMS * math.sqrt(weight.numel()) / norm)


def merge_lora(adapter):
    """Capture adapted text layers before PEFT removes the wrappers. Never rescale the whole model."""
    base = adapter.get_base_model()
    if not is_muse_30b(base.config):
        return adapter.merge_and_unload()
    targets = []
    for name, layer in base.model.language_model.layers.named_modules():
        if not hasattr(layer, "lora_A"):
            continue
        # PEFT can inject zero-initialized factors even where the adapter has no update.
        for key in layer.active_adapters:
            if key in layer.lora_A and layer.lora_B[key].weight.any() and layer.lora_A[key].weight.any():
                targets.append(name)
                break
    merged = adapter.merge_and_unload()
    for name in targets:
        reproject_muse_(merged.model.language_model.layers.get_submodule(name).weight)
    return merged
