"""Gen-7 Qwen4 harness adapters (workbook #125, #331)."""
from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path

import torch

from delight import group_advantages

EFFORTS = ("low", "high", "xhigh")
MODES = ("capability", "compression")
# The Gen-8 routing window of the deterministic QSA backward
# (scripts/qsa_ordered_bwd.py, kept torch-free here for the recipe path).
QSA_ROUTING_WINDOW = 2048
# The loss puts the cap in float32 and the budgets in int64. Past these the first step fails, not the preset.
MAX_CAP = torch.finfo(torch.float32).max
MAX_BUDGET = torch.iinfo(torch.int64).max


def qsa_geometry(config: dict) -> dict:
    """The attention shape the deterministic QSA backward must serve.

    One writer per (key tile, kv head): q heads group onto kv heads, so
    ``num_attention_heads % num_key_value_heads`` must be 0, and head_dim
    must be a power of two for the kernel path. Missing
    ``num_key_value_heads`` means multi-head attention. Refuses a shape the
    backward cannot serve rather than training with reordered gradients.
    """
    text = _text_config(config)
    q_heads = text.get("num_attention_heads")
    kv_heads = text.get("num_key_value_heads", q_heads)
    head_dim = text.get("head_dim")
    if head_dim is None:
        hidden = text.get("hidden_size")
        if type(hidden) is int and type(q_heads) is int and q_heads and hidden % q_heads == 0:
            head_dim = hidden // q_heads
    # type() and not isinstance(): a JSON true is an int to isinstance.
    if not (type(q_heads) is int and type(kv_heads) is int and q_heads >= 1
            and 1 <= kv_heads <= q_heads and q_heads % kv_heads == 0
            and type(head_dim) is int and head_dim >= 1 and head_dim & (head_dim - 1) == 0):
        raise ValueError("checkpoint attention shape does not fit the deterministic QSA backward")
    return {"q_heads": q_heads, "kv_heads": kv_heads, "kv_group": q_heads // kv_heads,
            "head_dim": head_dim, "routing_window": QSA_ROUTING_WINDOW}


def _text_config(config: dict) -> dict:
    """The text tower's config. A `text_config: null` or a list is refused here, not at the first `.get`."""
    text = config.get("text_config", {}) if config.get("model_type") == "qwen4_moe" else config
    if not isinstance(text, dict):
        raise ValueError("text_config must be a mapping")
    return text


def validate(cfg: dict) -> None:
    # An empty YAML section loads as None and a mistyped one as a list or text. Refuse those by name:
    # the dry run and the recipe report a ValueError, and would show a traceback for anything else.
    if not isinstance(cfg, dict):
        raise ValueError("the Qwen4 preset must be a mapping")
    # The types too: 32.0 == 32, but a layer cannot have 32.0 rows and a pool cannot ask for 8.0 samples.
    if any(type(cfg.get(key)) is not int or cfg[key] != value
           for key, value in (("rank", 32), ("alpha", 64), ("group_size", 8))):
        raise ValueError("Qwen4 requires rank 32, alpha 64 and 8 rollouts per effort")
    for mode in MODES:
        budgets = cfg[mode].get("budgets") if isinstance(cfg.get(mode), dict) else None
        if not isinstance(budgets, dict) or not all(isinstance(pair, (list, tuple)) for pair in budgets.values()):
            raise ValueError(f"{mode} needs positive token and tool budgets for {EFFORTS}")
    cap = cfg.get("effort_weight_cap")
    # Weights average 1 over the step's tokens, so a cap below 1 would only shrink the loss.
    # Compared, not passed to math.isfinite: that raises OverflowError for a whole number past float64.
    if type(cap) not in (int, float) or not 1 <= cap <= MAX_CAP:
        raise ValueError("Qwen4 needs a finite effort_weight_cap of at least 1")
    lr = cfg.get("lr")
    if type(lr) not in (int, float) or not 0 < lr < math.inf:
        raise ValueError(f"Qwen4 needs a positive lr, got {lr!r} (YAML reads 2e-5 as text: write 2.0e-5)")
    for mode in MODES:
        budgets = cfg[mode]["budgets"]
        if set(budgets) != set(EFFORTS) or any(
            len(pair) != 2 or any(type(n) is not int or not 0 < n <= MAX_BUDGET for n in pair)
            for pair in budgets.values()
        ):
            raise ValueError(f"{mode} needs positive token and tool budgets for {EFFORTS}")
        pairs = [budgets[effort] for effort in EFFORTS]
        if any(tools >= tokens for tokens, tools in pairs) or any(
            small > large for lower, higher in zip(pairs, pairs[1:]) for small, large in zip(lower, higher)
        ):
            raise ValueError(f"{mode} budgets are [tokens, tool calls] and must not fall from low to xhigh")
        steps = cfg[mode].get("steps")
        if type(steps) is not int or steps < 1:
            raise ValueError(f"{mode} needs steps, a whole number of at least 1")


def targets(config: dict) -> tuple[str, ...]:
    """Read the checkpoint schedule. Transformers calls full attention indexed_attention."""
    composite = config.get("model_type") == "qwen4_moe"
    text = _text_config(config)
    layers = text.get("layer_types") or []
    full = {"full_attention", "indexed_attention"}
    if (text.get("model_type") != "qwen4_moe_text" or len(layers) != text.get("num_hidden_layers")
            or set(layers) - full - {"linear_attention"} or not full.intersection(layers)):
        raise ValueError("expected a Qwen4-MoE text schedule with full attention")
    root = "model.language_model" if composite else "model"
    return tuple(f"{root}.layers.{i}.self_attn.{p}_proj"
                 for i, kind in enumerate(layers) if kind in full for p in "qkvo")


def _adapted(model, cfg: dict) -> dict:
    """The modules that get a LoRA, by exact path, after every check that leaves the model alone."""
    validate(cfg)
    paths = targets(model.config.to_dict())
    qsa_geometry(model.config.to_dict())  # refuse a shape the deterministic backward cannot serve
    return {path: model.get_submodule(path) for path in paths}


def _lora_config(cfg: dict, paths):
    """Exact module paths: PEFT list targets would also match suffixes."""
    from peft import LoraConfig

    return LoraConfig(r=cfg["rank"], lora_alpha=cfg["alpha"], bias="none", lora_dropout=0, task_type="CAUSAL_LM",
                      target_modules="|".join(map(re.escape, paths)))


def attach(model, cfg: dict):
    """A fresh policy. ``load`` goes on from a saved one."""
    from peft import get_peft_model

    paths = _adapted(model, cfg)
    model.requires_grad_(False)
    policy = get_peft_model(model, _lora_config(cfg, paths))
    expected = {f"base_model.model.{path}.lora_{side}.default.weight" for path in paths for side in "AB"}
    if {name for name, p in policy.named_parameters() if p.requires_grad} != expected:
        raise ValueError("unexpected Qwen4 trainable parameters; refusing to train")
    return policy


# Fields of adapter_config.json that do not change what the tensors compute. `load` checks the names itself.
_NOT_COMPARED = {"target_modules", "base_model_name_or_path", "inference_mode", "revision", "task_type", "auto_mapping",
                 "peft_version"}


def load(model, cfg: dict, source: Path | str):
    """The policy saved at ``source`` by ``save_pretrained``, ready to train. ``model`` is a fresh copy of the base.

    ``PeftModel.from_pretrained`` only warns when a tensor is missing or named for another layout, and puts a
    fresh adapter in its place. It takes a NaN and another alpha without a warning. This refuses all of
    them before it touches the model. The optimizer's state is the caller's to save and load.
    """
    from safetensors.torch import load_file

    source = Path(source)
    modules = _adapted(model, cfg)
    try:
        saved = json.loads((source / "adapter_config.json").read_text())
        state = load_file(str(source / "adapter_model.safetensors"))
    except Exception as err:  # safetensors raises its own error types for a damaged file
        raise ValueError(f"{source}: cannot read the adapter: {err}") from err
    if not isinstance(saved, dict):
        raise ValueError(f"{source}/adapter_config.json must be a JSON object")
    want = _lora_config(cfg, modules).to_dict()
    # A field this PEFT does not know may be left at an off value, and nothing else.
    other = sorted(key for key in (saved.keys() | {"r", "lora_alpha"}) - _NOT_COMPARED
                   if (saved.get(key) != want[key] if key in want else saved[key]))
    if other:
        raise ValueError(f"{source}: the adapter was saved with other settings: "
                         + ", ".join(f"{key} {saved.get(key)!r}" for key in other))
    shapes = {f"base_model.model.{path}.lora_{side}.weight": shape for path, module in modules.items()
              for side, shape in (("A", (cfg["rank"], module.in_features)), ("B", (module.out_features, cfg["rank"])))}
    if state.keys() != shapes.keys():
        raise ValueError(f"{source}: the adapter is for other layers: missing {sorted(shapes.keys() - state.keys())[:2]}, "
                         f"not expected {sorted(state.keys() - shapes.keys())[:2]}")
    for name, shape in shapes.items():
        tensor = state[name]
        if tuple(tensor.shape) != shape or not tensor.is_floating_point():
            raise ValueError(f"{source}: {name} is {tensor.dtype} {tuple(tensor.shape)}, expected floating point {shape}")
        if not torch.isfinite(tensor.float()).all():  # in float32, which is what the policy trains in
            raise ValueError(f"{source}: {name} is not finite")
    policy = attach(model, cfg)
    with torch.no_grad():
        for name, parameter in policy.named_parameters():
            if parameter.requires_grad:
                parameter.copy_(state[name.replace(".default.", ".")])
    return policy


def rollout_plan(cfg: dict, mode: str, tasks: list[dict], seed: int) -> list[dict]:
    """Filter on three prior base attempts, never on the current policy's rewards."""
    validate(cfg)
    if mode not in MODES:
        raise ValueError(f"unknown Qwen4 mode: {mode}")
    if not all(isinstance(row, dict) and isinstance(row.get("task_id"), str) and row["task_id"] for row in tasks):
        raise ValueError("each task needs a unique string task_id")
    by_id = {row["task_id"]: row for row in tasks}
    if len(by_id) != len(tasks):
        raise ValueError("each task needs a unique string task_id")
    plan = []
    for effort in EFFORTS:
        keep, never = [], []
        for key in sorted(by_id):
            if mode == "compression":
                keep.append(key)
                continue
            prior = by_id[key].get("base_passes")
            passes = prior.get(effort) if isinstance(prior, dict) else None
            if type(passes) is not int or not 0 <= passes <= 3:
                raise ValueError(f"{key}: expected base_passes.{effort} in [0, 3]")
            if passes == 0:
                never.append(key)
            elif passes < 3:
                keep.append(key)
        keep.extend(random.Random(f"{seed}:{effort}").sample(never, len(never) // 10))
        if not keep:
            raise ValueError(f"no {effort} tasks after filtering")
        plan.append({"chat_template_kwargs": {"reasoning_effort": effort}, "task_ids": keep,
                     "samples_per_task": cfg["group_size"], "budgets": cfg[mode]["budgets"][effort]})
    return plan


def rewards(cfg, mode, passed, tokens, tools):
    """Shape verified passes only. Rows are low, high, xhigh, respectively."""
    if mode not in MODES:
        raise ValueError(f"unknown Qwen4 mode: {mode}")
    limits = torch.tensor([cfg[mode]["budgets"][e] for e in EFFORTS], device=passed.device)
    # `validate` checks this, but a config can skip it. A negative budget pays for more
    # tokens and more tool calls; a tool budget of 0 gives 0 / 0.
    if not (limits > 0).all():
        raise ValueError(f"{mode} budgets must be positive")
    # NaN fails both tests. A negative count would earn more than the largest reward.
    if not ((tokens >= 0).all() and (tools >= 0).all()):
        raise ValueError("token and tool counts must be at least 0")
    length, calls = limits.T.unsqueeze(-1).unbind()
    return passed.float() * (1 + .2 * (1 - tools / calls).clamp_min(0) - .2 * (tokens / length).clamp_max(1))


def effort_weights(tokens: torch.Tensor, cap: float) -> torch.Tensor:
    """Advantage scale of each effort, from its trained tokens in one optimizer step.

    ``N / (K * N_e)``, with N the step's tokens and K the efforts present, turns
    the step's token mean into the mean of one token mean per effort, so long
    xhigh rollouts do not dominate. An effort at the cap weighs less than 1/K;
    the others keep their weight. An absent effort gets 0. Same rule as
    ``loss_group_max_weight`` in the trl-recipes Qwen4-35B-A3B patch.
    """
    if type(cap) not in (int, float) or not 1 <= cap <= MAX_CAP:
        raise ValueError("effort_weight_cap must be a number from 1 through the largest finite float32 value")
    # float16 cannot hold the sum of a normal step, and the loss divided by inf is 0 with no gradient.
    # bfloat16 rounds every count above 256.
    if tokens.dtype in (torch.float16, torch.bfloat16):
        raise ValueError("token counts in half precision are not exact; pass integers")
    present = tokens > 0
    if not (torch.isfinite(tokens) & (tokens >= 0)).all() or not present.any():
        raise ValueError("an optimizer step needs trained tokens")
    # Sum in the loss's arithmetic, not int64: valid individual counts can overflow an integer sum.
    counts = tokens if tokens.is_floating_point() else tokens.float()
    total = counts.sum()
    if tokens.is_floating_point() and not torch.isfinite(total):
        raise ValueError("the total number of trained tokens must be finite")
    fair = total / present.sum() / counts.clamp_min(1)
    # As a float: torch cannot take a whole number past 64 bits, and `validate` allows any up to MAX_CAP.
    return torch.where(present, fair.clamp_max(float(cap)), 0.)


def grpo_loss(cfg, mode, logp, old_logp, mask, passed, tools, clip=0.2, step_tokens=None):
    """One group per effort. Mask only generated tokens, not prompts, tool results or padding.

    With gradient accumulation, pass ``step_tokens``: the trained tokens of
    each effort over the whole step. The losses then sum to the step's loss,
    so do not divide them by the number of micro-batches.
    """
    shape = (len(EFFORTS), cfg["group_size"])
    if (passed.shape != shape or tools.shape != shape or passed.dtype != torch.bool or mask.dtype != torch.bool
            or logp.ndim != 3 or logp.shape[:2] != shape or mask.shape != logp.shape or old_logp.shape != logp.shape):
        raise ValueError("expected [effort, rollout, token] log-probs and mask, [effort, rollout] passes and tools")
    counts = mask.sum(-1)
    if (counts == 0).any() or not (tools >= 0).all():
        raise ValueError("empty rollout or negative tool count")
    if not 0 <= clip <= MAX_CAP:
        raise ValueError("clip must be between 0 and the largest finite float32 value")
    trained = counts.sum(-1)
    step = trained if step_tokens is None else torch.as_tensor(step_tokens, device=trained.device)
    if step.shape != trained.shape or not (torch.isfinite(step) & (step >= trained)).all():
        raise ValueError("step_tokens must count each effort's tokens over the whole step")
    step_total = step.sum(dtype=torch.float32)
    if not torch.isfinite(step_total):
        raise ValueError("step_tokens total must be finite in float32")
    advantages, _ = group_advantages(rewards(cfg, mode, passed, counts, tools))
    # A preset from before #331 has no cap. `.get` hands that to effort_weights, which refuses it by name.
    advantages = advantages * effort_weights(step, cfg.get("effort_weight_cap")).unsqueeze(-1)
    ratio = (logp.float() - old_logp.detach().float()).masked_fill(~mask, 0).exp()
    adv = advantages.unsqueeze(-1)
    # A ratio past float32 (the rollout log-prob was near -inf) gives a finite loss with NaN
    # gradients when the advantage is positive. Padding has ratio 1, so this reads trained tokens only.
    # A rollout log-prob of +inf is no probability, but its ratio of 0 looks like a token the policy dropped.
    unclipped = ratio * adv
    if not torch.isfinite(unclipped).all() or ((old_logp == float("inf")) & mask).any():
        raise ValueError("non-finite probability ratio on a trained token")
    clipped_ratio = ratio.clamp(1 - clip, 1 + clip)
    clipped = clipped_ratio * adv
    surrogate = torch.minimum(unclipped, clipped)
    # Finite token terms can overflow when summed before dividing by the step's token count.
    normalized = surrogate.masked_fill(~mask, 0) / step_total
    if logp.dtype == torch.float16 and logp.requires_grad:
        # Backward casts the gradient to logp's dtype. Outside the clamp only the
        # unclipped branch carries a derivative (half of it on a minimum tie).
        with torch.no_grad():
            gradient = torch.where(ratio == clipped_ratio, normalized,
                                   torch.where(unclipped < clipped, normalized,
                                               torch.where(unclipped == clipped, normalized / 2, 0.)))
            if (gradient.abs() > torch.finfo(logp.dtype).max).any():
                raise ValueError("float16 log-probability gradient would overflow; compute log probabilities in float32")
    return -normalized.sum()
