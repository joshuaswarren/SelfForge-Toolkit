#!/usr/bin/env python3
"""Stable full-parameter RL on Qwen4-35B-A3B: frozen routers and engram tables, IPO loss (Workbook #317).

``FreezeGuard`` keeps two parameter groups out of training and proves it:

- router: ``mlp.gate``, which picks the experts of a token. A small step here can swap
  experts, and the sampler and the trainer then run different networks.
- engram: ``ple.ple_embedding.ngram_embedding``, the hashed n-gram table (one tensor in
  transformers, 128 ``shard_*`` tensors in the published checkpoint). RL touches only a
  few of its rows, each with very little evidence.

``shared_expert_gate`` stays trainable: it scales the shared expert and chooses nothing.
So do ``gate_proj`` and ``gate_up_proj``, which are ordinary MLP weights.

``ipo_loss`` is INTELLECT Policy Optimization: a token counts only while its probability
under the trainer and under the sampler differ by at most ``eps``.

Sources: the recipe is from "Decision Assistants" (Chandra, Goel, Pal et al., 2026,
https://decision-assistants.com/paper.pdf), whose unlicensed code was not used. The loss follows
``IPOLoss`` in PrimeIntellect-ai/prime-rl @ c55ee5ba49 (Apache-2.0); the ``kl_tau`` term
follows its v0.9.0 default loss.
"""
from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from prime_rl_icepop import _mismatch_kl_from_log_ratio, _safe_mean

# ---------------------------------------------------------- freeze guard

# Names that DDP, FSDP, activation checkpointing and torch.compile put into a parameter path.
_WRAPPERS = re.compile(r"(?:^|(?<=\.))(?:module|_orig_mod|_fsdp_wrapped_module|_checkpoint_wrapped_module)\.")
# A trailing dot, so that LoRA weights on these modules match as well.
FROZEN_GROUPS = {
    "router": re.compile(r"(?:^|\.)mlp\.gate\."),
    "engram": re.compile(r"(?:^|\.)ple_embedding\.ngram_embedding\."),
}


def frozen_group(name: str) -> str | None:
    """"router", "engram", or None for a parameter that may train."""
    name = _WRAPPERS.sub("", name)
    return next((group for group, pattern in FROZEN_GROUPS.items() if pattern.search(name)), None)


def _fingerprint(param: Tensor, limit: int) -> Tensor:
    """All values of a small tensor, or ``limit`` evenly spaced values of a large one."""
    flat = param.detach().reshape(-1)
    if flat.numel() > limit:
        flat = flat[torch.linspace(0, flat.numel() - 1, limit, dtype=torch.float64).long().to(flat.device)]
    return flat.to("cpu", copy=True)


class FreezeGuard:
    """Freezes routers and engram tables, then checks that they stay frozen.

    Build it before the optimizer. A group in ``require`` without any parameter is an error:
    a renamed module must not turn the guard off. Pass ``require=("router",)`` for a model
    without engram tables.
    """

    def __init__(self, model: nn.Module, require: Iterable[str] = ("router", "engram"), sample: int = 1 << 20) -> None:
        self.model, self.sample = model, sample
        self.names: dict[str, list[str]] = {group: [] for group in FROZEN_GROUPS}
        frozen = {}
        # remove_duplicate=False: a tied tensor is frozen if any of its names is.
        for name, param in model.named_parameters(remove_duplicate=False):
            group = frozen_group(name)
            if group:
                self.names[group].append(name)
                frozen[name] = param
        missing = [group for group in require if not self.names[group]]
        if missing:
            raise ValueError(f"no parameters found for {missing}: nothing was frozen")
        for param in frozen.values():
            param.requires_grad_(False)
            param.grad = None
        self._before = {name: _fingerprint(param, sample) for name, param in frozen.items()}

    def mask(self) -> dict[str, bool]:
        """Parameter name to True if it trains."""
        return {name: param.requires_grad for name, param in self.model.named_parameters()}

    def trainable(self) -> list[nn.Parameter]:
        """What to hand to the optimizer."""
        return [param for param in self.model.parameters() if param.requires_grad]

    def verify(self, optimizer: torch.optim.Optimizer | None = None) -> None:
        """Raise if a frozen parameter can train, has a gradient, is in the optimizer, or changed.

        A tensor above ``sample`` values is compared at evenly spaced places only: the real
        table is tens of GiB. The other three checks cover every parameter in full.
        """
        params = dict(self.model.named_parameters(remove_duplicate=False))
        held = {id(p) for group in optimizer.param_groups for p in group["params"]} if optimizer else set()
        problems = []
        for name, param in params.items():
            if frozen_group(name) is None:
                continue
            if name not in self._before:
                problems.append(f"{name}: added after the guard was built")
                continue
            if param.requires_grad:
                problems.append(f"{name}: requires_grad is on")
            if param.grad is not None:
                problems.append(f"{name}: has a gradient")
            if id(param) in held:
                problems.append(f"{name}: is in the optimizer")
            if not torch.equal(_fingerprint(param, self.sample), self._before[name]):
                problems.append(f"{name}: values changed")
        problems += [f"{name}: is gone" for name in self._before if name not in params]
        if problems:
            raise RuntimeError("frozen parameters are not frozen: " + "; ".join(problems))


# -------------------------------------------------------------- IPO loss


def probability_change(trainer_logprobs: Tensor, sampler_logprobs: Tensor) -> Tensor:
    """``|exp(p) - exp(s)|`` as ``exp(max(p, s)) * -expm1(-|p - s|)``.

    Subtracting the two exponentials loses every digit when they are close, which is the
    normal case; ``expm1`` keeps them.
    """
    gap = (trainer_logprobs - sampler_logprobs).abs()
    return torch.exp(torch.maximum(trainer_logprobs, sampler_logprobs)) * -torch.expm1(-gap)


def clipped_ratio(log_ratio: Tensor, low: float, high: float) -> Tensor:
    """``exp(log_ratio)`` clipped to ``[low, high]``, with a gradient on both sides of the clip.

    The value is clipped before ``exp``, so it cannot overflow. A plain clamp would have
    zero gradient outside the band and silently stop learning from those tokens.
    """
    clipped = log_ratio.detach().clamp(math.log(low), math.log(high)).exp()
    # The brackets matter: 1.0 + log_ratio first would round the 1.0 away for a large log_ratio.
    return clipped * (1.0 + (log_ratio - log_ratio.detach()))


def ipo_loss(
    trainer_logprobs: Tensor,
    sampler_logprobs: Tensor,
    advantages: Tensor,
    loss_mask: Tensor,
    *,
    loss_weights: Tensor | None = None,
    eps: float = 0.2,
    ratio_low: float = 0.1,
    ratio_high: float = 10.0,
    kl_tau: float = 1e-3,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Summed IPO loss over the tokens of ``loss_mask``, and metrics. Divide by your token count.

    - A token whose probability moved by more than ``eps`` gives no policy gradient.
    - The importance ratio of the others is clipped (``clipped_ratio``).
    - ``kl_tau * (p - s) ** 2`` pulls every token back to the sampler. It includes the
      masked ones: they drifted the most.

    The defaults are the Decision Assistants settings. Prime-RL itself ships ``eps=0.3``, a
    cap of 1e4 with no lower bound, and no ``kl_tau`` term.
    """
    if not 0 < ratio_low <= 1 <= ratio_high < math.inf:
        raise ValueError(f"need 0 < ratio_low <= 1 <= ratio_high, got {ratio_low}, {ratio_high}")
    if eps < 0 or kl_tau < 0:
        raise ValueError("eps and kl_tau must not be negative")
    # Half precision has neither the digits for the mask nor the range for the square.
    trainer = trainer_logprobs[loss_mask].float()
    sampler = sampler_logprobs[loss_mask].detach().float()
    advantage = advantages[loss_mask].detach().float()
    weight = torch.ones_like(sampler) if loss_weights is None else loss_weights[loss_mask].detach().float()
    if not all(bool(torch.isfinite(x).all()) for x in (trainer, sampler, advantage, weight)):
        raise ValueError("a loss token has a non-finite logprob, advantage or weight")

    log_ratio = trainer - sampler
    change = probability_change(trainer.detach(), sampler)
    keep = change <= eps
    policy = -advantage * clipped_ratio(log_ratio, ratio_low, ratio_high) * keep
    loss = ((policy + kl_tau * log_ratio.square()) * weight).sum()

    with torch.no_grad():
        ratio_log = log_ratio.detach()
        kl = _mismatch_kl_from_log_ratio(ratio_log)
        clipped = keep & ((ratio_log < math.log(ratio_low)) | (ratio_log > math.log(ratio_high)))
        count = max(ratio_log.numel(), 1)
        metrics = {
            "is_masked": (~keep).sum() / count,
            "is_clipped": clipped.sum() / count,
            "max_probability_change": change.max() if change.numel() else change.new_zeros(()),
            "masked_mismatch_kl": _safe_mean(kl, ~keep),
            "unmasked_mismatch_kl": _safe_mean(kl, keep),
        }
    return loss, metrics


# ---------------------------------------------------------------- recipe


@dataclass(frozen=True)
class Qwen4RLRecipe:
    """The published settings for Qwen4-35B-A3B with full-parameter AdamW."""

    peak_lr: float = 1e-5
    warmup_updates: int = 10
    max_grad_norm: float = 1.0
    prompts_per_update: int = 32
    rollouts_per_prompt: int = 16
    penalty_per_flag: float = 0.01

    def lr(self, update: int) -> float:
        """Learning rate of update 0, 1, ...: linear from a tenth of the peak, then flat."""
        return self.peak_lr * min(1.0, 0.1 + 0.9 * update / self.warmup_updates)
