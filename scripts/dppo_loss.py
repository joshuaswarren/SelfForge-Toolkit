# Ported from facebookresearch/ArtRL backbone/torchtitan/rl/losses/dppo.py.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# BSD 3-Clause License -- see data/bsd-3-clause-artrl.txt.
# Toolkit change: torchtitan BaseLoss/DTensor plumbing dropped; this is the
# standalone functional core (torch only).

"""DPPO loss: unclipped importance-ratio surrogate with a divergence trust-region mask.

Faithful to open-instruct's ``loss_fn=dppo`` (the tmax recipe; DPPO paper
https://arxiv.org/abs/2602.04879). The surrogate is the UNCLIPPED ``-A * ratio``
(no PPO ratio clip); a per-token trust-region MASK zeros the loss for tokens that
would push the policy FURTHER from the rollout (behavior) policy AND whose
behavior<->policy divergence has already exceeded a threshold ``delta``. The mask
REPLACES the PPO clip as the trust region (that is the DPPO contribution). Tokens
that move the ratio back toward 1 are never masked, preserving PPO's asymmetry.

The divergence is the binary (Bernoulli over ``{sampled token, all others}``)
approximation from Eqs. 13/14 of the DPPO paper -- computed from only the
per-token logprobs, so it needs no extra forward pass. Recipe default: binary
total-variation divergence with ``divergence_threshold = 0.1``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

IGNORE_INDEX = -100

# Clamp |log(pi_theta/pi_old)| before exp() so a large generator/trainer
# logprob mismatch cannot overflow exp() to inf/NaN.
_MAX_LOG_RATIO = 10.0
# Clamp logprobs before exp() when forming the Bernoulli probabilities for the
# divergence (mirrors open-instruct's compute_binary_divergence).
_MIN_LOGPROB_FOR_PROB = -30.0

# Recipe defaults (tmax): binary total variation, delta = 0.1.
DIVERGENCE_THRESHOLD = 0.1
DIVERGENCE_TYPE = "tv"


def compute_logprobs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Per-position logprobs from logits and labels, output ``[batch, seq_len]``."""
    B, L, V = logits.shape
    return -F.cross_entropy(
        logits.float().reshape(B * L, V),
        labels.reshape(B * L),
        reduction="none",
        ignore_index=IGNORE_INDEX,
    ).reshape(B, L)


def binary_divergence(
    generator_logprobs: torch.Tensor,
    trainer_logprobs: torch.Tensor,
    *,
    divergence_type: str = DIVERGENCE_TYPE,
) -> torch.Tensor:
    """Bernoulli {sampled token vs all others} divergence from per-token logprobs."""
    mu = torch.exp(
        torch.clamp(generator_logprobs, min=_MIN_LOGPROB_FOR_PROB, max=0.0)
    )
    pi = torch.exp(
        torch.clamp(trainer_logprobs, min=_MIN_LOGPROB_FOR_PROB, max=0.0)
    )
    if divergence_type == "kl":
        eps = 1e-9
        mu_c = mu.clamp(eps, 1.0 - eps)
        pi_c = pi.clamp(eps, 1.0 - eps)
        return mu_c * (mu_c.log() - pi_c.log()) + (1.0 - mu_c) * (
            (1.0 - mu_c).log() - (1.0 - pi_c).log()
        )
    return (mu - pi).abs()  # total variation (recipe default)


def dppo_mask(
    generator_logprobs: torch.Tensor,
    trainer_logprobs: torch.Tensor,
    ratio: torch.Tensor,
    advantages: torch.Tensor,
    *,
    divergence_threshold: float = DIVERGENCE_THRESHOLD,
    divergence_type: str = DIVERGENCE_TYPE,
) -> torch.Tensor:
    """The 0/1 trust-region gate (detached semantics; callers wrap in no_grad).

    0 only for a token already outside the divergence ball that the update
    pushes further off-policy (ratio>1 with A>0, or ratio<1 with A<0). Tokens
    moving the ratio back toward 1 are never masked."""
    divergence = binary_divergence(
        generator_logprobs, trainer_logprobs, divergence_type=divergence_type
    )
    outside_region = divergence > divergence_threshold
    bad_high = (advantages > 0) & (ratio > 1.0) & outside_region
    bad_low = (advantages < 0) & (ratio < 1.0) & outside_region
    return (~(bad_high | bad_low)).to(advantages.dtype)


def dppo_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    generator_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    loss_mask: torch.Tensor,
    global_valid_tokens: float | None = None,
    divergence_threshold: float = DIVERGENCE_THRESHOLD,
    divergence_type: str = DIVERGENCE_TYPE,
    ratio_cap: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """The DPPO (unclipped ratio + divergence-mask) surrogate loss.

    ``generator_logprobs`` are the rollout (behavior/old) logprobs;
    ``advantages`` are per-token (0 on prompt/pad). ``ratio_cap`` > 0 turns on
    truncated importance sampling (recipe default 0 = unclipped): it bounds
    low-probability high-ratio tokens the TV mask does not.
    Returns ``(scalar_loss, metrics)``.
    """
    trainer_logprobs = compute_logprobs(logits, labels)
    # Drop tokens with a non-finite generator logprob (no valid old-policy
    # reference; e.g. vLLM under cudagraph), same as DAPO.
    raw_log_ratio = trainer_logprobs - generator_logprobs
    loss_mask = loss_mask & torch.isfinite(raw_log_ratio)
    log_ratio = torch.clamp(
        torch.nan_to_num(raw_log_ratio), -_MAX_LOG_RATIO, _MAX_LOG_RATIO
    )
    ratio = torch.exp(log_ratio)

    if ratio_cap > 0.0:
        ratio = ratio.clamp(max=ratio_cap)

    # Unclipped importance-weighted surrogate: -A * ratio. The DPPO mask below
    # is the only trust region.
    token_loss = -(advantages * ratio)

    with torch.no_grad():
        mask = dppo_mask(
            generator_logprobs,
            trainer_logprobs,
            ratio,
            advantages,
            divergence_threshold=divergence_threshold,
            divergence_type=divergence_type,
        )

    token_loss = token_loss * mask
    masked_loss = token_loss * loss_mask
    loss_denominator = (
        max(global_valid_tokens, 1) if global_valid_tokens is not None else 1
    )
    loss = masked_loss.sum() / loss_denominator

    trained = loss_mask.sum().clamp(min=1)
    metrics = {
        "dppo_mask_kept_frac": (mask * loss_mask).sum() / trained,
        "divergence_mean": (
            binary_divergence(
                generator_logprobs, trainer_logprobs,
                divergence_type=divergence_type,
            )
            * loss_mask
        ).sum()
        / trained,
        "ratio_mean": (ratio * loss_mask).sum() / trained,
        "masked_out_frac": ((~mask.bool()) & loss_mask).sum() / trained,
    }
    return loss, metrics
