#!/usr/bin/env python3
"""reinforce_k.py -- REINFORCE-K async RL stability penalty (arXiv:2612.27713).

One line of loss: with importance weights w = pi/pi_old between the live
policy and the stale engine that produced the rollout, add

    penalty = (beta / 2) * mean((log w)^2),  beta = 1e-3

to the policy loss. mean((log w)^2)/2 is the k2 (forward) KL estimator
used for the forward-KL penalty, not the square of a KL divergence.
It discourages the live policy from drifting away from the stale policy
that generated the rollout.

The full per-token objective is

    loss = -mean(w * A) + (beta / 2) * mean((log w)^2)

with w = pi/pi_old unclipped -- no PPO clip -- so the stale rollouts stay
usable and the k2 term alone damps the drift. ``reinforce_k_loss`` computes
it from per-token log-probs.

Boundary note (PARALLEL SPLIT #13978): the loss integration point lives in
nfcot.py / gen6_rl_dryrun.py -- w7R's files. This module is the standalone
primitive + tests; wiring it into rl_step is one line for the loss owner:

    loss = loss + reinforce_k.reinforce_k_penalty(logw)

or, to take the unclipped-IS weighting too:

    loss = reinforce_k.reinforce_k_loss(logp, logp_old, advantages, mask)
"""
from __future__ import annotations

import math

import torch

BETA = 1e-3

# w can be trusted unclipped only while it is representable: past
# exp(-log(1e-12)) the ratio would overflow the rollout's advantage anyway,
# so the ratio is capped there -- the same bound log_importance_weight
# implies. The penalty still sees the raw log w, so past the cap the only
# gradient is the one pulling logp back toward logp_old.
LOGW_MAX = -math.log(1e-12)


def log_importance_weight(pi: torch.Tensor, pi_old: torch.Tensor) -> torch.Tensor:
    """log(pi/pi_old) per element; clamped in log space, so pi_old == 0 on
    a sampled action yields a large-but-finite penalty instead of inf."""
    return torch.log(pi.clamp_min(1e-12)) - torch.log(pi_old.clamp_min(1e-12))


def reinforce_k_penalty(logw: torch.Tensor, beta: float = BETA) -> torch.Tensor:
    """(beta/2) * mean((log w)^2) over the whole rollout batch."""
    return (beta / 2) * (logw ** 2).mean()


def reinforce_k_loss(logp: torch.Tensor, logp_old: torch.Tensor,
                     advantages: torch.Tensor,
                     keep_mask: torch.Tensor | None = None,
                     beta: float = BETA) -> torch.Tensor:
    """Unclipped-IS policy loss + k2 penalty: ``-w * A + (beta/2) * logw^2``
    per token, masked-meaned, with ``logw = logp - logp_old``.

    ``logp`` and ``logp_old`` are per-token log-probs of the taken tokens
    under the live policy and the stale rollout engine; both must be
    finite. The IS weight is unclipped up to ``exp(LOGW_MAX)`` and bounded
    there, so extreme rollout lag yields a large-but-finite loss whose only
    gradient is the penalty pulling ``logp`` back toward ``logp_old``.
    """
    logw = logp - logp_old
    terms = (-logw.clamp(-LOGW_MAX, LOGW_MAX).exp() * advantages.detach()
             + (beta / 2) * logw ** 2)
    if keep_mask is not None:
        n = keep_mask.sum().clamp(min=1)
        return (terms * keep_mask).sum() / n
    return terms.mean()
