#!/usr/bin/env python3
"""reinforce_k.py -- REINFORCE-K async RL stability penalty (arXiv:2612.27713).

One line of loss: with importance weights w = pi/pi_old between the live
policy and the stale engine that produced the rollout, add

    penalty = (beta / 2) * mean((log w)^2),  beta = 1e-3

to the policy loss. (log w)^2 is the squared reverse-KL between the two
policies' sampling distributions; damping it keeps an asynchronous rollout
learner (heterogeneous Vulkan/MLX/vLLM engines serving stale weights)
from drifting away from the weights it trained on.

Boundary note (PARALLEL SPLIT #13978): the loss integration point lives in
nfcot.py / gen6_rl_dryrun.py -- w7R's files. This module is the standalone
primitive + tests; wiring it into rl_step is one line for the loss owner:

    loss = loss + reinforce_k.reinforce_k_penalty(logw)
"""
from __future__ import annotations

import torch

BETA = 1e-3


def log_importance_weight(pi: torch.Tensor, pi_old: torch.Tensor) -> torch.Tensor:
    """log(pi/pi_old) per element; clamped in log space, so pi_old == 0 on
    a sampled action yields a large-but-finite penalty instead of inf."""
    return torch.log(pi.clamp_min(1e-12)) - torch.log(pi_old.clamp_min(1e-12))


def reinforce_k_penalty(logw: torch.Tensor, beta: float = BETA) -> torch.Tensor:
    """(beta/2) * mean((log w)^2) over the whole rollout batch."""
    return (beta / 2) * (logw ** 2).mean()
