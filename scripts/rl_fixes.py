"""Pre-Gen-5 RL stability fixes (surgical, unit-tested).

Three published corrections applied to the SelfForge RL surface:

1. MaxRL advantage normalization — arXiv:2602.02710 (Tajwar et al.,
   ICML 2026). ``maxrl_advantages`` replaces GRPO's std normalization
   with normalization by the per-group mean reward:

       A_j = (r_j - r_hat) / r_hat      when r_hat > 0, else A_j = 0

   where r_hat is the group mean reward. This is the one-line change in
   the paper's on-policy algorithm (Alg. 1): the (r_j - r_hat) S_j sum
   scaled by 1/(N * r_hat). The 1/N factor is the same group-mean
   convention ``group_advantages`` already uses downstream.

2. Score Centering — arXiv:2609.20807 (Marek & Ryabinin). Cancels
   training-inference drift by subtracting the sampler's expected score
   from each token score. ``score_centering_loss`` is a torch port of the
   paper's top-k loss (Eq. 8 / App. A.3): an additive correction on the
   policy-gradient loss that needs the sampler's top-k logprobs, which
   Gen-5 rollout logging must record before this can be wired into the
   training loop.

3. Barron softmax/cross-entropy fix — arXiv:2610.31642 (Barron,
   Gnanapragasam & Tschannen). Standard log_softmax/softmax/CE have two
   numerical bugs: Softmax Collapse (target-logit gradient rounds to 0
   past a precision cliff, gradients stop summing to zero) and Softmax
   Cancellation (nonzero gradient when student == teacher logits).
   ``fixed_log_softmax``, ``fixed_softmax``, ``fixed_cross_entropy`` and
   ``fixed_soft_target_cross_entropy`` implement the paper's log1p /
   expm1 formulations (Eqs. 5, 6, 9).
"""
from __future__ import annotations

import torch


# ---------------------------------------------------------------- MaxRL

def maxrl_advantages(rewards, eps: float = 1e-6):
    """MaxRL group advantages (arXiv:2602.02710, Alg. 1).

    Same contract as ``delight.group_advantages``: ``rewards`` is a
    [..., rollouts] tensor; returns (adv, flat) where ``flat`` marks
    groups whose mean reward is ~0 (no successful rollouts -> zero
    gradient, matching the paper's K=0 drop).

        adv_j = (r_j - mean(r)) / mean(r)     if mean(r) > eps
        adv_j = 0                              otherwise
    """
    r = torch.as_tensor(rewards, dtype=torch.float32)
    mean = r.mean(dim=-1, keepdim=True)
    flat = (mean.squeeze(-1) <= eps)
    adv = (r - mean) / mean.clamp(min=eps)
    adv = torch.where(flat.unsqueeze(-1), torch.zeros_like(adv), adv)
    return adv, flat


# ------------------------------------------------------- Barron softmax

def fixed_log_softmax(logits: torch.Tensor) -> torch.Tensor:
    """Barron et al. log-softmax (arXiv:2610.31642, Eq. 5).

    Shifts all non-argmax logits by the max and forms the denominator as
    ``1 + sum(exp(others))`` evaluated as ``log1p(sum)``, so the max
    logit's probability never rounds to exactly 1 and its gradient never
    collapses to 0. Accurate down to exponent underflow; gradients sum
    to zero at every margin.
    """
    i_max = logits.argmax(dim=-1, keepdim=True)
    z_max = logits.gather(-1, i_max)
    is_max = torch.nn.functional.one_hot(
        i_max.squeeze(-1), logits.shape[-1]).bool()
    shifted = torch.where(is_max, torch.zeros_like(logits), logits - z_max)
    exp_others = torch.where(is_max, torch.zeros_like(logits),
                             torch.exp(shifted))
    s = exp_others.sum(dim=-1, keepdim=True)
    return shifted - torch.log1p(s)


def fixed_softmax(logits: torch.Tensor) -> torch.Tensor:
    return torch.exp(fixed_log_softmax(logits))


def fixed_cross_entropy(logits: torch.Tensor, targets: torch.Tensor,
                        ignore_index: int = -100) -> torch.Tensor:
    """Barron et al. hard-target cross-entropy (Eq. 6).

    ``logits`` [N, K], ``targets`` [N] class indices. Returns the mean
    loss over non-ignored rows, matching ``F.cross_entropy``'s
    reduction='mean' + ignore_index contract. The target logit enters
    only through the K-1 differences z_j - z_t, so autodiff yields
    g_t = -sum(g_j) exactly — no Softmax Collapse.
    """
    z_t = logits.gather(-1, targets.clamp(min=0).unsqueeze(-1))
    is_t = torch.nn.functional.one_hot(
        targets.clamp(min=0), logits.shape[-1]).bool()
    shifted = torch.where(is_t, torch.zeros_like(logits), logits - z_t)
    b = shifted.max(dim=-1, keepdim=True).values
    s = torch.where(is_t, torch.zeros_like(logits),
                    torch.exp(shifted - b)).sum(dim=-1)
    row_loss = b.squeeze(-1) + torch.log1p(s + torch.expm1(-b.squeeze(-1)))
    keep = targets != ignore_index
    return row_loss[keep].mean() if keep.any() else row_loss.sum() * 0.0


def fixed_soft_target_cross_entropy(z_student: torch.Tensor,
                                    z_teacher: torch.Tensor) -> torch.Tensor:
    """Barron et al. soft-target cross-entropy (Eq. 9).

    Computes q - p = softmax(z_S) - softmax(z_T) in log space via
    expm1/log1p, avoiding the Softmax Cancellation noise floor, and
    substitutes the exactly-zero-sum gradient g in the backward pass
    (same stop-gradient trick as the paper's JAX code). Returns a
    [...]-shaped per-row loss; forward value equals ordinary
    cross-entropy -sum(p * log q).
    """
    log_q = fixed_log_softmax(z_student)
    q = torch.exp(log_q)
    p = fixed_softmax(z_teacher)
    delta = z_student - z_teacher
    d = delta - (p * delta).sum(dim=-1, keepdim=True)
    s = d - torch.log1p((p * torch.expm1(d)).sum(dim=-1, keepdim=True))
    u = torch.where(s.abs() < 1, p * torch.expm1(s), q - p)
    g = u - q * u.sum(dim=-1, keepdim=True)
    loss = -(p * log_q.detach()).sum(dim=-1)
    # custom backward: d(loss)/dz_S = g  (zero when z_S == z_T)
    return loss + (g.detach() * (z_student - z_student.detach())).sum(dim=-1)


# ------------------------------------------------------ Score Centering

def score_centering_loss(train_logp: torch.Tensor,
                         samp_logp: torch.Tensor,
                         topk_ids: torch.Tensor,
                         sampled_token: torch.Tensor,
                         advantage: torch.Tensor,
                         eps: float = 1e-6) -> torch.Tensor:
    """Score-centering policy-gradient loss (arXiv:2609.20807, Eq. 8).

    Cancels the drift term E_q[s] that accumulates under
    training-inference mismatch by subtracting the sampler's expected
    score, estimated from the sampler's top-k logprobs with the
    trainer's distribution rescaled to match the sampler's tail mass.

    Args (all broadcastable, batch dims leading):
      train_logp    [..., V]  trainer log-probs over the vocabulary
      samp_logp     [..., K]  sampler log-probs for the top-k head
      topk_ids      [..., K]  vocab ids of those head tokens (long)
      sampled_token [...]     vocab id of the sampled token per row
      advantage     [...]     detached advantage per row

    Returns the per-row scalar loss -A * (logp_y - correction); the
    correction's coefficients are stop-gradient, so autograd recovers
    the centered score s_y - s_bar exactly.
    """
    head_ids = topk_ids.unsqueeze(-1) if topk_ids.dim() == samp_logp.dim() - 1 else topk_ids
    train_head_logp = train_logp.gather(-1, head_ids.long())
    samp_head_p = torch.exp(samp_logp)
    train_head_p = torch.exp(train_head_logp)
    train_tail = (1.0 - train_head_p.sum(dim=-1, keepdim=True)).clamp(min=eps)
    samp_tail = (1.0 - samp_head_p.sum(dim=-1, keepdim=True)).clamp(min=eps)
    tail_ratio = samp_tail / train_tail
    residual = samp_head_p - tail_ratio * train_head_p
    logp_correction = (residual.detach() * train_head_logp).sum(dim=-1)
    logp_y = train_logp.gather(-1, sampled_token.long().unsqueeze(-1)).squeeze(-1)
    return -advantage.detach() * (logp_y - logp_correction)


# ------------------------------------------------------ Turn-discounted RL
# (WB #276 Pradheep credit assignment: gamma=0.9 + turn-aligned baseline)

TURN_GAMMA = 0.9


def turn_discounted_returns(turn_rewards, gamma: float = TURN_GAMMA) -> torch.Tensor:
    """Backward discounted returns over the LAST dim (turns).

    ``turn_rewards`` [..., T] carries one reward per turn of a multi-turn
    rollout. Returns ``R_t = r_t + gamma * R_{t+1}`` — late turns collect
    discounted credit for the turns that follow them, so a plan that pays
    off at turn 3 still shows up at turn 1.
    """
    if not (0.0 < gamma <= 1.0):
        raise ValueError(f"gamma must lie in (0, 1], got {gamma}")
    r = torch.as_tensor(turn_rewards, dtype=torch.float32)
    if r.dim() == 0 or r.shape[-1] == 0:
        raise ValueError("turn_rewards must have a non-empty turn dim")
    out = r.clone()
    for t in range(r.shape[-1] - 2, -1, -1):
        out[..., t] = r[..., t] + gamma * out[..., t + 1]
    return out


def turn_aligned_baseline(returns: torch.Tensor) -> torch.Tensor:
    """Per-turn-position baseline: the mean discounted return AT turn t
    across every rollout (all leading dims), broadcast back.

    Turn-aligned, not rollout-aligned: a hard endgame turn does not get an
    easier baseline just because the early turns scored well.
    """
    r = torch.as_tensor(returns, dtype=torch.float32)
    if r.dim() < 2:
        raise ValueError("baseline needs at least one rollout dim and a turn dim")
    lead = tuple(range(r.dim() - 1))
    return r.mean(dim=lead, keepdim=True)


def turn_discounted_advantages(
    turn_rewards, gamma: float = TURN_GAMMA
) -> tuple[torch.Tensor, torch.Tensor]:
    """Discounted-return advantages with the turn-aligned baseline removed.

    ``turn_rewards`` [G, T] (or any [..., T]): returns ``(adv, returns)``
    where ``adv[g, t] = R[g, t] - mean_g R[g, t]`` — each turn's credit is
    relative to what OTHER rollouts achieved at the same turn index, the
    correction for turn-position difficulty confounds.
    """
    ret = turn_discounted_returns(turn_rewards, gamma)
    return ret - turn_aligned_baseline(ret), ret
