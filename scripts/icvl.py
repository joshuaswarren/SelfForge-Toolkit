"""In-Context Value Learning (ICVL): token-level advantages from a critic
that reads sibling rollouts.

GRPO gives every token of a rollout the same advantage, so one late bug
pushes all 4,000 tokens down. ICVL trains a value model that sees the other
rollouts for the same task and their rewards, and reads a value V(s_t) at
every token of the rollout being scored. The advantage of a token is how much
the value moved when it was written.

This module is the math around that critic. It does not ship one:

  * ``critic_prompt`` builds the critic's context for one rollout: the task
    prompt plus up to k sibling rollouts with their rewards. The rollout
    being scored and its own reward are never in it. With them the critic
    can memorize the return and every advantage goes to zero (paper,
    Table 2). Use the same function when training the critic and when
    scoring.
  * ``value_loss`` / ``binary_value_loss`` train the critic: at every token
    it predicts the rollout's final return (binned, or pass/fail). The paper
    reuses a few logits of the LM head as the bins, so ``bin_logits`` is
    ``logits[..., value_token_ids]``.
  * ``expected_value`` reads V(s_t) from the bins; for the binary critic
    V(s_t) is ``torch.sigmoid(logit)``.
  * ``token_advantages`` turns values and the final reward into per-token
    advantages (GAE with no discount). Feed them to ``delight.pg_loss`` or
    ``team_rl.cispo_pg_loss`` with the token mask.

``lam=0`` is the setting that gives token-level credit, and it trusts the
critic completely. In the paper's Table 3 it beat GRPO on all four
benchmarks with the ICVL critic, and with an ordinary critic it scored below
GRPO on all four and about level with the untuned base model. Do not use it
with a critic you have not checked against branched rollouts. ``lam`` near 1
falls back to reward minus value on every token.

Groups where every rollout got the same reward teach the critic nothing
about what separates success from failure; ``delight.group_advantages``
already flags them.

Not here: a trained critic, the paper's packed supervision (24 of 32
rollouts scored in one forward pass), and any check of critic accuracy.

shortcut: the context layout below is ours, the paper does not publish one;
upgrade if a released ICVL critic defines its own.

Reference: Manvi, Hong, Frans, Levine, "Token-Level Credit Assignment via
In-Context Value Learning", arXiv:2611.35388. Its results are for one
1.7B model on math with pass/fail rewards and a critic trained once.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F


def critic_prompt(prompt: str, rollouts: Sequence[str],
                  rewards: Sequence[float], target: int,
                  k: int | None = None) -> str:
    """Text that precedes rollout ``target`` in the critic's input.

    Holds the first ``k`` of the other rollouts in the group (all of them
    when ``k`` is None), each with its reward.
    """
    n = len(rollouts)
    if len(rewards) != n or not 0 <= target < n or n < 2:
        raise ValueError(
            f"need 2+ rollouts with one reward each and a target in "
            f"[0, {n}); got {n} rollouts, {len(rewards)} rewards, "
            f"target {target}")
    siblings = [i for i in range(n) if i != target][:k]
    shown = "".join(
        f"[attempt {j}] reward: {float(rewards[i]):g}\n{rollouts[i]}\n\n"
        for j, i in enumerate(siblings, 1))
    return (f"{prompt}\n\nOther attempts at this task and their rewards:\n\n"
            f"{shown}Attempt to score:\n")


def _edges(boundaries) -> torch.Tensor:
    edges = torch.as_tensor(boundaries, dtype=torch.float32)
    # one bin would make the value a constant and the loss zero
    if edges.dim() != 1 or len(edges) < 3 or (edges[1:] <= edges[:-1]).any():
        raise ValueError("bin boundaries must be 3+ increasing values")
    return edges


def _masked_mean(per_token: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (per_token * mask).sum() / mask.sum().clamp(min=1)


def return_bins(returns: torch.Tensor, boundaries) -> torch.Tensor:
    """Bin index of each return. Bin b is ``[r_b, r_b+1)``; the last bin
    also includes its upper edge."""
    edges = _edges(boundaries)
    r = torch.as_tensor(returns, dtype=torch.float32)
    if (r < edges[0]).any() or (r > edges[-1]).any():
        raise ValueError(
            f"return outside the bin range [{edges[0]:g}, {edges[-1]:g}]")
    return torch.bucketize(r, edges[1:-1], right=True)


def value_loss(bin_logits: torch.Tensor, returns: torch.Tensor, boundaries,
               mask: torch.Tensor) -> torch.Tensor:
    """Critic loss: cross-entropy, at every unmasked token, against the bin
    of that rollout's final return.

    ``bin_logits`` [B, T, n_bins], ``returns`` [B], ``mask`` [B, T].
    """
    n_bins = len(_edges(boundaries)) - 1
    if bin_logits.shape[-1] != n_bins:
        raise ValueError(
            f"{bin_logits.shape[-1]} logits per token for {n_bins} bins")
    target = return_bins(returns, boundaries).unsqueeze(1).expand(mask.shape)
    nll = F.cross_entropy(bin_logits.float().flatten(0, 1), target.flatten(),
                          reduction="none")
    return _masked_mean(nll.view(mask.shape), mask)


def binary_value_loss(logits: torch.Tensor, rewards: torch.Tensor,
                      mask: torch.Tensor) -> torch.Tensor:
    """Critic loss for pass/fail rewards: BCE of ``logits`` [B, T] against
    the rollout's 0/1 reward [B] at every unmasked token."""
    target = torch.as_tensor(rewards, dtype=torch.float32)
    bce = F.binary_cross_entropy_with_logits(
        logits.float(), target.unsqueeze(1).expand(logits.shape),
        reduction="none")
    return _masked_mean(bce, mask)


def expected_value(bin_logits: torch.Tensor, boundaries) -> torch.Tensor:
    """V(s_t): the bin midpoints weighted by the critic's probabilities."""
    edges = _edges(boundaries)
    return torch.softmax(bin_logits.float(), -1) @ ((edges[:-1] + edges[1:])
                                                    / 2)


def token_advantages(values: torch.Tensor, rewards: torch.Tensor,
                     mask: torch.Tensor, lam: float = 0.0) -> torch.Tensor:
    """Per-token advantages ``A_t = sum_l lam^(l-t) * delta_l``.

    ``values[b, t]`` is the critic's V(s_t) before token t of rollout b is
    written. ``delta_t`` is ``V(s_t+1) - V(s_t)``, and for a rollout's last
    token ``reward - V(s_t)``. ``mask`` [B, T] marks real tokens and must be
    right padded. Detached; zero on padding.
    """
    mask = mask.bool()
    if not mask[:, 0].all() or (mask[:, 1:] & ~mask[:, :-1]).any():
        raise ValueError("mask must be right padded with 1+ token per row")
    v = values.detach().float()
    rows = torch.arange(len(v), device=v.device)
    nxt = torch.cat([v[:, 1:], v.new_zeros(len(v), 1)], dim=1)
    nxt[rows, mask.sum(1) - 1] = torch.as_tensor(
        rewards, dtype=torch.float32, device=v.device)
    adv = (nxt - v) * mask
    for t in range(v.shape[1] - 2, -1, -1):
        adv[:, t] += lam * adv[:, t + 1]
    return adv
