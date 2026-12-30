#!/usr/bin/env python3
"""Reverse-KL GRPO stability guard: k3 estimator, clamping, budget kill-switch.

Clean-room stability machinery for GRPO on SelfForge rollouts (Workbook
#16288). GRPO's failure mode under stale or off-distribution rollouts is
the policy sprinting away from the reference: reverse KL
``KL(pi_theta || pi_ref)`` explodes and the importance-ratio updates get
degenerate. Three pieces:

  * ``reverse_kl_k3`` — Schulman's k3 estimator of KL(pi||ref) from
    per-token logprobs alone. With ``lr = logp_pi - logp_ref``,

        k3 = exp(-lr) - 1 + lr

    is unbiased (E_pi[k3] = KL), non-negative up to fp noise, and needs no
    extra forward pass. The exp input is clamped so a wildly stale ref
    cannot overflow to inf; the output is then pinned into
    ``[0, PER_TOKEN_KL_CAP]`` so a single token can never dominate the mean.

  * ``grpo_reverse_kl_loss`` — the full objective: clipped-ratio surrogate
    plus ``beta * mean(clamped k3)`` over the response mask, with a metrics
    receipt (mean_kl, frac_capped, clip fraction) for the stability guard.

  * ``ReverseKLGuard`` — a two-tier budget. Batch mean KL above
    ``kl_budget`` dampens the update (scale < 1); above ``kl_hard`` the
    update is zeroed entirely — a diverged batch contributes nothing rather
    than poisoning the weights.

Usage: ``python3 scripts/reverse_kl_grpo.py --demo``

Tests: ``pytest tests/test_reverse_kl_grpo.py``
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass

import torch

SCHEMA = "reverse-kl-grpo/1"

# Clamp the exp() input in k3: lr beyond this means the ref is so stale the
# estimate is noise anyway; clamping keeps the value finite.
MAX_LOGRATIO = 20.0
# Per-token clamp after the estimator: one token's k3 can never exceed this.
PER_TOKEN_KL_CAP = 50.0
DEFAULT_CLIP_EPS = 0.2
DEFAULT_BETA = 0.04
# Budget defaults: dampen past 0.5 nats/token mean, kill past 5.0.
DEFAULT_KL_BUDGET = 0.5
DEFAULT_KL_HARD = 5.0
DEFAULT_DAMPEN = 0.1


# ---------------------------------------------------------------------------
# k3 reverse-KL estimator + clamping
# ---------------------------------------------------------------------------


def reverse_kl_k3(
    policy_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    *,
    max_logratio: float = MAX_LOGRATIO,
) -> torch.Tensor:
    """k3 estimator of KL(pi_theta || pi_ref): exp(-lr) - 1 + lr, fp-stable."""
    if policy_logp.shape != ref_logp.shape:
        raise ValueError(
            f"policy_logp {tuple(policy_logp.shape)} and ref_logp "
            f"{tuple(ref_logp.shape)} must share shape"
        )
    if not 0 < max_logratio < math.inf:
        raise ValueError(f"max_logratio must be positive and finite, got {max_logratio}")
    lr = (policy_logp.float() - ref_logp.float()).clamp(-max_logratio, max_logratio)
    return torch.expm1(-lr) + lr


def clamped_reverse_kl(
    policy_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    *,
    kl_cap: float = PER_TOKEN_KL_CAP,
    max_logratio: float = MAX_LOGRATIO,
) -> torch.Tensor:
    """k3 pinned into [0, kl_cap]; lower bound kills fp-negative estimates."""
    if not 0 < kl_cap < math.inf:
        raise ValueError(f"kl_cap must be positive and finite, got {kl_cap}")
    return reverse_kl_k3(policy_logp, ref_logp, max_logratio=max_logratio).clamp(0.0, kl_cap)


# ---------------------------------------------------------------------------
# GRPO loss with the reverse-KL penalty
# ---------------------------------------------------------------------------


def grpo_reverse_kl_loss(
    policy_logp: torch.Tensor,
    old_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    *,
    beta: float = DEFAULT_BETA,
    clip_eps: float = DEFAULT_CLIP_EPS,
    kl_cap: float = PER_TOKEN_KL_CAP,
    max_logratio: float = MAX_LOGRATIO,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Clipped-ratio GRPO surrogate + beta * masked-mean(clamped reverse KL).

    ``policy_logp``, ``old_logp``, ``ref_logp``, ``advantages`` and ``mask``
    are [batch, seq]; mask marks response tokens (True = counted).
    """
    for name, t in (
        ("old_logp", old_logp),
        ("ref_logp", ref_logp),
        ("advantages", advantages),
        ("mask", mask),
    ):
        if t.shape != policy_logp.shape:
            raise ValueError(
                f"{name} {tuple(t.shape)} must match policy_logp {tuple(policy_logp.shape)}"
            )
    if not 0 <= beta < math.inf:
        raise ValueError(f"beta must be non-negative and finite, got {beta}")
    if not (0.0 < clip_eps < 1.0):
        raise ValueError(f"clip_eps must lie in (0, 1), got {clip_eps}")
    mask = mask.bool()
    if not mask.any():
        raise ValueError("mask selects no tokens")

    # A weight of 0 does not remove a token: 0 * nan is nan, and a pad token's log-probs are
    # -inf - -inf. Zeroed inputs give ratio 1, advantage 0 and KL 0, with no gradient.
    pl, old_logp, ref_logp, adv = (
        t.float().masked_fill(~mask, 0.0) for t in (policy_logp, old_logp, ref_logp, advantages))
    # No probability has a log of +inf, but the log-ratio clamp makes a finite loss of it. For
    # old_logp mean_kl stays normal too, so neither the check on the loss nor ReverseKLGuard would
    # see it. -inf is a probability that underflowed, which the clamp is there for.
    for name, t in (("policy_logp", pl), ("old_logp", old_logp), ("ref_logp", ref_logp)):
        if (t == math.inf).any():
            raise ValueError(f"{name} is not finite: +inf on a counted token")
    ratio = torch.exp((pl - old_logp).clamp(-max_logratio, max_logratio))
    unclipped = -adv * ratio
    clipped = -adv * ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
    surrogate = torch.maximum(unclipped, clipped)

    kl = clamped_reverse_kl(pl, ref_logp, kl_cap=kl_cap, max_logratio=max_logratio)
    kl_raw = reverse_kl_k3(pl, ref_logp, max_logratio=max_logratio)

    per_token = surrogate + beta * kl
    denom = mask.float().sum()
    loss = (per_token * mask.float()).sum() / denom
    # old_logp and advantages never reach mean_kl, so ReverseKLGuard would pass this update.
    if not torch.isfinite(loss):
        raise ValueError("loss is not finite: a counted token holds nan or inf")

    capped = (kl_raw > kl_cap) & mask
    clipped_frac = ((ratio > 1.0 + clip_eps) | (ratio < 1.0 - clip_eps)) & mask
    metrics = {
        "mean_kl": float((kl_raw.clamp(0.0) * mask.float()).sum().item() / denom.item()),
        "frac_kl_capped": float(capped.float().sum().item() / denom.item()),
        "frac_ratio_clipped": float(clipped_frac.float().sum().item() / denom.item()),
        "surrogate_mean": float((surrogate * mask.float()).sum().item() / denom.item()),
        "kl_penalty": float(beta * (kl * mask.float()).sum().item() / denom.item()),
    }
    return loss, metrics


# ---------------------------------------------------------------------------
# Two-tier divergence budget
# ---------------------------------------------------------------------------


@dataclass
class GuardVerdict:
    mean_kl: float
    scale: float
    tripped: bool
    killed: bool
    reason: str


@dataclass
class ReverseKLGuard:
    """Budget check on the batch mean reverse KL before the update lands."""

    kl_budget: float = DEFAULT_KL_BUDGET
    kl_hard: float = DEFAULT_KL_HARD
    dampen: float = DEFAULT_DAMPEN

    def __post_init__(self) -> None:
        if not (0.0 < self.kl_budget < self.kl_hard < math.inf):
            raise ValueError(
                f"need 0 < kl_budget < kl_hard < inf, got {self.kl_budget} / {self.kl_hard}"
            )
        if not (0.0 <= self.dampen < 1.0):
            raise ValueError(f"dampen must lie in [0, 1), got {self.dampen}")

    def check(self, mean_kl: float) -> GuardVerdict:
        """Scale to apply to the update for a batch with this mean KL."""
        # The limits can be reassigned, for example by a schedule. NaN fails both comparisons
        # below, and the guard would then pass every batch.
        self.__post_init__()
        if not math.isfinite(mean_kl) or mean_kl < 0:
            raise ValueError(f"mean_kl must be finite and >= 0, got {mean_kl}")
        if mean_kl >= self.kl_hard:
            return GuardVerdict(mean_kl, 0.0, True, True, "kl_hard exceeded: update killed")
        if mean_kl > self.kl_budget:
            return GuardVerdict(
                mean_kl, self.dampen, True, False, "kl_budget exceeded: update dampened"
            )
        return GuardVerdict(mean_kl, 1.0, False, False, "within budget")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    if args.demo:
        torch.manual_seed(0)
        pl = torch.randn(2, 8)
        ol = pl + 0.05 * torch.randn(2, 8)
        rl = pl + 0.2 * torch.randn(2, 8)
        adv = torch.randn(2, 8)
        mask = torch.ones(2, 8, dtype=torch.bool)
        loss, metrics = grpo_reverse_kl_loss(pl, ol, rl, adv, mask)
        verdict = ReverseKLGuard().check(metrics["mean_kl"])
        print(json.dumps({"loss": float(loss), "metrics": metrics, "guard": verdict.__dict__}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
