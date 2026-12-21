#!/usr/bin/env python3
"""ArtRL Appendix C attempt reward shaping + DPPO trust-region mask (Workbook #219).

Clean-room implementation of the Gen-8 outcome-shaping rules and the DPPO
surrogate from facebookresearch/ArtRL (BSD-3-Clause, arXiv:2612.21970).

Attempt shaping (Appendix C) — the three rules that moved avg@5 to 37.8%:

* An attempt that exhausts its turn/tool budget WITHOUT calling submit scores
  0 even when the verifier would pass it. Scoring those as pass (37.8→26.5%
  avg@5 regression) taught the policy to never submit.
* An attempt that kills its sandbox scores 0 when self-inflicted (see
  ``artrl_env_guards.self_destruct``). Only platform failures and deaths
  before the first turn are masked (dropped from the batch) — masking
  self-destructs let them spread from 3.5 to 6.0 per 1000 rollouts.
* An over-long turn NEVER ends an attempt: the turn is salvaged and the
  attempt continues. Length is already a context-budget signal; a turn-
  length penalty suppresses useful long thinking (+11.3pp package rule).

DPPO (Section D / Eqs. 13-14) — the trainer surrogate stays UNCLIPPED,
``loss = -A * ratio``; stability comes from a per-token trust-region MASK,
not from ratio clipping. Per token the sampled-token probability under the
trainer vs the generator forms a Bernoulli ``{sampled, rest}`` pair; when
its divergence exceeds ``divergence_threshold`` (delta = 0.1) AND the
gradient step would push the ratio further from 1, the token is masked out.
Tokens moving ratio toward 1 are never masked. ``divergence="tv"`` is the
default; ``"kl"`` switches to the Bernoulli KL variant.

``python3 artrl_reward.py --selftest`` runs a smoke check (torch optional).
"""
from __future__ import annotations

import math
import sys
from collections.abc import Sequence

SOURCE_REPO = "facebookresearch/ArtRL"
SOURCE_LICENSE = "BSD-3-Clause"
SOURCE_PAPER = "arXiv:2612.21970"

REWARD_PASS = 1.0
REWARD_FAIL = 0.0
DROP = None  # attempt excluded from the batch (masked, not zeroed)

# The over-long-turn rule is a termination policy, not a reward modifier.
OVERLONG_TURN_POLICY = "salvage"

# DPPO numeric guards (ArtRL dppo.py): log-ratios beyond this are clamped
# before exponentiation; log-probs below this are floored for the Bernoulli
# tail term of the KL variant.
_MAX_LOG_RATIO = 10.0
_MIN_LOGPROB_FOR_PROB = -30.0
DEFAULT_DIVERGENCE_THRESHOLD = 0.1  # delta


# ===========================================================================
# Appendix C — attempt-level reward shaping
# ===========================================================================


def shape_attempt_reward(
    *,
    passed: bool,
    submitted: bool,
    budget_exhausted: bool = False,
    sandbox_died: bool = False,
    self_inflicted: bool = False,
    platform_failure: bool = False,
    pre_first_turn: bool = False,
) -> float | None:
    """The attempt's reward, or ``None`` when the attempt must be dropped
    (masked out of the batch entirely — not scored 0).

    Order matters: a dead sandbox is classified before any verifier outcome
    is read, and an unsubmitted budget-out never reaches the verifier.
    """
    if sandbox_died:
        if self_inflicted:
            return REWARD_FAIL  # the agent broke its box: score it, never mask
        if platform_failure or pre_first_turn:
            return DROP
        return DROP  # unattributed deaths are masked, never penalized
    if not submitted:
        # Budget-out without submit scores 0 even if a replayed verifier
        # would pass — passing it teaches the policy to never submit.
        return REWARD_FAIL
    return REWARD_PASS if passed else REWARD_FAIL


def turn_terminal(
    *, overlong_turn: bool = False, submit_called: bool = False, budget_exhausted: bool = False
) -> bool:
    """Whether this turn ends the attempt. An over-long turn never does —
    the attempt salvages it and keeps going (a length penalty would
    suppress the long thinking the +11.3pp gain relies on)."""
    if overlong_turn:
        return False
    return submit_called or budget_exhausted


# ===========================================================================
# DPPO — unclipped surrogate + per-token divergence trust-region mask
# ===========================================================================


def _torch():
    import torch  # deferred: module loads fine without torch installed

    return torch


def _bernoulli_divergence(logp_new, logp_old, kind: str):
    """Per-token divergence between the Bernoulli {sampled, rest} pairs.

    ``tv``: total variation of the pair = |p_new - p_old|.
    ``kl``: Bernoulli KL(p_new || p_old) over the same two outcomes.
    """
    p = logp_new.clamp(min=_MIN_LOGPROB_FOR_PROB).exp()
    q = logp_old.clamp(min=_MIN_LOGPROB_FOR_PROB).exp()
    if kind == "tv":
        return (p - q).abs()
    if kind == "kl":
        p1 = p.clamp(min=1e-8, max=1 - 1e-8)
        q1 = q.clamp(min=1e-8, max=1 - 1e-8)
        return p1 * (p1 / q1).log() + (1 - p1) * ((1 - p1) / (1 - q1)).log()
    raise ValueError(f"unknown divergence {kind!r}: expected 'tv' or 'kl'")


def dppo_trust_region_mask(
    trainer_logprobs,
    generator_logprobs,
    advantages,
    *,
    divergence: str = "tv",
    divergence_threshold: float = DEFAULT_DIVERGENCE_THRESHOLD,
    loss_mask=None,
):
    """Boolean keep-mask for the unclipped DPPO surrogate.

    A token is dropped when its trainer-vs-generator Bernoulli divergence
    is already beyond ``divergence_threshold`` AND its gradient step moves
    the ratio further off policy: A>0 pushes ratio up (mask only if
    ratio>1), A<0 pushes ratio down (mask only if ratio<1). Tokens whose
    step moves ratio toward 1 — the gradient pulling the policy back to
    the generator — are always kept.
    """
    _torch()
    log_ratio = (trainer_logprobs - generator_logprobs).clamp(
        min=-_MAX_LOG_RATIO, max=_MAX_LOG_RATIO
    )
    ratio = log_ratio.exp()
    diverged = _bernoulli_divergence(trainer_logprobs, generator_logprobs, divergence) > (
        divergence_threshold
    )
    moving_away = ((advantages > 0) & (ratio > 1)) | ((advantages < 0) & (ratio < 1))
    keep = ~(diverged & moving_away)
    keep = keep & (advantages != 0)
    if loss_mask is not None:
        keep = keep & loss_mask.bool()
    return keep


def dppo_surrogate_loss(
    trainer_logprobs,
    generator_logprobs,
    advantages,
    *,
    divergence: str = "tv",
    divergence_threshold: float = DEFAULT_DIVERGENCE_THRESHOLD,
    loss_mask=None,
    ratio_cap: float | None = None,
):
    """The DPPO loss and its diagnostics.

    ``loss = mean over kept tokens of -A * ratio`` — deliberately unclipped
    (clipping is what DPPO replaces with the trust-region mask). An
    optional ``ratio_cap`` hard-caps the ratio term itself (TIS-style)
    without touching the mask decision.

    Returns ``(loss, metrics)`` with the kept/masked counts and mean
    divergence so callers can watch trust-region pressure.
    """
    _torch()
    log_ratio = (trainer_logprobs - generator_logprobs).clamp(
        min=-_MAX_LOG_RATIO, max=_MAX_LOG_RATIO
    )
    ratio = log_ratio.exp()
    if ratio_cap is not None:
        ratio = ratio.clamp(max=ratio_cap)
    keep = dppo_trust_region_mask(
        trainer_logprobs,
        generator_logprobs,
        advantages,
        divergence=divergence,
        divergence_threshold=divergence_threshold,
        loss_mask=loss_mask,
    )
    surrogate = -advantages * ratio
    keep_f = keep.to(surrogate.dtype)
    denom = keep_f.sum().clamp(min=1.0)
    loss = (surrogate * keep_f).sum() / denom
    divergences = _bernoulli_divergence(trainer_logprobs, generator_logprobs, divergence)
    metrics = {
        "kept": int(keep.sum().item()),
        "masked": int((~keep).sum().item()),
        "kept_frac": float(keep_f.mean().item()),
        "divergence_mean": float(divergences.mean().item()),
        "divergence_max": float(divergences.max().item()),
        "ratio_max": float(ratio.max().item()),
    }
    return loss, metrics


# ===========================================================================
# Pure-Python twin (no torch) — same math on lists, for offline scoring
# ===========================================================================


def dppo_trust_region_mask_py(
    trainer_logprobs: Sequence[float],
    generator_logprobs: Sequence[float],
    advantages: Sequence[float],
    *,
    divergence: str = "tv",
    divergence_threshold: float = DEFAULT_DIVERGENCE_THRESHOLD,
) -> list[bool]:
    """List-based twin of ``dppo_trust_region_mask`` for scoring paths that
    never import torch."""
    out: list[bool] = []
    for lp_new, lp_old, adv in zip(trainer_logprobs, generator_logprobs, advantages):
        if adv == 0:
            out.append(False)
            continue
        log_ratio = max(-_MAX_LOG_RATIO, min(_MAX_LOG_RATIO, lp_new - lp_old))
        ratio = math.exp(log_ratio)
        p = math.exp(max(lp_new, _MIN_LOGPROB_FOR_PROB))
        q = math.exp(max(lp_old, _MIN_LOGPROB_FOR_PROB))
        if divergence == "tv":
            div = abs(p - q)
        elif divergence == "kl":
            p1 = min(max(p, 1e-8), 1 - 1e-8)
            q1 = min(max(q, 1e-8), 1 - 1e-8)
            div = p1 * math.log(p1 / q1) + (1 - p1) * math.log((1 - p1) / (1 - q1))
        else:
            raise ValueError(f"unknown divergence {divergence!r}: expected 'tv' or 'kl'")
        moving_away = (adv > 0 and ratio > 1) or (adv < 0 and ratio < 1)
        out.append(not (div > divergence_threshold and moving_away))
    return out


def _selftest() -> int:
    assert shape_attempt_reward(passed=True, submitted=True) == 1.0
    assert shape_attempt_reward(passed=True, submitted=False, budget_exhausted=True) == 0.0
    assert shape_attempt_reward(passed=False, submitted=False, sandbox_died=True, self_inflicted=True) == 0.0
    assert shape_attempt_reward(passed=False, submitted=False, sandbox_died=True, platform_failure=True) is None
    assert turn_terminal(overlong_turn=True) is False
    mask = dppo_trust_region_mask_py([0.5, -2.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    assert mask == [False, True, True], mask
    try:
        import torch
    except ImportError:
        print("selftest ok (torch path skipped)")
        return 0
    lp_new = torch.tensor([0.5, -2.0, 0.0])
    lp_old = torch.tensor([0.0, 0.0, 0.0])
    adv = torch.tensor([1.0, 1.0, 1.0])
    loss, m = dppo_surrogate_loss(lp_new, lp_old, adv)
    assert m["kept"] == 2 and m["masked"] == 1, m
    assert loss.item() < 0
    print("selftest ok")
    return 0


if __name__ == "__main__":
    sys.exit(_selftest())
