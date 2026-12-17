"""Nibbling recipe (Base Labs, Dec 2026) for SelfForge Gen-5.

Nibbling post-trains a model to give the same answers in fewer tokens. It has
two stages, and this module carries the math for both:

  1. Train one GRPO teacher per domain on a length-penalized reward
     ``r~``. The advantage is ``r~_i - group mean`` as usual; only the
     reward changes. Use ``rollout_cost`` with ``linear_length_penalty`` (all
     three of the report's teachers) or ``budget_length_penalty`` (its STEM
     teacher).
  2. Distill the teachers into a fresh copy of the base with per-domain
     MOPD: ``A_t = beta * (logp_teacher(y_t) - logp_student(y_t))`` where the
     teacher is the one for that episode's domain and ``y_t`` is the token
     the student sampled. ``nibbling_mopd_loss`` is that objective,
     ``select_groups`` is the async batching rule, and ``NIBBLING_MOPD``
     holds the report's Table 2 settings.

How this differs from ``mopd.mopd_loss``: that one averages every teacher on
every token and clips the advantage to [-5, 5]. Here each episode is scored
only by its own domain's teacher, scaled by beta, with no clip. Both refuse a
teacher that has not passed ``mopd.teacher_reward_hack_audit``.

Not here: the teacher-side score centering with importance weights capped at
2 (see ``rl_fixes.score_centering_loss``), compaction, and the rollout
infrastructure.

Reference: Partridge et al., "Nibbling: Open-source post-training of Inkling
2 Small", labs.baseten.co/articles/nibbling-open-source-post-training.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from mopd import TeacherAudit, require_clean_audits

# Software-engineering cost weights from the report: the model learned to
# read huge files and sit in tool calls when only output tokens were priced.
SWE_COST = {"input_weight": 0.2, "tool_second_weight": 50.0}


@dataclass(frozen=True)
class NibblingMOPD:
    """Settings of the report's single MOPD run (Table 2)."""
    beta: float = 0.2
    learning_rate: float = 2e-6          # constant
    attempts_per_prompt: int = 8
    groups_per_update: int = 48          # first 48 groups to finish
    max_lag: int = 16
    temperature: float = 1.0
    score_centering: bool = False


NIBBLING_MOPD = NibblingMOPD()


# --------------------------------------------------------------------------
# Stage 1: length-penalized teacher reward
# --------------------------------------------------------------------------

def rollout_cost(output_tokens: torch.Tensor, new_input_tokens=0.0,
                 tool_seconds=0.0, input_weight: float = 0.0,
                 tool_second_weight: float = 0.0) -> torch.Tensor:
    """Rollout cost in output-token equivalents.

    The defaults charge output tokens only (the report's knowledge-work and
    STEM teachers). Pass ``**SWE_COST`` to also charge new input tokens and
    tool wall time.
    """
    return (torch.as_tensor(output_tokens, dtype=torch.float32)
            + input_weight * torch.as_tensor(new_input_tokens)
            + tool_second_weight * torch.as_tensor(tool_seconds))


def linear_length_penalty(reward: torch.Tensor, cost: torch.Tensor,
                          price) -> torch.Tensor:
    """``r~ = reward - price * cost``.

    ``price`` is per output-token equivalent: a float, or one value per
    rollout when the price depends on the rollout's reasoning effort.
    """
    return reward - torch.as_tensor(price) * cost


def length_budget(lengths: torch.Tensor, rewarded: torch.Tensor,
                  quantile: float = 0.75) -> torch.Tensor:
    """Budget for one environment and effort: the 75th percentile of the
    base model's rewarded rollout lengths."""
    kept = torch.as_tensor(lengths, dtype=torch.float32)[rewarded]
    if kept.numel() == 0:
        raise ValueError("no rewarded rollouts to set a length budget from")
    return torch.quantile(kept, quantile)


def budget_length_penalty(reward: torch.Tensor, length: torch.Tensor,
                          budget: float, limit: float,
                          correct: torch.Tensor) -> torch.Tensor:
    """Scale a correct answer's reward down linearly from 1x at ``budget``
    to 0 at ``limit`` (the rollout length limit). Answers within budget and
    incorrect answers are returned unchanged."""
    if limit <= budget:
        raise ValueError(f"limit {limit} must exceed budget {budget}")
    over = ((length - budget) / (limit - budget)).clamp(0.0, 1.0)
    return torch.where(correct, reward * (1.0 - over), reward)


# --------------------------------------------------------------------------
# Stage 2: per-domain MOPD
# --------------------------------------------------------------------------

def routed_advantages(teacher_logp: torch.Tensor, student_logp: torch.Tensor,
                      domain: torch.Tensor,
                      beta: float = NIBBLING_MOPD.beta) -> torch.Tensor:
    """``beta * (logp_teacher - logp_student)`` with one teacher per episode.

    ``teacher_logp`` [n_teachers, B, T] and ``student_logp`` [B, T] are
    log-probabilities of the tokens the student sampled. ``domain`` [B] is
    the teacher index for each episode. Detached, not clipped.
    """
    if teacher_logp.dim() != 3:
        raise ValueError("teacher_logp must be [n_teachers, B, T]")
    n_t, batch = teacher_logp.shape[:2]
    if domain.shape != (batch,) or domain.min() < 0 or domain.max() >= n_t:
        raise ValueError(
            f"domain must be {batch} teacher indices in [0, {n_t})")
    own = teacher_logp.detach()[domain, torch.arange(batch)]
    return beta * (own - student_logp.detach())


def nibbling_mopd_loss(student_logp: torch.Tensor,
                       teacher_logp: torch.Tensor,
                       domain: torch.Tensor,
                       audits: list[TeacherAudit],
                       teacher_names: list[str] | None = None,
                       mask: torch.Tensor | None = None,
                       beta: float = NIBBLING_MOPD.beta) -> torch.Tensor:
    """``-mean(A_t * logp_student)`` over unmasked tokens.

    Descending it lowers the reverse KL from the student to each episode's
    domain teacher. ``student_logp`` must carry grad. ``audits`` is required,
    as in ``mopd.mopd_loss``: one clean ``TeacherAudit`` per teacher.
    """
    require_clean_audits(audits, teacher_logp.shape[0], teacher_names)
    term = -(routed_advantages(teacher_logp, student_logp, domain, beta)
             * student_logp)
    if mask is None:
        return term.mean()
    return (term * mask).sum() / mask.sum().clamp(min=1)


def select_groups(finished_at: Sequence[float],
                  policy_steps: Sequence[Sequence[int]],
                  current_step: int,
                  n_groups: int = NIBBLING_MOPD.groups_per_update,
                  max_lag: int = NIBBLING_MOPD.max_lag) -> list[int]:
    """Indices of the groups to train on this update, in finish order.

    ``finished_at[i]`` is when group i's last rollout finished and
    ``policy_steps[i]`` is the policy step each of its rollouts was sampled
    from. A group with any rollout more than ``max_lag`` steps behind
    ``current_step`` is dropped whole. The first ``n_groups`` of the rest to
    finish are returned, so slow rollouts never hold up an update.
    """
    fresh = [i for i, steps in enumerate(policy_steps)
             if current_step - min(steps) <= max_lag]
    return sorted(fresh, key=lambda i: finished_at[i])[:n_groups]
