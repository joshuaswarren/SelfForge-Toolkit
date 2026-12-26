"""Multi-agent RL credit and reward shaping for SelfForge Gen-5 teams.

Ports the parts of two multi-agent RL systems that are pure functions of
rewards, costs and log-probs, so any Gen-5 trainer can call them:

  * CoMO -- Counterfactual Message Optimization (Wang & Yue, Caltech,
    arXiv:2612.10834, Algorithm 1). Agents that share one policy talk over
    a message board; each message is credited with the task reward it helps
    the *other* agents earn, estimated from the swarm rollouts GRPO already
    samples (no message replay).
  * Hydra (Perplexity, "Hydra: Scaling Multi-Agent Reinforcement Learning
    for Research", 2026): group-relative dollar-cost and modeled-latency
    penalties (Eq. 2 and 5), the modeled call latency (Eq. 3), turn-level
    credit redistribution for marked turns (Eq. 6), the groundedness cell
    reward (Sec. 3.1) and the CISPO policy-gradient weight (Sec. 2.1).

Not ported here, with reasons, in docs/multi-agent-rl.md: Hydra's top-k
score centering, async sampler/learner scheduling, the code-execution and
message-board harness, and the agentic citation grader.
"""
from __future__ import annotations

import torch
from delight import finite_loss, group_advantages

# Hydra Appendix B, Table 7: penalty weights per reasoning effort.
SINGLE_AGENT_COST = {"low": 0.06, "high": 0.03, "max": 0.0}
TEAM_TOOL_COST = {"low": 0.01, "high": 0.005, "max": 0.0}
TEAM_LATENCY = {"low": 0.02, "high": 0.01, "max": 0.0}

# Hydra Eq. 3, fit at the 0.1 quantile on 277k GLM-5.3-Flash calls:
# seconds = a + b * uncached_prompt_tokens/1000 + c * output_tokens/1000
# (about 8,000 tok/s prefill and 60 tok/s decode). Refit for your own server.
CALL_A_S, CALL_B_S_PER_KTOK, CALL_C_S_PER_KTOK = 2.44, 0.122, 16.5


# ---------------- CoMO ----------------

def como_advantages(rewards, omega: float = 1.0, delta: float = 0.0,
                    board_free=None, eps: float = 1e-6):
    """CoMO Algorithm 1 for one training instance.

    ``rewards`` is [N, G]: task reward of agent k in swarm rollout i, for
    N >= 2 independent swarm rollouts of G >= 2 agents. Returns
    ``(answer_adv, message_adv)``, both [N, G]: give ``answer_adv`` to every
    final-answer token of agent k in rollout i and ``message_adv`` to every
    message token. ``omega = delta = 0`` is vanilla swarm GRPO. ``delta > 0``
    needs ``board_free`` [N, G]: the reward of an extra answer generated
    without the message board (the board-gain residual).
    """
    r = torch.as_tensor(rewards, dtype=torch.float32)
    if r.dim() != 2 or min(r.shape) < 2:
        raise ValueError("rewards must be [N >= 2 rollouts, G >= 2 agents]")
    n = r.shape[0]
    task_adv = group_advantages(r.T, eps)[0].T                        # line 1
    # line 2 uses the other agents' mean reward; the 1/(G-1) is dropped here
    # because line 4 divides by this column's own spread, which cancels it.
    others = r.sum(1, keepdim=True) - r                                # line 2
    cmr = others - (others.sum(0) - others) / (n - 1)                  # line 3
    spread = others.std(0, unbiased=False)
    # line 4; a flat column carries no credit, as in delight.group_advantages
    cmr_adv = torch.where(spread <= eps, torch.zeros_like(cmr), cmr / spread)
    answer_adv = task_adv
    if delta:
        if board_free is None:
            raise ValueError("delta > 0 needs board_free rewards")
        rf = torch.as_tensor(board_free, dtype=torch.float32)
        if rf.shape != r.shape:
            raise ValueError("board_free must have the same shape as rewards")
        gain = (r - r.mean(0)) - (rf - rf.mean(0))                     # line 5
        answer_adv = task_adv + delta * gain                           # line 6
    return answer_adv, answer_adv + omega * cmr_adv                    # line 7


# ---------------- Hydra ----------------

def shaped_rewards(rewards, penalties):
    """Hydra Eq. 2 / Eq. 5 for one rollout group.

    ``rewards`` is [G] raw task rewards of G rollouts of one prompt at one
    effort; ``penalties`` is a list of ``(weight, values)`` with ``values``
    [G] (dollar cost, tool cost, modeled latency). Each value is divided by
    its group mean, so a term's mean penalty equals its weight whatever the
    task length. Nothing is subtracted when every raw reward is zero, and a
    term whose group mean is zero contributes nothing. Drop groups whose
    shaped rewards tie (``delight.group_advantages`` returns ``flat``).
    """
    r = torch.as_tensor(rewards, dtype=torch.float32)
    if not bool((r != 0).any()):
        return r.clone()
    out = r.clone()
    for weight, values in penalties:
        v = torch.as_tensor(values, dtype=torch.float32)
        mean = v.mean()
        if mean > 0:
            out = out - weight * v / mean
    return out


def modeled_call_seconds(uncached_prompt_tokens, output_tokens):
    """Hydra Eq. 3: modeled duration of one model call, in seconds. Sum a
    peer's calls and measured tool time for its modeled clock; the team's
    latency is the max over peers' finish times (Eq. 4)."""
    p = torch.as_tensor(uncached_prompt_tokens, dtype=torch.float32)
    o = torch.as_tensor(output_tokens, dtype=torch.float32)
    return CALL_A_S + CALL_B_S_PER_KTOK * p / 1000 + CALL_C_S_PER_KTOK * o / 1000


def redistribute_marked(advantage: float, marks, strength: float = 0.5):
    """Hydra Eq. 6: per-token advantages for one rollout whose rollout-level
    advantage is ``advantage`` and whose tokens carry ``marks`` [T] (how many
    code checks -- language drift, repetition, tool error -- flagged that
    token's turn). Marked tokens give up part of their credit to the
    unmarked tokens of the same rollout; the total and every sign are kept.
    """
    m = torch.as_tensor(marks, dtype=torch.float32)
    marked = m > 0
    n_marked, n_unmarked = int(marked.sum()), int((~marked).sum())
    a = torch.full_like(m, float(advantage))
    if n_marked == 0 or n_unmarked == 0:
        return a
    give = (1 - (1 - strength) ** m) * min(1.0, n_unmarked / n_marked)
    gain = torch.where(marked, torch.zeros_like(m), give.sum() / n_unmarked)
    return a + abs(advantage) * (gain - give)


def groundedness_reward(correct: int, incorrect: int, rows: int, cols: int) -> float:
    """Hydra Sec. 3.1: an M x N cited table scored by cell. Starts at 0.5 and
    moves 1/(2MN) per correct and -1/(2MN) per incorrect cell, so it stays in
    [0, 1]; cells the solver marks "unverified" count as neither."""
    cells = rows * cols
    if min(correct, incorrect) < 0 or correct + incorrect > cells or cells <= 0:
        raise ValueError("need 0 <= correct + incorrect <= rows * cols")
    return 0.5 + (correct - incorrect) / (2 * cells)


def cispo_pg_loss(log_probs, sample_log_probs, advantages, clip: float = 6.0,
                  keep_mask=None):
    """CISPO policy-gradient loss used by Hydra: -mean(A * sg[w] * log p) with
    w = min(p / mu, clip), where mu is the sampling policy. Every token keeps
    its gradient (no trust-region cut-off); stale or engine-mismatched tokens
    are only down- or capped-weighted. ``clip`` = 6 in Hydra."""
    w = torch.exp(log_probs.detach() - sample_log_probs.detach()).clamp(max=clip)
    terms = advantages.detach() * w * log_probs
    if keep_mask is not None:
        return finite_loss(-(terms * keep_mask).sum() / keep_mask.sum().clamp(min=1))
    return finite_loss(-terms.mean())
