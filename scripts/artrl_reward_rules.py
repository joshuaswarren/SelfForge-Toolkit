#!/usr/bin/env python3
"""ArtRL Appendix-C reward-shaping rules + the 50% context nudge (WB #219).

Ported from facebookresearch/ArtRL (arXiv:2612.21970, Appendix C "Careful
Reward Design with the Harness Enables Correct Agentic RL"; BSD 3-Clause,
data/bsd-3-clause-artrl.txt). Each rule is one ArtRL ablation won by the
plain outcome reward:

  1. Out-of-context but passing the verifier scores 0, not 1. Scoring 1
     taught the policy to keep working instead of submitting (training
     rollouts at the context limit rose 22% -> 39%, submitting
     Terminal-Bench trials fell 84% -> 50%, avg@5 26.5% vs 37.8% under 0).
     Context is a budget too.
  2. A dead sandbox scores 0 only when the AGENT killed it
     (``self_destruct.match_self_destruct``); platform failures (API
     throttling, pre-first-turn failures) are masked (dropped from the
     group). Masking self-destruction let it spread 3.5 -> 6.0 per 1,000
     training rollouts; scored 0 it stays near 1.
  3. Never end an attempt at an over-long turn (one that hits the
     16,384-token cap before emitting an action). The rule fired on only
     0.35% of rollouts yet taught the model to think less and give up
     early (43% of submissions called the task unsolved vs 8% without).
     Salvage an action or ask for a shorter one and keep going.
  4. The 50% context nudge: the model cannot see its budget, so a
     trajectory that hits the wall ends before it can submit and grades
     as failure. Tell it at the halfway point, repeat at 75% and 90%,
     and give the remaining-token count on every later turn.
"""
from __future__ import annotations

from collections.abc import Sequence

# The per-turn output cap above which a turn counts as over-long
# (TMAX_TURN_MAX_TOKENS upstream).
TURN_TOKEN_CAP = 16384

# Fraction of the context budget at which the first budget warning fires
# (TMAX_CONTEXT_WARN_FRAC default upstream).
CONTEXT_WARN_FRAC = 0.5

# Fractions (above warn_frac) at which the full warning repeats
# (_CONTEXT_REPEAT_WARN_FRACS upstream).
CONTEXT_REPEAT_FRACS = (0.75, 0.9)

# Every notice opens with this label so the model does not read it as
# terminal output (_CONTEXT_NOTICE_LABEL upstream).
CONTEXT_NOTICE_LABEL = "[Harness notice, not terminal output]"

# A failure the infra, not the policy, caused: the attempt is dropped from
# its group (no advantage, no gradient). Returned as None by score_rollout.
MASKED = None


def score_rollout(
    verifier_passed: bool,
    *,
    out_of_budget: bool = False,
    agent_killed_sandbox: bool = False,
    platform_failure: bool = False,
) -> float | None:
    """The Appendix-C outcome reward for one attempt.

    ``None`` (masked) only for platform failures -- Daytona-API-style
    infrastructure faults and failures before the first turn. Everything
    the policy did is scored: an unsubmitted attempt that ran out of
    context, time or turns earns 0 even when the verifier would pass it
    (rule 1), and an attempt that killed its own sandbox earns 0 (rule 2).
    """
    if platform_failure:
        return MASKED
    if agent_killed_sandbox or out_of_budget:
        return 0.0
    return 1.0 if verifier_passed else 0.0


def overlong_turn_action(emitted_action: bool) -> str:
    """What the harness does when a turn hits TURN_TOKEN_CAP.

    Never ``"fail"`` -- rule 3. If the turn emitted an action anyway, run
    it (``"act"``). Otherwise ``"reprompt"``: salvage an action from the
    truncated turn or ask the model for a shorter one, and continue the
    attempt.
    """
    return "act" if emitted_action else "reprompt"


def context_notice(
    used_tokens: int,
    max_tokens: int,
    warned_at: set[int] | None = None,
    *,
    warn_frac: float = CONTEXT_WARN_FRAC,
    repeat_fracs: Sequence[float] = CONTEXT_REPEAT_FRACS,
) -> str:
    """The context-budget notice preceding this turn's observation, or "".

    ``warned_at`` is the caller's per-session set of percentages already
    warned (pass the same set across turns). Nothing below ``warn_frac``;
    the first turn at or past it and each ``repeat_fracs`` threshold gets
    the full warning, every other turn past it gets the one-line status.
    Mirrors _AdapterLLM.context_notice's "v2" branch.
    """
    if warned_at is None:
        warned_at = set()
    if warn_frac <= 0 or max_tokens <= 0:
        return ""
    used = used_tokens
    left = max(0, max_tokens - used)
    pct = min(100, round(100 * used / max_tokens))
    first = round(100 * warn_frac)
    if pct < first:
        return ""
    repeats = {
        round(100 * f) for f in repeat_fracs if round(100 * f) > first
    }
    crossed = {first} | {t for t in repeats if pct >= t}
    if max(crossed) not in warned_at:
        warned_at.update(crossed)
        return (
            f"{CONTEXT_NOTICE_LABEL} You have used {pct}% of your context "
            f"window ({used:,} of {max_tokens:,} tokens); about {left:,} "
            "tokens remain. If it runs out, the episode ends before you "
            "can submit and the task counts as failed. Stop exploring: do "
            "not rewrite whole files, write long debug scripts, or run "
            "commands that print large output. Make small targeted edits, "
            "run the check once, then mark the task complete."
        )
    return f"[Context: {pct}% used, about {left:,} tokens remain]"


def context_warn_fractions(
    warn_frac: float = CONTEXT_WARN_FRAC,
    repeat_fracs: Sequence[float] = CONTEXT_REPEAT_FRACS,
) -> tuple[int, ...]:
    """The rounded percentages that trigger a full warning."""
    first = round(100 * warn_frac)
    return (first, *sorted(
        round(100 * f) for f in repeat_fracs if round(100 * f) > first
    ))


# ---------------------------------------------------------------------------
# Multiplicative-veto reward settlement (Halo Tier-1 T1-01)
# ---------------------------------------------------------------------------

# The component key a veto check's penalty settles under. A fired veto
# keeps this standing: the episode's reward is its penalties and nothing
# else. Carry it negative in ``components``.
VETO_PENALTY_KEY = "veto_penalty"

# The component keys whose terms an external backend scores after the
# episode (judge terms, reward models). Under
# ``degenerate_groups_exclude_external_terms`` they never rescue a group
# whose environment credit is flat.
EXTERNAL_PREFIX = "external:"


def settle_components(
    components: dict[str, float],
    *,
    vetoed: bool = False,
) -> dict[str, float]:
    """One member's settled credit under the veto rule.

    ``vetoed`` is multiplicative: every positive component is zeroed and
    the penalties stand -- ``-veto_penalty`` (and any other negative term)
    is what the episode earns. Without a veto the components pass through
    unchanged.
    """
    if not vetoed:
        return dict(components)
    return {key: min(value, 0.0) for key, value in components.items()}


def settle_group(
    members: Sequence[dict[str, float]],
    *,
    vetoes: Sequence[bool] = (),
    external_keys: frozenset[str] | Sequence[str] = (),
    skip_when_no_credit: bool = False,
    degenerate_groups_exclude_external_terms: bool = False,
) -> list[float | None]:
    """Settle one rollout group's reward components; ``None`` masks a member.

    Each member's components settle under the veto rule first, then the
    group is judged:

      * ``vetoes`` must be empty (no veto) or one flag per member: a
        shorter list would silently un-veto the tail members, so it is
        refused by name.
      * ``skip_when_no_credit`` masks a member whose settled credit sums
        to exactly 0 -- a member carrying no signal feeds no gradient.
        The invariant holds under veto: a vetoed member still pays its
        ``-veto_penalty`` (nonzero credit, kept), and a vetoed member
        with no penalty term earns literally nothing and is skipped.
      * ``degenerate_groups_exclude_external_terms`` judges group
        degeneracy on the non-external components alone: members whose
        settled credit differs only through ``external_keys`` (or the
        ``external:`` prefix) are still degenerate, and a degenerate
        group's members are all masked. When it fires, the members keep
        their full settled credit -- the exclusion is a test, not a cut.
    """
    ext = set(external_keys)
    if len(vetoes) not in (0, len(members)):
        raise ValueError(
            f"vetoes has {len(vetoes)} entries for {len(members)} members: "
            "a shorter list silently un-vetoes the tail members"
        )
    settled = [
        settle_components(
            m, vetoed=vetoes[i] if i < len(vetoes) else False,
        )
        for i, m in enumerate(members)
    ]
    totals = [sum(s.values()) for s in settled]

    def internal_credit(member: dict[str, float]) -> float:
        return sum(
            v for k, v in member.items()
            if k not in ext and not k.startswith(EXTERNAL_PREFIX)
        )

    if degenerate_groups_exclude_external_terms and totals:
        internals = [internal_credit(s) for s in settled]
        if len(set(internals)) == 1:
            return [MASKED] * len(settled)

    if skip_when_no_credit:
        return [t if t != 0.0 else MASKED for t in totals]
    return totals
