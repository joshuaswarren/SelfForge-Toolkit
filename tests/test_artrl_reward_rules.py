"""ArtRL Appendix-C reward rules: outcome-only scoring + context nudge."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "scripts"))
from artrl_reward_rules import (
    CONTEXT_NOTICE_LABEL,
    TURN_TOKEN_CAP,
    context_notice,
    context_warn_fractions,
    overlong_turn_action,
    score_rollout,
)


def test_submitted_pass_scores_one():
    assert score_rollout(True) == 1.0
    assert score_rollout(False) == 0.0


def test_out_of_context_pass_scores_zero():
    # Rule 1: an unsubmitted attempt earns 0 even when the verifier passes.
    assert score_rollout(True, out_of_budget=True) == 0.0
    assert score_rollout(False, out_of_budget=True) == 0.0


def test_agent_caused_sandbox_kill_scores_zero():
    # Rule 2: self-destruction is scored, not masked.
    assert score_rollout(True, agent_killed_sandbox=True) == 0.0
    assert score_rollout(False, agent_killed_sandbox=True) == 0.0


def test_platform_failure_is_masked():
    # Only infra failures drop out of the group (no advantage, no gradient).
    assert score_rollout(True, platform_failure=True) is None
    assert score_rollout(True, platform_failure=True, agent_killed_sandbox=True) is None


def test_overlong_turn_never_fails():
    # Rule 3: a >16K-token turn is salvaged or re-asked, never a hard fail.
    assert TURN_TOKEN_CAP == 16384
    assert overlong_turn_action(emitted_action=True) == "act"
    assert overlong_turn_action(emitted_action=False) == "reprompt"


def test_context_notice_silent_below_half():
    warned = set()
    assert context_notice(40_000, 100_000, warned) == ""
    assert warned == set()


def test_context_notice_first_warning_at_half():
    warned = set()
    notice = context_notice(50_001, 100_000, warned)
    assert notice.startswith(CONTEXT_NOTICE_LABEL)
    assert "50%" in notice
    assert "mark the task complete" in notice
    assert warned == {50}


def test_context_notice_status_lines_between_warnings():
    warned = {50}
    notice = context_notice(60_000, 100_000, warned)
    assert notice == "[Context: 60% used, about 40,000 tokens remain]"
    assert warned == {50}


def test_context_notice_repeats_at_75_and_90():
    warned = {50}
    n75 = context_notice(75_000, 100_000, warned)
    assert n75.startswith(CONTEXT_NOTICE_LABEL) and "75%" in n75
    assert warned == {50, 75}
    n80 = context_notice(80_000, 100_000, warned)
    assert n80.startswith("[Context: 80% used")
    n90 = context_notice(90_000, 100_000, warned)
    assert n90.startswith(CONTEXT_NOTICE_LABEL) and "90%" in n90


def test_context_warn_fractions():
    assert context_warn_fractions() == (50, 75, 90)
    assert context_warn_fractions(0.8) == (80, 90)


def test_context_notice_disabled():
    assert context_notice(90_000, 100_000, warn_frac=0.0) == ""
    assert context_notice(50, 0) == ""
