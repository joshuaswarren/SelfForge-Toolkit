"""ArtRL Appendix-C reward rules: outcome-only scoring + context nudge."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "scripts"))
import artrl_reward_rules as artrl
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


def test_veto_zeroes_positive_credit_leaves_penalty():
    # T1-01: a vetoed episode earns nothing positive; -veto_penalty stands.
    settled = artrl.settle_components(
        {"env": 1.0, "veto_penalty": -0.5, "bonus": 0.25}, vetoed=True)
    assert settled == {"env": 0.0, "veto_penalty": -0.5, "bonus": 0.0}
    assert sum(settled.values()) == -0.5


def test_no_veto_passes_components_through():
    components = {"env": 1.0, "bonus": 0.25}
    assert artrl.settle_components(components) == components
    assert artrl.settle_components(components, vetoed=False) == components


def test_settle_group_veto_leaves_only_penalty():
    got = artrl.settle_group(
        [{"env": 1.0, "veto_penalty": -0.5}], vetoes=[True])
    assert got == [-0.5]


def test_skip_when_no_credit_masks_zero_members():
    got = artrl.settle_group(
        [{"env": 1.0}, {"env": 0.0}, {"veto_penalty": -0.5}],
        vetoes=[False, True, True],
        skip_when_no_credit=True)
    assert got == [1.0, None, -0.5]


def test_skip_when_no_credit_invariant_under_veto():
    # A vetoed member with no penalty term earns literally 0 and is skipped;
    # one carrying -veto_penalty keeps nonzero credit and is not skipped.
    got = artrl.settle_group(
        [{"env": 1.0}, {"env": 1.0, "veto_penalty": -0.5}],
        vetoes=[True, True],
        skip_when_no_credit=True)
    assert got == [None, -0.5]


def test_degenerate_groups_exclude_external_terms_masks_flat_internals():
    # Members differ only through the external judge term: still degenerate.
    got = artrl.settle_group(
        [{"env": 1.0, "external:judge": 0.9},
         {"env": 1.0, "external:judge": -0.3}],
        degenerate_groups_exclude_external_terms=True)
    assert got == [None, None]


def test_degenerate_groups_external_terms_kept_when_not_degenerate():
    got = artrl.settle_group(
        [{"env": 1.0, "external:judge": 0.9},
         {"env": 0.0, "external:judge": -0.3}],
        degenerate_groups_exclude_external_terms=True)
    assert got == [1.9, -0.3]


def test_degenerate_groups_explicit_external_keys():
    got = artrl.settle_group(
        [{"env": 1.0, "judge": 0.9}, {"env": 1.0, "judge": -0.3}],
        external_keys={"judge"},
        degenerate_groups_exclude_external_terms=True)
    assert got == [None, None]


def test_settle_group_refuses_a_short_veto_list():
    # vetoes=[True] on a 4-member group used to veto only member 0 and
    # silently un-veto the tail: [None, 1.0, 1.0, 1.0]. The veto rule is
    # multiplicative, so a partial list weakens it without a trace.
    import pytest
    with pytest.raises(ValueError, match="4 members"):
        artrl.settle_group(
            [{"env": 1.0}] * 4, vetoes=[True], skip_when_no_credit=True)
    # empty means no veto and stays legal
    got = artrl.settle_group([{"env": 1.0}, {"env": 1.0}], vetoes=[])
    assert got == [1.0, 1.0]
    # full-length list is unchanged
    got = artrl.settle_group(
        [{"env": 1.0}, {"env": 1.0}], vetoes=[True, False],
        skip_when_no_credit=True)
    assert got == [None, 1.0]
