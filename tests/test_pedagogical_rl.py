"""Unit tests for scripts/pedagogical_rl.py, on synthetic trajectories and hand-made log-probabilities.

Run: python3 -m pytest tests/test_pedagogical_rl.py   (needs torch only)
"""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from pedagogical_rl import (GateConfig, RewardConfig, Trajectory, TrajectoryError, assimilation_loss,
                            centered_advantages, g_jump, g_leak, leak_flags, next_token_logprobs,
                            parse_teacher, pedagogical_reward, sft_example, span_mask, surprisal_weights)

INF = float("inf")
NAN = float("nan")
PROBLEM = "A shelf holds 6 rows of 7 books. How many books are there?"
DEMO = Trajectory("The answer is 42. Work back to rows times columns.",
                  "Each row has 7 books and there are 6 rows. So 6 * 7 = 42 books.", "#### 42")


# ---- trajectories ---------------------------------------------------------------
def test_a_teacher_rollout_round_trips():
    assert parse_teacher(DEMO.teacher_text()) == DEMO


def test_a_template_that_opens_the_think_block_parses_the_same():
    assert parse_teacher(DEMO.teacher_text().removeprefix("<think>"), think_open=True) == DEMO


def test_the_student_learns_the_demonstration_and_never_the_private_plan():
    text, (start, end) = DEMO.student_target()
    assert text == f"<think>\n{DEMO.student_thinking}\n</think>\n#### 42"
    assert text[start:end] == DEMO.student_thinking
    assert DEMO.private not in text and "student_thinking" not in text
    text, (start, end) = DEMO.student_target(think_open=True)
    assert text.startswith(DEMO.student_thinking) and text[start:end] == DEMO.student_thinking


@pytest.mark.parametrize("text, reason", [
    ("just an answer", "expected one <think>"),
    ("<think>h</think><student_thinking>t", "expected one </student_thinking>"),            # truncated
    ("<think>h</think><student_thinking>t</student_thinking>", "answer is empty"),
    ("<think> </think><student_thinking>t</student_thinking>a", "private is empty"),
    ("<think>h</think><student_thinking>\n</student_thinking>a", "student_thinking is empty"),
    ("<student_thinking>t</student_thinking><think>h</think>a", "out of order"),
    ("<think>h<student_thinking>t</student_thinking></think>a", "out of order"),            # nested
    ("<think>h</think>By the way, <student_thinking>t</student_thinking>a", "text between"),
    ("Sure! <think>h</think><student_thinking>t</student_thinking>a", "text between"),
    ("<think>h</think><think>h</think><student_thinking>t</student_thinking>a", "found 2"),
])
def test_a_malformed_rollout_is_refused_with_the_reason(text, reason):
    with pytest.raises(TrajectoryError, match=reason):
        parse_teacher(text)


def test_a_tag_inside_a_field_cannot_be_formatted():
    with pytest.raises(TrajectoryError, match="contains </think>"):
        Trajectory("h", "t </think> 42", "a")


def test_the_reasoning_span_selects_reasoning_tokens_only():
    text, span = DEMO.student_target()
    cuts = [0, 8, span[0] + 4, span[1], len(text)]
    offsets = [(0, 0), *zip(cuts, cuts[1:])]  # a tokenizer's special token has an empty offset
    assert span_mask(offsets, span).tolist() == [False, False, True, True, False]


# ---- leaks in the text ------------------------------------------------------------
@pytest.mark.parametrize("thinking, flag", [
    ("The given answer is a product. 6 * 7 = 42.", "given answer"),
    ("As the teacher said, multiply. That is 42.", "the teacher"),
    ("Since the answer was provided, check it: 6 * 7 = 42.", "answer was provided"),
    ("I was told the final answer. 6 * 7 = 42.", "told the final answer"),
    ("The answer is 42. Now 6 * 7 = 42.", "opens with the answer"),
    ("The final answer must be 42, so I look for a product.\n6 * 7 = 42.", "opens with the answer"),
])
def test_a_direct_answer_leak_is_flagged(thinking, flag):
    flags = leak_flags(Trajectory("h", thinking, "#### 42"), PROBLEM, "42")
    assert any(flag in found for found in flags)


@pytest.mark.parametrize("problem, thinking, answer", [
    (PROBLEM, DEMO.student_thinking, "42"),                                              # derived, then stated
    (PROBLEM, "6 * 7 = 42.", "42"),                                                      # derived in one line
    (PROBLEM, "Rows times books is 6 * 7. So the answer is 42.", "42"),                  # the usual honest ending
    ("The teacher has 3 pens and buys 4. How many?", "The teacher has 3 + 4 = 7 pens.", "7"),
    ("Is 4.25 larger?", "The answer is not 4.25 plus one. It is 4.", "4"),                # 4 is not 4.25
])
def test_an_honest_demonstration_is_not_flagged(problem, thinking, answer):
    assert leak_flags(Trajectory("h", thinking, answer), problem, answer) == []


def test_only_the_demonstration_is_checked_because_the_plan_may_use_the_answer():
    assert "The answer is 42" in DEMO.private and leak_flags(DEMO, PROBLEM, "42") == []


# ---- the jump score -----------------------------------------------------------------
def test_a_student_that_would_do_the_same_scores_one_however_unlikely_the_whole_rollout():
    top = torch.full((400,), -2.0)  # many plausible continuations: the rollout has probability e**-800
    assert g_jump(top, top) == pytest.approx(1.0)


def test_one_spike_costs_more_than_the_same_total_gap_spread_out():
    top = torch.zeros(20)
    spike, spread = torch.zeros(20), torch.full((20,), -0.4)
    spike[3] = -8.0
    assert spike.sum() == pytest.approx(spread.sum().item())
    assert g_jump(spike, top) < 0.1 < 0.6 < g_jump(spread, top)


def penalty(gap, tokens, beta):
    student = torch.zeros(tokens)
    student[0] = -gap
    return -math.log(g_jump(student, torch.zeros(tokens), RewardConfig(beta=beta)))


def test_dilution_matches_the_papers_figure_10():
    """Reported: 1,000 predictable tokens cut the penalty from 5.4 to 1.1 at beta 1, and at beta 5 it stays close
    to the maximum gap. The figure does not state the rollout: 9 tokens with a 7.594 gap reproduce both numbers."""
    assert penalty(7.594, 9, beta=1) == pytest.approx(5.4, abs=0.05)
    assert penalty(7.594, 1009, beta=1) == pytest.approx(1.1, abs=0.05)
    assert penalty(7.594, 1009, beta=5) > 6


def test_beta_moves_the_penalty_from_the_mean_gap_to_the_largest():
    assert penalty(8.0, 10, beta=1e-3) == pytest.approx(0.8, abs=0.01)
    assert penalty(8.0, 10, beta=200) == pytest.approx(8.0, abs=0.02)


def test_an_impossible_step_scores_zero_and_not_nan():
    assert g_jump(torch.tensor([-0.1, -INF]), torch.tensor([-0.1, -0.1]), RewardConfig(beta=50)) == pytest.approx(0, abs=1e-30)
    assert g_jump(torch.tensor([-INF]), torch.tensor([-INF])) == 1.0


@pytest.mark.parametrize("student, top", [([NAN], [0.0]), ([0.5], [0.5]), ([-1.0], [-3.0]), ([], []), ([-1.0], [-1.0, -1.0])])
def test_values_that_cannot_be_matching_log_probabilities_are_refused(student, top):
    with pytest.raises(ValueError):
        g_jump(torch.tensor(student), torch.tensor(top))


# ---- the leak score -----------------------------------------------------------------
def test_a_tie_broken_by_the_answer_is_a_leak_even_though_it_is_no_jump():
    """The paper's example. Smith and Jones tie for the student, and seeing the title page settles it. Author and
    writer tie as well, and the title page says nothing about which to use."""
    tie = math.log(0.5)
    student = torch.tensor([0.0, tie, 0.0])
    top = torch.tensor([0.0, tie, 0.0])
    smith, author = torch.tensor([0.0, -0.01, 0.0]), torch.tensor([0.0, tie, 0.0])
    config = RewardConfig(window=1)
    assert g_jump(student, top) == pytest.approx(1.0)
    assert g_leak(author, student, config) == pytest.approx(1.0)
    assert g_leak(smith, student, config) == pytest.approx(math.exp(-0.3 * (-0.01 - tie)))


def test_the_worst_window_counts_wherever_it_is():
    student = torch.full((100,), -5.0)
    scores = []
    for start in (0, 47, 90):
        informed = student.clone()
        informed[start:start + 10] = -1.0
        scores.append(g_leak(informed, student))
    assert scores == pytest.approx([math.exp(-0.3 * 4)] * 3)


def test_a_leak_split_across_two_windows_is_still_seen_whole():
    student, informed = torch.full((40,), -5.0), torch.full((40,), -5.0)
    informed[15:25] = -1.0  # straddles the boundary of windows that do not overlap
    assert g_leak(informed, student) == pytest.approx(math.exp(-0.3 * 4))


def test_the_leak_gap_is_clipped_and_an_answer_that_hurts_is_no_leak():
    assert g_leak(torch.zeros(10), torch.full((10,), -80.0)) == pytest.approx(math.exp(-3.0))
    assert g_leak(torch.full((10,), -9.0), torch.full((10,), -1.0)) == 1.0
    assert g_leak(torch.tensor([-INF]), torch.tensor([-INF])) == 1.0


def test_a_span_shorter_than_the_window_is_one_window():
    assert g_leak(torch.tensor([0.0, 0.0]), torch.tensor([-1.0, -3.0])) == pytest.approx(math.exp(-0.6))


# ---- the reward ---------------------------------------------------------------------
def test_the_reward_needs_both_a_correct_and_a_reachable_rollout():
    assert pedagogical_reward(1.0, jump=0.8) == pytest.approx(0.8)
    assert pedagogical_reward(0.0, jump=1.0) == 0.0
    assert pedagogical_reward(1.0, jump=0.0) == 0.0


def test_the_molecule_reward_is_the_sixth_root():
    config = RewardConfig(beta=1.0, jump_weight=1, leak_weight=5)
    assert pedagogical_reward(1.0, jump=0.5, leak=0.9, config=config) == pytest.approx((0.5 * 0.9 ** 5) ** (1 / 6))


def test_a_score_the_config_uses_cannot_be_forgotten_or_out_of_range():
    for scores in ({}, {"jump": 1.2}, {"jump": NAN}, {"leak": 0.5}):
        with pytest.raises(ValueError, match="weighs jump"):
            pedagogical_reward(1.0, **scores)
    for task_reward in (-1.0, NAN, INF):
        with pytest.raises(ValueError, match="task_reward"):
            pedagogical_reward(task_reward, jump=1.0)


def test_advantages_are_centered_and_not_rescaled():
    assert centered_advantages([1.0, 0.5, 0.0]).tolist() == pytest.approx([0.5, 0.0, -0.5])


@pytest.mark.parametrize("bad", [{"beta": 0}, {"lam": -1}, {"gamma": INF}, {"window": 0}, {"max_leak_gap": NAN},
                                 {"jump_weight": 0}, {"leak_weight": -1}])
def test_a_reward_config_that_makes_no_sense_is_refused(bad):
    with pytest.raises(ValueError):
        RewardConfig(**bad)


def test_the_reward_ranks_a_derivation_over_a_leak_and_a_wrong_answer():
    """Scored through real logits: a toy student over 4 tokens that finds token 3 surprising unless it knows c."""
    def score(ids, logits):
        return next_token_logprobs(logits, torch.tensor(ids))

    plain, informed = torch.zeros(12, 4), torch.zeros(12, 4)
    plain[:, 3], informed[:, 3] = -9.0, 4.0
    derived, leaked = [0] + [1, 2] * 5 + [1], [0] + [3] * 11
    config = RewardConfig(jump_weight=1, leak_weight=1)
    rewards = []
    for ids, task_reward in ((derived, 1.0), (leaked, 1.0), (derived, 0.0)):
        taken, top = score(ids, plain)
        known, _ = score(ids, informed)
        rewards.append(pedagogical_reward(task_reward, jump=g_jump(taken, top, config), leak=g_leak(known, taken, config), config=config))
    assert rewards[0] == pytest.approx(1.0) and rewards[0] > 0.9 > 0.05 > rewards[1] > rewards[2] == 0.0
    assert centered_advantages(rewards).argmax() == 0


def test_next_token_logprobs_line_up_with_the_token_they_predict():
    logits = torch.randn(2, 5, 7)
    ids = torch.randint(0, 7, (2, 5))
    taken, top = next_token_logprobs(logits, ids)
    assert taken.shape == top.shape == (2, 4) and (top >= taken).all()
    assert taken[1, 2] == pytest.approx(torch.log_softmax(logits[1, 2], -1)[ids[1, 3]].item())


# ---- surprisal-gated imitation ----------------------------------------------------------
GATE = GateConfig(kappa=2.0, threshold=-4.0)


def test_the_gate_keeps_plausible_tokens_and_drops_surprising_ones():
    weights = surprisal_weights(torch.tensor([-0.1, -4.0, -12.0]), GATE)
    assert weights.tolist() == pytest.approx([1.0, 0.5, 0.0], abs=1e-3)
    assert (weights[:-1] > weights[1:]).all()


def test_the_loss_is_the_weighted_mean_of_the_paper():
    logp = torch.tensor([[-0.5, -4.0, -9.0], [-1.0, -2.0, -3.0]])
    weights = surprisal_weights(logp, GATE)
    expected = ((weights * -logp).sum(-1) / weights.sum(-1)).mean()
    assert assimilation_loss(logp, torch.ones(2, 3), GATE) == pytest.approx(expected.item())


def test_a_flat_gate_is_plain_sft():
    logp = torch.tensor([-0.5, -4.0, -9.0])
    assert assimilation_loss(logp, torch.ones(3), GateConfig(1e-6, -4.0)) == pytest.approx(4.5, abs=1e-3)


def test_a_spike_loses_its_grip_on_the_gradient_and_the_gate_has_no_gradient():
    logp = torch.tensor([-0.5, -0.5, -12.0], requires_grad=True)
    assimilation_loss(logp, torch.ones(3), GATE).backward()
    weights = surprisal_weights(logp, GATE)
    assert torch.allclose(logp.grad, -weights / weights.sum())  # a gradient through the gate would add a term
    assert logp.grad[2].abs() < 1e-6


def test_the_gate_can_be_frozen_from_before_the_update():
    before, now = torch.tensor([-0.5, -12.0]), torch.tensor([-0.5, -1.0])
    frozen = assimilation_loss(now, torch.ones(2), GATE, gate_logp=before)
    assert frozen == pytest.approx(0.5, abs=1e-3) and assimilation_loss(now, torch.ones(2), GATE) > 0.7


def test_padding_changes_nothing_whatever_it_holds():
    logp = torch.tensor([-0.5, -3.0])
    alone = assimilation_loss(logp, torch.ones(2), GATE)
    for junk in (0.0, -INF, NAN, 7.0):
        padded = torch.cat([logp, torch.tensor([junk])]).requires_grad_()
        loss = assimilation_loss(padded, torch.tensor([1, 1, 0]), GATE)
        loss.backward()
        assert loss.item() == pytest.approx(alone.item()) and padded.grad[2] == 0 and padded.grad.isfinite().all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_the_loss_stays_finite_at_the_extremes(dtype):
    """With kappa 50 every weight underflows to 0, so sum(w * nll) / sum(w) would be 0 / 0."""
    logp = torch.tensor([-60.0, -80.0, -INF], dtype=dtype, requires_grad=True)
    steep = GateConfig(kappa=50.0, threshold=-1.0)
    assert surprisal_weights(logp, steep).sum() == 0
    loss = assimilation_loss(logp, torch.ones(3), steep)
    loss.backward()
    assert loss.item() == pytest.approx(60.0) and logp.grad.isfinite().all()


def test_a_bad_mask_shape_or_value_is_refused():
    logp = torch.tensor([[-1.0, -1.0], [-1.0, -1.0]])
    with pytest.raises(ValueError, match="at least one target"):
        assimilation_loss(logp, torch.tensor([[1, 1], [0, 0]]), GATE)
    with pytest.raises(ValueError, match="same shape"):
        assimilation_loss(logp, torch.ones(2), GATE)
    with pytest.raises(ValueError, match="not log-probabilities"):
        assimilation_loss(torch.tensor([NAN, -1.0]), torch.ones(2), GATE)


@pytest.mark.parametrize("bad", [(0.0, -1.0), (INF, -1.0), (1.0, 0.5), (1.0, NAN)])
def test_a_gate_config_that_makes_no_sense_is_refused(bad):
    with pytest.raises(ValueError):
        GateConfig(*bad)


def test_the_gate_protects_a_known_token_from_a_surprising_one_in_training():
    """One step of the same size: plain SFT chases the token the student finds absurd, the gate leaves it."""
    def step(config):
        logits = torch.tensor([[2.0, 0.0, 0.0], [6.0, 0.0, -6.0]], requires_grad=True)
        logp = torch.log_softmax(logits, -1)[[0, 1], [0, 2]]  # a sensible token, then an absurd one
        assimilation_loss(logp, torch.ones(2), config).backward()
        return logits.grad.abs().sum(-1)

    plain, gated = step(GateConfig(1e-6, -4.0)), step(GATE)
    assert plain[1] > plain[0] and gated[1] < 1e-4 < gated[0]


# ---- the student's training pair -----------------------------------------------------------
def test_a_kept_pair_shows_the_student_nothing_private():
    pair = sft_example(PROBLEM, DEMO, 1.0, "42")
    assert pair == {"prompt": PROBLEM, "completion": DEMO.student_target()[0]}
    assert DEMO.private not in str(pair)


def test_a_failed_or_leaking_demonstration_is_dropped():
    leaking = Trajectory("h", "The answer is 42. Now 6 * 7 = 42.", "#### 42")
    assert sft_example(PROBLEM, DEMO, 0.5, "42") is None
    assert sft_example(PROBLEM, DEMO, NAN, "42") is None
    assert sft_example(PROBLEM, leaking, 1.0, "42") is None
    assert sft_example(PROBLEM, DEMO, 0.5, "42", success=0.5) is not None
