"""Tests for scripts/team_rl.py: CoMO credit and Hydra reward shaping."""
import sys
from pathlib import Path

import pytest
import torch

# No .resolve(): mutation runners symlink the tree, and resolving would
# import the unmutated original.
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import team_rl as tr
from delight import group_advantages


# ---------------- CoMO ----------------

def test_vanilla_swarm_is_per_agent_grpo():
    r = torch.tensor([[1.0, 0.0, 1.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    ans, msg = tr.como_advantages(r, omega=0.0)
    expect = group_advantages(r.T)[0].T
    assert torch.allclose(ans, expect) and torch.allclose(msg, expect)


def test_message_is_credited_for_teammates_success():
    # Agent 0 fails in both rollouts; in rollout 0 its teammate succeeds.
    r = torch.tensor([[0.0, 1.0], [0.0, 0.0]])
    ans, msg = tr.como_advantages(r)
    assert ans[0, 0] == 0.0                 # its own answer earned nothing
    assert msg[0, 0] > 0 > msg[1, 0]        # its message is credited
    # agent 1's teammate never succeeds, so agent 1's message gets no CMR
    assert torch.allclose(msg[:, 1], ans[:, 1])


def test_cmr_is_hand_computed_leave_one_out():
    r = torch.tensor([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    ans, msg = tr.como_advantages(r, omega=2.0, eps=0.0)
    others = torch.tensor([[0.5, 0.5, 1.0], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
    cmr = others - (others.sum(0) - others) / 2
    std = others.std(0, unbiased=False)
    expect_cmr = torch.where(std > 0, cmr / torch.where(std > 0, std, 1.0), 0.0)
    assert torch.allclose(msg - ans, 2.0 * expect_cmr)


def test_cmr_sums_to_zero_over_rollouts():
    torch.manual_seed(0)
    r = (torch.rand(5, 4) > 0.5).float()
    ans, msg = tr.como_advantages(r, omega=1.0)
    assert torch.allclose((msg - ans).sum(0), torch.zeros(4), atol=1e-5)


def test_board_gain_residual_rewards_using_the_board():
    r = torch.tensor([[1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    # without the board agent 0 fails in rollout 0 and succeeds in rollout 1;
    # 3 rollouts x 2 agents keeps the rollout and agent axes distinguishable
    free = torch.tensor([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0]])
    ans0, _ = tr.como_advantages(r, omega=0.0)
    ans1, _ = tr.como_advantages(r, omega=0.0, delta=1.0, board_free=free)
    gain = (r - r.mean(0)) - (free - free.mean(0))
    assert torch.allclose(ans1, ans0 + gain)
    assert ans1[0, 0] > ans0[0, 0]


def test_constant_rewards_give_zero_advantages():
    ans, msg = tr.como_advantages(torch.ones(3, 4))
    assert not ans.any() and not msg.any()


@pytest.mark.parametrize("kwargs, msg", [
    ({"rewards": torch.ones(1, 4)}, "N >= 2"),
    ({"rewards": torch.ones(4, 1)}, "N >= 2"),
    ({"rewards": torch.ones(4)}, "N >= 2"),
    ({"rewards": torch.ones(2, 2), "delta": 1.0}, "board_free"),
    ({"rewards": torch.ones(2, 2), "delta": 1.0, "board_free": torch.ones(2, 3)},
     "same shape"),
])
def test_como_rejects_bad_input(kwargs, msg):
    with pytest.raises(ValueError, match=msg):
        tr.como_advantages(**kwargs)


# ---------------- Hydra shaping ----------------

def test_mean_penalty_equals_weight_whatever_the_cost_scale():
    r = torch.tensor([1.0, 0.5, 1.0, 0.0])
    for scale in (0.01, 10.0):
        cost = torch.tensor([1.0, 2.0, 3.0, 4.0]) * scale
        shaped = tr.shaped_rewards(r, [(0.06, cost)])
        assert torch.isclose((r - shaped).mean(), torch.tensor(0.06))


def test_all_zero_group_is_not_penalized():
    r = torch.zeros(3)
    assert torch.equal(tr.shaped_rewards(r, [(0.1, [1.0, 2.0, 3.0])]), r)


def test_zero_mean_term_and_max_effort_add_nothing():
    r = torch.tensor([1.0, 0.0])
    assert torch.equal(tr.shaped_rewards(r, [(0.5, [0.0, 0.0])]), r)
    assert torch.equal(tr.shaped_rewards(
        r, [(tr.SINGLE_AGENT_COST["max"], [1.0, 9.0])]), r)


def test_cheaper_rollout_can_beat_slightly_better_one():
    r = torch.tensor([1.0, 0.98])
    shaped = tr.shaped_rewards(r, [(tr.SINGLE_AGENT_COST["low"], [3.0, 1.0])])
    assert shaped[1] > shaped[0]


def test_team_penalty_sums_cost_and_latency_terms():
    r = torch.tensor([1.0, 1.0])
    shaped = tr.shaped_rewards(r, [(0.01, [1.0, 3.0]), (0.02, [60.0, 20.0])])
    expect = r - 0.01 * torch.tensor([0.5, 1.5]) - 0.02 * torch.tensor([1.5, 0.5])
    assert torch.allclose(shaped, expect)


def test_tied_groups_are_dropped_but_cost_still_splits_all_ones():
    ones = torch.ones(4)
    same = tr.shaped_rewards(ones, [(0.06, [2.0, 2.0, 2.0, 2.0])])
    split = tr.shaped_rewards(ones, [(0.06, [1.0, 2.0, 3.0, 4.0])])
    assert bool(group_advantages(same)[1]) and not bool(group_advantages(split)[1])


def test_modeled_call_matches_hydra_rates():
    assert tr.modeled_call_seconds(0, 0) == pytest.approx(2.44)
    # ~8,000 tok/s prefill and ~60 tok/s decode on top of the fixed overhead
    assert tr.modeled_call_seconds(8000, 0) - 2.44 == pytest.approx(0.976)
    assert tr.modeled_call_seconds(0, 60) - 2.44 == pytest.approx(0.99)


# ---------------- turn-level credit redistribution ----------------

@pytest.mark.parametrize("adv", [1.5, -0.8])
def test_redistribution_keeps_total_and_signs(adv):
    marks = torch.tensor([0, 0, 1, 2, 0, 1, 0])
    out = tr.redistribute_marked(adv, marks)
    assert out.sum().item() == pytest.approx(adv * len(marks), abs=1e-5)
    assert bool((out * adv >= 0).all())
    marked = marks > 0
    assert bool((out[marked] < adv).all()) and bool((out[~marked] > adv).all())


def test_more_checks_take_more_credit():
    out = tr.redistribute_marked(1.0, torch.tensor([0, 0, 0, 1, 2]))
    assert out[4] < out[3] < 1.0


def test_strength_sets_how_much_a_marked_token_gives():
    # one mark, plenty of unmarked tokens: give = 1 - (1 - s)^1 = s
    out = tr.redistribute_marked(2.0, torch.tensor([0, 0, 0, 1]), strength=0.25)
    assert out[3].item() == pytest.approx(2.0 * (1 - 0.25))
    assert out[0].item() == pytest.approx(2.0 + 2.0 * 0.25 / 3)


def test_many_marked_tokens_share_a_capped_budget():
    # 1 unmarked vs 3 marked: each give is scaled by U/M = 1/3
    out = tr.redistribute_marked(1.0, torch.tensor([0, 1, 1, 1]))
    assert out[1].item() == pytest.approx(1 - 0.5 / 3)
    assert out[0].item() == pytest.approx(1 + 0.5)


@pytest.mark.parametrize("marks", [[0, 0, 0], [1, 2, 1]])
def test_nothing_moves_without_both_kinds_of_token(marks):
    assert torch.equal(tr.redistribute_marked(0.7, torch.tensor(marks)),
                       torch.full((3,), 0.7))


# ---------------- groundedness + CISPO ----------------

def test_groundedness_reward_scores_cells_and_ignores_unverified():
    assert tr.groundedness_reward(0, 0, 4, 5) == 0.5
    assert tr.groundedness_reward(20, 0, 4, 5) == 1.0
    assert tr.groundedness_reward(0, 20, 4, 5) == 0.0
    assert tr.groundedness_reward(10, 2, 4, 5) == pytest.approx(0.5 + 8 / 40)
    assert tr.groundedness_reward(1, 0, 1, 1) == 1.0


@pytest.mark.parametrize("args", [(-1, 0, 2, 2), (0, -1, 2, 2), (3, 2, 2, 2),
                                  (0, 0, 0, 5)])
def test_groundedness_rejects_impossible_counts(args):
    with pytest.raises(ValueError):
        tr.groundedness_reward(*args)


def test_cispo_weights_ratio_and_caps_it():
    lp = torch.log(torch.tensor([0.2, 0.9, 0.5])).requires_grad_()
    sample = torch.log(torch.tensor([0.4, 0.1, 0.5]))   # ratios 0.5, 9, 1
    adv = torch.tensor([1.0, 1.0, -1.0])
    loss = tr.cispo_pg_loss(lp, sample, adv, clip=6.0)
    loss.backward()
    assert lp.grad is not None
    # d(-mean(A w lp))/d lp = -A w / n, with w capped at 6 and not differentiated
    assert torch.allclose(lp.grad, -torch.tensor([0.5, 6.0, -1.0]) / 3)


def test_cispo_mask_averages_over_kept_tokens():
    lp = torch.log(torch.tensor([0.5, 0.5, 0.5]))
    adv = torch.tensor([1.0, 1.0, 1.0])
    keep = torch.tensor([1.0, 1.0, 0.0])
    full = tr.cispo_pg_loss(lp, lp, adv)
    kept = tr.cispo_pg_loss(lp, lp, adv, keep_mask=keep)
    assert kept.item() == pytest.approx(full.item())  # same mean over 2 as over 3
    assert tr.cispo_pg_loss(lp, lp, adv, keep_mask=torch.zeros(3)).item() == 0.0
