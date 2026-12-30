"""Tests for scripts/icvl.py (In-Context Value Learning, arXiv:2611.35388)."""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import delight
import icvl

ROLLOUTS = ["alpha-kernel", "bravo-kernel", "charlie-kernel", "delta-kernel"]
REWARDS = [0.125, 0.25, 0.5, 0.75]


# ---------------- critic context ----------------

def test_context_leaves_out_the_target_rollout_and_its_reward():
    text = icvl.critic_prompt("write the kernel", ROLLOUTS, REWARDS, target=2)
    assert "write the kernel" in text
    assert "charlie-kernel" not in text and "0.5" not in text
    for i in (0, 1, 3):
        assert ROLLOUTS[i] in text and f"{REWARDS[i]:g}" in text


def test_each_sibling_is_paired_with_its_own_reward():
    text = icvl.critic_prompt("p", ROLLOUTS, REWARDS, target=0)
    for i in (1, 2, 3):
        head = text[:text.index(ROLLOUTS[i])]
        assert head.rstrip().endswith(f"reward: {REWARDS[i]:g}")


def test_a_group_of_two_puts_the_one_sibling_in_context():
    text = icvl.critic_prompt("p", ROLLOUTS[:2], REWARDS[:2], target=1)
    assert "[attempt 1] reward: 0.125\nalpha-kernel\n" in text
    assert "bravo-kernel" not in text and "[attempt 0]" not in text
    assert text.endswith("Attempt to score:\n")


def test_k_limits_the_number_of_siblings():
    text = icvl.critic_prompt("p", ROLLOUTS, REWARDS, target=3, k=2)
    assert [r in text for r in ROLLOUTS] == [True, True, False, False]
    assert icvl.critic_prompt("p", ROLLOUTS, REWARDS, target=3, k=99) == \
        icvl.critic_prompt("p", ROLLOUTS, REWARDS, target=3)


@pytest.mark.parametrize("rollouts,rewards,target", [
    (ROLLOUTS, REWARDS[:3], 0),      # a rollout with no reward
    (ROLLOUTS, REWARDS, 4),          # no such rollout
    (ROLLOUTS, REWARDS, -1),         # would silently pick the last one
    (ROLLOUTS[:1], REWARDS[:1], 0),  # no sibling: nothing in context
])
def test_bad_group_refuses(rollouts, rewards, target):
    with pytest.raises(ValueError):
        icvl.critic_prompt("p", rollouts, rewards, target)


# ---------------- critic loss and value read-out ----------------

EDGES = [0.0, 0.25, 0.5, 1.0]        # three bins


def test_bins_are_closed_below_and_the_last_bin_is_closed_above():
    got = icvl.return_bins(torch.tensor([0.0, 0.24, 0.25, 0.5, 0.99, 1.0]),
                           EDGES)
    assert got.tolist() == [0, 0, 1, 2, 2, 2]


@pytest.mark.parametrize("bad", [-0.01, 1.01])
def test_return_outside_the_bin_range_refuses(bad):
    with pytest.raises(ValueError):
        icvl.return_bins(torch.tensor([bad]), EDGES)


@pytest.mark.parametrize("edges", [
    [0.0, 0.5, 0.5, 1.0],                   # not increasing
    [0.0, 1.0],                             # one bin: a constant value
    [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]],   # not a flat list
])
def test_bad_bin_edges_refuse(edges):
    with pytest.raises(ValueError):
        icvl.return_bins(torch.tensor([0.5]), edges)


def test_two_bins_are_enough():
    assert icvl.return_bins(torch.tensor([0.2, 0.5]),
                            [0.0, 0.5, 1.0]).tolist() == [0, 1]


def _critic_batch(seed=0, b=3, t=5, bins=3):
    torch.manual_seed(seed)
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0], [1, 1, 0, 0, 0]],
                        dtype=torch.bool)
    return torch.randn(b, t, bins), torch.tensor([0.1, 0.3, 0.9]), mask


def test_value_loss_is_cross_entropy_on_the_rollout_return_at_every_token():
    logits, returns, mask = _critic_batch()
    bins = [0, 1, 2]                 # 0.1, 0.3, 0.9 under EDGES
    want = torch.stack([
        F.cross_entropy(logits[i, :n], torch.full((n,), bins[i]),
                        reduction="sum")
        for i, n in enumerate([5, 3, 2])]).sum() / 10
    got = icvl.value_loss(logits, returns, EDGES, mask)
    assert torch.allclose(got, want, atol=1e-6)


def test_value_loss_ignores_padding_and_trains_the_critic():
    logits, returns, mask = _critic_batch(1)
    logits.requires_grad_()
    icvl.value_loss(logits, returns, EDGES, mask).backward()
    assert logits.grad[mask].abs().sum() > 0
    assert logits.grad[~mask].abs().sum() == 0


def test_value_loss_refuses_a_logit_width_that_does_not_match_the_bins():
    logits, returns, mask = _critic_batch(2, bins=4)
    with pytest.raises(ValueError):
        icvl.value_loss(logits, returns, EDGES, mask)


def test_expected_value_is_the_probability_weighted_bin_midpoint():
    sure = torch.tensor([[[-50.0, 50.0, -50.0]]])
    assert icvl.expected_value(sure, EDGES).item() == pytest.approx(0.375)
    flat = torch.zeros(1, 1, 3)
    assert icvl.expected_value(flat, EDGES).item() == pytest.approx(
        (0.125 + 0.375 + 0.75) / 3)


def test_binary_value_loss_is_masked_bce_and_sigmoid_is_the_value():
    torch.manual_seed(3)
    logit = torch.randn(2, 4)
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool)
    reward = torch.tensor([1.0, 0.0])
    want = (-F.logsigmoid(logit[0]).sum()
            - F.logsigmoid(-logit[1, :2]).sum()) / 6
    assert torch.allclose(icvl.binary_value_loss(logit, reward, mask), want,
                          atol=1e-6)


def test_all_padding_gives_zero_loss_not_nan():
    logits, returns, mask = _critic_batch(4)
    none = torch.zeros_like(mask)
    assert icvl.value_loss(logits, returns, EDGES, none).item() == 0.0
    assert icvl.binary_value_loss(logits[..., 0], returns, none).item() == 0.0


# ---------------- token-level advantages ----------------

def _values(seed=0):
    torch.manual_seed(seed)
    mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]],
                        dtype=torch.bool)
    return torch.rand(2, 6), torch.tensor([1.0, 0.0]), mask


def test_lambda_zero_is_the_one_step_value_difference():
    v, r, mask = _values()
    adv = icvl.token_advantages(v, r, mask)
    assert torch.allclose(adv[0, :5], v[0, 1:] - v[0, :5])
    assert adv[0, 5].item() == pytest.approx(1.0 - v[0, 5].item())
    # the short rollout ends at its own last token, not at the pad
    assert torch.allclose(adv[1, :3], v[1, 1:4] - v[1, :3])
    assert adv[1, 3].item() == pytest.approx(0.0 - v[1, 3].item())
    assert adv[1, 4:].abs().sum() == 0


def test_lambda_zero_advantages_sum_to_reward_minus_initial_value():
    v, r, mask = _values(1)
    adv = icvl.token_advantages(v, r, mask)
    assert torch.allclose(adv.sum(1), r - v[:, 0], atol=1e-6)


def test_lambda_one_is_reward_minus_value_on_every_token():
    v, r, mask = _values(2)
    adv = icvl.token_advantages(v, r, mask, lam=1.0)
    assert torch.allclose(adv, (r.unsqueeze(1) - v) * mask, atol=1e-6)


def test_intermediate_lambda_matches_the_gae_sum():
    v, r, mask = _values(3)
    lam = 0.7
    got = icvl.token_advantages(v, r, mask, lam=lam)
    for row, n in enumerate([6, 4]):
        nxt = torch.cat([v[row, 1:n], r[row:row + 1]])
        delta = nxt - v[row, :n]
        for t in range(n):
            want = sum(lam ** (j - t) * delta[j] for j in range(t, n))
            assert got[row, t].item() == pytest.approx(want.item(), abs=1e-5)


def test_advantages_carry_no_grad():
    v, r, mask = _values(4)
    assert not icvl.token_advantages(v.requires_grad_(), r, mask
                                     ).requires_grad


@pytest.mark.parametrize("mask", [
    [[0, 1, 1, 1]],     # left padded
    [[1, 0, 1, 1]],     # hole
    [[0, 0, 0, 0]],     # empty rollout
])
def test_mask_that_is_not_a_right_padded_prefix_refuses(mask):
    with pytest.raises(ValueError):
        icvl.token_advantages(torch.rand(1, 4), torch.tensor([1.0]),
                              torch.tensor(mask, dtype=torch.bool))


def test_a_one_token_rollout_is_scored_on_its_reward():
    v = torch.tensor([[0.3, 0.9, 0.9]])
    mask = torch.tensor([[True, False, False]])
    adv = icvl.token_advantages(v, torch.tensor([1.0]), mask)
    assert torch.allclose(adv, torch.tensor([[0.7, 0.0, 0.0]]))


def test_one_late_bug_is_charged_to_its_token_not_the_whole_rollout():
    # The critic rates the rollout at 0.8 until token 6 commits the bug,
    # then at 0.1. The rollout fails (reward 0).
    n, bug = 10, 6
    v = torch.full((1, n), 0.8)
    v[0, bug + 1:] = 0.1
    mask = torch.ones(1, n, dtype=torch.bool)
    adv = icvl.token_advantages(v, torch.tensor([0.0]), mask)
    assert adv[0, bug].item() == pytest.approx(-0.7)
    assert adv[0, :bug].abs().sum() == 0
    assert adv[0, bug + 1:n - 1].abs().sum() == 0
    assert adv[0, n - 1].item() == pytest.approx(-0.1)

    # Through the toolkit's policy-gradient loss, only those two tokens move.
    logp = torch.zeros(1, n, requires_grad=True)
    delight.pg_loss(logp, adv, keep_mask=mask).backward()
    assert logp.grad[0].nonzero().flatten().tolist() == [bug, n - 1]
    assert logp.grad[0, bug] > 0      # descent lowers that token's log-prob

    # GRPO gives every token of the failed rollout the same advantage.
    grpo, _ = delight.group_advantages(torch.tensor([[0.0, 1.0]]))
    assert grpo[0, 0] < 0


# ---------------- negative controls ----------------

def test_a_critic_that_memorized_the_return_gives_zero_advantage():
    # The paper's Table-2 failure mode, made functional: if the critic can
    # see the target's own reward (the leak critic_prompt refuses) it reads
    # V(s_t) = return at every token -- every delta is then zero and no
    # token gets credit. A memorizing critic teaches nothing.
    mask = torch.tensor([[1, 1, 1, 1]], dtype=torch.bool)
    for r in (0.0, 0.4, 1.0):
        adv = icvl.token_advantages(torch.full((1, 4), r),
                                    torch.tensor([r]), mask)
        assert adv.abs().sum().item() == 0.0


def test_a_flat_critic_concentrates_the_whole_residual_on_the_last_token():
    # An uninformative critic (V constant) cannot fabricate token-level
    # credit: every interior delta is zero and the last token is charged
    # reward - V -- exactly the GRPO-style outcome, no more.
    v = torch.full((2, 5), 0.3)
    r = torch.tensor([1.0, 0.0])
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]],
                        dtype=torch.bool)
    adv = icvl.token_advantages(v, r, mask)
    assert torch.allclose(adv[0], torch.tensor([0., 0., 0., 0., 0.7]))
    assert torch.allclose(adv[1], torch.tensor([0., 0., -0.3, 0., 0.]))


def test_zero_advantages_drive_no_policy_update():
    # Composed control: zero advantages through the pg loss must give zero
    # gradient -- neither ICVL nor the loss should invent a signal.
    adv = torch.zeros(1, 4)
    mask = torch.ones(1, 4, dtype=torch.bool)
    logp = torch.zeros(1, 4, requires_grad=True)
    delight.pg_loss(logp, adv, keep_mask=mask).backward()
    assert logp.grad.abs().sum() == 0
