import pytest
import torch
from torch import nn
from torch.nn import functional as F

from scripts.npo_rlvr import negative_preference_loss


@pytest.mark.parametrize("masked", [False, True])
def test_reward_gating_sequence_reduction_and_gradient(masked):
    policy = torch.tensor([-5., -2., -5., -4., -7., -4., -3., -1., -1.],
                          dtype=torch.float64, requires_grad=True)
    reference = torch.full_like(policy, -3., requires_grad=True)
    lengths = torch.tensor([2, 3, 0, 3, 1])
    # Failed, successful, empty, partial (at threshold), failed but masked.
    rewards = torch.tensor([0., 1., 0., 0.25, 0.])
    mask = torch.tensor([True, False, True, True, True, True, True, True, False]) if masked else None
    beta = 0.4
    actual = negative_preference_loss(policy, reference, rollout_lengths=lengths, rewards=rewards,
                                      loss_mask=mask, beta=beta, max_negative_reward=0.25)
    groups = [[0], [5, 6, 7]] if masked else [[0, 1], [5, 6, 7], [8]]
    sampled_ref = reference.detach()
    expected = torch.stack([
        -F.logsigmoid(beta * (sampled_ref[group].sum() - policy[group].sum())) * (2 / beta)
        for group in groups
    ]).mean()
    torch.testing.assert_close(actual, expected)
    grad, ref_grad = torch.autograd.grad(actual, (policy, reference), allow_unused=True)
    torch.testing.assert_close(grad, torch.autograd.grad(expected, policy)[0])
    assert ref_grad is None
    assert (grad[2:5] == 0).all()
    assert (grad[groups[0]] > 0).all()


@pytest.mark.parametrize("rewards,mask", [([1., 1.], None), ([0., 0.], [False, False, False])])
def test_no_eligible_rollouts_do_not_train(rewards, mask):
    policy = torch.full((3,), -2., dtype=torch.bfloat16, requires_grad=True)
    loss = negative_preference_loss(
        policy, torch.full_like(policy, -3.), rollout_lengths=torch.tensor([2, 1]),
        rewards=torch.tensor(rewards), loss_mask=None if mask is None else torch.tensor(mask),
    )
    assert loss.dtype == torch.float32
    assert loss.item() == 0
    torch.testing.assert_close(torch.autograd.grad(loss, policy)[0], torch.zeros_like(policy))


def test_empty_completions_and_masked_nonfinite_padding():
    policy = torch.tensor([-torch.inf, -2.], requires_grad=True)
    reference = torch.tensor([-torch.inf, -2.])
    loss = negative_preference_loss(
        policy, reference, rollout_lengths=torch.tensor([0, 2]), rewards=torch.zeros(2),
        loss_mask=torch.tensor([False, True]),
    )
    torch.testing.assert_close(loss, 20 * torch.tensor(2.).log())
    torch.testing.assert_close(torch.autograd.grad(loss, policy)[0], torch.tensor([0., 1.]))


def test_lora_update_reduces_rejected_completion_probability():
    base = nn.Linear(3, 4, bias=False, dtype=torch.float64).requires_grad_(False)
    a = nn.Parameter(torch.tensor([[0.5, -1., 0.]], dtype=torch.float64))
    b = nn.Parameter(torch.zeros((4, 1), dtype=torch.float64))
    x = torch.eye(3, dtype=torch.float64)
    labels = torch.tensor([0, 1, 2])
    rows = torch.arange(3)
    opt = torch.optim.SGD((a, b), lr=0.1)

    base_logits = base(x)
    reference = base_logits.log_softmax(-1)[rows, labels]

    def policy_logprobs():
        return (base_logits + x @ a.T @ b.T).log_softmax(-1)[rows, labels]

    loss = negative_preference_loss(policy_logprobs(), reference, rollout_lengths=torch.tensor([2, 1]),
                                    rewards=torch.tensor([0., 1.]))
    loss.backward()
    opt.step()

    updated = policy_logprobs().detach()
    assert updated[:2].sum() < reference[:2].sum()
    torch.testing.assert_close(updated[2], reference[2])
    assert base.weight.grad is None
