"""Parity for the flat worker-to-trainer RLVR batch contract."""
import math

import pytest
import torch

from scripts import bench_rlvr_rollout_pack as bench
from scripts import npo_rlvr as npo
from scripts import rlvr_rollout_pack as pack
from scripts.prime_rl_icepop import TokenSupport, icepop_loss


def _support(widths, *, dtype=torch.float32):
    lengths = torch.tensor(widths, dtype=torch.long)
    offsets = torch.cat((torch.zeros(1, dtype=torch.long), lengths.cumsum(0)))
    n = int(offsets[-1])
    return TokenSupport(torch.arange(n, dtype=torch.int32), offsets, lengths > 0,
                        -math.log(512) - torch.arange(n, dtype=dtype).sin())


@pytest.mark.parametrize("widths,k", [
    ([0, 2, 128, 129, 0, 140, 129, 1], 128),
    ([1, 0, 3, 0, 2], 128),
    ([0, 0], 128),
    ([7, 2, 8, 16, 9, 2], 3),
])
def test_support_matches_scalar_across_ragged_prefix_and_overflow(widths, k, monkeypatch):
    monkeypatch.setattr(pack, "_OVERFLOW_TILE_ENTRIES", 40)  # exercise multiple overflow tiles
    support = _support(widths, dtype=torch.float64)
    actual = pack.support_to_top_k_tensors(support, max_k=k)
    for lhs, rhs in zip(actual, bench.scalar_support(support, max_k=k)):
        torch.testing.assert_close(lhs, rhs, rtol=0, atol=0)
    ids, scores, valid = actual
    assert ids.dtype == torch.long and scores.dtype == torch.float64 and valid.dtype == torch.bool
    assert (ids[~valid] == 0).all() and torch.isneginf(scores[~valid]).all()


def test_mixed_top_k_copacks_strided_ids_and_scores():
    base = _support([0, 3, 129, 128, 130, 1, 256], dtype=torch.float64)
    ids = torch.stack((base.ids, torch.zeros_like(base.ids)), dim=1)[:, 0]
    scores = torch.stack((base.logprobs, torch.zeros_like(base.logprobs)), dim=1)[:, 0]
    support = TokenSupport(ids, base.offsets, base.replayed, scores)
    for actual, expected in zip(pack.support_to_top_k_tensors(support), bench.scalar_support(support)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(ids, base.ids)
    torch.testing.assert_close(scores, base.logprobs)


def test_uniform_support_uses_views():
    source = _support([128, 128, 128])
    ids64 = source.ids.long()
    support = TokenSupport(ids64, source.offsets, source.replayed, source.logprobs)
    ids, logp, valid = pack.support_to_top_k_tensors(support)
    assert ids.data_ptr() == ids64.data_ptr()
    assert logp.data_ptr() == source.logprobs.data_ptr()
    assert ids.shape == (3, 128) and valid.all()
    torch.testing.assert_close(ids.flatten(), ids64)


def test_group_advantages_interleaved_and_near_flat():
    group_ids = torch.tensor([71, -2, 71, 91, -2, 71, 91, 101, -2, 13, 13])
    rewards = torch.tensor([1., .25, .3, 1., .25, 0., 1., .4, .75, .5, .5000001])
    advantages = pack.rollout_advantages(rewards, group_ids)
    for cohort in group_ids.unique():
        member = group_ids == cohort
        expected, _ = bench.group_advantages(rewards[member])
        torch.testing.assert_close(advantages[member], expected)
    assert torch.count_nonzero(advantages[group_ids == 13]) == 0
    assert torch.count_nonzero(advantages[group_ids == 91]) == 0
    assert advantages[group_ids == 101].item() == 0


def test_pack_group_order_masks_and_grpo_consumer():
    support = _support([1, 0, 2, 3, 2, 1, 3])
    inputs = dict(labels=torch.tensor([800, 1, 2, 3, 4, 5, 6]), inference_logprobs=torch.full((7,), -4.),
                  rollout_lengths=torch.tensor([2, 0, 3, 2]), rewards=torch.tensor([1., 0., 0., .75]),
                  group_ids=torch.tensor([15, 10, 15, 10]),
                  loss_mask=torch.tensor([True, False, True, True, True, True, True]))
    expected = bench.scalar_batch(support, **inputs)
    actual = pack.pack_rlvr_batch(support, **inputs)
    bench.assert_equal(actual, expected)
    # The sampled token can be outside the NPO head; never silently change it.
    assert actual.labels[0] == 800 and not torch.any(actual.top_token_ids[0] == 800)
    assert actual.advantages[1] == 0
    trainer_logprobs = torch.full((7,), -4., requires_grad=True)
    loss, _ = icepop_loss(trainer_logprobs, **actual.grpo_inputs())
    ref, _ = icepop_loss(trainer_logprobs, **expected.grpo_inputs())
    torch.testing.assert_close(loss, ref)
    grad, = torch.autograd.grad(loss, trainer_logprobs)
    assert grad[1] == 0 and torch.count_nonzero(grad) > 0


def test_packed_head_feeds_npo_loss_and_policy_gradient():
    support = _support([3, 0, 4, 2, 1])
    inputs = dict(labels=torch.tensor([29, 0, 18, 20, 21]), inference_logprobs=torch.full((5,), -4.),
                  rollout_lengths=torch.tensor([2, 3]), rewards=torch.tensor([1., 0.]),
                  group_ids=torch.tensor([15, 15]), loss_mask=torch.tensor([True, False, True, True, True]))
    batch = pack.pack_rlvr_batch(support, **inputs)
    scalar = bench.scalar_batch(support, **inputs)
    for actual, expected in zip(npo.support_to_top_k_tensors(support), bench.scalar_support(support)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    policy = (torch.arange(160, dtype=torch.float64).view(5, 32) / 10).cos().requires_grad_()
    anchor = policy.detach().sin()
    actual_loss, metrics = npo.npo_loss_from_logits(policy, anchor, **batch.npo_inputs())
    scalar_loss, _ = npo.npo_loss_from_logits(policy, anchor, **scalar.npo_inputs())
    actual_grad, = torch.autograd.grad(actual_loss, policy)
    scalar_grad, = torch.autograd.grad(scalar_loss, policy)
    torch.testing.assert_close(actual_loss, scalar_loss)
    torch.testing.assert_close(actual_grad, scalar_grad)
    assert metrics["valid_tokens"] == 4
    assert torch.count_nonzero(actual_grad[1]) == 0


def test_ready_samples_and_unrenormalized_head():
    sampler_logp = torch.tensor([.10, .20, .15, .40]).log()
    support = TokenSupport(torch.tensor([4, 8, 3, 7]), torch.tensor([0, 3, 4]),
                           torch.tensor([False, False]), sampler_logp)
    batch = pack.pack_rlvr_batch(support, labels=torch.tensor([4, 7]), inference_logprobs=sampler_logp[[0, 3]],
                                rollout_lengths=torch.tensor([2]), sample_advantages=torch.tensor([-.75]), max_k=2)
    kwargs = batch.npo_inputs()
    assert set(kwargs) == {"labels", "advantages", "loss_mask", "top_token_ids", "top_sampler_logp", "top_valid_mask"}
    assert kwargs["top_token_ids"].tolist() == [[8, 3], [7, 0]]
    torch.testing.assert_close(1 - kwargs["top_sampler_logp"].exp().sum(-1), torch.tensor([.65, .60]))
    torch.testing.assert_close(kwargs["advantages"], torch.tensor([-.75, -.75]))
    torch.testing.assert_close(batch.inference_logprobs, sampler_logp[[0, 3]])
