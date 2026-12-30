"""Numeric edge cases of the Gen-8 GRPO losses and the advantage helpers they share."""
import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import delight  # noqa: E402
import gated_erl as erl  # noqa: E402
import reverse_kl_grpo as rkl  # noqa: E402
import sid1_rlvr_guards as sid1  # noqa: E402

INF, NAN = math.inf, math.nan
NORMALIZERS = [delight.group_advantages, sid1.dr_grpo_advantages]


def masked(logits, labels, mask, scale=1.0, **kwargs):
    """Loss and gradient. ``scale`` is a loss scale, which float16 needs to represent small gradients."""
    logits = logits.clone().requires_grad_()
    loss = erl.masked_grpo_loss(logits, labels, mask, **kwargs)
    (loss.float() * scale if scale != 1 else loss).backward()
    return loss.detach(), logits.grad.double() / scale


# --- masked_grpo_loss ------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("tokens,confidence", [
    (70_000, 0.0),   # the token count and the loss sum both pass float16's 65,504
    (70_000, 12.0),  # only the count does: a confident policy, so the sum stays small
    (30_000, 0.0),   # only the sum does
    (512, 7.0),      # nothing overflows: rounding alone
])
def test_half_precision_logits_train_like_float32(dtype, tokens, confidence):
    rng = torch.Generator().manual_seed(0)
    logits = torch.randn(1, tokens, 32, generator=rng)
    labels = torch.randint(0, 32, (1, tokens), generator=rng)
    logits.scatter_add_(2, labels.unsqueeze(-1), torch.full((1, tokens, 1), confidence))
    logits = logits.to(dtype)
    mask = torch.ones(1, tokens, dtype=torch.long)
    adv = torch.tensor([1.7])
    want, want_grad = masked(logits.float(), labels, mask, advantages=adv)
    loss, grad = masked(logits, labels, mask, scale=2.0**12, advantages=adv)
    torch.testing.assert_close(loss.float(), want)
    assert want_grad.abs().sum() > 0
    assert (grad - want_grad).abs().sum() < 1e-2 * want_grad.abs().sum()
    assert loss.dtype == torch.float32


def test_each_sequence_keeps_its_own_advantage_when_masks_differ():
    rng = torch.Generator().manual_seed(2)
    logits = torch.randn(3, 6, 5, generator=rng)
    labels = torch.randint(0, 5, (3, 6), generator=rng)
    labels[2, 4] = -100
    mask = torch.tensor([[0, 1, 1, 0, 1, 0], [0, 0, 0, 0, 0, 1], [1, 0, 1, 1, 1, 1]])
    adv = [2.0, -3.0, 0.5]
    logp = logits.log_softmax(-1)
    terms = [-adv[b] * logp[b, t, labels[b, t]] for b in range(3) for t in range(6)
             if mask[b, t] and labels[b, t] != -100]
    loss, grad = masked(logits, labels, mask, advantages=torch.tensor(adv))
    torch.testing.assert_close(loss, sum(terms) / 8)
    trained = (mask == 1) & (labels != -100)
    assert grad[~trained].count_nonzero() == 0 and (grad[trained].abs().sum(-1) > 0).all()


def test_float64_logits_keep_their_precision():
    logits = torch.randn(1, 4, 5, dtype=torch.float64)
    loss, _ = masked(logits, torch.zeros(1, 4, dtype=torch.long), torch.ones(1, 4, dtype=torch.long))
    assert loss.dtype == torch.float64


@pytest.mark.parametrize("case", ["banned-vocab-id", "float16-sum-overflow"])
def test_a_batch_without_trained_tokens_has_zero_loss_and_gradient(case):
    if case == "banned-vocab-id":
        logits = torch.randn(1, 8, 16)
        logits[..., 3] = -INF
    else:
        logits = torch.full((1, 4096, 32), 9.0, dtype=torch.float16)
    nothing = torch.zeros(logits.shape[:2], dtype=torch.long)
    loss, grad = masked(logits, nothing, nothing, advantages=1.0)
    assert loss == 0 and grad.count_nonzero() == 0


@pytest.mark.parametrize("advantages", [None, 1.0, -1.0, 0.0])
def test_a_trained_token_the_policy_cannot_produce_is_refused(advantages):
    logits = torch.zeros(1, 4, 6)
    logits[..., 3] = -INF
    labels = torch.tensor([[0, 3, 1, 2]])
    with pytest.raises(erl.GatedErlError, match="trained token"):
        masked(logits, labels, (1, 1, 1, 1), advantages=advantages)
    # The same token in the masked context is no problem.
    loss, grad = masked(logits, labels, (1, 0, 1, 1), advantages=advantages)
    assert torch.isfinite(loss) and torch.isfinite(grad).all()


@pytest.mark.parametrize("bad", [NAN, INF, -INF])
def test_non_finite_advantages_and_rewards_are_refused(bad):
    logits, labels = torch.zeros(2, 3, 4), torch.zeros(2, 3, dtype=torch.long)
    for advantages in (bad, torch.tensor([1.0, bad])):
        with pytest.raises(erl.GatedErlError, match="advantages"):
            masked(logits, labels, (1, 1, 1), advantages=advantages)
    with pytest.raises(erl.GatedErlError, match="rewards"):
        erl.group_relative_advantages([1.0, bad, 0.0])


# --- shared advantage helpers ----------------------------------------------------------------


@pytest.mark.parametrize("normalize", NORMALIZERS)
def test_equal_rewards_are_a_tie_at_any_size(normalize):
    spread = [0.0, 1.0]
    for size in (2, 4, 6, 8, 12, 16):
        for reward in (0.0, 0.1, 1.2, 10.7, 16.2, 21.7, 1000.1, -345.6, 1e30):
            # One group per call, as rl_step does: torch sums a lone row in another order,
            # and only there was the rounded mean far enough off to hide the tie.
            adv, flat = normalize([[reward] * size])
            assert flat.all() and adv.count_nonzero() == 0, (size, reward)
            adv, flat = normalize([[reward] * size, spread * (size // 2)])
            assert flat.tolist() == [True, False], (size, reward)
            assert adv[0].count_nonzero() == 0 and adv[1].count_nonzero() == size


@pytest.mark.parametrize("normalize", NORMALIZERS)
def test_a_small_spread_between_large_rewards_is_not_a_tie(normalize):
    adv, flat = normalize([[1000.0, 1000.0, 1000.0, 1000.5]])
    assert not flat.any() and adv[0, 3] > 0 > adv[0, 0]


@pytest.mark.parametrize("normalize", NORMALIZERS)
@pytest.mark.parametrize("bad", [NAN, INF, -INF])
def test_non_finite_rewards_do_not_reach_the_loss(normalize, bad):
    with pytest.raises(ValueError, match="rewards must be finite"):
        normalize([[1.0, bad, 0.0], [1.0, 0.0, 0.0]])


# --- grpo_reverse_kl_loss --------------------------------------------------------------------


def reverse_kl(edit=None, **kwargs):
    rng = torch.Generator().manual_seed(1)
    logp = -torch.rand(2, 6, generator=rng)
    batch = {"policy_logp": logp, "old_logp": logp - 0.1 * torch.rand(2, 6, generator=rng),
             "ref_logp": logp - torch.rand(2, 6, generator=rng), "advantages": torch.randn(2, 6, generator=rng),
             "mask": torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 0]])}
    if edit:
        edit(batch)
    batch["policy_logp"] = batch["policy_logp"].requires_grad_()
    loss, metrics = rkl.grpo_reverse_kl_loss(**batch, **kwargs)
    loss.backward()
    return loss.detach(), batch["policy_logp"].grad, metrics


@pytest.mark.parametrize("field", ["policy_logp", "old_logp", "ref_logp", "advantages"])
@pytest.mark.parametrize("junk", [NAN, INF, -INF])
def test_reverse_kl_loss_never_reads_padding(field, junk):
    clean = reverse_kl()

    def edit(batch):
        batch[field] = batch[field].masked_fill(batch["mask"] == 0, junk)
    loss, grad, metrics = reverse_kl(edit)
    assert torch.equal(loss, clean[0]) and torch.equal(grad, clean[1]) and metrics == clean[2]


@pytest.mark.parametrize("field", ["policy_logp", "old_logp", "ref_logp", "advantages"])
def test_reverse_kl_loss_refuses_nan_on_a_trained_token(field):
    # A NaN advantage leaves mean_kl finite, so ReverseKLGuard would have let the update through.
    def edit(batch):
        batch[field][0, 1] = NAN
    with pytest.raises(ValueError, match="not finite"):
        reverse_kl(edit)


def test_reverse_kl_loss_still_clamps_infinite_log_ratios():
    for field in ("old_logp", "ref_logp"):
        def edit(batch, field=field):
            batch[field][0, 1] = -INF
        loss, grad, _ = reverse_kl(edit)
        assert torch.isfinite(loss) and torch.isfinite(grad).all()
