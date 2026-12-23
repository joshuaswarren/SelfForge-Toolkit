"""The GRPO pieces working together, end to end, on a model small enough for a laptop.

Each module has its own tests. These ask what none of them can: does the output of one fit the
input of the next, and do two modules that compute the same thing agree?

    rewards -> advantages          delight, gated_erl, prob_weighted_grpo
    log-probs + advantages -> loss reverse_kl_grpo, gen7_qwen4 (WB #331)
    loss receipt -> update scale   reverse_kl_grpo.ReverseKLGuard
    trainable parameters           a plain model, or zero-init ESC on a frozen one (WB #330)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import delight  # noqa: E402
import esc_skip as es  # noqa: E402
import gated_erl  # noqa: E402
import gen7_qwen4 as g7  # noqa: E402
import prob_weighted_grpo as pwg  # noqa: E402
import reverse_kl_grpo as rkl  # noqa: E402
from test_esc_skip import LoopedLM  # noqa: E402

PROMPT = [5, 2, 7, 1]
ROLLOUTS = ([3, 3, 9, 4, 6, 6], [4, 4, 4, 8], [6, 1, 6, 1, 9], [2, 2, 5])
PAD = 0


class TinyLM(torch.nn.Module):
    def __init__(self, vocab=12, width=8):
        super().__init__()
        torch.manual_seed(11)
        self.embed = torch.nn.Embedding(vocab, width)
        self.head = torch.nn.Linear(width, vocab)

    def forward(self, input_ids):
        return self.head(torch.tanh(self.embed(input_ids)))


def batch(rollouts=ROLLOUTS):
    """One prompt and its sampled completions, padded: ids, and the mask of completion tokens
    among the next-token targets."""
    width = len(PROMPT) + max(map(len, rollouts))
    ids = torch.full((len(rollouts), width), PAD)
    mask = torch.zeros(len(rollouts), width - 1, dtype=torch.bool)
    for row, completion in enumerate(rollouts):
        ids[row, : len(PROMPT) + len(completion)] = torch.tensor(PROMPT + list(completion))
        mask[row, len(PROMPT) - 1: len(PROMPT) - 1 + len(completion)] = True
    return ids, mask


def token_log_probs(logits, ids):
    """Log-prob of each next token: [rollout, token]."""
    return logits[:, :-1].float().log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)


def collate(logp, mask):
    """What a collator leaves under the mask: a pad token's log-prob is -inf."""
    return logp.masked_fill(~mask, -math.inf)


def per_token(advantages, mask):
    """One advantage per rollout, spread over its tokens, NaN where there is no token."""
    adv = torch.as_tensor(advantages, dtype=torch.float32)[:, None].expand(mask.shape)
    return adv.masked_fill(~mask, math.nan)


def run(forward, parameters, rewards, guard, *, steps, lr, beta=0.0):
    """Offline GRPO as a trainer would wire it: the rollout policy is the KL reference, the
    guard reads the loss receipt, and its scale multiplies the update."""
    ids, mask = batch()
    with torch.no_grad():
        rollout = collate(token_log_probs(forward(ids), ids), mask)
    advantages, _ = delight.group_advantages(rewards)
    optimizer = torch.optim.SGD(parameters, lr=lr)
    receipts, verdicts, snapshots = [], [], []
    for _ in range(steps):
        logp = collate(token_log_probs(forward(ids), ids), mask)
        loss, receipt = rkl.grpo_reverse_kl_loss(
            logp, rollout, rollout, per_token(advantages, mask), mask, beta=beta)
        verdict = guard.check(receipt["mean_kl"])
        optimizer.zero_grad(set_to_none=True)
        (loss * verdict.scale).backward()
        optimizer.step()
        receipts.append(receipt)
        verdicts.append(verdict)
        snapshots.append([p.detach().clone() for p in parameters])
    with torch.no_grad():
        final = token_log_probs(forward(ids), ids)
    moved = ((final - rollout).masked_fill(~mask, 0.0)).sum(-1)
    return moved, receipts, verdicts, snapshots


# ---- rewards -> advantages ------------------------------------------------------------------

@pytest.mark.parametrize("rewards", [[1.0, 0.0, 0.0, 0.0], [0.2, 0.9, 0.4, 0.4], [3.0, -1.0, 7.5, 0.0]])
def test_the_three_advantage_normalizers_agree(rewards):
    """A trainer may take its advantages from any of them; the loss must not care which."""
    tensor, tie = delight.group_advantages(rewards)
    assert not tie
    assert gated_erl.group_relative_advantages(rewards) == pytest.approx(tensor.tolist(), rel=1e-4)
    assert pwg.grpo_advantages(rewards) == pytest.approx(tensor.tolist(), rel=1e-4)
    assert sum(tensor.tolist()) == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize("reward", [0.0, 1.0])
def test_a_group_without_spread_is_a_zero_advantage_in_all_three(reward):
    rewards = [reward] * 4
    tensor, tie = delight.group_advantages(rewards)
    assert tie and tensor.tolist() == [0.0] * 4
    assert gated_erl.group_relative_advantages(rewards) == (0.0,) * 4
    assert pwg.grpo_advantages(rewards) == [0.0] * 4


# ---- advantages + log-probs -> loss -> guard -> update ---------------------------------------

def test_the_rollout_policy_is_inside_the_budget_and_its_loss_ignores_the_padding():
    """Step 0 of offline GRPO: policy, rollout policy and reference are the same model."""
    model = TinyLM()
    ids, mask = batch()
    logp = token_log_probs(model(ids), ids)
    advantages, _ = delight.group_advantages([1.0, 0.0, 0.0, 0.0])
    loss, receipt = rkl.grpo_reverse_kl_loss(
        collate(logp, mask), collate(logp.detach(), mask), collate(logp.detach(), mask),
        per_token(advantages, mask), mask)
    assert receipt["mean_kl"] == 0.0 and receipt["frac_ratio_clipped"] == 0.0
    # Ratio 1 on every token leaves the token mean of the advantage, negated.
    counts = mask.sum(-1)
    assert loss.item() == pytest.approx(-(advantages * counts).sum().item() / counts.sum().item(), rel=1e-5)
    verdict = rkl.ReverseKLGuard().check(receipt["mean_kl"])
    assert verdict.scale == 1.0 and not verdict.tripped
    loss.backward()
    assert all(p.grad.isfinite().all() for p in model.parameters())
    assert model.head.weight.grad.abs().sum() > 0


def test_guarded_steps_raise_the_rewarded_rollout_and_report_the_drift():
    model = TinyLM()
    moved, receipts, verdicts, _ = run(
        model, list(model.parameters()), [1.0, 0.0, 0.0, 0.0], rkl.ReverseKLGuard(), steps=6, lr=0.3)
    assert moved[0] > 0 and moved[0] > moved[1:].max()
    drift = [r["mean_kl"] for r in receipts]
    assert drift[0] == 0.0 and drift[-1] > 0 and all(math.isfinite(d) for d in drift)
    assert not any(v.killed for v in verdicts)


def test_a_killed_step_leaves_the_policy_where_it_was():
    """The first step starts at the reference, so it passes. It moves the policy, and with a
    budget this small the second step must not land."""
    model = TinyLM()
    guard = rkl.ReverseKLGuard(kl_budget=1e-12, kl_hard=2e-12)
    _, receipts, verdicts, snapshots = run(
        model, list(model.parameters()), [1.0, 0.0, 0.0, 0.0], guard, steps=3, lr=0.3)
    assert [v.killed for v in verdicts] == [False, True, True]
    assert receipts[1]["mean_kl"] > 2e-12
    for kept, after in zip(snapshots[0], snapshots[2]):
        assert torch.equal(kept, after)


def test_the_kl_penalty_holds_the_policy_nearer_its_reference():
    drift = {}
    for beta in (0.0, 5.0):
        model = TinyLM()
        _, receipts, _, _ = run(model, list(model.parameters()), [1.0, 0.0, 0.0, 0.0],
                                rkl.ReverseKLGuard(kl_budget=4.0), steps=6, lr=0.3, beta=beta)
        drift[beta] = receipts[-1]["mean_kl"]
    assert 0 < drift[5.0] < drift[0.0]


def test_length_compression_gives_a_gradient_where_plain_grpo_has_none():
    """Every rollout passes. Plain advantages are zero and so is the gradient; the
    prob-weighted ones, fed by the same masked log-probs, prefer the short rollout."""
    model = TinyLM()
    ids, mask = batch()
    logp = token_log_probs(model(ids), ids)
    rollout = collate(logp.detach(), mask)
    counts = mask.sum(-1)
    mean_logp = (logp.detach().masked_fill(~mask, 0.0).sum(-1) / counts).tolist()
    group = [{"reward": 1.0, "n_tokens": n, "mean_log_prob": lp} for n, lp in zip(counts.tolist(), mean_logp)]

    plain, tie = delight.group_advantages([row["reward"] for row in group])
    assert tie
    loss, _ = rkl.grpo_reverse_kl_loss(collate(logp, mask), rollout, rollout, per_token(plain, mask), mask)
    assert torch.autograd.grad(loss, model.head.weight, retain_graph=True)[0].abs().sum() == 0

    shaped, receipt = pwg.prob_weighted_advantages(group)
    assert receipt["n_boosted"] == 3 and shaped[3] == max(shaped) and shaped[0] == 0.0
    loss, _ = rkl.grpo_reverse_kl_loss(collate(logp, mask), rollout, rollout, per_token(shaped, mask), mask)
    assert torch.autograd.grad(loss, model.head.weight)[0].abs().sum() > 0


# ---- the Gen-7 multi-effort loss (WB #331) ---------------------------------------------------

def gen7_case():
    """Three efforts of eight rollouts with the same number of trained tokens each, so every
    effort weighs 1 and the multi-effort loss is a plain token mean."""
    torch.manual_seed(4)
    cfg = {"group_size": 8, "effort_weight_cap": 4.0,
           "capability": {"budgets": {effort: [64, 4] for effort in g7.EFFORTS}}}
    shape = (len(g7.EFFORTS), 8, 7)
    lengths = torch.tensor([3, 7, 5, 4, 6, 2, 7, 6])
    mask = (torch.arange(7) < lengths[:, None]).expand(shape).clone()
    old = -torch.rand(shape) * 3
    logp = (old + 0.3 * torch.randn(shape)).requires_grad_()
    passed = torch.rand(shape[:2]) < 0.5
    passed[:, 0], passed[:, 1] = True, False
    tools = torch.randint(0, 6, shape[:2])
    return cfg, logp, old, mask, passed, tools


def test_the_gen7_loss_and_the_reverse_kl_surrogate_are_the_same_function():
    """Two implementations of the clipped GRPO surrogate. With equal effort weights and no KL
    penalty they must give one loss and one gradient."""
    cfg, logp, old, mask, passed, tools = gen7_case()
    ours = g7.grpo_loss(cfg, "capability", collate(logp, mask), collate(old, mask), mask, passed, tools)

    advantages, _ = delight.group_advantages(g7.rewards(cfg, "capability", passed, mask.sum(-1), tools))
    flat = lambda t: t.flatten(0, 1)  # noqa: E731
    theirs, receipt = rkl.grpo_reverse_kl_loss(
        flat(collate(logp, mask)), flat(collate(old, mask)), flat(collate(old, mask)),
        per_token(flat(advantages), flat(mask)), flat(mask), beta=0.0)
    assert 0 < receipt["frac_ratio_clipped"] < 1
    assert ours.item() == pytest.approx(theirs.item(), rel=1e-5)
    grad_ours, grad_theirs = (torch.autograd.grad(loss, logp, retain_graph=True)[0] for loss in (ours, theirs))
    assert grad_ours.abs().sum() > 0 and torch.allclose(grad_ours, grad_theirs, atol=1e-7)


def test_the_gen7_loss_drift_is_measured_by_the_same_guard():
    """The Gen-7 loss has no KL term of its own. Its log-probs fit the estimator as they are."""
    _, logp, old, mask, _, _ = gen7_case()
    kl = rkl.clamped_reverse_kl(logp.detach(), old).masked_fill(~mask, 0.0)
    mean_kl = kl.sum().item() / mask.sum().item()
    assert 0 < mean_kl < rkl.DEFAULT_KL_BUDGET
    assert rkl.ReverseKLGuard().check(mean_kl).scale == 1.0
    assert rkl.ReverseKLGuard().check(mean_kl + rkl.DEFAULT_KL_HARD).killed


# ---- zero-init ESC as the trained parameters (WB #330) ---------------------------------------

def looped_with_esc():
    model = LoopedLM(streams=2)
    model.requires_grad_(False)
    return model, es.attach(model)


def test_a_zero_init_esc_policy_has_no_drift_from_the_model_without_it():
    """`esc.disabled()` is the KL reference a trainer has for free: the frozen base model."""
    model, esc = looped_with_esc()
    ids, mask = batch()
    logp = token_log_probs(model(input_ids=ids).logits, ids)
    with torch.no_grad(), esc.disabled():
        reference = token_log_probs(model(input_ids=ids).logits, ids)
    assert torch.equal(logp.detach(), reference)
    advantages, _ = delight.group_advantages([1.0, 0.0, 0.0, 0.0])
    loss, receipt = rkl.grpo_reverse_kl_loss(
        collate(logp, mask), collate(reference, mask), collate(reference, mask),
        per_token(advantages, mask), mask)
    assert receipt["mean_kl"] == 0.0 and rkl.ReverseKLGuard().check(receipt["mean_kl"]).scale == 1.0
    loss.backward()
    assert esc.alpha.grad.isfinite().all() and esc.alpha.grad.abs().sum() > 0


def test_guarded_grpo_trains_esc_alone_and_the_reference_does_not_move():
    model, esc = looped_with_esc()
    forward = lambda ids: model(input_ids=ids).logits  # noqa: E731
    ids, _ = batch()
    with torch.no_grad():
        before = token_log_probs(forward(ids), ids)
    moved, receipts, verdicts, _ = run(
        forward, list(esc.parameters()), [1.0, 0.0, 0.0, 0.0], rkl.ReverseKLGuard(), steps=6, lr=0.05)
    assert not esc.is_zero() and moved[0] > moved[1:].max()
    assert receipts[0]["mean_kl"] == 0.0 and 0 < receipts[-1]["mean_kl"] < rkl.DEFAULT_KL_HARD
    assert not any(v.killed for v in verdicts)
    with torch.no_grad(), esc.disabled():
        assert torch.equal(token_log_probs(forward(ids), ids), before)


def test_a_killed_step_leaves_esc_where_it_was():
    model, esc = looped_with_esc()
    guard = rkl.ReverseKLGuard(kl_budget=1e-12, kl_hard=2e-12)
    _, _, verdicts, snapshots = run(lambda ids: model(input_ids=ids).logits, list(esc.parameters()),
                                    [1.0, 0.0, 0.0, 0.0], guard, steps=3, lr=0.05)
    assert [v.killed for v in verdicts] == [False, True, True]
    assert not esc.is_zero()
    for kept, after in zip(snapshots[0], snapshots[2]):
        assert torch.equal(kept, after)


def test_the_gen7_multi_effort_loss_reaches_a_zero_init_esc():
    model, esc = looped_with_esc()
    torch.manual_seed(9)
    completions = [torch.randint(1, 12, (int(n),)).tolist() for n in torch.randint(2, 7, (24,))]
    ids, mask = batch(completions)
    logp = token_log_probs(model(input_ids=ids).logits, ids)
    shape = (len(g7.EFFORTS), 8)
    cfg = {"group_size": 8, "effort_weight_cap": 4.0,
           "capability": {"budgets": {effort: [64, 4] for effort in g7.EFFORTS}}}
    passed = torch.zeros(shape, dtype=torch.bool)
    passed[:, :3] = True
    loss = g7.grpo_loss(cfg, "capability", collate(logp, mask).unflatten(0, shape),
                        collate(logp.detach(), mask).unflatten(0, shape), mask.unflatten(0, shape),
                        passed, torch.zeros(shape, dtype=torch.long))
    assert math.isfinite(loss.item())
    loss.backward()
    assert esc.alpha.grad.isfinite().all() and esc.alpha.grad.abs().sum() > 0
