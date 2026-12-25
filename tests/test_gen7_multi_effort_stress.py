"""Property and stress tests for the WB #331 multi-effort loss, budget CDF and checkpoint selector.

Seeded random cases, no extra dependency. Each property is stated against a
reference written here from the formula, not against the code under test.
"""
import contextlib
import io
import itertools
import json
import math
import random
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gen7_checkpoint_select as select  # noqa: E402
import gen7_qwen4 as qwen  # noqa: E402
from gen7_dryrun import load_config  # noqa: E402

CFG = load_config(ROOT / "configs/gen7-selfforge-35b.yaml")["qwen4_lora"]
CAP = CFG["effort_weight_cap"]
GROUP = CFG["group_size"]
# The largest |z-score| in a group of n under the population std is sqrt(n - 1).
MAX_ADVANTAGE = math.sqrt(GROUP - 1)


def _batch(lengths, seed=0, spread=0.3, dtype=torch.float32):
    """[3, 8, T] log-probs within ``spread`` nats of the rollout's, mixed passes and tool counts."""
    rng = torch.Generator().manual_seed(seed)
    lengths = torch.as_tensor(lengths).expand(3, GROUP)
    mask = torch.arange(int(lengths.max())) < lengths.unsqueeze(-1)
    old = -torch.rand(mask.shape, generator=rng)
    logp = old + 2 * spread * torch.rand(mask.shape, generator=rng) - spread
    passed = (torch.arange(GROUP) + torch.arange(3)[:, None]) % 3 > 0
    tools = torch.randint(0, 40, (3, GROUP), generator=rng)
    return [logp.to(dtype).requires_grad_(), old.to(dtype), mask, passed, tools]


def _random_lengths(rng, longest):
    return [[rng.randint(1, longest) for _ in range(GROUP)] for _ in range(3)]


def _reference(batch, step=None, cap=CAP, clip=0.2):
    """The step loss in float64, one rollout at a time."""
    logp, old, mask, passed, tools = batch
    counts = mask.sum(-1)
    reward = qwen.rewards(CFG, "compression", passed, counts, tools).double()
    step = counts.sum(-1).double() if step is None else torch.as_tensor(step).double()
    total = 0.
    for e in range(3):
        adv = (reward[e] - reward[e].mean()) / (reward[e].std(unbiased=False) + 1e-6)
        if reward[e].std(unbiased=False) <= 1e-6:
            adv = torch.zeros_like(adv)
        weight = min(float(step.sum() / (3 * step[e])), cap)
        for i in range(GROUP):
            ratio = (logp[e, i].detach().float() - old[e, i].float())[mask[e, i]].double().exp()
            total += -weight * torch.minimum(ratio * adv[i], ratio.clamp(1 - clip, 1 + clip) * adv[i]).sum()
    return total / step.sum()


# --- effort weights -------------------------------------------------------------------------


def test_effort_weights_stay_in_bounds_and_never_exceed_the_token_mean():
    rng = random.Random(331)
    for _ in range(500):
        tokens = [rng.choice([0, 1, rng.randint(1, 50), rng.randint(1, 10 ** rng.randint(1, 9))]) for _ in range(3)]
        if not any(tokens):
            continue
        cap = rng.choice([1, 1.5, 3, 10, 1e9])
        n = torch.tensor(tokens)
        w = qwen.effort_weights(n, cap).double()
        assert torch.isfinite(w).all() and (w >= 0).all() and (w <= cap).all()
        assert (w[n == 0] == 0).all() and (w[n > 0] > 0).all()
        # The weights are a token mean (they sum to N over the tokens) unless the cap removed weight.
        weighed = float((w * n).sum())
        total, present = sum(tokens), sum(t > 0 for t in tokens)
        capped = any(t and total / (present * t) > cap for t in tokens)
        assert weighed <= total * (1 + 1e-5)
        assert capped or weighed == pytest.approx(total, rel=1e-5)
        # Every effort below the cap carries the same share of the loss, 1 / K.
        shares = [float(w[i]) * t / total for i, t in enumerate(tokens) if t and total / (present * t) <= cap]
        assert all(s == pytest.approx(1 / present, rel=1e-5) for s in shares)
        # Fewer tokens never mean less weight per token.
        order = sorted((t, float(w[i])) for i, t in enumerate(tokens) if t)
        assert all(a[1] >= b[1] * (1 - 1e-6) for a, b in zip(order, order[1:]))


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, torch.float32, torch.float64])
def test_effort_weights_do_not_depend_on_the_count_dtype(dtype):
    # 3 * 2**30 wraps in int32: K * N_e as one product gave -3 for all three efforts.
    for tokens in ([2 ** 30, 2 ** 30, 2 ** 30], [2 ** 30, 2 ** 20, 7], [90, 9, 1]):
        expected = qwen.effort_weights(torch.tensor(tokens, dtype=torch.float64), CAP)
        got = qwen.effort_weights(torch.tensor(tokens, dtype=dtype), CAP)
        assert (got >= 0).all()
        torch.testing.assert_close(got.double(), expected, rtol=1e-5, atol=0)


def test_fractional_optimizer_step_counts_are_refused():
    batch = _batch(6, seed=4)
    counts = batch[MASK].sum((1, 2))
    exact_float = counts.to(torch.float64)
    torch.testing.assert_close(
        qwen.grpo_loss(CFG, "compression", *batch, step_tokens=exact_float).float(),
        qwen.grpo_loss(CFG, "compression", *batch, step_tokens=counts),
    )
    exact_float[0] += 0.5
    with pytest.raises(ValueError, match="step_tokens.*whole"):
        qwen.grpo_loss(CFG, "compression", *batch, step_tokens=exact_float)
    assert batch[0].grad is None


def test_the_step_total_does_not_wrap_at_int64():
    step = torch.tensor([2**62, 2**62, 2**61])
    torch.testing.assert_close(qwen.effort_weights(step, CAP), torch.tensor([5/6, 5/6, 5/3]))
    batch = _batch(6, seed=4)
    loss = qwen.grpo_loss(CFG, "compression", *batch, step_tokens=step)
    torch.testing.assert_close(loss.double(), _reference(batch, step), rtol=1e-4, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_token_counts_in_half_precision_are_refused(dtype):
    # Each count fits float16 and their sum does not: the loss and every gradient were exactly 0.
    # bfloat16 rounds a count above 256, which moved the weights without a word.
    step = torch.tensor([40_000, 50_000, 60_000])
    with pytest.raises(ValueError, match="half precision"):
        qwen.effort_weights(step.to(dtype), CAP)
    with pytest.raises(ValueError, match="half precision"):
        qwen.grpo_loss(CFG, "compression", *_batch(5), step_tokens=step.to(dtype))
    batch = _batch(5)
    qwen.grpo_loss(CFG, "compression", *batch, step_tokens=step).backward()
    assert batch[0].grad.abs().sum() > 0


@pytest.mark.parametrize("cap", [2**64 - 1, 2**64, int(qwen.MAX_CAP)])
def test_a_whole_number_cap_that_validate_takes_works_at_the_first_step(cap):
    """The cap went to torch as a whole number. From 2**64 on, the preset passed and the first step did not."""
    cfg, tokens = CFG | {"effort_weight_cap": cap}, torch.tensor([90, 9, 1])
    qwen.validate(cfg)
    assert torch.equal(qwen.effort_weights(tokens, cap), qwen.effort_weights(tokens, float(cap)))
    assert torch.isfinite(qwen.grpo_loss(cfg, "compression", *_batch(5)))


@pytest.mark.parametrize("tokens", [
    [float("nan"), 5., 5.], [float("inf"), 5., 5.], [5., -1., 5.], [0., 0., 0.], [2e38, 2e38, 2e38],
])
def test_effort_weights_refuse_counts_that_are_not_counts(tokens):
    with pytest.raises(ValueError, match="trained tokens"):
        qwen.effort_weights(torch.tensor(tokens), CAP)


@pytest.mark.parametrize("cap", [float("nan"), float("inf"), 10**100, 0, -1, 0.5, None, True, "3"])
def test_effort_weights_refuse_a_cap_that_validate_would_refuse(cap):
    # grpo_loss reads the cap from the config without calling validate(): 0 silenced the loss,
    # -1 turned it upside down and NaN made it NaN.
    with pytest.raises(ValueError, match="effort_weight_cap"):
        qwen.effort_weights(torch.tensor([90, 9, 1]), cap)
    with pytest.raises(ValueError, match="effort_weight_cap"):
        qwen.grpo_loss({**CFG, "effort_weight_cap": cap}, "compression", *_batch(5))


# --- loss: values ----------------------------------------------------------------------------


def test_loss_refuses_a_nonfinite_tool_count_instead_of_paying_for_the_rollout():
    batch = _batch(5)
    batch[-1] = batch[-1].float()
    batch[-1][0, 1] = float("inf")  # a verified pass still received credit after the tool term clamped
    with pytest.raises(ValueError, match="tool counts must be finite"):
        qwen.grpo_loss(CFG, "compression", *batch)


@pytest.mark.parametrize("seed", range(12))
def test_loss_matches_the_float64_reference_on_random_ragged_steps(seed):
    rng = random.Random(seed)
    # Odd seeds give one effort a single token per rollout, which puts it at the cap.
    lengths = _random_lengths(rng, 200)
    if seed % 2:
        lengths[rng.randrange(3)] = [1] * GROUP
    batch = _batch(lengths, seed)
    loss = qwen.grpo_loss(CFG, "compression", *batch)
    torch.testing.assert_close(loss.double(), _reference(batch), rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize("seed", range(6))
def test_any_split_into_micro_batches_sums_to_the_step_loss_also_at_the_cap(seed):
    rng = random.Random(100 + seed)
    batches = [_batch(_random_lengths(rng, 60), seed=10 * seed + k) for k in range(rng.randint(2, 5))]
    for b in batches[:len(batches) * (seed % 2)]:  # odd seeds: one token per `low` rollout, so `low` is capped
        b[2] = b[2] & (torch.arange(b[2].shape[-1]) < torch.tensor([1, 10 ** 6, 10 ** 6])[:, None, None])
    step = sum(b[2].sum((1, 2)) for b in batches)
    assert (float(step.sum() / (3 * step.min())) > CAP) == bool(seed % 2)
    total = sum(qwen.grpo_loss(CFG, "compression", *b, step_tokens=step) for b in batches)
    expected = sum(_reference(b, step) for b in batches)
    torch.testing.assert_close(total.double(), expected, rtol=1e-4, atol=1e-7)
    # A list of counts is the same step as a tensor of them.
    again = sum(qwen.grpo_loss(CFG, "compression", *b, step_tokens=step.tolist()) for b in batches)
    assert torch.equal(total, again)


def test_rollout_order_within_an_effort_does_not_matter():
    batch = _batch(_random_lengths(random.Random(5), 80), seed=5)
    loss = qwen.grpo_loss(CFG, "compression", *batch)
    grad, = torch.autograd.grad(loss, batch[0])
    perm = torch.stack([torch.randperm(GROUP, generator=torch.Generator().manual_seed(e)) for e in range(3)])
    rows = torch.arange(3)[:, None]
    logp = batch[0].detach()[rows, perm].requires_grad_()
    moved = [logp, batch[1][rows, perm], batch[2][rows, perm], batch[3][rows, perm], batch[4][rows, perm]]
    loss2 = qwen.grpo_loss(CFG, "compression", *moved)
    grad2, = torch.autograd.grad(loss2, logp)
    torch.testing.assert_close(loss2, loss, rtol=1e-4, atol=1e-7)
    torch.testing.assert_close(grad2, grad[rows, perm], rtol=1e-4, atol=1e-9)


@pytest.mark.parametrize("passed", [False, True])
def test_a_step_with_no_contrast_has_exactly_zero_loss_and_gradient(passed):
    batch = _batch(17, seed=3)
    batch[3] = torch.full((3, GROUP), passed)
    batch[4] = torch.full((3, GROUP), 4)
    loss = qwen.grpo_loss(CFG, "compression", *batch)
    grad, = torch.autograd.grad(loss, batch[0])
    assert loss == 0 and grad.count_nonzero() == 0


# --- loss: gradients -------------------------------------------------------------------------


@pytest.mark.parametrize("dtype,tolerance", [(torch.float32, 1e-4), (torch.float64, 1e-4),
                                             (torch.bfloat16, 2e-2), (torch.float16, 2e-2)])
@pytest.mark.parametrize("lengths", ["ragged", "thin-low", "thin-xhigh", "long"])
def test_every_token_gradient_is_bounded_by_its_weight_and_ratio(dtype, tolerance, lengths):
    rng = random.Random(7)
    shape = {"ragged": _random_lengths(rng, 300), "thin-low": [[1], [400], [4096]],
             "thin-xhigh": [[4096], [400], [1]], "long": [[2048], [4096], [8192]]}[lengths]
    batch = _batch(shape, seed=11, spread=0.5, dtype=dtype)
    logp, old, mask = batch[:3]
    loss = qwen.grpo_loss(CFG, "compression", *batch)
    grad, = torch.autograd.grad(loss, logp)
    assert loss.dtype == torch.float32 and torch.isfinite(loss) and torch.isfinite(grad).all()
    assert grad[~mask].count_nonzero() == 0
    # |dL/dlogp_t| = w_e |A_i| ratio_t / N on the unclipped branch and 0 on the clipped one.
    tokens = mask.sum((1, 2))
    weight = qwen.effort_weights(tokens, CAP).double()
    ratio = (logp.detach().float() - old.float()).double().exp()
    bound = weight[:, None, None] * MAX_ADVANTAGE * ratio / tokens.sum()
    assert (grad.double().abs() <= bound * (1 + tolerance) + 1e-12)[mask].all()
    # So no effort can take more than cap * N_e / N of the step, however long the others are.
    share = grad.double().abs().sum((1, 2))
    limit = weight * tokens / tokens.sum() * MAX_ADVANTAGE * ratio.max()
    assert (share <= limit * (1 + tolerance)).all()


def test_the_cap_holds_a_one_token_effort_to_its_share_of_the_gradient():
    # low: 8 tokens of 65,608. Uncapped it would carry a third of the step on 8 tokens.
    batch = _batch([[1], [4096], [4096]], seed=2)
    capped, = torch.autograd.grad(qwen.grpo_loss(CFG, "compression", *batch), batch[0])
    free, = torch.autograd.grad(qwen.grpo_loss({**CFG, "effort_weight_cap": 1e9}, "compression", *batch), batch[0])
    n = 8 + 2 * 8 * 4096
    torch.testing.assert_close(capped[0], free[0] * CAP / (n / 24), rtol=1e-4, atol=0)
    torch.testing.assert_close(capped[1:], free[1:])
    assert capped[0].abs().max() <= CAP * MAX_ADVANTAGE * 1.2 * math.e ** 0.3 / n


@pytest.mark.parametrize("junk", [float("nan"), -math.inf, math.inf, -9999.0])
def test_junk_under_the_mask_changes_neither_loss_nor_gradient(junk):
    batch = _batch(_random_lengths(random.Random(1), 40), seed=1)
    loss = qwen.grpo_loss(CFG, "compression", *batch)
    grad, = torch.autograd.grad(loss, batch[0])
    logp, old, mask = batch[0].detach().clone(), batch[1].clone(), batch[2]
    logp[~mask] = junk
    old[~mask] = -junk if junk == junk else junk
    logp.requires_grad_()
    dirty = qwen.grpo_loss(CFG, "compression", logp, old, mask, *batch[3:])
    dirty_grad, = torch.autograd.grad(dirty, logp)
    assert torch.equal(dirty, loss) and torch.equal(dirty_grad, grad)
    # Wider padding is the same step, up to the order the tokens are summed in.
    wide = [torch.nn.functional.pad(t, (0, 9), value=v) for t, v in zip(batch[:3], (junk, junk, False))]
    wide[0] = wide[0].detach().requires_grad_()
    torch.testing.assert_close(qwen.grpo_loss(CFG, "compression", *wide, *batch[3:]), loss, rtol=1e-5, atol=1e-8)


# --- loss: refusals --------------------------------------------------------------------------


@pytest.mark.parametrize("rollout_logp", [-89.5, -200.0, -9999.0, -math.inf])
@pytest.mark.parametrize("case", ["passed", "failed", "flat"])
def test_a_ratio_past_float32_is_refused_instead_of_training_on_nan(rollout_logp, case):
    # Servers report an impossible token as -9999 or -inf. exp() of the difference is inf in float32.
    # Before: a passed rollout gave a finite loss with NaN gradients, a failed one inf, a flat group NaN.
    batch = _batch(6, seed=4)
    if case == "flat":
        batch[3] = torch.zeros(3, GROUP, dtype=torch.bool)
    rollout = int((batch[3][1] == (case == "passed")).nonzero()[0])
    batch[1][1, rollout, 2] = rollout_logp
    with pytest.raises(ValueError, match="non-finite probability ratio"):
        qwen.grpo_loss(CFG, "compression", *batch)


def test_a_nan_log_prob_on_a_trained_token_is_refused_and_a_large_finite_ratio_is_not():
    batch = _batch(6, seed=4)
    logp = batch[0].detach().clone()
    logp[2, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite probability ratio"):
        qwen.grpo_loss(CFG, "compression", logp.requires_grad_(), *batch[1:])
    # 60 nats is e**60 = 1.1e26: far off-policy, still a number. The step is the caller's to clip.
    batch[1][0, 0, 0] = -60.0
    loss = qwen.grpo_loss(CFG, "compression", *batch)
    grad, = torch.autograd.grad(loss, batch[0])
    assert torch.isfinite(loss) and torch.isfinite(grad).all()
    # A token the policy now gives probability 0 has ratio 0 and trains nothing by itself.
    logp = batch[0].detach().clone()
    logp[1, 1, 1] = -math.inf
    loss = qwen.grpo_loss(CFG, "compression", logp.requires_grad_(), *_batch(6, seed=4)[1:])
    grad, = torch.autograd.grad(loss, logp)
    assert torch.isfinite(loss) and torch.isfinite(grad).all() and grad[1, 1, 1] == 0


def test_fp16_refuses_a_finite_loss_with_an_unrepresentable_gradient():
    batch = _batch(6, seed=4, dtype=torch.float16)
    failed = int((~batch[3][1]).nonzero()[0])
    passed = int(batch[3][1].nonzero()[0])
    batch[1][1, failed, 0] = -35.0  # unclipped negative advantage; fp16 backward would be inf
    with pytest.raises(ValueError, match="float16.*gradient"):
        qwen.grpo_loss(CFG, "compression", *batch)

    logp32 = batch[0].detach().float().requires_grad_()
    grad, = torch.autograd.grad(qwen.grpo_loss(CFG, "compression", logp32, *batch[1:]), logp32)
    assert torch.isfinite(grad).all() and grad[1, failed, 0] > torch.finfo(torch.float16).max

    batch[1][1, failed, 0] = batch[0][1, failed, 0].detach()
    batch[1][1, passed, 0] = -35.0  # high ratio, but the positive advantage is clipped
    grad, = torch.autograd.grad(qwen.grpo_loss(CFG, "compression", *batch), batch[0])
    assert torch.isfinite(grad).all() and grad[1, passed, 0] == 0


def test_large_finite_surrogates_are_normalized_before_summing():
    batch = _batch(6, seed=4)
    # Each failed rollout has a finite per-token surrogate, but their sum overflows float32.
    batch[1][~batch[3]] = -88.0
    loss = qwen.grpo_loss(CFG, "compression", *batch)
    grad, = torch.autograd.grad(loss, batch[0])
    assert torch.isfinite(grad).all()
    torch.testing.assert_close(loss.double(), _reference(batch), rtol=1e-5, atol=0)


LOGP, OLD, MASK, PASSED, TOOLS = range(5)


@pytest.mark.parametrize("which, damage", [
    # One value per rollout or per effort broadcasts, and gives a loss, over tokens or rollouts it does not describe.
    ((OLD,), lambda t: t[..., :1]), ((MASK,), lambda t: t[..., :1]),
    ((PASSED,), lambda t: t[:, :1]), ((TOOLS,), lambda t: t[:, :1]),
    # `~` of an integer mask is not its opposite, and a float pass could be a score.
    ((MASK,), lambda t: t.long()), ((PASSED,), lambda t: t.float()),
    ((LOGP, OLD, MASK), lambda t: t[:2]), ((LOGP, OLD, MASK), lambda t: t.unsqueeze(-1)),
], ids=["old-one-token", "mask-one-token", "passed-one-rollout", "tools-one-rollout", "mask-integer", "passed-float",
        "two-efforts", "four-dimensions"])
def test_one_argument_of_the_wrong_shape_or_type_is_refused(which, damage):
    batch = _batch(5)
    for i in which:
        batch[i] = damage(batch[i])
    with pytest.raises(ValueError, match=r"expected \[effort, rollout, token\]"):
        qwen.grpo_loss(CFG, "compression", *batch)


def test_one_rollout_without_a_trained_token_is_refused():
    batch = _batch(5)
    batch[MASK][1, 3] = False
    with pytest.raises(ValueError, match="empty rollout"):
        qwen.grpo_loss(CFG, "compression", *batch)


def test_nan_counts_and_a_nan_clip_are_refused():
    batch = _batch(6, seed=4)
    tools = batch[4].float()
    tools[0, 0] = float("nan")
    with pytest.raises(ValueError, match="tool count"):
        qwen.grpo_loss(CFG, "compression", *batch[:4], tools)
    for step in ([float("nan"), 100., 100.], [math.inf, 100., 100.], [47, 48, 48], [48, 48]):
        with pytest.raises(ValueError, match="step_tokens"):
            qwen.grpo_loss(CFG, "compression", *batch, step_tokens=torch.tensor(step))
    for clip in (float("nan"), float("inf"), 10**100, -0.1):
        with pytest.raises(ValueError, match="clip"):
            qwen.grpo_loss(CFG, "compression", *batch, clip=clip)
    assert torch.isfinite(qwen.grpo_loss(CFG, "compression", *batch, clip=0))


# --- budget CDF ------------------------------------------------------------------------------


def _attempts(rng, n):
    return [select.Attempt(rng.random() < 0.6, rng.choice([0, 1, 500, rng.randint(0, 200_000)]), rng.randint(0, 60))
            for _ in range(n)]


def test_budget_curve_is_a_cdf_that_ends_at_the_solve_rate():
    rng = random.Random(331)
    for _ in range(300):
        attempts = _attempts(rng, rng.randint(1, 40))
        budgets = sorted({rng.choice([0, 1, 499, 500, 501, rng.randint(0, 250_000)]) for _ in range(6)})
        budgets.append(200_000)
        curve = select.budget_curve(attempts, budgets)
        within = [curve["solved_within"][b] for b in budgets]
        assert within == [sum(a.solved and a.output_tokens <= b for a in attempts) / len(attempts) for b in budgets]
        assert all(0 <= a <= b <= curve["solve_rate"] <= 1 for a, b in zip(within, within[1:]))
        assert within[-1] == curve["solve_rate"] == sum(a.solved for a in attempts) / len(attempts)
        # A budget is inclusive, and failed attempts never count however cheap they were.
        solved = sorted(a.output_tokens for a in attempts if a.solved)
        if solved:
            low = select.budget_curve(attempts, [solved[0] - 1, solved[0]])["solved_within"]
            assert low[solved[0] - 1] == 0 and low[solved[0]] > 0
        else:
            assert set(within) == {0.0} and curve["median_solved_tokens"] is None
        rng.shuffle(attempts)
        assert select.budget_curve(attempts, budgets) == curve
    with pytest.raises(ValueError, match="needs attempts"):
        select.budget_curve([], [10])


def _rows(policy, rate, tokens, seed, tasks=12, benchmark="tb", skip=()):
    rng = random.Random(seed)
    return [dict(policy=policy, benchmark=benchmark, effort=effort, task_id=f"t{t:02d}", attempt=a,
                 solved=rng.random() < rate, output_tokens=int(tokens * (0.5 + rng.random())),
                 tool_calls=rng.randint(1, 30))
            for effort in qwen.EFFORTS for t in range(tasks) if (effort, t) not in skip for a in range(3)]


def _report(rows, mode="capability", **limits):
    return select.report(select.load_attempts(json.dumps(r) for r in rows), mode, budgets=[4000, 8000, 16000],
                         **limits)


def test_budget_curves_compare_both_models_on_the_same_tasks_at_every_effort():
    # The candidate lost task 3 at `low` and task 7 at `xhigh`: both leave every curve, for both models.
    rows = _rows("base", 0.6, 8000, 1) + _rows("step-10", 0.7, 6000, 2, skip={("low", 3), ("xhigh", 7)})
    curves = _report(rows, min_coverage=0.5)["candidates"]["step-10"]["budget_curves"]["tb"]
    assert curves["tasks"] == 10
    for effort in qwen.EFFORTS:
        for arm in ("base", "candidate"):
            curve = curves[effort][arm]
            assert curve["attempts"] == 30
            assert curve["solved_within"][4000] <= curve["solved_within"][8000] <= curve["solved_within"][16000]
            assert curve["solved_within"][16000] <= curve["solve_rate"]


# --- checkpoint selector ---------------------------------------------------------------------


def _settings(rng, healthy):
    out = []
    for benchmark in ("tb", "swe"):
        for effort in qwen.EFFORTS:
            delta = rng.uniform(-3, 6) if healthy or rng.random() < 0.7 else rng.uniform(-30, -6)
            width = rng.uniform(0.5, 4)
            coverage = 1.0 if healthy or rng.random() < 0.8 else rng.uniform(0, 0.89)
            ratio = rng.uniform(0.5, 0.99) if healthy or rng.random() < 0.8 else rng.choice([1.0, 1.3, None])
            out.append(select.Setting(benchmark, effort, 20, coverage, delta, delta - width, delta + width, 15,
                                      ratio, rng.uniform(0.5, 0.99)))
    return out


@pytest.mark.parametrize("mode", qwen.MODES)
def test_the_choice_is_always_eligible_and_best_by_the_stated_rule(mode):
    rng = random.Random(331)
    seen = {True: 0, False: 0}
    for _ in range(400):
        results = {f"step-{10 * i}": _settings(rng, rng.random() < 0.5) for i in range(rng.randint(1, 6))}
        out = select.select(results, mode)
        table, chosen = out["candidates"], out["chosen"]
        eligible = [p for p in table if not table[p]["refused"]]
        seen[bool(eligible)] += 1
        assert (chosen is None) == (not eligible)
        for policy, settings in results.items():
            broken = any(s.coverage < 0.9 or s.delta < -5 or s.hi < 0 or (mode == "compression" and (
                s.token_ratio is None or s.token_ratio >= 1 or s.tool_ratio >= 1)) for s in settings)
            assert bool(table[policy]["refused"]) == broken
        if not eligible:
            continue
        assert chosen in eligible
        best = max(table[p]["mean_delta"] for p in eligible)
        if mode == "capability":
            assert table[chosen]["mean_delta"] == best
        else:
            tied = [p for p in eligible if table[p]["mean_delta"] >= best - 1.5]
            assert chosen in tied
            assert table[chosen]["mean_token_ratio"] == min(table[p]["mean_token_ratio"] for p in tied)
        # A refused checkpoint cannot move the choice, whatever its numbers.
        refused = [p for p in table if table[p]["refused"]]
        if refused:
            assert select.select({p: results[p] for p in eligible}, mode)["chosen"] == chosen
        # Nor can the order the checkpoints were listed in, unless two are exactly level.
        flipped = dict(reversed(list(results.items())))
        assert select.select(flipped, mode)["chosen"] == chosen
    assert min(seen.values()) > 20


@pytest.mark.parametrize("limits", [{"min_coverage": float("nan")}, {"min_coverage": -1}, {"min_coverage": 1.5},
                                    {"max_drop": float("nan")}, {"max_drop": -5},
                                    {"tie_points": float("nan")}, {"tie_points": -1}])
def test_a_limit_that_is_not_a_limit_is_refused(limits, tmp_path):
    # NaN compares false with everything: min_coverage=nan chose a checkpoint graded on half the tasks.
    rows = _rows("base", 0.6, 8000, 1) + _rows("step-10", 0.9, 8000, 2, skip={(e, t) for e in qwen.EFFORTS
                                                                             for t in range(6)})
    assert _report(rows)["chosen"] is None
    assert "50% of tasks graded" in _report(rows)["candidates"]["step-10"]["refused"][0]
    with pytest.raises(ValueError, match="max_drop and tie_points"):
        _report(rows, **limits)
    path = tmp_path / "attempts.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    (flag, value), = limits.items()
    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()) as out:
        code = select.main(["--attempts", str(path), "--mode", "capability", f"--{flag.replace('_', '-')}={value}"])
    assert code == 2 and not out.getvalue() and "max_drop and tie_points" in err.getvalue()


def test_a_checkpoint_with_nothing_compared_is_not_eligible():
    out = select.select({"step-10": []}, "capability")
    assert out["chosen"] is None and out["candidates"]["step-10"]["refused"] == ["no setting was compared"]


def test_report_does_not_depend_on_the_order_of_the_attempt_lines():
    rows = (_rows("base", 0.6, 8000, 1) + _rows("step-10", 0.3, 8000, 2) + _rows("step-20", 0.7, 6000, 3)
            + _rows("step-30", 0.65, 5000, 4, skip={("high", 0)}))
    first = _report(rows, "compression")
    for seed in range(3):
        random.Random(seed).shuffle(rows)
        assert _report(rows, "compression") == first
    assert first["candidates"]["step-10"]["refused"]


# --- checkpoint selector: ties ---------------------------------------------------------------


def _solved_rows(policy, solved_per_task):
    """Three attempts per task at every effort; ``solved_per_task[t]`` of them solved."""
    return [dict(policy=policy, benchmark="tb", effort=effort, task_id=f"t{t}", attempt=a, solved=a < k,
                 output_tokens=8000, tool_calls=10)
            for effort in qwen.EFFORTS for t, k in enumerate(solved_per_task) for a in range(3)]


def test_checkpoints_with_the_same_result_tie_instead_of_being_ranked_by_rounding():
    # Each checkpoint solves one attempt of twelve more than the base, on different tasks: +8.33 points.
    # Summed in task order that is 8.333333333333336, ...334 and ...332, and the largest float used to win.
    # Python 3.11, whose sum() does not compensate, gives two values and not three.
    solved = {"step-90": (0, 0, 1, 2), "step-100": (0, 3, 0, 0), "step-110": (0, 0, 0, 3)}
    rows = _solved_rows("base", (0, 0, 1, 1)) + [r for p, k in solved.items() for r in _solved_rows(p, k)]
    out = _report(rows)
    means = {p: out["candidates"][p]["mean_delta"] for p in solved}
    assert len(set(means.values())) > 1 and max(means, key=means.get) != "step-90"
    assert all(m == pytest.approx(100 / 12) for m in means.values())
    assert (out["chosen"], out["tied"]) == ("step-90", ["step-100", "step-110"])
    # The names do not matter, only the order they give: the earliest step.
    renamed = {"step-90": "step-110", "step-110": "step-90"}
    swapped = [{**r, "policy": renamed.get(r["policy"], r["policy"])} for r in rows]
    assert (_report(swapped)["chosen"], _report(swapped)["tied"]) == ("step-90", ["step-100", "step-110"])


@pytest.mark.parametrize("mode", qwen.MODES)
def test_a_tie_goes_to_the_earliest_step_whatever_the_listing_order(mode):
    def settings(delta, ratio=0.8):
        return [select.Setting("tb", e, 20, 1.0, d, d - 2, d + 2, 15, ratio, 0.9)
                for e, d in zip(qwen.EFFORTS, delta)]

    # [0.1, 0.2, 0.3] and [0.2, 0.2, 0.2] have the same mean; fmean gives 0.19999999999999998 and 0.20000000000000004.
    level = {"step-100": settings([0.3, 0.2, 0.1]), "step-20": settings([0.2, 0.2, 0.2]),
             "step-9": settings([0.1, 0.2, 0.3]), "step-30": settings([0.1, 0.1, 0.1])}
    names = list(level)
    for order in (names, names[::-1], sorted(names)):
        out = select.select({p: level[p] for p in order}, mode)
        # step-20 has the best worst setting (0.2 against 0.1), so it wins before the step is asked.
        assert (out["chosen"], out["tied"]) == ("step-20", [])
        out = select.select({p: level[p] for p in order if p != "step-20"}, mode)
        assert (out["chosen"], out["tied"]) == ("step-9", ["step-100"])
    assert sorted(["step-100", "step-9", "step-20", "ckpt", "step-9b"], key=select._step_order) == [
        "step-9", "step-9b", "step-20", "step-100", "ckpt"]
    # A real difference still decides, however small against the tolerance's scale.
    out = select.select({"step-10": settings([1.0, 1.0, 1.0]), "step-20": settings([1.0, 1.0, 1.001])}, "capability")
    assert (out["chosen"], out["tied"]) == ("step-20", [])
    assert select.select({"step-10": settings([-9, -9, -9])}, mode) | {"candidates": 0} == {
        "chosen": None, "tied": [], "candidates": 0}


def test_compression_breaks_a_token_tie_by_quality_before_the_step():
    def settings(delta, ratio):
        return [select.Setting("tb", e, 20, 1.0, delta, delta - 2, delta + 2, 15, ratio, 0.9) for e in qwen.EFFORTS]

    runs = {"step-10": settings(1.0, 0.7), "step-20": settings(2.0, 0.7 + 1e-13), "step-30": settings(2.0, 0.7),
            "step-40": settings(3.0, 0.9)}
    out = select.select(runs, "compression")
    assert (out["chosen"], out["tied"]) == ("step-20", ["step-30"])
    # At exactly tie_points below the best mean a checkpoint is still in: 3.1 - 1.5 is 1.6 in floats or not.
    edge = {"hi": settings(3.1, 0.9), "lo": settings(1.6, 0.5), "below": settings(1.59, 0.4)}
    assert select.select(edge, "compression")["chosen"] == "lo"


@pytest.mark.parametrize("mode", qwen.MODES)
def test_names_that_give_the_same_step_number_do_not_tie_on_the_listing_order(mode):
    level = [select.Setting("tb", e, 20, 1.0, 1.0, -1.0, 3.0, 15, 0.8, 0.9) for e in qwen.EFFORTS]
    names = ["step-100", "step-90", "step-090", "step-0090"]
    results = [select.select(dict.fromkeys(order, level), mode) for order in itertools.permutations(names)]
    assert {(r["chosen"], *r["tied"]) for r in results} == {("step-0090", "step-090", "step-90", "step-100")}


@pytest.mark.parametrize("mode", qwen.MODES)
def test_a_name_without_a_number_never_counts_as_the_earliest_step(mode):
    level = [select.Setting("tb", e, 20, 1.0, 1.0, -1.0, 3.0, 15, 0.7, 0.9) for e in qwen.EFFORTS]
    for order in itertools.permutations(["final", "step-140", "step-90", "best"]):
        out = select.select({name: level for name in order}, mode)
        assert (out["chosen"], out["tied"]) == ("step-90", ["step-140", "best", "final"])


@pytest.mark.parametrize("mode", qwen.MODES)
@pytest.mark.parametrize("field", ["delta", "lo", "hi", "token_ratio", "tool_ratio"])
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_a_checkpoint_with_a_value_that_is_not_finite_is_never_chosen(mode, field, bad):
    """NaN passed every limit. Then it won, vanished or raised, depending on the order of the results."""
    fields = dict(benchmark="tb", tasks=20, coverage=1.0, delta=1.0, lo=-1.0, hi=3.0, shared=15, token_ratio=0.7, tool_ratio=0.9)
    good = [select.Setting(effort=e, **fields) for e in qwen.EFFORTS]
    broken = [*good[:2], select.Setting(effort="xhigh", **fields | {field: bad})]
    for order in (("step-10", "step-20"), ("step-20", "step-10")):
        out = select.select({name: {"step-10": broken, "step-20": good}[name] for name in order}, mode)
        assert (out["chosen"], out["tied"]) == ("step-20", [])
        assert out["candidates"]["step-10"]["refused"] == ["tb/xhigh: a measured value is not finite"]
    assert select.select({"step-10": broken}, mode)["chosen"] is None


@pytest.mark.parametrize("damage", ["count", "nesting"])
def test_input_the_selector_cannot_compute_exits_2_not_1(tmp_path, capsys, damage):
    """A traceback exits 1, which this command defines as "no checkpoint is eligible"."""
    rows = [dict(row, output_tokens=10**400) for policy in ("base", "step-10") for row in _solved_rows(policy, [3, 3])]
    path = tmp_path / "attempts.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)) if damage == "count" else "[" * 100_000 + "]" * 100_000)
    assert select.main(["--attempts", str(path), "--mode", "capability"]) == 2
    assert "gen7_checkpoint_select: " in capsys.readouterr().err


def test_a_limit_met_exactly_is_not_failed_by_rounding():
    def setting(**change):
        fields = dict(benchmark="tb", effort="low", tasks=20, coverage=1.0, delta=1.0, lo=-1.0, hi=3.0, shared=15,
                      token_ratio=0.8, tool_ratio=0.8) | change
        return [select.Setting(**fields)]

    noise = 1e-13
    assert not select.refusals(setting(delta=-5.0 - noise, lo=-9.0, hi=0.0), "capability", 5.0, 0.9)
    assert not select.refusals(setting(hi=-noise), "capability", 5.0, 0.9)
    assert select.refusals(setting(delta=-5.01, lo=-9.0), "capability", 5.0, 0.9)
    assert select.refusals(setting(hi=-0.01), "capability", 5.0, 0.9)
    # Spending the same is not a saving, also when the quotient comes out one ulp under 1.
    for name in ("token_ratio", "tool_ratio"):
        assert select.refusals(setting(**{name: 1.0 - 1e-16}), "compression", 5.0, 0.9)
        assert not select.refusals(setting(**{name: 0.999}), "compression", 5.0, 0.9)


# --- Oh My Pi preset -------------------------------------------------------------------------


def test_every_role_of_the_preset_asks_for_a_trained_effort_and_the_serve_command_matches():
    import yaml

    preset = ROOT / "configs/omp-qwen4-multi-effort"
    (provider, spec), = yaml.safe_load((preset / "models.yml").read_text())["providers"].items()
    model, = spec["models"]
    (_, roles), = yaml.safe_load((preset / "config.yml").read_text())["modelPresets"].items()
    # `plan` too: an effort outside the trained three reaches the adapter as a value it never saw.
    for role, selector in roles["modelRoles"].items():
        target, effort = selector.rsplit(":", 1)
        assert target == f"{provider}/{model['id']}" and effort in qwen.EFFORTS, role
    assert {"smol", "default", "slow", "plan"} <= set(roles["modelRoles"])
    assert set(model["thinking"]["efforts"]) == set(qwen.EFFORTS)
    # The documented server must serve this adapter name, rank and context.
    doc = (ROOT / "docs/gated-erl-gen7.md").read_text()
    serve = doc[doc.index("vllm serve"):doc.index("omp --config")]
    assert f"--lora-modules {model['id']}=" in serve
    assert f"--max-lora-rank {CFG['rank']} " in serve
    assert f"--max-model-len {model['contextWindow']}" in serve
    assert f"--preset {next(iter(yaml.safe_load((preset / 'config.yml').read_text())['modelPresets']))}" in doc
    # A reply may use the largest trained token budget and still fit the window.
    largest = max(tokens for mode in qwen.MODES for tokens, _ in CFG[mode]["budgets"].values())
    assert largest <= model["maxTokens"] < model["contextWindow"]
