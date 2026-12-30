"""Non-finite rewards and the NaN guards of the GRPO stack: properties and stress.

Each module refuses the bad inputs its own tests list. These ask it of the whole path, with
seeded random inputs: can a reward, an advantage or a log-prob that is NaN or infinite, or a
finite one large enough to overflow, become an update?

    rewards -> advantages     delight, sid1_rlvr_guards, gated_erl, prob_weighted_grpo
    advantages -> loss        reverse_kl_grpo, gated_erl.masked_grpo_loss, gen7_qwen4 (WB #331)
    loss receipt -> scale     reverse_kl_grpo.ReverseKLGuard
    trained parameters        a plain model, or zero-init ESC on a frozen one (WB #330)

The rule every test holds a function to: it returns finite numbers or it raises ValueError.
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import delight  # noqa: E402
import esc_skip as es  # noqa: E402
import gated_erl as erl  # noqa: E402
import gen7_qwen4 as g7  # noqa: E402
import prob_weighted_grpo as pwg  # noqa: E402
import reinforce_k  # noqa: E402
import reverse_kl_grpo as rkl  # noqa: E402
import sid1_rlvr_guards as sid1  # noqa: E402
import team_rl  # noqa: E402
from test_esc_skip import LoopedLM  # noqa: E402

NAN, INF = math.nan, math.inf
NON_FINITE = [NAN, INF, -INF]

# One group of rewards in, one list of advantages out. The first three divide by the spread.
NORMALIZERS = {
    "delight": lambda rewards, **kw: delight.group_advantages(rewards, **kw)[0].tolist(),
    "gated_erl": lambda rewards, **kw: list(erl.group_relative_advantages(rewards, **kw)),
    "prob_weighted": lambda rewards, **kw: pwg.grpo_advantages(rewards, **kw),
    "sid1": lambda rewards, **kw: sid1.dr_grpo_advantages(rewards, **kw)[0].tolist(),
}
STANDARDIZED = ["delight", "gated_erl", "prob_weighted"]


def finite(values) -> bool:
    return bool(torch.isfinite(torch.as_tensor(values, dtype=torch.float64)).all())


def ordinary_rewards(rng: random.Random, size: int) -> list[float]:
    """What a verifier and a shaping term produce: passes near 1, fails at 0, some ties."""
    return [rng.choice([0.0, 0.0, 1.0, round(rng.uniform(0.8, 1.2), 3)]) for _ in range(size)]


# ---- rewards -> advantages ------------------------------------------------------------------

@pytest.mark.parametrize("name", NORMALIZERS)
@pytest.mark.parametrize("bad", NON_FINITE)
def test_a_non_finite_reward_is_refused_wherever_it_sits(name, bad):
    rng = random.Random(f"{name}:{bad}")
    for _ in range(60):
        rewards = ordinary_rewards(rng, rng.randint(1, 16))
        for index in rng.sample(range(len(rewards)), rng.randint(1, len(rewards))):
            rewards[index] = bad
        with pytest.raises(ValueError):
            NORMALIZERS[name](rewards)


EDGE_GROUPS = [
    [3e38, 3e38, 0.0, 0.0],        # finite in float32; their sum is not
    [-3e38, 3e38],
    [1.7e308, 1.7e308, 0.0, 0.0],  # finite in float64; their sum is not
    [1e200, 0.0, 0.0, 0.0],        # the squared distance to the mean overflows
    [1e20, 0.0, 0.0, 0.0],
    [1e-30, 0.0, 0.0, 0.0],
    [5e-324, 0.0],
    [1e30] * 4,
    [3e38] * 4,
]


@pytest.mark.parametrize("name", NORMALIZERS)
def test_finite_rewards_give_finite_advantages_or_a_refusal(name):
    """No reward, however large, comes out as NaN or as an error the trainer does not expect."""
    rng = random.Random(name)
    groups = list(EDGE_GROUPS)
    for _ in range(400):
        scale = 10.0 ** rng.uniform(-40, rng.choice([30, 308]))
        groups.append([rng.choice([0.0, 1.0, -1.0, rng.random()]) * scale for _ in range(rng.randint(1, 12))])
    accepted = refused = 0
    for rewards in groups:
        try:
            advantages = NORMALIZERS[name](rewards)
        except ValueError:
            refused += 1
            continue
        assert finite(advantages) and len(advantages) == len(rewards), rewards
        accepted += 1
    assert accepted > 100 and refused > 0


@pytest.mark.parametrize("name", STANDARDIZED)
def test_a_group_with_a_spread_never_comes_out_as_all_zeros(name):
    """Zeros are finite, so the test above passes them. At 1e154 the squares are finite and their
    sum is not: the scale was infinite and a group with winners and losers trained nothing."""
    for size in (1e30, 1e100, 1e153, 1e154, 1.3e154, 1e160):
        for rewards in ([size, -size] * 2, [size, 0.0, 0.0, size, 0.0], [size] + [0.0] * 15):
            try:
                assert any(NORMALIZERS[name](rewards)), rewards
            except ValueError:
                pass


@pytest.mark.parametrize("name", STANDARDIZED)
def test_standardized_advantages_stay_inside_the_bound_of_the_group_size(name):
    """No value lies more than sqrt(n - 1) population standard deviations from the mean. With
    the advantages bounded, so is the gradient of a loss that is linear in them."""
    rng = random.Random(name)
    for _ in range(300):
        size = rng.randint(1, 16)
        rewards = ordinary_rewards(rng, size) if rng.random() < 0.7 else [rng.uniform(-5, 5) for _ in range(size)]
        advantages = NORMALIZERS[name](rewards)
        assert max(map(abs, advantages)) <= math.sqrt(size - 1) + 1e-4, rewards
        assert abs(sum(advantages)) <= 1e-4 * size, rewards
        if max(rewards) == min(rewards):
            assert not any(advantages), rewards


def test_the_normalizers_agree_on_ordinary_rewards():
    rng = random.Random(5)
    for _ in range(200):
        rewards = ordinary_rewards(rng, rng.randint(2, 16))
        first, *others = (NORMALIZERS[name](rewards) for name in STANDARDIZED)
        for other in others:
            assert other == pytest.approx(first, rel=1e-3, abs=1e-4), rewards
        centered = NORMALIZERS["sid1"](rewards)
        assert [a > 0 for a in centered] == [a > 0 for a in first], rewards


@pytest.mark.parametrize("name", NORMALIZERS)
@pytest.mark.parametrize("eps", [NAN, INF, -INF, -1.0, -1e-6])
def test_an_eps_that_is_not_a_small_positive_number_is_refused(name, eps):
    """NaN gave NaN advantages, a negative eps flipped their sign, infinity made every group a tie."""
    for rewards in ([1.0, 0.0, 0.0, 0.0], [1.0] * 4):
        with pytest.raises(ValueError, match="eps"):
            NORMALIZERS[name](rewards, eps=eps)


@pytest.mark.parametrize("name", NORMALIZERS)
def test_an_eps_of_zero_never_divides_a_tie_by_zero(name):
    for rewards in ([1.0, 0.0, 0.0, 0.0], [1.0] * 4, [0.0] * 4):
        try:
            assert finite(NORMALIZERS[name](rewards, eps=0.0))
        except ValueError as refused:
            assert "eps" in str(refused)


ROW = {"reward": 1.0, "n_tokens": 6, "mean_log_prob": -0.5}


@pytest.mark.parametrize("field, bad", [
    *[("reward", bad) for bad in (NAN, INF, -INF, "nan", "inf", None, 1e200)],
    *[("n_tokens", bad) for bad in (NAN, INF, 6.0, True, -1, None, "6")],
    *[("mean_log_prob", bad) for bad in (NAN, INF, -INF, 0.5, None)],
])
def test_prob_weighted_advantages_refuse_a_row_they_cannot_weigh(field, bad):
    group = [dict(ROW), dict(ROW, reward=0.0, n_tokens=9), dict(ROW, n_tokens=3)]
    for index in range(len(group)):
        rows = [dict(row) for row in group]
        rows[index][field] = bad
        with pytest.raises(ValueError):
            pwg.prob_weighted_advantages(rows)


def test_prob_weighted_advantages_are_finite_and_only_ever_add_to_a_pass():
    rng = random.Random(11)
    for _ in range(300):
        group = [{"reward": rng.choice([0.0, 1.0, rng.uniform(0.8, 1.2)]), "n_tokens": rng.randint(0, 4000),
                  "mean_log_prob": -rng.choice([0.0, 1e-9, rng.uniform(0, 3), rng.uniform(0, 700), 1e300])}
                 for _ in range(rng.randint(1, 12))]
        shaped, receipt = pwg.prob_weighted_advantages(group)
        plain = pwg.grpo_advantages([row["reward"] for row in group])
        assert finite(shaped) and finite([receipt["adv_mean"], receipt["gate"], receipt["accuracy"]])
        for row, with_boost, without in zip(group, shaped, plain):
            boost = with_boost - without
            assert 0 <= boost <= pwg.LENGTH_COEF + 1e-9
            assert row["reward"] > 0 or boost == 0


# ---- advantages + log-probs -> loss ---------------------------------------------------------

def reverse_kl_batch(rng: torch.Generator):
    rows, width = (int(torch.randint(low, 9, (1,), generator=rng)) for low in (1, 2))
    mask = torch.arange(width) < torch.randint(1, width, (rows, 1), generator=rng)
    old = -3 * torch.rand(rows, width, generator=rng)
    fields = {"policy_logp": (old + 0.2 * torch.randn(rows, width, generator=rng)).requires_grad_(),
              "old_logp": old, "ref_logp": old - 0.3 * torch.rand(rows, width, generator=rng),
              "advantages": torch.randn(rows, width, generator=rng)}
    return fields, mask


def loss_and_gradient(fields, mask, **knobs):
    loss, receipt = rkl.grpo_reverse_kl_loss(**fields, mask=mask, **knobs)
    return loss, torch.autograd.grad(loss, fields["policy_logp"])[0], receipt


def test_the_reverse_kl_loss_and_its_gradient_are_finite_or_it_refuses():
    """One bad value on a counted token, in any of the four inputs."""
    rng = torch.Generator().manual_seed(3)
    picker = random.Random(3)
    outcomes = {"finite": 0, "refused": 0}
    for _ in range(600):
        fields, mask = reverse_kl_batch(rng)
        name = picker.choice(sorted(fields))
        bad = picker.choice([NAN, INF, -INF, 3e38, -3e38, 1e30, -1e30])
        row, column = picker.choice(mask.nonzero().tolist())
        with torch.no_grad():
            fields[name][row, column] = bad
        try:
            loss, gradient, receipt = loss_and_gradient(fields, mask, beta=picker.choice([0.0, 0.04, 1.0]))
        except ValueError:
            outcomes["refused"] += 1
            continue
        assert not math.isnan(bad), name
        assert finite(loss) and finite(gradient) and finite(list(receipt.values())), (name, bad)
        assert rkl.ReverseKLGuard().check(receipt["mean_kl"]).scale in (0.0, rkl.DEFAULT_DAMPEN, 1.0)
        outcomes["finite"] += 1
    assert min(outcomes.values()) > 50, outcomes


@pytest.mark.parametrize("name", ["policy_logp", "old_logp", "ref_logp"])
def test_the_reverse_kl_loss_refuses_a_log_prob_of_plus_infinity(name):
    """The clamp made a finite loss of it. In old_logp mean_kl was normal too, so the guard passed it."""
    fields, mask = reverse_kl_batch(torch.Generator().manual_seed(12))
    row, column = mask.nonzero()[0].tolist()
    with torch.no_grad():
        fields[name][row, column] = INF
    with pytest.raises(ValueError, match=f"{name} is not finite"):
        rkl.grpo_reverse_kl_loss(**fields, mask=mask)


@pytest.mark.parametrize("name", ["logp", "old_logp"])
@pytest.mark.parametrize("rollout", [0, 1])  # one that passed and one that failed
def test_the_gen7_loss_refuses_a_log_prob_of_plus_infinity(name, rollout):
    """In old_logp it gave a ratio of 0, and a loss that looks like any other."""
    shape = (len(g7.EFFORTS), 8, 4)
    fields = {"logp": torch.full(shape, -1.0), "old_logp": torch.full(shape, -1.0)}
    passed = torch.zeros(shape[:2], dtype=torch.bool)
    passed[:, 0] = True
    mask, tools = torch.ones(shape, dtype=torch.bool), torch.ones(shape[:2])
    assert finite(g7.grpo_loss(gen7_config(), "capability", **fields, mask=mask, passed=passed, tools=tools))
    fields[name][0, rollout, 0] = INF
    with pytest.raises(ValueError, match="non-finite probability ratio"):
        g7.grpo_loss(gen7_config(), "capability", **fields, mask=mask, passed=passed, tools=tools)
    mask[0, rollout, 0] = False  # the same value in padding is not read
    assert finite(g7.grpo_loss(gen7_config(), "capability", **fields, mask=mask, passed=passed, tools=tools))


@pytest.mark.parametrize("count", ["tokens", "tools"])
@pytest.mark.parametrize("bad", [NAN, -INF, -1.0])
def test_the_gen7_rewards_refuse_a_count_that_is_nan_or_negative(count, bad):
    counts = {name: torch.ones(len(g7.EFFORTS), 8) for name in ("tokens", "tools")}
    counts[count][1, 3] = bad
    with pytest.raises(ValueError, match="counts must be finite and at least 0"):
        g7.rewards(gen7_config(), "capability", torch.ones(len(g7.EFFORTS), 8, dtype=torch.bool), **counts)


POLICY_LOSSES = {
    "delight": delight.pg_loss,
    "delight-gated": lambda logp, adv, keep_mask=None: delight.dg_pg_loss(logp, adv, keep_mask=keep_mask),
    "cispo": lambda logp, adv, keep_mask=None: team_rl.cispo_pg_loss(logp, logp, adv, keep_mask=keep_mask),
    "reinforce-k": lambda logp, adv, keep_mask=None: reinforce_k.reinforce_k_loss(logp, logp.detach(), adv, keep_mask),
}


@pytest.mark.parametrize("name", POLICY_LOSSES)
@pytest.mark.parametrize("bad_advantage, bad_logp", [(NAN, -1.0), (INF, -1.0), (-INF, -1.0), (0.0, -INF), (0.5, NAN)])
@pytest.mark.parametrize("dropped", [False, True])
def test_a_policy_loss_is_finite_or_it_refuses(name, bad_advantage, bad_logp, dropped):
    """These returned NaN or inf. Dropping the rollout does not help: 0 * nan is nan."""
    keep = torch.tensor([True, True, False]) if dropped else None
    advantages = torch.tensor([0.5, -0.5, 0.25])
    assert finite(POLICY_LOSSES[name](torch.full((3,), -1.0), advantages, keep_mask=keep))
    advantages[2] = bad_advantage
    with pytest.raises(ValueError, match="loss is not finite"):
        POLICY_LOSSES[name](torch.tensor([-1.0, -1.0, bad_logp]), advantages, keep_mask=keep)


def test_the_reverse_kl_loss_reads_nothing_under_the_mask():
    """Every uncounted position of every input holds garbage at once."""
    rng = torch.Generator().manual_seed(4)
    picker = random.Random(4)
    for _ in range(200):
        fields, mask = reverse_kl_batch(rng)
        beta = picker.choice([0.0, 0.04, 1.0])
        loss, gradient, receipt = loss_and_gradient(fields, mask, beta=beta)
        junk = torch.tensor([picker.choice([NAN, INF, -INF, 3e38, -3e38]) for _ in range(mask.numel())]).view_as(mask)
        dirty = {name: torch.where(mask, tensor.detach(), junk) for name, tensor in fields.items()}
        dirty["policy_logp"].requires_grad_()
        dirty_loss, dirty_gradient, dirty_receipt = loss_and_gradient(dirty, mask, beta=beta)
        assert torch.equal(dirty_loss, loss) and torch.equal(dirty_gradient, gradient)
        assert dirty_receipt == receipt
        assert not dirty_gradient[~mask].any()


def test_at_the_rollout_policy_the_gradient_is_no_larger_than_the_largest_advantage():
    """Step 0 of offline GRPO: policy, rollout policy and reference agree, so every ratio is 1
    and the KL term is flat. The summed gradient is then the token mean of |advantage|."""
    rng = torch.Generator().manual_seed(6)
    for _ in range(200):
        fields, mask = reverse_kl_batch(rng)
        rewards = torch.rand(mask.shape[0], generator=rng).tolist()
        advantages, _ = delight.group_advantages(rewards)
        fields["advantages"] = advantages[:, None].expand(mask.shape).clone()
        fields["old_logp"] = fields["ref_logp"] = fields["policy_logp"].detach().clone()
        _, gradient, receipt = loss_and_gradient(fields, mask, beta=1.0)
        assert receipt["mean_kl"] == 0.0
        assert gradient.abs().sum() <= advantages.abs().max() + 1e-5
        assert gradient.abs().sum() <= math.sqrt(mask.shape[0] - 1) + 1e-5


def test_the_masked_grpo_loss_is_finite_or_it_refuses():
    """Finite advantages near the float32 limit used to give a loss of inf or NaN."""
    rng = torch.Generator().manual_seed(8)
    picker = random.Random(8)
    outcomes = {"finite": 0, "refused": 0}
    for _ in range(300):
        rows, width, vocab = (int(torch.randint(1, 6, (1,), generator=rng)) + 1 for _ in range(3))
        logits = (torch.randn(rows, width, vocab, generator=rng) * picker.choice([1.0, 30.0])).requires_grad_()
        labels = torch.randint(0, vocab, (rows, width), generator=rng)
        trained = torch.randint(0, 2, (rows, width), generator=rng)
        advantages = [picker.choice([-1.0, 1.0]) * 10.0 ** picker.uniform(-30, 38.5) for _ in range(rows)]
        if picker.random() < 0.15:
            advantages[picker.randrange(rows)] = picker.choice(NON_FINITE)
        try:
            loss = erl.masked_grpo_loss(logits, labels, trained, advantages=advantages)
        except erl.GatedErlError:
            outcomes["refused"] += 1
            continue
        assert finite(advantages) and finite(loss), advantages
        assert finite(torch.autograd.grad(loss, logits)[0])
        outcomes["finite"] += 1
    assert min(outcomes.values()) > 30, outcomes


@pytest.mark.parametrize("advantages", [[1e38, 1e38], [3e38, -3e38], [-2e38, -2e38]])
def test_the_masked_grpo_loss_refuses_advantages_that_overflow_its_sum(advantages):
    logits, labels = torch.zeros(2, 4, 7), torch.zeros(2, 4, dtype=torch.long)
    with pytest.raises(erl.GatedErlError, match="not finite"):
        erl.masked_grpo_loss(logits, labels, torch.ones(2, 4, dtype=torch.long), advantages=advantages)


# ---- the Gen-7 reward (WB #331) -------------------------------------------------------------

def gen7_config(budget=(64, 4)):
    return {"group_size": 8, "effort_weight_cap": 4.0,
            "capability": {"budgets": {effort: list(budget) for effort in g7.EFFORTS}}}


@pytest.mark.parametrize("budget", [(64, 0), (0, 4), (-64, 4), (64, -4), (NAN, 4), (64, NAN), (-INF, 4)])
def test_the_gen7_reward_refuses_a_budget_that_is_not_positive(budget):
    """`validate` refuses these, but a config can reach the loss without it. A negative budget
    paid for more tokens and more tool calls, and a tool budget of 0 only failed on 0 calls."""
    shape = (len(g7.EFFORTS), 8)
    passed = torch.ones(shape, dtype=torch.bool)
    tokens, tools = torch.full(shape, 5), torch.full(shape, 2)
    with pytest.raises(ValueError, match="budgets must be positive"):
        g7.rewards(gen7_config(budget), "capability", passed, tokens, tools)
    mask = torch.ones(*shape, 5, dtype=torch.bool)
    with pytest.raises(ValueError, match="budgets must be positive"):
        g7.grpo_loss(gen7_config(budget), "capability", torch.zeros(*shape, 5), torch.zeros(*shape, 5),
                     mask, passed, tools)


def test_the_gen7_reward_is_bounded_for_any_count_and_zero_for_a_fail():
    rng = torch.Generator().manual_seed(12)
    shape = (len(g7.EFFORTS), 8)
    for _ in range(200):
        passed = torch.rand(shape, generator=rng) < 0.5
        tokens = torch.randint(1, 2 ** 40, shape, generator=rng)
        tools = torch.randint(0, 2 ** 40, shape, generator=rng).float()
        tools[torch.rand(shape, generator=rng) < 0.3] = 0.0
        reward = g7.rewards(gen7_config(), "capability", passed, tokens, tools)
        assert finite(reward)
        assert not reward[~passed].any()
        assert ((reward[passed] >= 0.8) & (reward[passed] <= 1.2)).all()
    # an infinite count is refused outright: clamping it would hide it
    tools[0, 0] = INF
    with pytest.raises(ValueError, match="counts must be finite and at least 0"):
        g7.rewards(gen7_config(), "capability", passed, tokens, tools)


# ---- loss receipt -> update scale -----------------------------------------------------------

def test_the_guard_never_scales_an_update_up_and_never_judges_a_kl_that_is_not_a_number():
    rng = random.Random(13)
    for _ in range(200):
        budget = 10.0 ** rng.uniform(-12, 3)
        guard = rkl.ReverseKLGuard(kl_budget=budget, kl_hard=budget * rng.uniform(1.001, 100), dampen=rng.random())
        drifts = sorted([0.0, guard.kl_budget, guard.kl_hard, math.nextafter(guard.kl_hard, 0.0), 1e30,
                         *(10.0 ** rng.uniform(-15, 6) for _ in range(20))])
        verdicts = [guard.check(drift) for drift in drifts]
        scales = [verdict.scale for verdict in verdicts]
        assert scales == sorted(scales, reverse=True) and set(scales) <= {1.0, guard.dampen, 0.0}
        for drift, verdict in zip(drifts, verdicts):
            assert verdict.killed == (drift >= guard.kl_hard) and verdict.tripped == (drift > guard.kl_budget)
            assert verdict.killed == (verdict.scale == 0.0) or guard.dampen == 0.0
        for bad in (NAN, INF, -INF, -1e-12, torch.tensor(NAN), torch.tensor(INF)):
            with pytest.raises(ValueError, match="mean_kl"):
                guard.check(bad)


@pytest.mark.parametrize("field", ["kl_budget", "kl_hard", "dampen"])
@pytest.mark.parametrize("bad", [NAN, INF, -1.0])
def test_a_guard_whose_limits_were_set_to_nonsense_refuses_to_judge(field, bad):
    """The limits are plain attributes, so a schedule can assign them. With a NaN budget the
    guard passed a mean KL of 1e9 at full scale, and a NaN `dampen` became the scale."""
    guard = rkl.ReverseKLGuard()
    assert guard.check(1e9).killed
    setattr(guard, field, bad)
    for drift in (0.0, 1.0, 1e9):
        with pytest.raises(ValueError):
            guard.check(drift)


# ---- end to end: a bad reward never becomes an update ---------------------------------------

PROMPT = [5, 2, 7, 1]
ROLLOUTS = ([3, 3, 9, 4, 6, 6], [4, 4, 4, 8], [6, 1, 6, 1, 9], [2, 2, 5])


class TinyLM(torch.nn.Module):
    def __init__(self, vocab=12, width=8):
        super().__init__()
        torch.manual_seed(11)
        self.embed = torch.nn.Embedding(vocab, width)
        self.head = torch.nn.Linear(width, vocab)

    def forward(self, input_ids):
        return self.head(torch.tanh(self.embed(input_ids)))


def plain_policy():
    model = TinyLM()
    return model, list(model.parameters()), None


def esc_policy():
    model = LoopedLM(streams=2)
    model.requires_grad_(False)
    esc = es.attach(model)
    return (lambda ids: model(input_ids=ids).logits), list(esc.parameters()), esc


def batch():
    """One prompt and its sampled completions, padded, and the mask of completion tokens."""
    width = len(PROMPT) + max(map(len, ROLLOUTS))
    ids = torch.zeros(len(ROLLOUTS), width, dtype=torch.long)
    mask = torch.zeros(len(ROLLOUTS), width - 1, dtype=torch.bool)
    for row, completion in enumerate(ROLLOUTS):
        ids[row, : len(PROMPT) + len(completion)] = torch.tensor(PROMPT + list(completion))
        mask[row, len(PROMPT) - 1: len(PROMPT) - 1 + len(completion)] = True
    return ids, mask


def token_log_probs(forward, ids, mask):
    """Log-prob of each next token, -inf under the mask as a collator leaves it."""
    logp = forward(ids)[:, :-1].float().log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    return logp.masked_fill(~mask, -INF)


def guarded_step(forward, parameters, advantages, lr=0.3):
    """One offline GRPO step as a trainer wires it: loss, guard, scaled update."""
    ids, mask = batch()
    with torch.no_grad():
        rollout = token_log_probs(forward, ids, mask)
    per_token = torch.as_tensor(advantages, dtype=torch.float32)[:, None].expand(mask.shape)
    loss, receipt = rkl.grpo_reverse_kl_loss(
        token_log_probs(forward, ids, mask), rollout, rollout, per_token.masked_fill(~mask, NAN), mask)
    verdict = rkl.ReverseKLGuard().check(receipt["mean_kl"])
    optimizer = torch.optim.SGD(parameters, lr=lr)
    optimizer.zero_grad(set_to_none=True)
    (loss * verdict.scale).backward()
    optimizer.step()


@pytest.mark.parametrize("policy", [plain_policy, esc_policy])
@pytest.mark.parametrize("name", NORMALIZERS)
@pytest.mark.parametrize("bad", NON_FINITE)
def test_a_non_finite_reward_never_becomes_an_update(policy, name, bad):
    forward, parameters, esc = policy()
    before = [p.detach().clone() for p in parameters]
    for index in (0, len(ROLLOUTS) - 1):
        rewards = [1.0, 0.0, 0.0, 0.0]
        rewards[index] = bad
        with pytest.raises(ValueError):
            guarded_step(forward, parameters, NORMALIZERS[name](rewards))
        assert all(torch.equal(now, kept) for now, kept in zip(parameters, before))
        assert esc is None or esc.is_zero()
    # The same step with a reward it can use does train, so the refusals above are not vacuous.
    guarded_step(forward, parameters, NORMALIZERS[name]([1.0, 0.0, 0.0, 0.0]))
    assert any(not torch.equal(now, kept) for now, kept in zip(parameters, before))
    assert all(finite(p) for p in parameters)
    assert esc is None or not esc.is_zero()


@pytest.mark.parametrize("policy", [plain_policy, esc_policy])
@pytest.mark.parametrize("bad", [*NON_FINITE, 3e38])
def test_a_bad_advantage_that_skipped_the_normalizer_is_stopped_by_the_loss(policy, bad):
    """A trainer may pass raw rewards as advantages. The loss is the last check before the update."""
    forward, parameters, esc = policy()
    before = [p.detach().clone() for p in parameters]
    for index in (0, len(ROLLOUTS) - 1):
        advantages = [1.5, -0.5, -0.5, -0.5]
        advantages[index] = bad
        with pytest.raises(ValueError):
            guarded_step(forward, parameters, advantages)
        ids, mask = batch()
        with pytest.raises(erl.GatedErlError):
            erl.masked_grpo_loss(forward(ids)[:, :-1], ids[:, 1:], mask.long(),
                                 advantages=[2 * a for a in advantages])
    assert all(torch.equal(now, kept) for now, kept in zip(parameters, before))
    assert esc is None or esc.is_zero()


def test_an_esc_that_took_a_nan_update_cannot_be_saved_or_trained_on(tmp_path):
    """What happens after a trainer without these checks has written NaN into ESC: the damage
    cannot be saved, the next loss refuses its log-probs, and the base model is untouched."""
    forward, parameters, esc = esc_policy()
    ids, mask = batch()
    with torch.no_grad(), esc.disabled():
        base = token_log_probs(forward, ids, mask)
    optimizer = torch.optim.SGD(parameters, lr=0.1)
    esc.alpha.grad = torch.full_like(esc.alpha, NAN)
    optimizer.step()
    assert not esc.is_zero() and not finite(esc.alpha)

    with pytest.raises(es.Refused, match="not finite"):
        esc.save(tmp_path / "esc")
    assert not (tmp_path / "esc").exists()
    with pytest.raises(ValueError, match="not finite"):
        guarded_step(forward, parameters, [1.5, -0.5, -0.5, -0.5])
    with torch.no_grad(), esc.disabled():
        assert torch.equal(token_log_probs(forward, ids, mask), base) and finite(base[mask])
