"""Closed-loop training through the WB #331 multi-effort loss, then through the checkpoint selector.

The other tests check one step. Here a small policy samples its own rollouts, is graded, and
takes many steps. It has one shared table plus one row per effort, as one adapter sees one
instruction per effort. A rollout is a run of thoughts and tool calls that ends with an answer.
The answer is right if the rollout had as many thoughts as its task needs, 2 to 6, which the
policy is not told. So thinking for longer than 6 is waste, and for less loses tasks.

The seeds below are not special: the seeded tests also pass on 40 others.
"""
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gen7_checkpoint_select as select  # noqa: E402
import gen7_qwen4 as qwen  # noqa: E402
from gen7_dryrun import load_config  # noqa: E402

PRESET = load_config(ROOT / "configs/gen7-selfforge-35b.yaml")["qwen4_lora"]
THINK, TOOL, ANSWER = range(3)
GROUP, LONGEST, HARDEST = PRESET["group_size"], 32, 6


@pytest.fixture(autouse=True)
def one_thread():
    """The tensors are tiny: more threads only wait for each other."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def small(**changes):
    """The shipped preset with token budgets of 8, 12 to 16 and 24 to 32, and 6 tool calls."""
    cfg = {**PRESET, **changes}
    for mode in qwen.MODES:
        budgets = {e: [tokens // 1024, 6] for e, (tokens, _) in PRESET[mode]["budgets"].items()}
        cfg[mode] = {**PRESET[mode], "budgets": budgets}
    return cfg


class Policy(torch.nn.Module):
    """Starts out answering at random times: later the higher the effort, and often too early."""

    def __init__(self):
        super().__init__()
        self.shared = torch.nn.Parameter(torch.zeros(LONGEST, 3))
        rows = torch.tensor([[0.0, -1.5, -1.5], [0.0, -1.5, -2.0], [0.0, -1.5, -2.5]])
        self.effort = torch.nn.Parameter(rows[:, None].repeat(1, LONGEST, 1))

    def logp(self):
        return (self.shared + self.effort).log_softmax(-1)


def rollouts(policy, tasks, rng, per_task=GROUP, need=None):
    """Tokens, mask, passes and tool calls, as [task, effort, rollout, token] and [task, effort, rollout]."""
    with torch.no_grad():
        p = policy.logp().exp().reshape(-1, 3)
    draws = torch.multinomial(p, per_task * tasks, replacement=True, generator=rng)
    tokens = draws.view(3, LONGEST, tasks, per_task).permute(2, 0, 3, 1)
    if need is None:
        need = torch.randint(2, HARDEST + 1, (tasks, 1, 1), generator=rng)
    answer = tokens == ANSWER
    mask = answer.cumsum(-1) - answer.long() == 0
    passed = answer.any(-1) & (((tokens == THINK) & mask).sum(-1) >= need)
    return tokens, mask, passed, ((tokens == TOOL) & mask).sum(-1)


def train(policy, steps, *, mode="compression", cfg=None, seed=0, lr=10.0, judge=None, save_every=None):
    """On-policy steps of eight tasks each. Returns the saved copies of the policy by step."""
    cfg, rng = cfg or small(), torch.Generator().manual_seed(seed)
    opt = torch.optim.SGD(policy.parameters(), lr=lr)
    effort, position = torch.arange(3)[:, None, None], torch.arange(LONGEST)
    saved = {}
    for step in range(1, steps + 1):
        tokens, mask, passed, tools = rollouts(policy, 8, rng)
        graded = judge(passed) if judge else passed
        old = policy.logp().detach()
        opt.zero_grad()
        for i in range(len(tokens)):
            logp = policy.logp()[effort, position, tokens[i]]
            qwen.grpo_loss(cfg, mode, logp, old[effort, position, tokens[i]], mask[i], graded[i], tools[i],
                           step_tokens=mask.sum((0, 2, 3))).backward()
        opt.step()
        if save_every and step % save_every == 0:
            copy = Policy()
            copy.load_state_dict(policy.state_dict())
            saved[step] = copy
    return saved


def measure(policy, seed=99):
    """Solve rate, rollout length and tool calls at each effort."""
    _, mask, passed, tools = rollouts(policy, 1000, torch.Generator().manual_seed(seed), per_task=4)
    return (passed.float().mean((0, 2)), mask.sum(-1).float().mean((0, 2)), tools.float().mean((0, 2)))


def attempts(name, policy, seed, tasks=100):
    """Three graded attempts per task, in the format the selector reads. Every policy gets the same tasks."""
    need = 2 + torch.arange(tasks).view(-1, 1, 1) % (HARDEST - 1)
    _, mask, passed, tools = rollouts(policy, tasks, torch.Generator().manual_seed(seed), per_task=3, need=need)
    length = mask.sum(-1)
    return [json.dumps({"policy": name, "benchmark": "toy", "effort": effort, "task_id": f"t{t}", "attempt": a,
                        "solved": bool(passed[t, e, a]), "output_tokens": int(length[t, e, a]),
                        "tool_calls": int(tools[t, e, a])})
            for t in range(tasks) for e, effort in enumerate(qwen.EFFORTS) for a in range(3)]


def choose(base, checkpoints, mode="compression"):
    lines = attempts("base", base, seed=1000)
    for step, policy in checkpoints.items():
        lines += attempts(f"step-{step}", policy, seed=1000 + step)
    return select.report(select.load_attempts(lines), mode, budgets=[8, 16, LONGEST])


# --- the loss trains every effort ------------------------------------------------------------


@pytest.mark.parametrize("mode", qwen.MODES)
@pytest.mark.parametrize("seed", range(3))
def test_every_effort_learns_the_task_in_the_same_run(mode, seed):
    policy = Policy()
    solved, _, tools = measure(policy)
    assert solved.max() < 0.7
    train(policy, 30, mode=mode, seed=seed)
    after, length, fewer = measure(policy)
    assert (after > 0.8).all() and after.max() - after.min() < 0.1
    assert (fewer < tools).all() and (length > HARDEST).all()


def test_an_effort_with_longer_rollouts_learns_at_exactly_the_same_pace():
    # The compression budgets are 1 : 2 : 4. Rollouts in that ratio with the same content carry the
    # same signal, so the three rows must stay equal. A token mean over the step gives xhigh 4x low.
    cfg, rng = small(), torch.Generator().manual_seed(3)
    ratio = [tokens // cfg["compression"]["budgets"]["low"][0] for tokens, _ in cfg["compression"]["budgets"].values()]
    assert ratio == [1, 2, 4]
    table = torch.zeros(3, 4, requires_grad=True)
    opt = torch.optim.SGD([table], lr=1.0)
    for _ in range(60):
        draws = torch.multinomial(table[0].detach().softmax(-1), GROUP * 6, replacement=True, generator=rng).view(GROUP, 6)
        length = torch.randint(1, 7, (GROUP, 1), generator=rng)
        tokens = torch.stack([draws.repeat_interleave(r, -1).repeat(1, 4 // r) for r in ratio])
        mask = torch.stack([torch.arange(24) < r * length for r in ratio])
        passed = (((draws == 0) & (torch.arange(6) < length)).sum(-1) * 2 >= length[:, 0]).expand(3, GROUP)
        logp = table.log_softmax(-1)[torch.arange(3)[:, None, None], tokens]
        opt.zero_grad()
        qwen.grpo_loss(cfg, "compression", logp, logp.detach(), mask, passed, torch.zeros(3, GROUP)).backward()
        opt.step()
    assert table[0].softmax(-1)[0] > 0.5  # from 0.25
    torch.testing.assert_close(table[1], table[0], rtol=1e-3, atol=1e-4)
    torch.testing.assert_close(table[2], table[0], rtol=1e-3, atol=1e-4)


def test_a_starved_effort_learns_slower_but_learns_and_leaves_the_others_alone():
    def run(low_tokens, cap, steps):
        """One draw per rollout, repeated to its effort's length. Token 0 is right."""
        rng, table = torch.Generator().manual_seed(4), torch.zeros(3, 3, requires_grad=True)
        opt = torch.optim.SGD([table], lr=0.5)
        mask = (torch.arange(12) < torch.tensor([low_tokens, 12, 12])[:, None, None]).expand(3, GROUP, 12)
        for _ in range(steps):
            draws = torch.multinomial(table.detach().softmax(-1), GROUP, replacement=True, generator=rng)
            logp = table.log_softmax(-1)[torch.arange(3)[:, None], draws][..., None].expand(3, GROUP, 12)
            opt.zero_grad()
            qwen.grpo_loss(small(effort_weight_cap=cap), "compression", logp, logp.detach(), mask, draws == 0,
                           torch.zeros(3, GROUP)).backward()
            opt.step()
        return table.detach().softmax(-1)[:, 0]

    # At 1 token against 12 and 12, low has 1/25 of the step and is at the cap of 3.
    starved, uncapped, fed = run(1, 3, 40), run(1, 1e9, 40), run(12, 3, 40)
    assert 1 / 3 < starved[0] < uncapped[0] - 0.05
    torch.testing.assert_close(starved[1:], fed[1:])
    torch.testing.assert_close(starved[1:], uncapped[1:])
    assert run(1, 3, 400)[0] > 0.9


# --- the selector catches what the loss does not ----------------------------------------------


@pytest.mark.parametrize("seed", range(3))
def test_training_too_long_costs_accuracy_and_the_selector_goes_back(seed):
    """A group where all rollouts pass still rewards the shorter ones. A group where all fail has no
    gradient. So a long run gets shorter than the hard tasks allow, at every effort."""
    policy = Policy()
    train(policy, 15, mode="capability", seed=seed)
    base = Policy()
    base.load_state_dict(policy.state_dict())
    saved = train(policy, 120, seed=100 + seed, save_every=10)
    before, last = measure(base), measure(saved[120])
    assert (last[1] < before[1]).all() and (last[0] < before[0] - 0.1).all()

    out = choose(base, saved)
    step = int(out["chosen"].removeprefix("step-"))
    assert step <= 30  # every seed tried peaks at step 10, 20 or 30
    solved, length, tools = measure(saved[step])
    assert (solved > before[0] - 0.05).all() and (length < before[1]).any() and (tools < before[2]).all()
    row = out["candidates"][out["chosen"]]
    assert all(s["token_ratio"] < 1 and s["tool_ratio"] < 1 for s in row["settings"])
    refused = " ".join(out["candidates"]["step-120"]["refused"])
    assert all(f"toy/{effort}: solve rate -" in refused for effort in qwen.EFFORTS)

    # The CDF shows both sides: solves come earlier, and the overtrained policy stops short of the base.
    curves, over = (out["candidates"][c]["budget_curves"]["toy"] for c in (out["chosen"], "step-120"))
    for effort in qwen.EFFORTS:
        assert curves[effort]["candidate"]["solved_within"][16] > curves[effort]["base"]["solved_within"][16]
        assert over[effort]["candidate"]["solve_rate"] < over[effort]["base"]["solve_rate"] - 0.05


def test_a_verifier_that_passes_everything_yields_no_checkpoint():
    policy = Policy()
    train(policy, 15, mode="capability")
    base = Policy()
    base.load_state_dict(policy.state_dict())
    saved = train(policy, 40, seed=5, save_every=20, judge=torch.ones_like)
    solved, length, _ = measure(saved[40])
    assert (length < 2).all() and (solved < 0.05).all()  # it learned to answer at once
    for mode in qwen.MODES:
        assert choose(base, saved, mode)["chosen"] is None
