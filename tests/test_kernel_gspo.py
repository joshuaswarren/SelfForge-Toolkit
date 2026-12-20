import hashlib
import json
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "scripts"))
import kernel_gspo as g
import gen7_recipe


def test_recovery_does_not_change_failure_or_leak_through_it():
    assert g.turn_returns([1, -2, 0, 10]) == [1, -2, 4, 10]
    assert g.turn_returns([0, None, 5]) == [0, None, 5]
    with pytest.raises(ValueError):
        g.turn_returns([math.nan])


def test_turn_statistics_ignore_infra_and_short_trajectories():
    adv = g.turn_advantages([[0, 1], [0.1, 1], [None], []])
    assert adv == pytest.approx({(0, 0): -0.2, (1, 0): 0.2})
    assert g.turn_advantages([[None], [1], [1, 0]]) == {}
    assert g.turn_advantages([[1]] + [[0]] * 12)[0, 0] == 3
    assert g.turn_advantages([[-1]] + [[0]] * 12)[0, 0] == -3


def test_sequence_ratio_and_infra_mask_have_real_gradients():
    p = torch.tensor(
        [[[-1.0, -3.0, math.nan]], [[-2.0, -2.0, math.nan]], [[math.nan] * 3]], requires_grad=True
    )
    old = torch.full_like(p, -2.0, requires_grad=True)
    mask = torch.tensor([[[1, 1, 0]], [[1, 1, 0]], [[0, 0, 0]]], dtype=torch.bool)
    loss = g.gspo_loss(p, old, mask, [[1], [0], [None]])
    assert loss.item() == pytest.approx(0.0)  # exp(mean(+1,-1)), not mean(exp(...))
    loss.backward()
    assert old.grad is None
    torch.testing.assert_close(
        p.grad[:, 0], torch.tensor([[-0.25, -0.25, 0], [0.25, 0.25, 0], [0.0, 0.0, 0.0]])
    )
    assert g.gspo_loss(p, old, mask, [[None], [None], [None]]) is None
    with pytest.raises(ValueError):
        g.gspo_loss(p, old, mask, [[1], [0], [1]])


def test_frozen_base_gate_not_current_outcomes():
    p = torch.full((2, 1, 1), -2.0, requires_grad=True)
    base = torch.full_like(p, -1.0, requires_grad=True)
    mask = torch.ones_like(p, dtype=torch.bool)
    args = p, p.detach(), mask, [[1], [0]]
    anchor = g.gspo_loss(*args, base_passes=[False] * 8, base_logp=base)
    anchor.backward()
    assert (p.grad < 0).all() and base.grad is None
    p.grad = None
    g.gspo_loss(*args, base_passes=[True] + [False] * 7, base_logp=base).backward()
    assert p.grad[0].item() < 0 < p.grad[1].item()
    with pytest.raises(ValueError):
        g.gspo_loss(*args, base_passes=[False] * 8)


def test_pass_at_k_without_replacement():
    assert g.pass_at_k(4, 2, 2) == pytest.approx(5 / 6)
    assert g.pass_at_k(128, 1, 16) == pytest.approx(0.125)
    assert g.pass_at_k(128, 1, 128) == 1
    assert g.pass_at_k(128, 0, 1) == 0
    for counts in [(3, 2, 4), (3, 4, 1), (3, 0, 0), (3, -1, 2)]:
        with pytest.raises(ValueError):
            g.pass_at_k(*counts)


TRAIN = dict(
    task_id="a", name="01_Mat-mul", baseline_code="return x @ y", license="Apache-2.0", kb="tile"
)
TEST = dict(task_id="b", name="sum", baseline_code="return x.sum()", license="CC0-1.0")


@pytest.mark.parametrize(
    "change",
    [
        dict(task_id=" b "),
        dict(name="02_SUM"),
        dict(baseline_code="return   x.sum()"),
        dict(license="CC-BY-NC-4.0"),
        dict(license=""),
        dict(name=" "),
        dict(baseline_sha256="0" * 64),
    ],
)
def test_preflight_blocks_one_collision_or_bad_provenance(change):
    with pytest.raises(ValueError):
        g.rollout_plan([{**TRAIN, **change}], [TEST])


def test_preflight_blocks_within_split_and_checks_digest():
    record = dict(TRAIN, baseline_sha256=hashlib.sha256(b"return x @ y").hexdigest())
    assert g.rollout_plan([record], [TEST])
    with pytest.raises(ValueError):
        g.rollout_plan([record, dict(record, task_id="c", name="new")], [TEST])
    with pytest.raises(ValueError):
        g.rollout_plan([record], [])


def test_gen7_plan_balances_each_problem_and_bounds_updates(tmp_path, capsys):
    a, b = tmp_path / "train", tmp_path / "test"
    a.write_text(json.dumps(TRAIN))
    b.write_text(json.dumps(TEST))
    args = ["--kernel-gspo", str(b), "--tasks", str(a)]
    assert gen7_recipe.main(args) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["steps"] == len(plan["rollouts"]) == 10
    for group in plan["rollouts"]:
        assert group["task_id"] == "a" and sorted(group["arms"]) == ["bare"] * 4 + ["kb"] * 4
    for n in (8, 12):
        assert len(g.rollout_plan([TRAIN], [TEST], steps=n)) == n
    for n in (7, 13):
        with pytest.raises(ValueError):
            g.rollout_plan([TRAIN], [TEST], steps=n)
    b.write_text(a.read_text())
    with pytest.raises(SystemExit, match="2"):
        gen7_recipe.main(args)
    assert not capsys.readouterr().out


def test_exact_threshold_and_clipped_sequence_ratio():
    p = torch.tensor([[[-1.0]], [[-3.0]]], requires_grad=True)
    mask = torch.ones_like(p, dtype=torch.bool)
    loss = g.gspo_loss(p, torch.full_like(p, -2.0), mask, [[1], [0]], base_passes=[True] + [False] * 9)
    assert loss.item() == pytest.approx(-0.2)
    loss.backward()
    assert not p.grad.any()
    with pytest.raises(ValueError):
        g.gspo_loss(p, p, mask, [[1], [0]], clip=-0.1)
    with pytest.raises(ValueError):
        g.gspo_loss(p, p, mask, [[1], [0]], base_passes=[])


def test_discount_boundaries_and_plan_inputs():
    assert g.turn_returns([0.5, 1], 0) == [0.5, 1]
    assert g.turn_returns([0.5, 1], 1) == [1.5, 1]
    for bad in (-0.1, 1.01):
        with pytest.raises(ValueError):
            g.turn_returns([1], bad)
    with pytest.raises(ValueError):
        g.turn_advantages([[1], [0]], std_floor=0)
    with pytest.raises(ValueError):
        g.rollout_plan([dict(TRAIN, kb="")], [TEST])


def test_ragged_multiturn_skips_only_unscorable_or_flat_groups():
    p = torch.zeros(3, 3, 1, requires_grad=True)
    old = p.detach().clone()
    mask = torch.ones_like(p, dtype=torch.bool)
    assert g.gspo_loss(p, old, mask, [[1], [1], []]) is None
    with pytest.raises(ValueError):
        g.gspo_loss(p, old, mask.float(), [[1], [0], []])
    rewards = [[1, 0, None], [1, 1], [0]]
    g.gspo_loss(p, old, mask, rewards).backward()
    assert p.grad[0, 1] > 0 > p.grad[1, 1]
    assert not p.grad[:, 2].any() and not p.grad[2, 1:].any()
    old[0, 0] = math.nan
    with pytest.raises(ValueError, match="nonfinite"):
        g.gspo_loss(p, old, mask, rewards)


def test_plan_rejects_model_output(tmp_path):
    train = tmp_path / "train"
    train.write_text(json.dumps(TRAIN))
    with pytest.raises(SystemExit, match="2"):
        gen7_recipe.main(
            ["--kernel-gspo", str(train), "--tasks", str(train), "--out", str(tmp_path / "out")]
        )
    assert not (tmp_path / "out").exists()
