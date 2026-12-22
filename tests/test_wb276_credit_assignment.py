"""Tests for WB #276 (Pradheep P credit assignment):

  * frozen-teacher invariant — full_vocab_opd.FrozenTeacherInvariant
    (module pin) and mopd.FrozenTeacherGuard (module + callable probes)
  * turn-discounted RL — rl_fixes.turn_discounted_*, gamma=0.9
  * zero-mean batch centering — execution_grader + speedup_coverage_reward
  * dual pass@1/pass@8/entropy tracking — rl_release_gate
"""
import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import execution_grader as eg
import mopd
import rl_fixes as rlf
import rl_release_gate as rrg
import speedup_coverage_reward as scr
from full_vocab_opd import FrozenTeacherDriftError, FrozenTeacherInvariant


# ---------------------------------------------------------------------------
# Frozen-teacher invariant — full_vocab_opd module pin
# ---------------------------------------------------------------------------


def _frozen_linear(seed=0):
    torch.manual_seed(seed)
    m = torch.nn.Linear(8, 8)
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval()


def test_invariant_binds_frozen_module_and_verifies():
    m = _frozen_linear()
    inv = FrozenTeacherInvariant(m)
    inv.verify(m)  # clean module passes


def test_invariant_refuses_train_mode_at_bind():
    m = _frozen_linear().train()
    with pytest.raises(ValueError):
        FrozenTeacherInvariant(m)


def test_invariant_refuses_requires_grad_at_bind():
    m = torch.nn.Linear(4, 4)  # default requires_grad=True
    with pytest.raises(ValueError):
        FrozenTeacherInvariant(m)


def test_invariant_catches_weight_mutation():
    m = _frozen_linear()
    inv = FrozenTeacherInvariant(m)
    with torch.no_grad():
        m.weight[0, 0] += 1e-3
    with pytest.raises(FrozenTeacherDriftError):
        inv.verify(m)


def test_invariant_catches_train_mode_flip():
    m = _frozen_linear()
    inv = FrozenTeacherInvariant(m)
    m.train()
    with pytest.raises(FrozenTeacherDriftError):
        inv.verify(m)


def test_invariant_catches_reenabled_grad():
    m = _frozen_linear()
    inv = FrozenTeacherInvariant(m)
    m.weight.requires_grad_(True)
    with pytest.raises(FrozenTeacherDriftError):
        inv.verify(m)


def test_invariant_catches_param_swap():
    m = _frozen_linear()
    inv = FrozenTeacherInvariant(m)
    with torch.no_grad():
        m.weight.copy_(_frozen_linear(seed=7).weight)
    with pytest.raises(FrozenTeacherDriftError):
        inv.verify(m)


def test_invariant_rejects_paramless_module():
    with pytest.raises(ValueError):
        FrozenTeacherInvariant(torch.nn.ReLU())


def test_invariant_pins_a_module_with_a_scalar_parameter():
    m = _frozen_linear()
    m.temperature = torch.nn.Parameter(torch.tensor(1.0), requires_grad=False)
    inv = FrozenTeacherInvariant(m, name="scalar-teacher")
    inv.verify(m)
    with torch.no_grad():
        m.temperature.add_(0.5)
    with pytest.raises(FrozenTeacherDriftError):
        inv.verify(m)


# ---------------------------------------------------------------------------
# Frozen-teacher guard — mopd probe determinism
# ---------------------------------------------------------------------------


def test_mopd_guard_binds_deterministic_callable_and_verifies():
    torch.manual_seed(0)
    w = torch.randn(16, 4)
    teacher = lambda x: x @ w  # noqa: E731 — deterministic callable
    probe = torch.randn(3, 16)
    guard = mopd.FrozenTeacherGuard([teacher], probe)
    guard.verify()


def test_mopd_guard_refuses_stochastic_teacher_at_bind():
    teacher = lambda x: x + torch.randn_like(x)  # noqa: E731
    with pytest.raises(ValueError):
        mopd.FrozenTeacherGuard([teacher], torch.randn(2, 4))


def test_mopd_guard_catches_drifted_callable():
    state = {"w": torch.ones(4, 4)}
    teacher = lambda x: x @ state["w"]  # noqa: E731
    guard = mopd.FrozenTeacherGuard([teacher], torch.randn(2, 4))
    state["w"] = torch.zeros(4, 4)  # checkpoint swap mid-run
    with pytest.raises(mopd.TeacherDriftError):
        guard.verify()


def test_mopd_guard_checks_module_mode_and_grad():
    m = _frozen_linear()
    probe = torch.randn(2, 8)
    guard = mopd.FrozenTeacherGuard([m], probe)
    m.train()
    with pytest.raises(mopd.TeacherDriftError):
        guard.verify()


def test_mopd_guard_refuses_train_mode_module_at_bind():
    with pytest.raises(ValueError):
        mopd.FrozenTeacherGuard([torch.nn.Linear(4, 4).eval()], torch.randn(2, 4))
    m = _frozen_linear().train()
    with pytest.raises(ValueError):
        mopd.FrozenTeacherGuard([m], torch.randn(2, 8))


def test_mopd_guard_requires_teachers():
    with pytest.raises(ValueError):
        mopd.FrozenTeacherGuard([], torch.randn(2, 4))


def test_mopd_guard_refuses_a_teacher_that_rewrites_its_output_buffer():
    # The first three outputs are 1, 2 and 3, each the same buffer object.
    buf = torch.zeros(2)
    with pytest.raises(ValueError, match="deterministic"):
        mopd.FrozenTeacherGuard([lambda x: buf.add_(1)], torch.randn(2, 4))


def test_mopd_guard_reference_survives_a_later_buffer_rewrite():
    buf = torch.ones(2)
    calls = []

    def teacher(x):
        calls.append(1)
        if len(calls) > 2:  # stable through bind, then the buffer starts moving
            buf.add_(1)
        return buf

    guard = mopd.FrozenTeacherGuard([teacher], torch.randn(2, 4))
    with pytest.raises(mopd.TeacherDriftError):
        guard.verify()


# ---------------------------------------------------------------------------
# Turn-discounted RL (gamma = 0.9, turn-aligned baseline)
# ---------------------------------------------------------------------------


def test_turn_returns_discount_backwards():
    r = torch.tensor([[1.0, 0.0, 0.0]])
    ret = rlf.turn_discounted_returns(r, gamma=0.9)
    assert torch.allclose(ret, torch.tensor([[1.0, 0.0, 0.0]]))


def test_turn_returns_propagate_late_reward():
    r = torch.tensor([[0.0, 0.0, 1.0]])
    ret = rlf.turn_discounted_returns(r, gamma=0.9)
    assert torch.allclose(ret, torch.tensor([[0.81, 0.9, 1.0]]), atol=1e-6)


def test_turn_returns_manual_values():
    r = torch.tensor([[1.0, 2.0, 3.0]])
    ret = rlf.turn_discounted_returns(r, gamma=0.9)
    # R = [1 + .9*2 + .81*3, 2 + .9*3, 3] = [5.23, 4.7, 3.0]
    assert torch.allclose(ret, torch.tensor([[5.23, 4.7, 3.0]]), atol=1e-5)


def test_turn_advantages_zero_mean_per_turn():
    r = torch.randn(8, 4)
    adv, ret = rlf.turn_discounted_advantages(r, gamma=0.9)
    assert adv.shape == r.shape
    assert torch.allclose(adv.mean(dim=0), torch.zeros(4), atol=1e-6)


def test_turn_advantages_relative_to_same_turn():
    # Rollout A is uniformly better → positive advantage at EVERY turn even
    # though both rollouts share the endgame payoff structure.
    r = torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    adv, ret = rlf.turn_discounted_advantages(r, gamma=0.9)
    assert (adv[0] > 0).all() and (adv[1] < 0).all()
    assert torch.allclose(adv[0], -adv[1])


def test_turn_gamma_must_be_in_unit_interval():
    with pytest.raises(ValueError):
        rlf.turn_discounted_returns(torch.ones(2, 3), gamma=0.0)
    with pytest.raises(ValueError):
        rlf.turn_discounted_returns(torch.ones(2, 3), gamma=1.5)


def test_turn_baseline_needs_rollout_dim():
    with pytest.raises(ValueError):
        rlf.turn_aligned_baseline(torch.ones(4))  # turns only, no group dim


def test_turn_default_gamma_is_090():
    assert rlf.TURN_GAMMA == 0.9


# ---------------------------------------------------------------------------
# Zero-mean batch centering — execution_grader + speedup_coverage_reward
# ---------------------------------------------------------------------------


def test_execution_centering_zero_mean():
    out = eg.center_batch_scores([1, -1, 1, -1])
    assert sum(out) == pytest.approx(0.0)
    # mean-centered (WB #276: rewards are relative, not absolute), NOT std-normalized:
    # the group mean is 0, so each score maps to itself.
    assert out == [1.0, -1.0, 1.0, -1.0]
    out2 = eg.center_batch_scores([2, 0, 2, 0])  # a shifted group lands on the same relative rewards
    assert out2 == [1.0, -1.0, 1.0, -1.0]


def test_execution_centering_excludes_none_from_mean_and_zeros_it():
    out = eg.center_batch_scores([1, None, -1])
    assert sum(out) == pytest.approx(0.0)
    assert out[1] == 0.0


def test_execution_centering_uniform_group_collapses_to_zero():
    assert eg.center_batch_scores([1, 1, 1]) == [0.0, 0.0, 0.0]
    assert eg.center_batch_scores([-1, -1]) == [0.0, 0.0]


def test_execution_centering_all_none_is_all_zero():
    assert eg.center_batch_scores([None, None]) == [0.0, 0.0]
    assert eg.center_batch_scores([]) == []


def test_speedup_center_rewards_zero_mean():
    out = scr.batch_center_rewards([2.0, 1.0, 0.0])
    assert sum(out) == pytest.approx(0.0)
    assert out == [1.0, 0.0, -1.0]
    assert scr.batch_center_rewards([]) == []


def test_speedup_coverage_carries_centered_rewards():
    grades = [scr.finish(True, [2.0], "", 0.0), scr.finish(False, [], "", 0.0)]
    cov = scr.coverage(grades)
    assert "reward_centered" in cov and "reward_std" in cov
    assert sum(cov["reward_centered"]) == pytest.approx(0.0)
    assert cov["reward_std"] >= 0.0


# ---------------------------------------------------------------------------
# Dual pass@1 / pass@8 / entropy tracking — rl_release_gate
# ---------------------------------------------------------------------------


def test_pass_at_k_edges():
    assert rrg.pass_at_k(8, 8, 1) == 1.0
    assert rrg.pass_at_k(8, 0, 8) == 0.0
    assert rrg.pass_at_k(8, 4, 1) == pytest.approx(0.5)
    assert rrg.pass_at_k(8, 4, 8) == 1.0  # n-c=4 < 8 → 1.0
    # manual: 1 - C(6,2)/C(8,2) = 1 - 15/28
    assert rrg.pass_at_k(8, 2, 2) == pytest.approx(1 - 15 / 28)


def test_pass_at_k_degrades_when_k_exceeds_n():
    assert rrg.pass_at_k(4, 2, 8) == pytest.approx(rrg.pass_at_k(4, 2, 4))


def test_pass_at_k_rejects_bad_counts():
    with pytest.raises(ValueError):
        rrg.pass_at_k(0, 0, 1)
    with pytest.raises(ValueError):
        rrg.pass_at_k(8, 9, 1)


def test_advantage_entropy_binary_groups_are_zero():
    assert rrg.advantage_entropy([0.0, 1.0, 0.0]) == 0.0
    assert rrg.advantage_entropy([0.5]) == pytest.approx(math.log(2))
    assert rrg.advantage_entropy([0.5, 0.5]) == pytest.approx(math.log(2))


def test_advantage_entropy_validates():
    with pytest.raises(ValueError):
        rrg.advantage_entropy([])
    with pytest.raises(ValueError):
        rrg.advantage_entropy([1.5])


def test_dual_tracking_computes_all_three():
    outcomes = {
        "t1": [True, True, True, True, True, True, True, True],
        "t2": [True, False, True, False, True, False, True, False],
        "t3": (8, 2),
    }
    tr = rrg.dual_tracking(outcomes)
    assert set(tr) == {"pass_at_1", "pass_at_8", "adv_entropy"}
    assert 0.0 <= tr["pass_at_1"] <= 1.0
    assert tr["pass_at_8"] >= tr["pass_at_1"] - 1e-9
    assert tr["adv_entropy"] > 0.0


def test_dual_tracking_rejects_empty_and_bad():
    with pytest.raises(ValueError):
        rrg.dual_tracking({})
    with pytest.raises(ValueError):
        rrg.dual_tracking({"t": (4, 5)})


def test_dual_tracking_bool_tuple_is_two_outcomes_not_two_counts():
    as_list = rrg.dual_tracking({"t": [True, False]})
    assert as_list["pass_at_1"] == pytest.approx(0.5)
    assert as_list["pass_at_8"] == pytest.approx(1.0)
    for outcomes in ((True, False), (False, True)):
        assert rrg.dual_tracking({"t": outcomes}) == as_list
    assert rrg.dual_tracking({"t": (2, 1)}) == as_list  # two ints stay a count pair


def test_gate_carries_tracking_when_eval_fn_reports_it():
    sft = {"w": torch.ones(2)}
    rl = {"w": torch.zeros(2)}

    def eval_fn(sd):
        base = float(sd["w"].sum())
        return {
            "optbench_v4": 10.0 + base,
            "python_bpb": 1.0 - 0.1 * base,
            "pass_at_1": 0.5 + 0.1 * base,
            "pass_at_8": 0.9,
            "adv_entropy": 0.3,
        }

    res = rrg.auto_soup_on_regression(sft, rl, eval_fn)
    assert res.tracking is not None
    for stage in res.evaluations:
        assert set(res.tracking.get(stage, {})) == set(rrg.DUAL_TRACKING_METRICS)


def test_gate_tracking_none_when_eval_fn_omits_it():
    def eval_fn(sd):
        return {"optbench_v4": 10.0, "python_bpb": 1.0}

    res = rrg.auto_soup_on_regression({"w": torch.ones(1)}, {"w": torch.ones(1)}, eval_fn)
    assert res.tracking is None
