"""Tests for scripts/rollout_parity_gate.py and its wiring into the Gen-5/6 audits."""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).parent))
import gen5_recipe as gr  # noqa: E402
import rollout_parity_gate as rpg  # noqa: E402
import test_gen5_recipe as t5  # noqa: E402


def _lp(n=16, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    return (-torch.rand(1, n, generator=g) * 6).to(dtype)


def _next_up(t):
    """The float32 tensor one ULP away in the positive-bits direction."""
    return (t.view(torch.int32) + 1).view(torch.float32)


# ---------------- compare_logp ----------------

def test_identical_tensors_are_bitwise_with_zero_probs_gap():
    a = _lp()
    res = rpg.compare_logp(a, a.clone())
    assert res["bitwise"] is True
    assert res["rollout_probs_diff_max"] == 0.0
    assert res["logp_diff_max"] == 0.0
    assert res["tokens"] == 16
    assert res["reason"] == ""


def test_one_ulp_difference_fails_and_shows_in_probability_space():
    a = _lp()
    b = a.clone()
    b[0, 3] = _next_up(b[0, 3:4])[0]
    res = rpg.compare_logp(a, b)
    assert res["bitwise"] is False
    assert res["reason"] == "bit patterns differ"
    assert 0.0 < res["logp_diff_max"] < 1e-5
    assert 0.0 < res["rollout_probs_diff_max"] < 1e-5


def test_probability_gap_is_computed_in_float64_probability_space():
    a = torch.tensor([[math.log(0.5), math.log(0.25)]])
    b = torch.tensor([[math.log(0.4), math.log(0.25)]])
    res = rpg.compare_logp(a, b)
    assert res["rollout_probs_diff_max"] == pytest.approx(0.1, abs=1e-6)
    assert res["logp_diff_max"] == pytest.approx(math.log(0.5) - math.log(0.4), abs=1e-6)


def test_signed_zero_is_a_bitwise_mismatch():
    a = torch.zeros(1, 4)
    b = a.clone()
    b[0, 1] = -0.0
    assert float((a - b).abs().max()) == 0.0   # the bare check would pass
    res = rpg.compare_logp(a, b)
    assert res["bitwise"] is False


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_on_either_side_fails(bad):
    a = _lp()
    b = a.clone()
    b[0, 5] = bad
    for pair in ((a, b), (b, a), (b, b.clone())):
        res = rpg.compare_logp(*pair)
        assert res["bitwise"] is False
        assert res["reason"] == "non-finite logp"
        assert res["rollout_probs_diff_max"] == math.inf


def test_shape_and_dtype_mismatches_fail_instead_of_broadcasting():
    a = _lp(16)
    assert rpg.compare_logp(a, a[:, :1])["reason"].startswith("shape")
    assert rpg.compare_logp(a, a.view(16, 1))["reason"].startswith("shape")
    zeros = torch.zeros(1, 4)
    res = rpg.compare_logp(zeros, zeros.to(torch.bfloat16))
    assert res["bitwise"] is False and res["reason"].startswith("dtype")


def test_empty_tensor_fails():
    res = rpg.compare_logp(torch.zeros(1, 0), torch.zeros(1, 0))
    assert res["bitwise"] is False and res["reason"] == "no tokens"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_all_float_dtypes_are_compared_by_bits(dtype):
    a = _lp(dtype=dtype)
    assert rpg.compare_logp(a, a.clone())["bitwise"] is True
    b = a.clone()
    b[0, 0] = torch.nextafter(b[0, 0], torch.tensor(1.0, dtype=dtype))
    assert rpg.compare_logp(a, b)["bitwise"] is False


def test_integer_tensors_are_rejected():
    with pytest.raises(TypeError):
        rpg.compare_logp(torch.ones(1, 3, dtype=torch.int32), torch.ones(1, 3, dtype=torch.int32))


# ---------------- gate / audit ----------------

def test_gate_passes_only_when_every_pair_matches():
    a, b = _lp(seed=1), _lp(seed=2)
    ok = rpg.gate([(a, a.clone()), (b, b.clone())])
    assert ok["bitwise"] is True and ok["checked"] == 2
    assert ok["rollout_probs_diff_max"] == 0.0
    bad = rpg.gate([(a, a.clone()), (b, a.clone())])
    assert bad["bitwise"] is False and bad["mismatched"] == 1
    assert bad["rollout_probs_diff_max"] > 0.0


def test_nothing_audited_is_not_a_pass():
    assert rpg.gate([])["bitwise"] is False
    assert rpg.gate([(None, None), (None, None)])["bitwise"] is False


def test_a_side_missing_fails_and_text_only_pairs_are_skipped():
    a = _lp()
    res = rpg.gate([(a, a.clone()), (None, None), (a, None)])
    assert res["checked"] == 1 and res["missing"] == 1
    assert res["bitwise"] is False


def test_nan_gap_cannot_hide_behind_python_max():
    """``max(0.0, nan)`` is 0.0, which is how a NaN gap folded into a clean
    audit; the gate must keep it as a failure whatever order pairs arrive."""
    assert max(0.0, float("nan")) == 0.0
    a = _lp()
    nan = a.clone()
    nan[0, 0] = float("nan")
    for pairs in ([(a, a.clone()), (a, nan)], [(a, nan), (a, a.clone())]):
        res = rpg.gate(pairs)
        assert res["bitwise"] is False
        assert res["logp_diff_max"] == math.inf
        assert res["rollout_probs_diff_max"] == math.inf


def test_require_raises_with_the_numbers():
    a = _lp()
    rpg.require(rpg.gate([(a, a.clone())]))
    with pytest.raises(RuntimeError, match="rollout_probs_diff_max gate failed"):
        rpg.require(rpg.gate([(a, _lp(seed=9))]))


def test_failure_message_names_the_cause():
    a = _lp()
    mism = rpg.audit([(a, _lp(seed=9))])
    assert "logp gap" in rpg.failure_message(mism)
    assert "bit patterns differ" in rpg.failure_message(mism)
    assert "lack train_logits" in rpg.failure_message(rpg.audit([(a, None)]))
    assert "nothing audited" in rpg.failure_message(rpg.audit([]))


# ---------------- wired into the recipes ----------------

def _task_and_group():
    task = t5._train_task()
    return task, t5._group(task)


def test_recipe_receipt_carries_rollout_probs_diff_max():
    task, group = _task_and_group()
    rec = gr.rl_step(task, group, gr.RecipeConfig(opd_weight=0.0))
    assert rec["ok"] is True
    inv = rec["invariant_kernel"]
    assert inv["bitwise"] is True and inv["rollout_probs_diff_max"] == 0.0
    assert inv["max_gap"] == 0.0


def test_recipe_step_fails_on_a_nan_trainer_logit_that_the_old_audit_missed():
    task, group = _task_and_group()
    group[0].train_logits = group[0].train_logits.clone()
    group[0].train_logits[0, 0] = float("nan")
    rec = gr.rl_step(task, group, gr.RecipeConfig(opd_weight=0.0))
    assert rec["ok"] is False
    assert rec["invariant_kernel"]["bitwise"] is False
    assert "non-finite" in rec["error"]
