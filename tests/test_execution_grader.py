import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "scripts"))
from execution_grader import grade
from kernel_gspo import gspo_loss


@pytest.mark.parametrize(
    "wrong", [lambda x: x.half(), lambda x: x[0], lambda x: x * torch.nan, lambda x: (x, x)]
)
def test_strict_tensor_contract(wrong):
    assert grade(torch.clone, wrong, (torch.ones(3),)) == -1


def test_integer_output_does_not_lose_precision_to_cast():
    assert grade(torch.clone, lambda x: x + 1, (torch.tensor([2**45]),)) == -1
    assert grade(torch.clone, lambda x: x + 1e-6, (torch.ones(4),), atol=1e-5) == 1


def test_write_then_restore_in_view_fails_without_full_input_copy():
    x = torch.ones(100, 20).T

    def corrupt(t):
        assert t.data_ptr() == x.data_ptr()
        t[5, 4] += 1
        t[5, 4] -= 1
        return t

    assert grade(torch.clone, corrupt, (x,)) == -1


def test_negative_probe_runs_only_for_valid_reference_and_checks_all_outputs():
    x = torch.rand(32) + 0.1
    assert grade(torch.nn.functional.elu, lambda t: t, (x,)) == -1
    assert grade(torch.sqrt, torch.sqrt, (x,)) == 1
    assert grade(lambda t: (t, t.relu()), lambda t: (t, t), (x,)) == -1
    assert grade(lambda t, i: t[i], lambda t, i: t[i], (x, torch.tensor([1, 3]))) == 1
    assert grade(torch.relu, lambda t: t.relu_() if t[0] < 0 else t, (x,)) == -1


def test_bad_candidate_not_masked_as_infra():
    def crash(t):
        raise RuntimeError("bad implementation")

    assert grade(torch.clone, crash, (torch.ones(1),)) == -1
    assert grade(crash, torch.clone, (torch.ones(1),)) is None


def test_real_verified_group_uses_infra_mask_and_penalizes_shortcut():
    def unavailable(t):
        raise torch.OutOfMemoryError("allocation failed")

    x = torch.ones(8)
    group = [torch.relu, lambda t: t, unavailable]
    rewards = [[grade(torch.relu, fn, (x,))] for fn in group]
    assert rewards == [[1], [-1], [None]]
    logp = torch.zeros(3, 1, 1, requires_grad=True)
    gspo_loss(logp, logp.detach(), torch.ones_like(logp, dtype=torch.bool), rewards).backward()
    assert logp.grad[0] < 0 < logp.grad[1] and logp.grad[2] == 0


def test_versionless_write_sentinel_and_invalid_reference():
    def corrupt(x):
        out = x.clone()
        x.data[-1] += 1
        return out

    assert grade(torch.clone, corrupt, (torch.ones(4),)) == -1
    assert grade(torch.sqrt, torch.sqrt, (-torch.ones(1),)) is None
    with pytest.raises(ValueError):
        grade(torch.clone, torch.clone, ())


def test_half_precision_and_probe_budget():
    assert grade(torch.clone, torch.clone, (torch.ones(2, dtype=torch.float16),)) == 1

    def unavailable(t):
        raise torch.OutOfMemoryError("reference failed")

    assert grade(unavailable, torch.clone, (torch.ones(1),)) is None
    # An expanded input has a large logical probe size without a large allocation.
    large = torch.ones(1).expand(70_000_000)
    assert grade(lambda t: t[0], lambda t: t[0].abs(), (large,)) == 1
