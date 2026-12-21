"""CPU checks for per-token, per-physical-layer cross-loop reuse."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from loop_routing import LoopRoutingMonitor, unique_experts_u3


def visits(stride):
    return torch.stack([torch.arange(8) + stride * i for i in range(3)])


def test_identical_permuted_partial_and_disjoint_sets():
    repeated = visits(0)
    repeated[1] = repeated[1].flip(0)
    ids = torch.stack([repeated, visits(3), visits(8)], dim=1)
    assert unique_experts_u3(ids).tolist() == [8, 14, 24]
    assert unique_experts_u3(visits(8)).item() == 24
    assert unique_experts_u3(ids.flip(0).int()).tolist() == [8, 14, 24]


def test_matches_set_union_across_batched_noncontiguous_tokens():
    g = torch.Generator().manual_seed(42)
    ids = torch.rand(3, 7, 4, 32, generator=g).topk(8).indices.transpose(1, 2)
    want = [len(set(ids[:, b, t].flatten().tolist())) for b in range(4) for t in range(7)]
    assert unique_experts_u3(ids).tolist() == want


def test_different_tokens_can_use_every_expert_and_still_collapse():
    ids = torch.arange(24).reshape(1, 3, 8).expand(3, -1, -1)
    assert unique_experts_u3(ids).tolist() == [8, 8, 8]


def test_accumulates_per_layer_weighted_by_valid_tokens_and_resets():
    m = LoopRoutingMonitor()
    m.update("a", visits(0)[:, None, :])
    ids = torch.stack([visits(8), visits(8), visits(2), torch.full((3, 8), -1)], dim=1)
    ids = ids.reshape(3, 2, 2, 8)
    m.update("a", ids, torch.tensor([[1, 1], [1, 0]]))
    m.update("b", visits(1)[:, None, :])
    m.update("masked", ids, torch.zeros(2, 2))
    report = m.report()
    assert set(report) == {"a", "b"}
    assert report["a"] == {
        "tokens": 4,
        "mean_u3": 17,
        "histogram": {8: 1, 12: 1, 24: 2},
        "collapse_at": 8,
        "collapsed_fraction": 0.25,
    }
    assert report["b"]["mean_u3"] == 10
    assert report["b"]["collapsed_fraction"] == 0
    assert report == m.report()
    m.reset()
    assert m.report() == {}
    assert report["a"]["tokens"] == 4


def test_optional_near_collapse_cutoff_is_inclusive():
    m = LoopRoutingMonitor(collapse_at=10)
    m.update("block", torch.stack([visits(1), visits(2)], dim=1))
    assert m.report()["block"]["collapsed_fraction"] == 0.5


@pytest.mark.parametrize("value", [7, 25, 8.5])
def test_bad_threshold(value):
    with pytest.raises(ValueError):
        LoopRoutingMonitor(value)


@pytest.mark.parametrize(
    "ids",
    [
        torch.zeros(2, 4, 8, dtype=torch.long),
        torch.zeros(3, 4, 7, dtype=torch.long),
        torch.zeros(3, 4, 8, dtype=torch.long),  # duplicates in a visit
        visits(8)[:, None, :].float(),
        visits(8)[:, None, :] - 1,
    ],
)
def test_bad_visits_do_not_pollute_state(ids):
    m = LoopRoutingMonitor()
    with pytest.raises(ValueError):
        m.update("a", ids)
    assert m.report() == {}


@pytest.mark.parametrize("mask", [torch.ones(2), torch.tensor([-1]), torch.tensor([2])])
def test_bad_mask(mask):
    with pytest.raises(ValueError, match="mask"):
        unique_experts_u3(visits(0)[:, None, :], mask)
