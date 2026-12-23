"""CPU checks for per-token, per-physical-layer cross-loop reuse."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from loop_routing import LoopRoutingMonitor, unique_experts_uR


def visits(stride, r=3, experts=8):
    return torch.stack([torch.arange(experts) + stride * i for i in range(r)])


def test_identical_permuted_partial_and_disjoint_sets():
    repeated = visits(0)
    repeated[1] = repeated[1].flip(0)
    ids = torch.stack([repeated, visits(3), visits(8)], dim=1)
    assert unique_experts_uR(ids).tolist() == [8, 14, 24]
    assert unique_experts_uR(visits(8)).item() == 24
    assert unique_experts_uR(ids.flip(0).int()).tolist() == [8, 14, 24]


@pytest.mark.parametrize("r", [2, 3, 5])
def test_matches_set_union_across_batched_noncontiguous_tokens(r):
    g = torch.Generator().manual_seed(42)
    ids = torch.rand(r, 7, 4, 32, generator=g).topk(8).indices.transpose(1, 2)
    want = [len(set(ids[:, b, t].flatten().tolist())) for b in range(4) for t in range(7)]
    assert unique_experts_uR(ids).tolist() == want


def test_two_visits_are_what_a_two_pass_loop_needs():
    ids = torch.stack([visits(0), visits(0).flip(0)], dim=1)
    assert unique_experts_uR(ids).unique().item() == 8  # identical sets, order free


def test_different_tokens_can_use_every_expert_and_still_collapse():
    ids = torch.arange(24).reshape(1, 3, 8).expand(3, -1, -1)
    assert unique_experts_uR(ids).tolist() == [8, 8, 8]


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
        "mean_uR": 17,
        "histogram": {8: 1, 12: 1, 24: 2},
        "collapse_at": 8,
        "collapsed_fraction": 0.25,
    }
    assert report["b"]["mean_uR"] == 10
    assert report["b"]["collapsed_fraction"] == 0
    assert report == m.report()
    m.reset()
    assert m.report() == {}
    assert report["a"]["tokens"] == 4


def test_optional_near_collapse_cutoff_is_inclusive():
    m = LoopRoutingMonitor(collapse_at=10)
    m.update("block", torch.stack([visits(1), visits(2)], dim=1))
    assert m.report()["block"]["collapsed_fraction"] == 0.5


def test_collapse_cutoff_must_be_reachable_by_the_visit_count():
    m = LoopRoutingMonitor(collapse_at=25)
    with pytest.raises(ValueError, match="above the 24"):
        m.update("block", visits(0))
    LoopRoutingMonitor(collapse_at=25).update("wide", visits(0, r=3, experts=9)[:, None, :] + torch.tensor([0, 8, 16])[:, None, None])


@pytest.mark.parametrize("value", [7, 8.5])
def test_bad_threshold(value):
    with pytest.raises(ValueError):
        LoopRoutingMonitor(value)


@pytest.mark.parametrize(
    "ids",
    [
        torch.zeros(1, 4, 8, dtype=torch.long),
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
        unique_experts_uR(visits(0)[:, None, :], mask)
