"""RCO controls the allocation, independently of the quantizer that produces candidates."""
import itertools
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rco import RCO


def test_exact_discrete_search_agrees_with_enumeration():
    sizes, costs, budget = [2, 3, 5], [2, 3, 5], 34
    rco = RCO(sizes, costs, budget)
    scores = torch.tensor([[2., 5., 6.], [8., 2., 0.], [-2., 1., 4.]])
    with torch.no_grad():
        rco.logits.copy_(scores)
    feasible = [choice for choice in itertools.product(range(3), repeat=3)
                if sum(n * costs[i] for n, i in zip(sizes, choice)) == budget]
    best = max(feasible, key=lambda c: sum(scores[j, i] for j, i in enumerate(c)))
    assert rco.assignment() == [costs[i] for i in best]


def test_project_gradient_retract_and_transport_adam_momentum():
    rco = RCO([2, 3, 5], [2, 3, 5], budget=34, lr=0.3)
    sizes = torch.tensor([[2.], [3.], [5.]])
    bits = torch.tensor([2., 3., 5.])
    for _ in range(5):
        cost = (rco.logits.softmax(-1) * sizes * bits).sum()
        assert cost.item() == pytest.approx(34, abs=1e-10, rel=0)
        normal, = torch.autograd.grad(cost, rco.logits)
        prev = rco.logits.detach().clone()
        grad = torch.arange(9, dtype=prev.dtype).reshape(3, 3)
        grad -= normal * (grad * normal).sum() / normal.square().sum()
        rco.step((rco.logits * torch.arange(9).reshape(3, 3)).sum())
        assert not torch.equal(prev, rco.logits)
        new_cost = (rco.logits.softmax(-1) * sizes * bits).sum()
        new_normal, = torch.autograd.grad(new_cost, rco.logits)
        moment = rco.optimizer.state[rco.logits]["exp_avg"]
        assert abs((moment * new_normal).sum()) < 1e-10
        if _ == 0:
            transported = grad - new_normal * (grad * new_normal).sum() / new_normal.square().sum()
            torch.testing.assert_close(moment, 0.1 * transported)


def test_quantization_hook_learns_where_extra_bits_matter():
    rco = RCO([4, 4], [2, 4], budget=24, lr=0.25)
    weights = [torch.tensor([[1.25, 0.25], [-0.25, 0.75]]), torch.eye(2)]

    def quantize(w, bits):
        levels = 2 ** (bits - 1) - 1
        scale = w.abs().max() / levels
        return (w / scale).round() * scale

    rng = torch.Generator().manual_seed(23)
    for _ in range(12):
        output = rco.compress(weights, quantize, temperature=0.2, generator=rng)
        assert any(torch.equal(output[0], quantize(weights[0], b)) for b in (2, 4))
        rco.step(sum((q - w).square().sum() for q, w in zip(output, weights)))
    assert rco.assignment() == [4, 2]
    with torch.no_grad():
        export = rco.compress(weights, quantize)
    torch.testing.assert_close(export, [quantize(weights[0], 4), quantize(weights[1], 2)])


def test_binary_pruning_enforces_count_even_with_gumbel_noise():
    rco = RCO([1] * 4, [0, 1], budget=2)
    gen = torch.Generator().manual_seed(15)
    for _ in range(8):
        gates = rco.compress([torch.ones(1)] * 4, lambda x, keep: x * keep, temperature=1, generator=gen)
        assert sorted(x.item() for x in gates) == [0, 0, 1, 1]


@pytest.mark.parametrize("sizes,bits,budget", [([0, 1], [2, 4], 3), ([1], [2, 2], 2), ([1], [2, 4], 5),
                                                ([2, 3], [2, 4], 11), ([1], [2, 4], 2.5),
                                                ([2, 3, 5], [2, 3, 5], 33)])
def test_bad_or_unreachable_budget(sizes, bits, budget):
    with pytest.raises(ValueError):
        RCO(sizes, bits, budget)


def test_wrong_layer_size_and_nonfinite_signal_do_not_corrupt_allocation():
    rco = RCO([2, 2], [2, 4], budget=12)
    original = rco.logits.detach().clone()
    with pytest.raises(ValueError):
        rco.compress([torch.ones(2), torch.ones(3)], lambda w, bits: w)
    with pytest.raises(ValueError, match="shape"):
        rco.compress([torch.ones(2)] * 2, lambda w, bits: w.mean())
    with pytest.raises(ValueError):
        rco.step(rco.logits.sum() * float("nan"))
    assert torch.equal(original, rco.logits)
