"""RCO controls the allocation, independently of the quantizer that produces candidates."""
import itertools
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rco import RCO, _DensePlan, _SparsePlan


def _ref_dict_dp(sizes, bits, budget, scores: torch.Tensor) -> list[int]:
    """Verbatim reference sparse dict DP from the original RCO specification."""
    remaining = sum(sizes)
    low, high = min(bits), max(bits)
    frontier = {0: 0.0}
    history = []
    for size, row in zip(sizes, scores.detach().tolist(), strict=True):
        remaining -= size
        lower = budget - remaining * high
        upper = budget - remaining * low
        best, choices = {}, {}
        for spent, score in frontier.items():
            for k, bit in enumerate(bits):
                cost = spent + size * bit
                value = score + row[k]
                if lower <= cost <= upper and value > best.get(cost, -math.inf):
                    best[cost] = value
                    choices[cost] = k
        if not best:
            raise ValueError("no discrete assignment meets the exact budget")
        history.append(choices)
        frontier = best
    cost = budget
    result = []
    for size, choices in zip(reversed(sizes), reversed(history)):
        k = choices[cost]
        result.append(k)
        cost -= size * bits[k]
    return result[::-1]


def _ref_bisect_shift(logits: torch.Tensor, bits: list[int], sizes: list[int], budget: int) -> float:
    cost = torch.tensor(bits, dtype=torch.float64)
    size = torch.tensor(sizes, dtype=torch.float64)[:, None]
    hi = float(logits.max() - logits.min()) + 64.0
    lo = -hi
    for _ in range(64):
        shift = (lo + hi) / 2.0
        probs = (logits + shift * cost).softmax(-1)
        error = float((size * probs * cost).sum()) - budget
        if abs(error) <= budget * 1e-13:
            return shift
        if error < 0:
            lo = shift
        else:
            hi = shift
    raise ArithmeticError("bisection failed")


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


@pytest.mark.parametrize(
    "name,sizes,bits,bpw_frac",
    [
        ("gqa_4l", [4, 1, 1, 4, 11, 11, 11] * 4, [33, 37, 41, 42, 49, 55], 0.42),
        ("gqa_with_stray_coprime", [13] + [4, 1, 1, 4, 11, 11, 11] * 3, [33, 37, 41, 42, 49, 55], 0.48),
        ("dory_8l", [16, 16, 128] * 8, [33, 37, 41, 42, 49, 55], 0.55),
        ("moe_4sizes", [1, 4, 16, 64] * 4, [33, 37, 41, 42, 49, 55], 0.37),
        ("unsorted_bits", [3, 5, 7, 11, 5, 3, 7, 11], [55, 33, 49, 37, 42, 41], 0.50),
        ("scaled_bits_gcd4", [6, 12, 18, 6, 12, 18], [2, 6, 10, 14], 0.50),
        ("single_group", [7], [2, 5, 9], None),
    ],
)
def test_lattice_dp_matches_reference_dict_dp_across_topologies(name, sizes, bits, bpw_frac):
    scale = 256 if name != "single_group" else 1
    scaled_sizes = [s * scale for s in sizes]
    low, high = min(bits), max(bits)
    total = sum(scaled_sizes)
    if bpw_frac is None:
        budget = scaled_sizes[0] * bits[1]
    else:
        g_size = math.gcd(*scaled_sizes)
        g_bit = math.gcd(*(b - low for b in bits if b != low))
        step = g_size * g_bit
        raw = low * total + bpw_frac * (high - low) * total
        budget = int(round((raw - low * total) / step)) * step + low * total

    rco = RCO(scaled_sizes, bits, budget)
    assert isinstance(rco._plan, _DensePlan)

    gen = torch.Generator().manual_seed(12345)
    scores = torch.randn(len(scaled_sizes), len(bits), dtype=torch.float64, generator=gen)
    got = rco._indices(scores)
    ref = _ref_dict_dp(scaled_sizes, bits, budget, scores)
    assert got == ref
    assert sum(s * bits[k] for s, k in zip(scaled_sizes, got)) == budget

    # Tied scores (linear prior s * b): exact optimal objective and exact budget.
    tied = torch.tensor([[float(b) * (1.0 + (i % 3)) for b in bits] for i in range(len(scaled_sizes))],
                        dtype=torch.float64)
    got_tied = rco._indices(tied)
    ref_tied = _ref_dict_dp(scaled_sizes, bits, budget, tied)
    assert sum(s * bits[k] for s, k in zip(scaled_sizes, got_tied)) == budget
    got_obj = sum(tied[i, k].item() for i, k in enumerate(got_tied))
    ref_obj = sum(tied[i, k].item() for i, k in enumerate(ref_tied))
    assert got_obj == pytest.approx(ref_obj, rel=1e-12, abs=1e-12)


def test_large_bit_menu_over_256_uses_uint16_choices():
    sizes = [1, 2, 3, 2]
    bits = list(range(260))
    budget = 500
    rco = RCO(sizes, bits, budget)
    gen = torch.Generator().manual_seed(77)
    scores = torch.randn(len(sizes), len(bits), dtype=torch.float64, generator=gen)
    got = rco._indices(scores)
    ref = _ref_dict_dp(sizes, bits, budget, scores)
    assert got == ref
    assert sum(s * bits[k] for s, k in zip(sizes, got)) == budget


@pytest.mark.parametrize("bits", [[0, 1], [7, 3]])
def test_uniform_binary_fast_path_exact_parity_ties_and_nonfinite(bits):
    n = 40
    sizes = [4] * n
    hi_count = 17
    low, high = min(bits), max(bits)
    budget = 4 * (n * low + hi_count * (high - low))
    rco = RCO(sizes, bits, budget)
    assert isinstance(rco._plan, _DensePlan)
    assert rco._plan.uniform_binary is not None

    gen = torch.Generator().manual_seed(99)
    scores = torch.randn(n, 2, dtype=torch.float64, generator=gen)
    got = rco._indices(scores)
    ref = _ref_dict_dp(sizes, bits, budget, scores)
    assert got == ref

    # Tied gains: optimal objective, exact budget, and deterministic across calls.
    tied = torch.zeros(n, 2, dtype=torch.float64)
    tied[:5, 1] = 3.0
    tied[5:25, 1] = 1.0
    got_t1 = rco._indices(tied)
    got_t2 = rco._indices(tied)
    ref_t = _ref_dict_dp(sizes, bits, budget, tied)
    assert got_t1 == got_t2
    assert sum(s * bits[k] for s, k in zip(sizes, got_t1)) == budget
    assert sum(tied[i, k].item() for i, k in enumerate(got_t1)) == pytest.approx(
        sum(tied[i, k].item() for i, k in enumerate(ref_t))
    )

    # Non-finite entry falls back cleanly to exact DP and excludes -inf.
    masked = scores.clone()
    hi_idx = bits.index(high)
    masked[0, hi_idx] = float("-inf")
    got_m = rco._indices(masked)
    ref_m = _ref_dict_dp(sizes, bits, budget, masked)
    assert got_m == ref_m
    assert got_m[0] != hi_idx


def test_sparse_fallback_matches_brute_force_on_huge_coprime_sizes():
    sizes = [1_000_003, 1_000_033, 1_000_037, 1_000_039]
    bits = [2, 3, 5]
    choice_target = (0, 2, 1, 2)
    budget = sum(s * bits[k] for s, k in zip(sizes, choice_target))
    rco = RCO(sizes, bits, budget)
    assert isinstance(rco._plan, _SparsePlan)

    gen = torch.Generator().manual_seed(314)
    scores = torch.randn(len(sizes), len(bits), dtype=torch.float64, generator=gen)
    got = rco._indices(scores)
    feasible = [
        c for c in itertools.product(range(len(bits)), repeat=len(sizes))
        if sum(s * bits[k] for s, k in zip(sizes, c)) == budget
    ]
    best = list(max(feasible, key=lambda c: sum(scores[i, k].item() for i, k in enumerate(c))))
    assert got == best

    # Infeasible huge coprime budget must raise cleanly without dense OOM.
    with pytest.raises(ValueError, match="no discrete assignment"):
        RCO(sizes, bits, budget + 1)


@pytest.mark.parametrize(
    "sizes,bits,budget",
    [
        ([4, 8], [2, 6], 26),             # fails step GCD
        ([4, 4, 11], [0, 1], 13),         # passes GCD=1 & range, fails CRT/reachability
        ([4, 6, 10], [0, 3, 7], 23),      # passes GCD=1 & range, fails subset-sum reachability
        ([7], [2, 5, 9], 21),             # single group, 21 not in {14, 35, 63}
    ],
)
def test_infeasible_budgets_rejected_at_every_stage(sizes, bits, budget):
    with pytest.raises(ValueError, match="no discrete assignment"):
        RCO(sizes, bits, budget)


def test_indices_ieee754_nonfinite_and_shape_validation():
    sizes, bits, budget = [2, 3, 5], [2, 3, 5], 34
    rco = RCO(sizes, bits, budget)
    base_scores = torch.tensor([[2.0, 5.0, 6.0], [8.0, 2.0, 0.0], [-2.0, 1.0, 4.0]], dtype=torch.float64)

    # -inf masks out a choice; matches reference dict DP.
    s_ninf = base_scores.clone()
    s_ninf[0, 2] = float("-inf")
    assert rco._indices(s_ninf) == _ref_dict_dp(sizes, bits, budget, s_ninf)

    # NaN entry is ignored rather than poisoning argmax.
    s_nan = base_scores.clone()
    s_nan[0, 0] = float("nan")
    assert rco._indices(s_nan) == _ref_dict_dp(sizes, bits, budget, s_nan)

    # +inf on a feasible choice wins without making unreachable costs reachable.
    s_pinf = base_scores.clone()
    s_pinf[2, 2] = float("inf")
    got_pinf = rco._indices(s_pinf)
    assert got_pinf == _ref_dict_dp(sizes, bits, budget, s_pinf)
    assert sum(s * bits[k] for s, k in zip(sizes, got_pinf)) == budget

    # Entire row -inf or NaN has no finite assignment -> ValueError.
    for bad_val in (float("-inf"), float("nan")):
        s_bad = base_scores.clone()
        s_bad[1, :] = bad_val
        with pytest.raises(ValueError, match="no discrete assignment"):
            rco._indices(s_bad)

    # Float32 scores work cleanly; wrong shapes raise ValueError.
    assert rco._indices(base_scores.float()) == _ref_dict_dp(sizes, bits, budget, base_scores.float())
    with pytest.raises(ValueError, match="expected scores"):
        rco._indices(torch.zeros(2, 3, dtype=torch.float64))
    with pytest.raises(ValueError, match="expected scores"):
        rco._indices(torch.zeros(3, 2, dtype=torch.float64))


def test_newton_retract_matches_bisection_and_extreme_regimes():
    sizes = [4, 1, 1, 4, 11, 11, 11] * 8
    bits = [33, 37, 41, 42, 49, 55]
    total = sum(sizes)
    gen = torch.Generator().manual_seed(2026)

    for budget, scale, atol in (
        (int(2.75 * 16 * total), 1.0, 1e-11),
        (min(bits) * total + 4, 1.0, 1e-8),
        (max(bits) * total - 6, 1.0, 1e-8),
        (int(2.90 * 16 * total), 40.0, 1e-8),
    ):
        rco = RCO(sizes, bits, budget)
        init_logits = torch.randn(len(sizes), len(bits), dtype=torch.float64, generator=gen) * scale
        ref_shift = _ref_bisect_shift(init_logits, bits, sizes, budget)

        with torch.no_grad():
            rco.logits.copy_(init_logits)
            rco._retract()
        expected = init_logits + ref_shift * torch.tensor(bits, dtype=torch.float64)
        torch.testing.assert_close(rco.logits.detach(), expected, rtol=1e-9, atol=atol)
        probs = rco.logits.detach().softmax(-1)
        actual_cost = float((rco._size * probs * rco._cost).sum())
        assert abs(actual_cost - budget) <= budget * 1e-13

        # Torch path matches CPU NumPy path to machine precision.
        hi = float(init_logits.max() - init_logits.min()) + 64.0
        with torch.no_grad():
            rco.logits.copy_(init_logits)
            sh_cpu = rco._retract_shift_cpu(-hi, hi, budget * 1e-13)
            sh_torch = rco._retract_shift_torch(-hi, hi, budget * 1e-13)
        assert abs(sh_cpu - sh_torch) < 1e-12

    # Multi-step RCO.step() trajectory matches reference bisection to < 1e-10.
    budget = int(2.75 * 16 * total)
    rco_newton = RCO(sizes, bits, budget, lr=0.05)
    rco_bisect = RCO(sizes, bits, budget, lr=0.05)
    with torch.no_grad():
        rco_bisect.logits.copy_(rco_newton.logits)
    grad_gen = torch.Generator().manual_seed(909)
    for _ in range(8):
        coeff = torch.randn(len(sizes), len(bits), dtype=torch.float64, generator=grad_gen)
        rco_newton.step((rco_newton.logits.softmax(-1) * coeff).sum())
        # Reference step using exact bisection retraction.
        loss_ref = (rco_bisect.logits.softmax(-1) * coeff).sum()
        grad_ref, = torch.autograd.grad(loss_ref, rco_bisect.logits)
        with torch.no_grad():
            rco_bisect.logits.grad = grad_ref.clone()
            normal = rco_bisect._normal()
            rco_bisect.logits.grad.sub_(normal * ((rco_bisect.logits.grad * normal).sum() / normal.square().sum()))
            rco_bisect.optimizer.step()
            sh = _ref_bisect_shift(rco_bisect.logits.detach(), bits, sizes, budget)
            rco_bisect.logits.add_(rco_bisect._cost, alpha=sh)
            normal2 = rco_bisect._normal()
            exp_avg = rco_bisect.optimizer.state[rco_bisect.logits]["exp_avg"]
            exp_avg.sub_(normal2 * ((exp_avg * normal2).sum() / normal2.square().sum()))
    torch.testing.assert_close(rco_newton.logits.detach(), rco_bisect.logits.detach(), rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(
        rco_newton.optimizer.state[rco_newton.logits]["exp_avg"],
        rco_bisect.optimizer.state[rco_bisect.logits]["exp_avg"],
        rtol=1e-10,
        atol=1e-10,
    )

    # Non-finite logits raise ArithmeticError.
    rco_bad = RCO([2, 3], [2, 4], budget=16)
    with torch.no_grad():
        rco_bad.logits[0, 0] = float("nan")
    with pytest.raises(ArithmeticError, match="could not retract"):
        rco_bad._retract()
