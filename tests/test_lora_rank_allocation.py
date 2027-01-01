"""Check the suggested ranks against exact spectra and exhaustive search."""

import itertools
import json
import math

import pytest
import torch

from scripts.lora_rank_allocation import rank_diagnostic


def sv(*values) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float64)


def test_analytic_spectra_exact_numbers():
    result = rank_diagnostic({"a": sv(4, 3, 2, 1), "b": sv(10, 1)}, target_rank=2)
    # default budget = target_rank * module_count = 4
    assert result["budget"] == 4
    assert result["used"] == 4
    assert result["unused"] == 0
    # a: energy 30, uniform top-2 = 25/30, rank_95: cum 16,25,29 >= 28.5 at k=3
    # b: energy 101, uniform rank 2 = every available value -> 101/101, rank_95 = 1
    assert result["modules"]["a"]["energy"] == pytest.approx(30.0)
    assert result["modules"]["a"]["uniform_retained"] == pytest.approx(25.0 / 30.0)
    assert result["modules"]["a"]["rank_95"] == 3
    assert result["modules"]["b"]["energy"] == pytest.approx(101.0)
    assert result["modules"]["b"]["uniform_retained"] == pytest.approx(1.0)
    assert result["modules"]["b"]["rank_95"] == 1
    # greedy marginals after the forced 1/module: a+1 (9) then a+2 (4) beat b+1 (1)
    assert result["modules"]["a"]["allocated_rank"] == 3
    assert result["modules"]["b"]["allocated_rank"] == 1
    assert result["modules"]["a"]["allocated_retained"] == pytest.approx(29.0 / 30.0)
    assert result["modules"]["b"]["allocated_retained"] == pytest.approx(100.0 / 101.0)
    assert result["uniform_retained"] == pytest.approx(126.0 / 131.0)
    assert result["allocated_retained"] == pytest.approx(129.0 / 131.0)
    assert result["allocated_retained"] > result["uniform_retained"]


def test_unsorted_input_sorted_before_truncation():
    assert rank_diagnostic({"m": sv(1, 4, 3)}, 1) == rank_diagnostic({"m": sv(4, 3, 1)}, 1)


def test_dtype_conversion_int_and_fp32():
    result = rank_diagnostic({"i": torch.tensor([3, 1], dtype=torch.int64),
                              "f": torch.tensor([2.0, 1.0], dtype=torch.float32)}, 1)
    assert result["modules"]["i"]["energy"] == pytest.approx(10.0)
    assert result["modules"]["f"]["energy"] == pytest.approx(5.0)


def test_tie_broken_by_module_name_and_deterministic():
    first = rank_diagnostic({"x": sv(2, 1), "y": sv(2, 1)}, 1, budget=3)
    again = rank_diagnostic({"y": sv(2, 1), "x": sv(2, 1)}, 1, budget=3)
    assert first == again  # insertion order must not matter
    # one spare rank, both marginals tie at 1.0 -> lexicographically first wins
    assert first["modules"]["x"]["allocated_rank"] == 2
    assert first["modules"]["y"]["allocated_rank"] == 1


def test_module_keys_sorted_and_names_preserved():
    result = rank_diagnostic({"zz": sv(1), "aa": sv(2)}, 1)
    assert list(result["modules"]) == ["aa", "zz"]


@pytest.mark.parametrize("bad", [sv(-1), sv(1e200), torch.tensor([1j])])
def test_invalid_singular_values_cannot_produce_allocations(bad):
    with pytest.raises(ValueError):
        rank_diagnostic({"m": bad}, 1)


def test_malformed_inputs_raise():
    with pytest.raises(ValueError, match="non-empty"):
        rank_diagnostic({}, 1)
    for bad in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match="target_rank"):
            rank_diagnostic({"m": sv(1)}, bad)
    with pytest.raises(ValueError, match="budget"):
        rank_diagnostic({"m": sv(1), "n": sv(1)}, 1, budget=1)  # < module count
    with pytest.raises(ValueError, match="budget"):
        rank_diagnostic({"m": sv(1)}, 1, budget=False)
    with pytest.raises(ValueError, match="1-D"):
        rank_diagnostic({"m": torch.zeros(2, 2, dtype=torch.float64)}, 1)
    with pytest.raises(TypeError, match="torch.Tensor"):
        rank_diagnostic({"m": [3.0, 1.0]}, 1)
    with pytest.raises(ValueError, match="non-finite"):
        rank_diagnostic({"m": sv(float("nan"), 1)}, 1)
    with pytest.raises(ValueError, match="non-finite"):
        rank_diagnostic({"m": sv(float("inf"))}, 1)


def test_heterogeneous_dimensions_with_empty_qr_spectrum():
    spectra = {
        "deep": sv(5, 4, 3, 2, 1),
        "wide": sv(3, 3),
        "qr_empty": torch.tensor([], dtype=torch.float64),
        "tiny": sv(7),
    }
    result = rank_diagnostic(spectra, target_rank=2)
    assert result["budget"] == 8
    # empty QR spectrum: forced minimum of one rank, zero energy -> 100% retained
    qr = result["modules"]["qr_empty"]
    assert qr["allocated_rank"] == 1
    assert qr["uniform_rank"] == 0
    assert qr["uniform_retained"] == pytest.approx(1.0)
    assert qr["allocated_retained"] == pytest.approx(1.0)
    assert qr["energy"] == pytest.approx(0.0)
    assert qr["rank_95"] == 0
    # single-value module never exceeds its one available rank
    tiny = result["modules"]["tiny"]
    assert tiny["allocated_rank"] == 1
    assert tiny["uniform_rank"] == 1
    assert tiny["rank_95"] == 1
    # deep energy 55, wide energy 18, tiny 49, qr 0 -> total 122
    assert result["modules"]["deep"]["uniform_retained"] == pytest.approx(41.0 / 55.0)
    assert result["allocated_retained"] == pytest.approx((54 + 18 + 49) / 122.0)
    assert result["uniform_retained"] == pytest.approx((41 + 18 + 49) / 122.0)


def test_zero_energy_units_left_unused_and_reported():
    result = rank_diagnostic({"u": sv(5, 0, 0), "v": sv(1)}, target_rank=2)
    assert result["modules"]["u"]["allocated_rank"] == 1  # zero tail gains ignored
    assert result["used"] == 2
    assert result["unused"] == 2
    assert result["allocated_retained"] == pytest.approx(1.0)


def test_all_zero_energy_is_full_retention():
    result = rank_diagnostic({"z": sv(0, 0)}, target_rank=3)
    assert result["budget"] == 3
    assert result["modules"]["z"]["allocated_rank"] == 1
    assert result["modules"]["z"]["rank_95"] == 0
    assert result["uniform_retained"] == pytest.approx(1.0)
    assert result["allocated_retained"] == pytest.approx(1.0)


def test_budget_equals_module_count_gives_uniform_floor():
    result = rank_diagnostic({"a": sv(5, 1), "b": sv(3, 2)}, 1, budget=2)
    assert result["used"] == 2
    assert result["unused"] == 0
    for name in ("a", "b"):
        assert result["modules"][name]["allocated_rank"] == 1
        assert result["modules"][name]["allocated_retained"] == pytest.approx(
            result["modules"][name]["uniform_retained"])
    assert result["allocated_retained"] == pytest.approx(result["uniform_retained"])


def test_oversized_budget_caps_at_available_ranks():
    result = rank_diagnostic({"a": sv(5, 1), "b": sv(3)}, 1, budget=100)
    assert result["used"] == 3  # a capped at 2 available, b at 1
    assert result["unused"] == 97
    assert result["allocated_retained"] == pytest.approx(1.0)


def test_json_strict_and_key_set():
    result = rank_diagnostic({"a": sv(4, 2), "b": sv(1)}, 1)
    payload = json.loads(json.dumps(result, allow_nan=False))
    assert math.isfinite(payload["uniform_retained"])
    assert set(payload) == {"budget", "used", "unused", "uniform_retained",
                            "allocated_retained", "modules"}
    for module in payload["modules"].values():
        assert set(module) == {"allocated_rank", "uniform_rank", "uniform_retained",
                               "allocated_retained", "energy", "rank_95"}


def test_exhaustive_tiny_optimality():
    spectra = {"a": sv(3, 2, 1), "b": sv(2, 2, 0), "c": sv(4)}
    result = rank_diagnostic(spectra, target_rank=2, budget=5)
    s2 = {n: (t ** 2).tolist() for n, t in spectra.items()}
    ranges = [len(values) for values in s2.values()]
    best = -1.0
    winners = []
    for ranks in itertools.product(*(range(1, cap + 1) for cap in ranges)):
        if sum(ranks) > 5:
            continue
        captured = sum(sum(s2[n][:k]) for n, k in zip(("a", "b", "c"), ranks))
        if captured > best + 1e-12:
            best, winners = captured, [ranks]
        elif abs(captured - best) <= 1e-12:
            winners.append(ranks)
    got = tuple(result["modules"][n]["allocated_rank"] for n in ("a", "b", "c"))
    assert got in winners
    assert result["used"] == sum(got)
    assert result["allocated_retained"] == pytest.approx(best / 38.0)  # total energy
