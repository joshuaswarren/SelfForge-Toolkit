"""Tests for scripts/seed_pinning.py (HALO T2-05/T2-06 seed pinning + McNemar)."""
from __future__ import annotations

import array
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import seed_pinning as sp  # noqa: E402


class TestPinSeed:
    def test_stable_across_calls(self):
        assert sp.pin_seed("row-1", 0, 0) == sp.pin_seed("row-1", 0, 0)

    def test_differs_by_each_component(self):
        base = sp.pin_seed("row-1", 0, 0)
        assert sp.pin_seed("row-2", 0, 0) != base
        assert sp.pin_seed("row-1", 1, 0) != base
        assert sp.pin_seed("row-1", 0, 1) != base

    def test_within_32_bits(self):
        assert all(0 <= sp.pin_seed(f"r{i}", i, i) < 2**32 for i in range(20))

    def test_int_and_str_row_ids_are_representation_stable(self):
        # int 1 and str "1" are the same row; the pin must not depend on
        # how the caller typed the id.
        assert sp.pin_seed(1, 0, 0) == sp.pin_seed("1", 0, 0)


    @pytest.mark.parametrize("a,b", [
        (("a|0", 1, "r"), ("a", 0, "1|r")),
        (("a|", 0, "r"), ("a", "|0", "r")),
        (("a\\", 0, "r"), ("a", "\\|0", "r")),
        (("a\\|0", 1, "r"), ("a\\", 0, "1|r")),
    ])
    def test_delimiters_inside_ids_do_not_collide(self, a, b):
        assert sp.pin_seed(*a) != sp.pin_seed(*b)
        result = sp.equivalence_gate(lambda x: x, lambda x: x, [(*a, 1), (*b, 1)])
        assert len(result["pins"]) == 2


class TestDraws:
    def test_uniform_is_deterministic_and_bounded(self):
        for _ in range(3):
            assert 0.0 <= sp.draw_for("r", 0, 0) < 1.0
        assert sp.draw_for("r", 0, 0) == sp.draw_for("r", 0, 0)

    def test_int_draw_is_deterministic(self):
        assert sp.draw_for("r", 0, 0, kind="int") == sp.draw_for("r", 0, 0, kind="int")
        assert 0 <= sp.draw_for("r", 0, 0, kind="int") < 2**31

    def test_choice_bounds_and_determinism(self):
        assert sp.draw_choice("r", 0, 0, 10) == sp.draw_choice("r", 0, 0, 10)
        assert 0 <= sp.draw_choice("r", 0, 0, 10) < 10
        with pytest.raises(ValueError):
            sp.draw_choice("r", 0, 0, 0)

    def test_unknown_kind_raises(self):
        with pytest.raises(ValueError):
            sp.draw_for("r", 0, 0, kind="gaussian")


class TestCrossSeedVariance:
    def test_reports_per_row_spread(self):
        result = sp.cross_seed_variance(
            lambda row, s, q, seed: (seed % 5) + (0.1 * s),
            rows=["a"], samples=[0, 1], requests=[0], seeds=[1, 2, 3])
        assert result["per_row"]["a"]["n"] == 6
        assert result["per_row"]["a"]["spread"] > 0
        assert result["global_min"] == 1.0
        assert result["global_max"] == pytest.approx(3.1)

    def test_iterator_axes_run_every_draw(self):
        calls = []

        def draw(*key):
            calls.append(key)
            return 1.0

        result = sp.cross_seed_variance(
            draw, rows=iter(["a", "b"]), samples=iter([0, 1]),
            requests=iter([0, 1]), seeds=iter([7, 8]))
        assert len(calls) == len(set(calls)) == 16
        assert result["seeds"] == [7, 8]
        assert {row: r["n"] for row, r in result["per_row"].items()} == {"a": 8, "b": 8}

    def test_empty_seed_iterator_raises(self):
        with pytest.raises(ValueError):
            sp.cross_seed_variance(lambda *a: 1.0, rows=["a"], samples=[0],
                                   requests=[0], seeds=iter([]))

    def test_seed_spread_is_separate_from_pooled_spread(self):
        by_sample = sp.cross_seed_variance(
            lambda row, s, q, seed: 100 * s,
            rows=["a"], samples=[0, 1], requests=[0], seeds=[1, 2])
        assert by_sample["spread"] == 100
        assert by_sample["seed_spread"] == by_sample["per_row"]["a"]["seed_spread"] == 0
        by_seed = sp.cross_seed_variance(
            lambda row, s, q, seed: 100 * s + seed,
            rows=["a"], samples=[0, 1], requests=[0], seeds=[1, 4])
        assert by_seed["seed_spread"] == 3

    def test_empty_seeds_raises(self):
        with pytest.raises(ValueError):
            sp.cross_seed_variance(lambda *a: 1.0, rows=["a"], samples=[0],
                                   requests=[0], seeds=[])

    def test_non_finite_draw_raises(self):
        with pytest.raises(ValueError):
            sp.cross_seed_variance(lambda *a: float("nan"), rows=["a"], samples=[0],
                                   requests=[0], seeds=[1])


class TestMcNemar:
    def test_strong_difference_is_ok(self):
        result = sp.mcnemar([(True, False)] * 10 + [(False, True)])
        assert result["ok"] is True
        assert result["better"] == "a"
        assert result["p_value"] < 0.05

    def test_tie_is_not_ok(self):
        result = sp.mcnemar([(True, False)] * 3 + [(False, True)] * 3)
        assert result["ok"] is False
        assert result["better"] == "tie"
        assert result["p_value"] == 1.0

    def test_too_few_discordant_is_not_ok(self):
        result = sp.mcnemar([(True, False)] * 2 + [(True, True)] * 5)
        assert result["ok"] is False
        assert result["discordant"] == 2

    def test_concordant_pairs_do_not_count(self):
        result = sp.mcnemar([(True, True)] * 10 + [(False, False)] * 10)
        assert result["discordant"] == 0
        assert result["ok"] is False

    def test_better_b(self):
        result = sp.mcnemar([(False, True)] * 10 + [(True, False)])
        assert result["ok"] is True
        assert result["better"] == "b"


    @pytest.mark.parametrize("pair", [("false", False), (1, False), (None, True)])
    def test_non_boolean_outcomes_raise(self, pair):
        with pytest.raises(ValueError):
            sp.mcnemar([pair] * 6)

    @pytest.mark.parametrize("alpha", [0, 1, 1.1, -0.1, float("nan"), float("inf"), True, "0.05"])
    def test_alpha_outside_open_unit_interval_raises(self, alpha):
        with pytest.raises(ValueError):
            sp.mcnemar([(True, False)] * 6, alpha=alpha)

    def test_small_p_value_keeps_its_precision(self):
        assert sp.mcnemar([(True, False)] * 22)["p_value"] == 2.0**-21


class TestEquivalenceGate:
    def test_in_place_candidate_cannot_change_reference_or_caller(self):
        def increment(x):
            x[0] += 1
            return x

        payload = [0]
        result = sp.equivalence_gate(lambda x: x, increment, [("r", 0, 0, payload)])
        assert result["ok"] is False
        assert result["first_mismatch"]["reference"] == [0]
        assert result["first_mismatch"]["candidate"] == [1]
        assert payload == [0]

    def test_in_place_reference_does_not_feed_candidate(self):
        def double(x):
            x["v"][0] *= 2
            return x["v"]

        payload = {"v": [3]}
        result = sp.equivalence_gate(double, double, [("r", 0, 0, payload)])
        assert result["ok"] is True
        assert payload == {"v": [3]}

    def test_reference_result_is_snapshotted(self):
        shared = [0]

        def candidate(_):
            shared[0] = 9
            return [9]

        result = sp.equivalence_gate(lambda _: shared, candidate, [("r", 0, 0, 1)])
        assert result["ok"] is False
        assert result["first_mismatch"]["reference"] == [0]

    @pytest.mark.parametrize("ref,cand", [
        (True, 1), (1.0, 1), (0.0, -0.0), ([1], (1,)), ([True], [1]),
        ({"a": 1}, {"a": True}), ({1: "x"}, {True: "x"}), ({1}, {True}),
        (complex(0.0, 0.0), complex(0.0, -0.0)),
        (array.array("d", [0.0]), array.array("d", [-0.0])),
        (b"a", bytearray(b"a")),
    ])
    def test_exact_mode_is_type_and_bit_aware(self, ref, cand):
        inputs = [("r", 0, 0, None)]
        assert sp.equivalence_gate(lambda _: ref, lambda _: cand, inputs)["ok"] is False
        assert sp.equivalence_gate(lambda _: ref, lambda _: ref, inputs)["ok"] is True
        assert sp.equivalence_gate(lambda _: cand, lambda _: cand, inputs)["ok"] is True

    @pytest.mark.parametrize("value", [float("nan"), float("inf")])
    def test_bit_identical_non_finite_outputs_match(self, value):
        for tolerance in (0.0, 1e-6):
            assert sp.equivalence_gate(lambda _: value, lambda _: value,
                                       [("r", 0, 0, None)], tolerance=tolerance)["ok"]

    def test_no_inputs_is_not_evidence(self):
        result = sp.equivalence_gate(lambda x: x, lambda x: x, [])
        assert result["ok"] is False
        assert result["checked"] == 0

    @pytest.mark.parametrize("tolerance", [float("inf"), float("nan"), -1.0, True, "0"])
    def test_invalid_tolerance_raises(self, tolerance):
        with pytest.raises(ValueError):
            sp.equivalence_gate(lambda x: 0.0, lambda x: 999.0, [("r", 0, 0, 1)],
                                tolerance=tolerance)

    def test_identical_callables_pass(self):
        result = sp.equivalence_gate(lambda x: x * 2, lambda x: x * 2,
                                    [("r", 0, 0, 21), ("r", 1, 0, 7)])
        assert result["ok"] is True
        assert result["checked"] == 2

    def test_mismatch_reports_first(self):
        result = sp.equivalence_gate(lambda x: x * 2, lambda x: x * 2 + 1,
                                      [("r", 0, 0, 21)])
        assert result["ok"] is False
        assert result["first_mismatch"]["reference"] == 42
        assert result["first_mismatch"]["candidate"] == 43
        assert result["first_mismatch"]["seed"] == sp.pin_seed("r", 0, 0)

    def test_float_tolerance(self):
        assert sp.equivalence_gate(lambda x: 0.1 + 0.2, lambda x: 0.3,
                                   [("r", 0, 0, 1)], tolerance=1e-9)["ok"]
        assert not sp.equivalence_gate(lambda x: 0.1 + 0.2, lambda x: 0.3,
                                       [("r", 0, 0, 1)])["ok"]

    def test_list_outputs_compare_elementwise(self):
        result = sp.equivalence_gate(lambda x: [x, x + 1], lambda x: [x, x + 1],
                                     [("r", 0, 0, 3)])
        assert result["ok"] is True

    def test_pins_recorded_for_every_input(self):
        result = sp.equivalence_gate(lambda x: x, lambda x: x,
                                     [("r", 0, 0, 1), ("r", 1, 0, 2)])
        assert result["pins"]["r|0|0"] == sp.pin_seed("r", 0, 0)
        assert result["pins"]["r|1|0"] == sp.pin_seed("r", 1, 0)
