"""Tests for scripts/frostbite_reward_swap.py (Workbook #291) — the Frostbite
reward-swap OOD eval over frozen Coreglass hardware profiles.

Everything here is deterministic and CPU-only: profiles are frozen copies of
the coreglass calibration numbers and each recipe's metrics come from the
roofline model. No weights, no GPU, no downloads.
"""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import frostbite_reward_swap as frs  # noqa: E402


def _profile(key: str = "m5-max") -> frs.FrozenProfile:
    return frs.freeze_profile(frs.COREGLASS_PROFILES[key])


def _replace_workload(**kw) -> frs.Workload:
    return dataclasses.replace(frs.DEFAULT_WORKLOAD, **kw)


class TestFreezeProfile:
    def test_freeze_pins_the_numbers_and_is_immutable(self):
        src = dict(frs.COREGLASS_PROFILES["m5-max"])
        prof = frs.freeze_profile(src)
        assert len(prof.digest) == 64
        assert prof.flops_per_s == 65e12
        assert prof.bandwidth_bytes_per_s == 560e9
        # mutating the source mapping afterwards cannot touch the frozen profile
        src["BW"] = 1.0
        assert prof.bandwidth_bytes_per_s == 560e9
        assert frs.freeze_profile(frs.COREGLASS_PROFILES["m5-max"]).digest == prof.digest
        # any change to a pinned number changes the digest
        changed = dict(frs.COREGLASS_PROFILES["m5-max"], BW=561e9)
        assert frs.freeze_profile(changed).digest != prof.digest
        with pytest.raises(dataclasses.FrozenInstanceError):
            prof.name = "other"

    def test_freeze_rejects_bad_profiles(self):
        good = frs.COREGLASS_PROFILES["m5-max"]
        bad = [
            {},
            dict(good, name=""),
            dict(good, vendor=" "),
            dict(good, F=0.0),
            dict(good, F=-1.0),
            dict(good, F=float("nan")),
            dict(good, BW=float("inf")),
            dict(good, BW="560e9"),
            dict(good, F=True),
            dict(good, tensor_gemm_dtype=7),
        ]
        for profile in bad:
            with pytest.raises(ValueError):
                frs.freeze_profile(profile)
        with pytest.raises(ValueError):
            frs.freeze_profile(["not", "a", "mapping"])

    def test_bundled_profiles_carry_the_coreglass_calibrations(self):
        expected = {
            "m5-max": ("Apple M5 Max", "apple", 65e12, 560e9),
            "m1-ultra": ("Apple M1 Ultra", "apple", 13.14e12, 730144440320),
            "b60": ("Intel Arc Pro B60", "intel", 98.18e12, 442e9),
            "gb10": ("NVIDIA DGX Spark GB10", "nvidia", 127e12, 246e9),
            "rx9070": ("AMD Radeon RX 9070", "amd", 27.066e12, 610e9),
        }
        assert set(frs.COREGLASS_PROFILES) == set(expected)
        for key, (name, vendor, flops, bw) in expected.items():
            prof = _profile(key)
            assert (prof.name, prof.vendor) == (name, vendor)
            assert prof.flops_per_s == flops
            assert prof.bandwidth_bytes_per_s == bw

    def test_load_profile_keys_display_names_and_json_paths(self, tmp_path):
        prof = _profile("m5-max")
        assert frs.load_profile("m5-max").digest == prof.digest
        assert frs.load_profile("Apple M5 Max").digest == prof.digest
        path = tmp_path / "m5-max.json"
        path.write_text(json.dumps(frs.COREGLASS_PROFILES["m5-max"]))
        assert frs.load_profile(path).digest == prof.digest
        path.write_text("{not json")
        with pytest.raises(ValueError):
            frs.load_profile(path)
        with pytest.raises(ValueError):
            frs.load_profile("no-such-profile")


class TestRooflineModel:
    def test_recipe_table_is_deterministic_and_modeled(self):
        prof = _profile()
        table = frs.recipe_table(prof)
        assert table == frs.recipe_table(prof)
        assert [row["recipe"] for row in table] == [r.name for r in frs.RECIPES]
        for row in table:
            assert row["prov"] == "modeled"
            assert row["latency_ms"] > 0
            assert row["tok_s"] == pytest.approx(1000.0 / row["latency_ms"], rel=1e-5)
            assert row["vram_mb"] > 0
            assert row["bound"] == "memory"  # 8B decode on this profile is bandwidth-bound
            assert isinstance(row["in_cap"], bool)
            assert row["ulp_error"] >= 0

    def test_latency_is_the_roofline_bound_over_efficiency(self):
        prof = _profile("rx9070")
        wk = frs.DEFAULT_WORKLOAD
        recipe = frs.RECIPES_BY_NAME["w4a16-fused"]
        bytes_moved = (wk.weight_bytes * recipe.weight_bits / 16
                       + wk.kv_bytes * recipe.kv_bits / 16)
        want = max(wk.flops / prof.flops_per_s,
                   bytes_moved / prof.bandwidth_bytes_per_s) / recipe.efficiency * 1e3
        got = frs.recipe_metrics(prof, recipe, wk)
        assert got["latency_ms"] == pytest.approx(want, rel=1e-5)
        assert got["vram_mb"] == pytest.approx(bytes_moved / (1 << 20) + recipe.scratch_mb, rel=1e-5)

    def test_lower_bit_recipes_move_fewer_bytes(self):
        prof = _profile()
        by_name = {row["recipe"]: row for row in frs.recipe_table(prof)}
        assert by_name["w4kv4-fused"]["vram_mb"] < by_name["w4a16-fused"]["vram_mb"]
        assert by_name["w4a16-fused"]["vram_mb"] < by_name["fp16-fused"]["vram_mb"]


class TestObjectives:
    def test_objectives_select_different_optima(self):
        table = frs.recipe_table(_profile())
        assert frs.best_recipe("min_latency", table)["recipe"] == "w4kv4-fused"
        assert frs.best_recipe("min_vram", table)["recipe"] == "w4kv4-fused"
        assert frs.best_recipe("max_tok_s_capped", table)["recipe"] == "w4a16-fused"
        exact = frs.best_recipe("zero_ulp_parity", table)
        assert exact["ulp_error"] == 0
        assert len({frs.best_recipe(o, table)["recipe"] for o in frs.OBJECTIVES}) >= 3

    def test_ratio_objectives_normalise_to_one_at_the_optimum(self):
        table = frs.recipe_table(_profile())
        for objective in ("min_latency", "min_vram"):
            rewards = [frs.objective_reward(objective, row, table) for row in table]
            assert max(rewards) == pytest.approx(1.0)
            assert min(rewards) < 1.0

    def test_zero_ulp_reward_is_binary_exact(self):
        table = frs.recipe_table(_profile())
        for row in table:
            want = 1.0 if row["ulp_error"] == 0 else 0.0
            assert frs.objective_reward("zero_ulp_parity", row, table) == want
        assert {row["recipe"] for row in table if row["ulp_error"] == 0} == {
            "fp16-fused", "fp16-unfused"}

    def test_capped_objective_zeroes_an_over_cap_recipe(self):
        prof = _profile()
        table = frs.recipe_table(prof)
        by_name = {row["recipe"]: row for row in table}
        assert not by_name["w4kv4-fused"]["in_cap"]  # fastest recipe breaches the cap
        assert frs.objective_reward("max_tok_s_capped", by_name["w4kv4-fused"], table) == 0.0
        assert frs.objective_reward("max_tok_s_capped", by_name["w4a16-fused"], table) == 1.0

    def test_power_and_thermal_caps_each_move_the_winner(self):
        prof = _profile()
        open_caps = _replace_workload(power_cap_w=100.0, thermal_cap_c=100.0)
        table = frs.recipe_table(prof, open_caps)
        assert frs.best_recipe("max_tok_s_capped", table)["recipe"] == "w4kv4-fused"

        tight_power = _replace_workload(power_cap_w=30.0, thermal_cap_c=100.0)
        table = frs.recipe_table(prof, tight_power)
        assert frs.best_recipe("max_tok_s_capped", table)["recipe"] == "w4a16-fused"

        # a low thermal-rise envelope where only the thermal cap excludes the
        # fastest recipe (w4kv4 reaches 47 C, w4a16 39 C)
        rise = _replace_workload(power_cap_w=100.0, thermal_rise_c=20.0, thermal_cap_c=47.0)
        table = frs.recipe_table(prof, rise)
        assert frs.best_recipe("max_tok_s_capped", table)["recipe"] == "w4kv4-fused"
        tighter_thermal = dataclasses.replace(rise, thermal_cap_c=46.0)
        table = frs.recipe_table(prof, tighter_thermal)
        assert frs.best_recipe("max_tok_s_capped", table)["recipe"] == "w4a16-fused"

    def test_unknown_objective_is_refused(self):
        table = frs.recipe_table(_profile())
        with pytest.raises(ValueError):
            frs.objective_reward("max_tokens", table[0], table)
        with pytest.raises(ValueError):
            frs.best_recipe("max_tokens", table)


class TestPolicyEvaluation:
    def test_objective_aware_policy_tracks_the_swap(self):
        ev = frs.evaluate_policy(frs.objective_aware_policy, _profile())
        s = ev["summary"]
        assert s["id_score"] == 1.0
        assert s["ood_score"] == 1.0
        assert s["generalization_gap"] == 0.0
        assert s["ood_optimal_rate"] == 1.0
        assert s["recipe_collapsed"] is False
        assert len(s["distinct_recipes"]) >= 3
        for task in ev["tasks"]:
            assert task["optimal"] is True
            assert task["recipe"] == task["best_recipe"]
            assert task["reward"] == 1.0

    def test_memorized_policy_fails_the_swapped_objectives(self):
        ev = frs.evaluate_policy(frs.memorized_policy(), _profile())
        s = ev["summary"]
        assert s["recipe_collapsed"] is True
        assert s["distinct_recipes"] == ["w4a16-fused"]
        assert s["id_score"] == 1.0  # it was trained on max_tok_s_capped
        assert s["ood_score"] < 0.7
        assert s["generalization_gap"] > 0.3
        assert s["ood_optimal_rate"] == 0.0
        per = ev["per_objective"]
        assert per["max_tok_s_capped"]["optimal"] is True
        assert per["min_latency"]["reward"] < 1.0
        assert per["min_vram"]["reward"] < 1.0
        assert per["zero_ulp_parity"]["reward"] == 0.0
        assert per["min_latency"]["best_recipe"] != per["min_latency"]["recipe"]

    def test_swap_works_with_any_training_objective(self):
        ev = frs.evaluate_policy(frs.memorized_policy("zero_ulp_parity"), _profile(),
                                 train_objective="zero_ulp_parity")
        s = ev["summary"]
        assert s["recipe_collapsed"] is True
        assert s["id_score"] == 1.0
        assert ev["per_objective"]["zero_ulp_parity"]["optimal"] is True
        assert ev["per_objective"]["zero_ulp_parity"]["recipe"] == "fp16-fused"
        assert ev["per_objective"]["max_tok_s_capped"]["reward"] == 0.0  # fp16-fused breaches the cap
        assert s["ood_score"] < 0.5

    def test_reward_swap_report_separates_causal_from_memorized(self):
        prof = _profile()
        report = frs.reward_swap_report(prof)
        assert report["schema"] == frs.SCHEMA
        assert report["frozen_profile"]["digest"] == prof.digest
        assert report["train_objective"] == frs.DEFAULT_TRAIN_OBJECTIVE
        assert report["objectives"] == list(frs.OBJECTIVES)
        sep = report["separation"]
        assert sep["separated"] is True
        assert sep["ood_separation"] > 0.3
        assert sep["aware_ood_score"] == 1.0
        assert sep["memorized_recipe_collapsed"] is True
        assert report == frs.reward_swap_report(prof)  # deterministic

    def test_every_bundled_profile_shows_the_separation(self):
        for key in frs.COREGLASS_PROFILES:
            report = frs.reward_swap_report(_profile(key))
            assert report["separation"]["separated"] is True, key
            assert report["policies"]["objective_aware"]["summary"]["ood_score"] == 1.0

    def test_policy_contract_fails_closed(self):
        prof = _profile()
        with pytest.raises(ValueError):
            frs.evaluate_policy(lambda p, o, w: "no-such-recipe", prof)
        with pytest.raises(ValueError):
            frs.evaluate_policy(lambda p, o, w: 42, prof)
        with pytest.raises(ValueError):
            frs.evaluate_policy(frs.objective_aware_policy, prof, train_objective="max_tokens")
        with pytest.raises(ValueError):
            frs.memorized_policy("max_tokens")
        with pytest.raises(ValueError):
            frs.fixed_recipe_policy("no-such-recipe")
        # a policy may also return a Recipe object
        ev = frs.evaluate_policy(lambda p, o, w: frs.RECIPES[0], prof)
        assert ev["summary"]["distinct_recipes"] == ["fp16-fused"]

    def test_fixed_recipe_policy_is_a_static_control(self):
        ev = frs.evaluate_policy(frs.fixed_recipe_policy("w4a16-fused"), _profile())
        assert ev["summary"]["recipe_collapsed"] is True
        assert ev["summary"]["ood_score"] < 1.0


class TestCli:
    def test_json_report_is_machine_readable_and_deterministic(self, capsys):
        assert frs.main(["--profile", "m5-max", "--json"]) == 0
        first = capsys.readouterr().out
        assert frs.main(["--profile", "m5-max", "--json"]) == 0
        assert capsys.readouterr().out == first
        report = json.loads(first)
        assert report["schema"] == frs.SCHEMA
        assert report["frozen_profile"]["name"] == "Apple M5 Max"
        assert report["separation"]["separated"] is True
        assert len(report["recipe_table"]) == len(frs.RECIPES)

    def test_list_mode_prints_profiles_objectives_recipes(self, capsys):
        assert frs.main(["--list"]) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["objectives"] == list(frs.OBJECTIVES)
        assert set(out["profiles"]) == set(frs.COREGLASS_PROFILES)
        assert out["recipes"] == [r.name for r in frs.RECIPES]

    def test_text_summary_and_single_policy_modes(self, capsys):
        assert frs.main(["--profile", "gb10"]) == 0
        text = capsys.readouterr().out
        assert "separation:" in text
        assert "objective_aware" in text and "memorized" in text
        assert "zero_ulp_parity" in text

        assert frs.main(["--profile", "b60", "--policy", "memorized"]) == 0
        out = capsys.readouterr().out
        assert "policy=memorized" in out
        assert "reward=0.000" in out  # zero_ulp_parity gets nothing from the memorised recipe

        assert frs.main(["--profile", "b60", "--policy", "static", "--static-recipe",
                         "fp16-fused", "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["policy"] == "static"
        assert payload["evaluation"]["summary"]["recipe_collapsed"] is True

    def test_unknown_profile_is_a_usage_error(self, capsys):
        assert frs.main(["--profile", "no-such-profile"]) == 2
        assert "unknown hardware profile" in capsys.readouterr().err
