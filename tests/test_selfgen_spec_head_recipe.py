"""Tests for scripts/selfgen_spec_head_recipe.py: the 131 MB budget is exact
arithmetic, the self-generation window has hard edges, and every refusal the
workbook implies is a refusal the planner actually makes."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import selfgen_spec_head_recipe as recipe  # noqa: E402


def test_parameter_count_is_exact_arithmetic():
    # 2 layers at d=1400: 16d^2 + 2d each = 31,362,800; no untied output head.
    assert recipe.head_parameters(1400, 2) == 2 * (16 * 1400 * 1400 + 2 * 1400)
    assert recipe.head_parameters(1400, 1) == 16 * 1400 * 1400 + 2 * 1400


def test_an_untied_head_is_billed_its_output_projection():
    tied = recipe.head_parameters(1400, 2)
    untied = recipe.head_parameters(1400, 2, vocab=500, tied_head=False)
    assert untied == tied + 500 * 1400


def test_the_budget_boundary_sits_between_d_1430_and_d_1431_at_two_layers():
    fits = recipe.budget(1430, 2)
    assert fits["within_budget"] is True and fits["mb"] == pytest.approx(130.89, abs=0.01)
    over = recipe.budget(1431, 2)
    assert over["within_budget"] is False and over["mb"] > recipe.HEAD_BUDGET_MB


def test_a_plan_at_the_boundary_passes_and_one_layer_more_refuses():
    ok = recipe.plan_recipe(1430, 2, recipe.TOKEN_CEILING)
    assert ok.get("refused") is None
    refused = recipe.plan_recipe(1431, 2, recipe.TOKEN_CEILING)
    assert any("over the 131.0 MB budget" in p for p in refused["refused"])


def test_fp32_doubles_the_bytes_and_can_break_the_same_config():
    small = recipe.budget(2000, 1, precision="bf16")
    assert small["within_budget"] is True
    big = recipe.budget(2000, 1, precision="fp32")
    assert big["bytes"] == small["bytes"] * 2 and big["within_budget"] is False


def test_unknown_precision_is_named_in_the_error():
    with pytest.raises(ValueError, match="precision"):
        recipe.budget(1000, 1, precision="int4")


@pytest.mark.parametrize("tokens", [99_999_999, 165_000_001, 0, -1])
def test_token_budgets_outside_the_workbook_window_refuse(tokens):
    refused = recipe.plan_recipe(1400, 2, tokens)
    assert any("outside the 100000000-165000000 window" in p for p in refused["refused"])


@pytest.mark.parametrize("tokens", [100_000_000, 132_500_000, 165_000_000])
def test_token_budgets_inside_the_window_plan_cleanly(tokens):
    assert recipe.plan_recipe(1400, 2, tokens).get("refused") is None


def test_an_external_corpus_is_refused_because_a_drafter_tuned_on_outside_text():
    refused = recipe.plan_recipe(1400, 2, 165_000_000, corpus_policy="open-web")
    assert any("trunk's own tokens only" in p for p in refused["refused"])


def test_the_recipe_carries_the_ladder_the_bypass_and_the_quality_gate():
    plan = recipe.plan_recipe(1400, 2, 165_000_000)
    assert plan["schema"] == recipe.SCHEMA
    assert plan["verify_ladder"] == list(range(1, 17))
    assert plan["bypass"] == {"context_tokens": 32_768, "action": "plain_decode"}
    assert "held-out acceptance" in plan["selection"]
    assert plan["quality_gate"] == "scripts/spec_retention_floor_gate.py"
    assert plan["selfgen"]["window"] == [recipe.TOKEN_FLOOR, recipe.TOKEN_CEILING]


def test_degenerate_shapes_are_refused_with_the_reason():
    with pytest.raises(ValueError, match="positive"):
        recipe.head_parameters(0, 2)
    with pytest.raises(ValueError, match="positive"):
        recipe.head_parameters(1400, 0)
    with pytest.raises(ValueError, match="untied"):
        recipe.head_parameters(1400, 2, vocab=0, tied_head=False)


def test_cli_plan_writes_the_recipe_and_exits_zero(tmp_path, capsys):
    out = tmp_path / "recipe.json"
    code = recipe.main(["plan", "--d-model", "1400", "--layers", "2", "--tokens", "165000000",
                        "--out", str(out)])
    assert code == 0
    written = json.loads(out.read_text())
    assert written["schema"] == recipe.SCHEMA and capsys.readouterr().out == ""


def test_cli_plan_over_budget_exits_44_and_still_writes_the_refusal(tmp_path):
    out = tmp_path / "recipe.json"
    code = recipe.main(["plan", "--d-model", "2000", "--layers", "2", "--tokens", "165000000",
                        "--out", str(out)])
    assert code == 44
    assert any("over the 131.0 MB budget" in p for p in json.loads(out.read_text())["refused"])


def test_cli_budget_prints_the_breakdown(capsys):
    code = recipe.main(["budget", "--d-model", "1400", "--layers", "2"])
    assert code == 0
    seen = json.loads(capsys.readouterr().out)
    assert seen["parameters"] == recipe.head_parameters(1400, 2)
    assert seen["budget_mb"] == 131.0


def test_the_evidence_head_size_is_the_budget_the_module_defends():
    # Neutrino-2's shipped head is 131 MB: the budget is that number, so the
    # gate can never wave through what the workbook caught.
    assert recipe.HEAD_BUDGET_MB == 131.0
    assert recipe.TOKEN_CEILING == 165_000_000
