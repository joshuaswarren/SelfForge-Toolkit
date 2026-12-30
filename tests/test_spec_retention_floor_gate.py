"""Tests for scripts/spec_retention_floor_gate.py: the Neutrino-2 scoreboard
must fail this gate, the 98.8% mean must not rescue it, a missing LiveCodeBench
run must refuse rather than pass by absence, and tau is always stratified."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import spec_retention_floor_gate as floor_gate  # noqa: E402

# The published Neutrino-2 nine-benchmark scoreboard (workbook #355): base
# scores reconstructed from the reported deltas, 85.61 -> 78.79 GPQA-Diamond.
NEUTRINO_SCOREBOARD = {
    "benchmarks": [
        {"name": "gsm8k", "base": 96.44, "candidate": 96.36},
        {"name": "math_500", "base": 98.40, "candidate": 98.40},
        {"name": "humaneval_plus", "base": 92.68, "candidate": 93.29},
        {"name": "mgsm", "base": 89.38, "candidate": 89.78},
        {"name": "ifeval", "base": 92.98, "candidate": 89.65},
        {"name": "mmlu_pro", "base": 84.05, "candidate": 82.20},
        {"name": "gpqa_diamond", "base": 85.61, "candidate": 78.79},
        {"name": "bfcl_single_turn", "base": 76.13, "candidate": 78.06},
        {"name": "mbpp_plus", "base": 76.46, "candidate": 76.19},
        {"name": "livecodebench", "base": 37.90, "candidate": 37.00},
    ]
}


def test_the_evidence_retention_is_what_the_workbook_caught():
    row = {"name": "gpqa_diamond", "base": 85.61, "candidate": 78.79}
    assert floor_gate.retained(row) == pytest.approx(0.9202, abs=0.0005)


def test_the_neutrino_scoreboard_fails_on_gpqa_diamond_with_the_point_drop_named():
    verdict = floor_gate.gate(NEUTRINO_SCOREBOARD)
    assert verdict["pass"] is False
    gpqa = next(p for p in verdict["problems"] if "gpqa_diamond" in p)
    assert "92.03% below the 97.00% floor" in gpqa
    assert "-6.82 pp drop, 85.61 -> 78.79" in gpqa


def test_the_high_mean_does_not_rescue_the_floor_breach():
    verdict = floor_gate.gate(NEUTRINO_SCOREBOARD)
    assert verdict["mean_retained"] > 0.98  # the dilution the workbook caught
    assert verdict["mean_is_not_the_verdict"] is True
    assert verdict["pass"] is False


def test_a_missing_required_benchmark_refuses_rather_than_passing_by_absence():
    scoreboard = {**NEUTRINO_SCOREBOARD,
                  "benchmarks": [r for r in NEUTRINO_SCOREBOARD["benchmarks"]
                                 if r["name"] != "livecodebench"]}
    verdict = floor_gate.gate(scoreboard)
    assert verdict["pass"] is False
    assert any("livecodebench was not evaluated" in p for p in verdict["problems"])


def test_deleting_the_failing_row_cannot_sneak_a_pass():
    scoreboard = {**NEUTRINO_SCOREBOARD,
                  "benchmarks": [r for r in NEUTRINO_SCOREBOARD["benchmarks"]
                                 if r["name"] != "gpqa_diamond"]}
    verdict = floor_gate.gate(scoreboard)
    assert verdict["pass"] is False  # it surfaces as the missing-benchmark refusal


def test_relaxed_floors_let_the_same_scoreboard_pass():
    floors = {"gpqa_diamond": 0.90, "livecodebench": 0.90, "*": 0.90}
    assert floor_gate.gate(NEUTRINO_SCOREBOARD, floors)["pass"] is True


def test_ifeval_at_minus_3_33_pp_clears_the_default_floor_but_not_a_97_floor():
    row = {"name": "ifeval", "base": 92.98, "candidate": 89.65}
    assert floor_gate.retained(row) == pytest.approx(0.9642, abs=0.0005)
    assert floor_gate.floor_for("ifeval", floor_gate.DEFAULT_FLOORS) == 0.95
    verdict = floor_gate.gate({"benchmarks": [row, NEUTRINO_SCOREBOARD["benchmarks"][6],
                                              NEUTRINO_SCOREBOARD["benchmarks"][-1]]})
    ifeval_problem = [p for p in verdict["problems"] if "ifeval" in p]
    assert ifeval_problem == []  # 96.42% retained clears the 95% default


def test_an_exact_floor_beats_the_star_default():
    floors = {"*": 0.99, "gpqa_diamond": 0.90}
    assert floor_gate.floor_for("gpqa_diamond", floors) == 0.90
    assert floor_gate.floor_for("livecodebench", floors) == 0.99
    with pytest.raises(ValueError, match="no floor"):
        floor_gate.floor_for("mystery_bench", {"gpqa_diamond": 0.9})


@pytest.mark.parametrize("base,candidate", [(-1, 10), (85.61, -2), (True, 5), (85.61, False)])
def test_broken_scores_are_refused_by_name(base, candidate):
    with pytest.raises(ValueError, match="score must be"):
        floor_gate.retained({"name": "gpqa_diamond", "base": base, "candidate": candidate})


def test_a_zero_base_has_no_retention_to_defend():
    with pytest.raises(ValueError, match="zero base"):
        floor_gate.retained({"name": "gpqa_diamond", "base": 0, "candidate": 1})


def test_duplicates_and_malformed_rows_are_refused():
    dup = {"benchmarks": [NEUTRINO_SCOREBOARD["benchmarks"][0]] * 2}
    with pytest.raises(ValueError, match="twice"):
        floor_gate.gate(dup)
    with pytest.raises(ValueError, match="name, base, candidate"):
        floor_gate.gate({"benchmarks": [{"name": "gsm8k", "base": 1}]})
    with pytest.raises(ValueError, match="non-empty"):
        floor_gate.gate({"benchmarks": []})


def test_a_clean_unanimous_scoreboard_passes_and_carries_the_schema():
    good = {"benchmarks": [{"name": name, "base": 50.0, "candidate": 50.0}
                           for name in floor_gate.REQUIRED_BENCHMARKS]}
    verdict = floor_gate.gate(good)
    assert verdict["pass"] is True and verdict["problems"] == []
    assert verdict["schema"] == floor_gate.SCHEMA


def test_tau_means_are_exact_per_regime():
    acceptance = [
        {"regime": "structured", "accepted": 8.0},
        {"regime": "structured", "accepted": 8.56},
        {"regime": "math", "accepted": 4.97},
        {"regime": "live", "accepted": 3.0},
        {"regime": "live", "accepted": 3.54},
    ]
    report = floor_gate.tau_by_regime(acceptance)
    assert report["regimes"]["structured"]["mean_tau"] == pytest.approx(8.28, abs=0.001)
    assert report["regimes"]["math"]["mean_tau"] == pytest.approx(4.97, abs=0.001)
    assert report["regimes"]["live"]["mean_tau"] == pytest.approx(3.27, abs=0.001)
    assert report["regimes"]["live"]["samples"] == 2
    assert report["structured_over_live"] == pytest.approx(8.28 / 3.27, abs=0.001)


def test_an_unlabeled_regime_is_refused_because_a_pooled_mean_is_the_headline_trick():
    with pytest.raises(ValueError, match="not one of"):
        floor_gate.tau_by_regime([{"regime": "overall", "accepted": 8.0}])
    with pytest.raises(ValueError, match="empty"):
        floor_gate.tau_by_regime([])


def test_negative_or_non_numeric_acceptance_is_refused():
    with pytest.raises(ValueError, match="numeric accepted"):
        floor_gate.tau_by_regime([{"regime": "live", "accepted": -1}])
    with pytest.raises(ValueError, match="numeric accepted"):
        floor_gate.tau_by_regime([{"regime": "live", "accepted": "many"}])


def test_speedup_estimate_matches_the_documented_model():
    # (1 + tau) / (1 + depth * draft_cost): 9.28 / 1.4 at the headline tau.
    assert floor_gate.estimated_speedup(8.28, 8, 0.05) == pytest.approx(6.6286, abs=0.0005)
    assert floor_gate.estimated_speedup(3.27, 8, 0.05) == pytest.approx(4.27 / 1.4, abs=0.0005)
    assert floor_gate.estimated_speedup(8.28, 8, 0.05) > floor_gate.estimated_speedup(3.27, 8, 0.05)
    assert floor_gate.estimated_speedup(3.27, 8, 0.05) > floor_gate.estimated_speedup(3.27, 16, 0.05)


def test_speedup_refuses_impossible_inputs():
    with pytest.raises(ValueError):
        floor_gate.estimated_speedup(-1, 8, 0.05)
    with pytest.raises(ValueError):
        floor_gate.estimated_speedup(3.0, 0, 0.05)
    with pytest.raises(ValueError):
        floor_gate.estimated_speedup(3.0, 8, -0.05)


def test_a_structured_only_headline_is_audited_and_a_live_one_is_not():
    acceptance = [{"regime": "structured", "accepted": 8.28}, {"regime": "live", "accepted": 3.27}]
    report = floor_gate.tau_report(acceptance, depth=8, draft_cost=0.05)
    problem = report["headline_audit"]["problem"]
    assert problem and "tau=8.28" in problem and "102.1 tok/s" in problem
    even = floor_gate.tau_report([{"regime": "structured", "accepted": 4.0},
                                  {"regime": "live", "accepted": 4.0}], depth=8, draft_cost=0.05)
    assert even["headline_audit"]["problem"] is None


def test_cli_gate_exit_codes_are_pass_fail_refuse(tmp_path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps({**NEUTRINO_SCOREBOARD, "benchmarks": [
        {"name": "gpqa_diamond", "base": 85.61, "candidate": 85.00},
        {"name": "livecodebench", "base": 37.90, "candidate": 37.50}]}))
    assert floor_gate.main(["gate", "--results", str(good)]) == 0

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(NEUTRINO_SCOREBOARD))
    assert floor_gate.main(["gate", "--results", str(bad)]) == 1

    malformed = tmp_path / "malformed.json"
    malformed.write_text(json.dumps({"benchmarks": "nine benchmarks"}))
    assert floor_gate.main(["gate", "--results", str(malformed)]) == floor_gate.REFUSE


def test_cli_tau_prints_the_stratified_report(tmp_path, capsys):
    acceptance = tmp_path / "acceptance.json"
    acceptance.write_text(json.dumps({"acceptance": [
        {"regime": "structured", "accepted": 8.28}, {"regime": "live", "accepted": 3.27}]}))
    assert floor_gate.main(["tau", "--acceptance", str(acceptance), "--depth", "8"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["regimes"]["structured"]["mean_tau"] == pytest.approx(8.28)
    assert report["speedup_estimates"]["structured"]["estimated_speedup"] > \
        report["speedup_estimates"]["live"]["estimated_speedup"]


def test_cli_tau_refuses_missing_acceptance_list(tmp_path):
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"note": "no runs were reported"}))
    assert floor_gate.main(["tau", "--acceptance", str(empty)]) == floor_gate.REFUSE


@pytest.mark.parametrize(
    "base,candidate",
    [
        (85.61, float("inf")),
        (85.61, float("nan")),
        (float("inf"), 85.61),
        (float("nan"), 85.61),
        (10**400, 85.61),
        (85.61, 10**400),
    ],
)
def test_nonfinite_and_huge_scores_are_refused_never_silent_pass(base, candidate):
    with pytest.raises(ValueError, match="finite"):
        floor_gate.retained({"name": "gpqa_diamond", "base": base, "candidate": candidate})


def test_overflowing_retention_ratio_is_refused(tmp_path):
    with pytest.raises(ValueError, match="not finite"):
        floor_gate.retained({"name": "gpqa_diamond", "base": 1e-308, "candidate": 1e308})
    inf_file = tmp_path / "inf_candidate.json"
    inf_file.write_text(
        '{"benchmarks": ['
        '{"name": "gpqa_diamond", "base": 85.61, "candidate": Infinity},'
        '{"name": "livecodebench", "base": 37.9, "candidate": 37.9}]}'
    )
    assert floor_gate.main(["gate", "--results", str(inf_file)]) == floor_gate.REFUSE


@pytest.mark.parametrize(
    "bad_floor",
    [0, 0.0, -0.5, float("nan"), float("inf"), float("-inf"), True, False, "0.97", None, 10**400],
)
def test_invalid_or_vacuous_floors_are_refused(bad_floor):
    floors = {"gpqa_diamond": bad_floor, "*": 0.95}
    with pytest.raises(ValueError, match="finite number > 0"):
        floor_gate.floor_for("gpqa_diamond", floors)


def test_cli_gate_refuses_malformed_floors_file(tmp_path):
    good = tmp_path / "good.json"
    good.write_text(
        json.dumps(
            {
                "benchmarks": [
                    {"name": "gpqa_diamond", "base": 85.61, "candidate": 0.0},
                    {"name": "livecodebench", "base": 37.90, "candidate": 37.90},
                ]
            }
        )
    )
    bad_floors = tmp_path / "floors.json"
    bad_floors.write_text('{"gpqa_diamond": -1.0, "*": 0.95}')
    assert floor_gate.main(["gate", "--results", str(good), "--floors", str(bad_floors)]) == floor_gate.REFUSE


@pytest.mark.parametrize(
    "tau,depth,draft_cost",
    [
        (float("nan"), 8, 0.05),
        (float("inf"), 8, 0.05),
        (True, 8, 0.05),
        (3.0, True, 0.05),
        (3.0, 1.5, 0.05),
        (3.0, 10**400, 0.05),
        (3.0, 8, float("nan")),
        (3.0, 8, float("inf")),
        (3.0, 10**200, 1e200),
    ],
)
def test_speedup_refuses_nonfinite_bool_and_overflow_inputs(tau, depth, draft_cost):
    with pytest.raises(ValueError):
        floor_gate.estimated_speedup(tau, depth, draft_cost)


def test_cli_tau_refuses_nonfinite_draft_cost_and_non_object_rows(tmp_path):
    valid = tmp_path / "valid.json"
    valid.write_text(json.dumps({"acceptance": [{"regime": "live", "accepted": 3.0}]}))
    assert floor_gate.main(["tau", "--acceptance", str(valid), "--draft-cost", "nan"]) == floor_gate.REFUSE
    assert floor_gate.main(["tau", "--acceptance", str(valid), "--draft-cost", "inf"]) == floor_gate.REFUSE

    bad_rows = tmp_path / "bad_rows.json"
    bad_rows.write_text(json.dumps({"acceptance": [None]}))
    assert floor_gate.main(["tau", "--acceptance", str(bad_rows)]) == floor_gate.REFUSE


def test_tau_by_regime_mean_does_not_overflow_and_guards_ratio():
    report = floor_gate.tau_by_regime(
        [{"regime": "live", "accepted": 1e308}, {"regime": "live", "accepted": 1e308}]
    )
    assert report["regimes"]["live"]["mean_tau"] == 1e308
    with pytest.raises(ValueError, match="structured_over_live"):
        floor_gate.tau_by_regime(
            [{"regime": "structured", "accepted": 1e308}, {"regime": "live", "accepted": 1e-308}]
        )
