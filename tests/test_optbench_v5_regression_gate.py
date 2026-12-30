"""Unit tests for the OptBench-v5 Gen-7/Gen-8 regression gate."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import optbench_v5_regression_gate as gate  # noqa: E402


def _row(number: int, speedup: float | None, **changes):
    row = {
        "dataset": "joshuaswarren/OptBench-v5",
        "license": "Apache-2.0",
        "task_id": f"v5-pub-{number:03d}",
        "tier": "multi_pass_fused",
        "family": "fused_residual_rmsnorm",
        "variant": 0,
        "regime": "uniform",
        "verdict": "pass" if speedup is not None else "fail",
        "solved": speedup is not None,
        "speedup": speedup,
        "gen_s": 1.0,
        "wall_s": 2.0,
        "turns": 1,
        "prompt_tokens": 10,
        "completion_tokens": 20,
        "reasoning_tokens": 0,
        "total_tokens": 30,
        "tokens_estimated": False,
    }
    row.update(changes)
    return row


def _rows(speedups):
    return [_row(index, speedup) for index, speedup in enumerate(speedups, 1)]


def _write_rows(path: Path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_accepts_complete_traces_with_no_variance_increase():
    gen7 = _rows([1.0, 2.0, 3.0])
    gen8 = _rows([2.0, 3.0, 4.0])
    report = gate.compare_candidates(gen8, gen7)
    assert report["ok"] is True
    assert report["speedup"]["gen8_variance"] == report["speedup"]["gen7_variance"] == 1.0
    assert report["speedup"]["variance_ratio"] == 1.0
    assert report["trace_completeness"]["gen8"]["completeness"] == 1.0


def test_rejects_variance_above_configured_ratio():
    report = gate.compare_candidates(
        _rows([1.0, 2.0, 4.0]), _rows([1.0, 2.0, 3.0]), max_variance_ratio=2.0
    )
    assert report["ok"] is False
    assert report["speedup"]["variance_ratio"] == pytest.approx(7 / 3)
    assert any("variance ratio 2.33333 > allowed 2" in issue for issue in report["violations"])


def test_rejects_variance_increase_from_zero_baseline():
    report = gate.compare_candidates(_rows([1.0, 2.0, 3.0]), _rows([2.0, 2.0, 2.0]))
    assert report["ok"] is False
    assert report["speedup"]["variance_ratio"] is None
    assert any("zero-variance" in issue for issue in report["violations"])


def test_zero_variance_on_both_sides_passes():
    report = gate.compare_candidates(_rows([3.0, 3.0, 3.0]), _rows([2.0, 2.0, 2.0]))
    assert report["ok"] is True
    assert report["speedup"]["variance_ratio"] == 1.0


def test_rejects_incomplete_gen8_trace():
    gen8 = _rows([2.0, 3.0, 4.0])
    del gen8[1]["wall_s"]
    report = gate.compare_candidates(gen8, _rows([1.0, 2.0, 3.0]))
    assert report["ok"] is False
    assert report["trace_completeness"]["gen8"]["complete_rows"] == 2
    assert report["trace_completeness"]["gen8"]["row_issues"][0]["issues"] == ["missing wall_s"]


def test_trace_completeness_cannot_regress_with_lower_absolute_floor():
    gen7 = _rows([1.0, 2.0, 3.0])
    del gen7[0]["gen_s"]
    gen8 = _rows([2.0, 3.0, 4.0])
    del gen8[0]["gen_s"]
    del gen8[1]["gen_s"]
    report = gate.compare_candidates(gen8, gen7, min_trace_completeness=0.5)
    assert report["trace_completeness"]["required_gen8"] == pytest.approx(2 / 3)
    assert report["trace_completeness"]["ok"] is False


def test_rejects_missing_gen8_speedup_to_prevent_subset_selection():
    gen8 = _rows([2.0, None, 4.0])
    report = gate.compare_candidates(gen8, _rows([1.0, 2.0, 3.0]))
    assert report["ok"] is False
    assert report["speedup"]["missing_gen8_task_ids"] == ["v5-pub-002"]
    assert any("lacks 1 speedups" in issue for issue in report["violations"])


def test_rejects_task_coverage_gap_and_duplicate_ids():
    gen7 = _rows([1.0, 2.0, 3.0])
    gen8 = _rows([2.0, 3.0, 4.0])
    gen8[1]["task_id"] = "v5-pub-099"
    gen8.append(dict(gen8[0]))
    report = gate.compare_candidates(gen8, gen7)
    assert report["ok"] is False
    assert report["tasks"]["gen7_only"] == ["v5-pub-002"]
    assert report["tasks"]["gen8_only"] == ["v5-pub-099"]
    assert any("duplicate task_id" in issue for issue in report["violations"])


@pytest.mark.parametrize(("field", "value"), [
    ("regime", "sparse"), ("variant", 1), ("dataset", "joshuaswarren/OptBench-v5h"),
])
def test_matching_ids_do_not_pair_different_workloads(field, value):
    gen7 = _rows([1.0, 2.0, 3.0])
    gen8 = _rows([2.0, 3.0, 4.0])
    gen8[1][field] = value
    report = gate.compare_candidates(gen8, gen7)
    assert report["ok"] is False
    assert report["tasks"]["gen7_only"] == report["tasks"]["gen8_only"] == []
    assert report["tasks"]["paired"] == report["speedup"]["n_paired"] == 2
    assert any("v5-pub-002" in issue and field in issue for issue in report["violations"])


def test_requires_two_paired_speedups_and_valid_numbers():
    report = gate.compare_candidates(_rows([2.0]), _rows([1.0]))
    assert report["ok"] is False
    assert any("at least two" in issue for issue in report["violations"])

    invalid = gate.compare_candidates(_rows([2.0, float("nan"), 4.0]), _rows([1.0, 2.0, 3.0]))
    assert invalid["ok"] is False
    row_issues = invalid["trace_completeness"]["gen8"]["row_issues"]
    assert any("positive finite" in issue for issue in row_issues[0]["issues"])


def test_extreme_finite_speedups_fail_with_strict_json():
    report = gate.compare_candidates(
        _rows([1e154, 2e154, 3e154]), _rows([1e-154, 2e-154, 3e-154])
    )
    assert report["ok"] is False
    assert report["speedup"]["variance_ratio"] is None
    assert any("not finite" in issue for issue in report["violations"])
    json.dumps(report, allow_nan=False)

    overflow = gate.compare_candidates(_rows([1e200, 2e200, 3e200]), _rows([1.0, 2.0, 3.0]))
    assert overflow["ok"] is False
    assert any("overflowed" in issue for issue in overflow["violations"])


def test_cli_exit_codes_and_report_output(tmp_path, capsys):
    gen7 = _write_rows(tmp_path / "gen7.jsonl", _rows([1.0, 2.0, 3.0]))
    gen8 = _write_rows(tmp_path / "gen8.jsonl", _rows([2.0, 3.0, 4.0]))
    output = tmp_path / "gate.json"
    assert gate.main(["--gen7", str(gen7), "--gen8", str(gen8), "--output", str(output)]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    assert json.loads(output.read_text(encoding="utf-8"))["schema"] == gate.SCHEMA

    _write_rows(gen8, _rows([1.0, 2.0, 4.0]))
    assert gate.main(["--gen7", str(gen7), "--gen8", str(gen8)]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_cli_input_and_threshold_errors_return_gate_failure(tmp_path, capsys):
    missing = tmp_path / "missing.jsonl"
    valid = _write_rows(tmp_path / "valid.jsonl", _rows([1.0, 2.0, 3.0]))
    assert gate.main(["--gen7", str(missing), "--gen8", str(valid)]) == 1
    failure = json.loads(capsys.readouterr().out)
    assert failure["ok"] is False
    assert "input error:" in failure["violations"][0]

    assert gate.main([
        "--gen7", str(valid), "--gen8", str(valid), "--max-variance-ratio", "0"
    ]) == 1
    failure = json.loads(capsys.readouterr().out)
    assert failure["ok"] is False
    assert "max_variance_ratio" in failure["violations"][0]


def test_load_rows_rejects_malformed_json(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text("{not-json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bad.jsonl:1: invalid JSON"):
        gate.load_rows(path)


def test_a_row_with_non_numeric_token_counts_is_reported_not_raised():
    # total_tokens is a valid int, so the coverage sum in validate_result_row used to run on
    # the raw operands: a null, string or list prompt_tokens raised TypeError and the gate
    # printed a traceback instead of its report.
    for bad in (None, "10", [10], {"n": 10}):
        gen8 = _rows([2.0, 3.0])
        gen8[0]["prompt_tokens"] = bad
        report = gate.compare_candidates(gen8, _rows([1.0, 2.0]))
        assert report["ok"] is False
        issues = report["trace_completeness"]["gen8"]["row_issues"][0]["issues"]
        assert any("prompt_tokens must be a non-negative int" in issue for issue in issues)


def test_cli_reports_a_row_with_non_numeric_token_counts(tmp_path, capsys):
    gen8 = _rows([2.0, 3.0])
    gen8[0]["prompt_tokens"] = None
    out = tmp_path / "gate.json"
    code = gate.main(["--gen7", str(_write_rows(tmp_path / "gen7.jsonl", _rows([1.0, 2.0]))),
                      "--gen8", str(_write_rows(tmp_path / "gen8.jsonl", gen8)),
                      "--output", str(out)])
    assert code == 1
    assert "Traceback" not in capsys.readouterr().err
    assert json.loads(out.read_text(encoding="utf-8"))["ok"] is False
