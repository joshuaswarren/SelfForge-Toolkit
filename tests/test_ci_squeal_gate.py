"""Tests for tools/ci_squeal_gate.py (the squeal selective-run gate)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import ci_squeal_gate


def _run(tmp_path, report):
    report_file = tmp_path / "run.json"
    report_file.write_text(json.dumps(report))
    argv = sys.argv
    try:
        sys.argv = ["ci_squeal_gate.py", str(report_file)]
        return ci_squeal_gate.main()
    finally:
        sys.argv = argv


def test_all_selected_passed_skips_full_suite(tmp_path):
    report = {
        "code": 0,
        "selected": [
            {"path": "tests/test_a.py", "verdict": "passed"},
            {"path": "tests/test_b.py", "verdict": "skipped"},
        ],
    }
    assert _run(tmp_path, report) == 0


def test_selected_failure_fails_job(tmp_path):
    report = {
        "code": 1,
        "selected": [{"path": "tests/test_a.py", "verdict": "failed"}],
    }
    assert _run(tmp_path, report) == 1


def test_missing_selected_with_code_zero_is_inconclusive(tmp_path):
    # code 0 alone proves nothing: no verdict block means nothing ran.
    assert _run(tmp_path, {"code": 0}) == 3


def test_error_report_with_code_zero_is_inconclusive(tmp_path):
    assert _run(tmp_path, {"error": "no baseline", "code": 0}) == 3


def test_error_report_with_nonzero_code_is_inconclusive(tmp_path):
    assert _run(tmp_path, {"error": "timeout", "code": 2}) == 3


def test_empty_selected_list_is_inconclusive(tmp_path):
    assert _run(tmp_path, {"code": 0, "selected": []}) == 3


def test_non_list_selected_is_inconclusive(tmp_path):
    assert _run(tmp_path, {"code": 0, "selected": {"path": "x"}}) == 3


def test_selected_non_dict_entry_is_inconclusive(tmp_path):
    assert _run(tmp_path, {"code": 0, "selected": ["tests/test_a.py"]}) == 3


def test_selected_unproven_verdict_is_inconclusive(tmp_path):
    report = {
        "code": 0,
        "selected": [{"path": "tests/test_a.py", "verdict": "timeout"}],
    }
    assert _run(tmp_path, report) == 3


def test_report_not_object_is_inconclusive(tmp_path):
    assert _run(tmp_path, [1, 2]) == 3


def test_unreadable_report_is_inconclusive(tmp_path):
    report_file = tmp_path / "run.json"
    report_file.write_text("{ not json")
    argv = sys.argv
    try:
        sys.argv = ["ci_squeal_gate.py", str(report_file)]
        assert ci_squeal_gate.main() == 3
    finally:
        sys.argv = argv
