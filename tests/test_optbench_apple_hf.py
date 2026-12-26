"""OptBench-Apple HF packager validators: task rows, receipt rows, JSONL replay.

The v5 packager has ``tests/test_optbench_v5_hf.py``; the Apple one had no direct tests, so
its schema and replay validators were only exercised through the evaluator. These cover the
validators themselves and the malformed inputs that used to reach the caller as a traceback
instead of a report.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import optbench_apple as oa  # noqa: E402
import optbench_apple_hf as hf  # noqa: E402


def _rows() -> list[dict]:
    return [t.to_public_row() for t in oa.load_tasks_apple()]


def _write(path: Path, *lines) -> Path:
    """One JSONL file; a str line is written as it is, anything else as JSON."""
    path.write_text("".join(
        (line if isinstance(line, str) else json.dumps(line)) + "\n" for line in lines
    ), encoding="utf-8")
    return path


def _result_row(**changes) -> dict:
    row = {
        "task_id": "oa-pub-001", "solved": True, "verdict": "pass",
        "prompt_tokens": 10, "completion_tokens": 20, "reasoning_tokens": 0,
        "total_tokens": 30, "wall_s": 2.0, "gen_s": 1.0,
    }
    row.update(changes)
    return row


# ------------------------------------------------------------- row schema

def test_validate_task_row_accepts_canonical_rows():
    for t in oa.load_tasks_apple():
        assert hf.validate_task_row(t.to_public_row()) == [], t.task_id


def test_validate_task_row_flags_every_schema_break():
    row = _rows()[0]
    assert hf.validate_task_row(row) == []

    cases = [
        ("task_id", "oa-cfm-001"),        # private prefix in a public row
        ("task_id", "not-an-id"),
        ("tier", "bogus_tier"),
        ("family", "not_a_family"),
        ("variant", 6),
        ("variant", "0"),
        ("regime", ""),
        ("inputs", []),
        ("dtypes", "fp32"),
        ("shapes_json", "not json"),
        ("tolerance", 0),
        ("min_speedup", -1.0),
        ("vram_mult", "16"),
        ("spec", ""),
        ("prompt", "   "),
        ("ref_impl", "def not_forward():"),
        ("bench_impl", ""),
        ("input_meta", []),
        ("split", "private_confirm_manifest"),
    ]
    for key, bad in cases:
        broken = dict(row)
        broken[key] = bad
        issues = hf.validate_task_row(broken)
        assert issues, f"expected an issue for {key}={bad!r}"
        assert any(key in i for i in issues), (key, issues)


def test_validate_task_row_checks_shape_arity_and_elements():
    row = _rows()[0]
    shapes = json.loads(row["shapes_json"])

    arity = dict(row)
    arity["shapes_json"] = json.dumps(shapes + [[1, 2]])
    assert any("arity mismatch" in i for i in hf.validate_task_row(arity))

    ragged = dict(row)
    broken = [list(shape) for shape in shapes]
    broken[0] = []
    ragged["shapes_json"] = json.dumps(broken)
    assert any("every shape must be" in i for i in hf.validate_task_row(ragged))


# ---------------------------------------------------------- receipt rows

def test_validate_result_row_accepts_a_complete_row():
    assert hf.validate_result_row(_result_row()) == []


def test_validate_result_row_enforces_solve_accounting():
    assert any("solved must be a bool" in i
               for i in hf.validate_result_row(_result_row(solved=1)))
    assert any("row needs a bool 'solved'" in i
               for i in hf.validate_result_row({"task_id": "oa-pub-001", "verdict": "maybe"}))
    assert any("task_id" in i for i in hf.validate_result_row(_result_row(task_id="v5-pub-001")))
    for key in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens"):
        assert any(key in i for i in hf.validate_result_row(_result_row(**{key: -1})))
        assert any(key in i for i in hf.validate_result_row(_result_row(**{key: 1.5})))
        assert any(key in i for i in hf.validate_result_row(_result_row(**{key: True})))
    for key in ("wall_s", "gen_s"):
        assert any(key in i for i in hf.validate_result_row(_result_row(**{key: "2.0"})))
    assert any("total_tokens must cover" in i
               for i in hf.validate_result_row(_result_row(total_tokens=25)))


@pytest.mark.parametrize("bad", [None, "10", [10], {"n": 10}])
def test_result_row_token_sum_never_touches_a_non_number(bad):
    # total_tokens is a valid int, so the coverage sum used to run on the raw
    # operands and raised TypeError; the row must be reported instead.
    issues = hf.validate_result_row(_result_row(prompt_tokens=bad))
    assert any("prompt_tokens must be a non-negative int" in i for i in issues)
    issues = hf.validate_result_row(_result_row(completion_tokens=bad))
    assert any("completion_tokens must be a non-negative int" in i for i in issues)


# ------------------------------------------------------- JSONL replay

def test_validate_public_jsonl_accepts_the_canonical_export(tmp_path):
    rows = _rows()
    report = hf.validate_public_jsonl(_write(tmp_path / "public_benchmark.jsonl", *rows))
    assert report["ok"] is True
    assert report["issues"] == []
    assert report["rows"] == len(rows) == 93
    assert report["sha256"]
    assert report["manifest_sha256"] == oa.manifest_sha256()


@pytest.mark.parametrize("raw,kind", [("[1, 2]", "list"), ("42", "int"), ('"text"', "str"),
                                      ("null", "NoneType"), ("true", "bool")])
def test_a_line_that_is_not_an_object_is_an_issue(tmp_path, raw, kind):
    rows = _rows()
    report = hf.validate_public_jsonl(_write(tmp_path / "x.jsonl", rows[0], raw))
    assert report["ok"] is False
    assert f"line 2: not a JSON object ({kind})" in report["issues"]
    assert report["rows"] == 1


@pytest.mark.parametrize("bad_id", [["oa-pub-001"], {"id": "oa-pub-001"}])
def test_an_unhashable_task_id_is_an_issue_not_a_crash(tmp_path, bad_id):
    rows = _rows()
    report = hf.validate_public_jsonl(
        _write(tmp_path / "x.jsonl", rows[0], {**rows[1], "task_id": bad_id}))
    assert report["ok"] is False
    assert any("task_id" in i and "must match" in i for i in report["issues"])
    assert report["rows"] == 2


def test_invalid_json_blank_lines_and_unreadable_paths(tmp_path):
    rows = _rows()
    report = hf.validate_public_jsonl(_write(tmp_path / "x.jsonl", rows[0], "not json", ""))
    assert any(i.startswith("line 2: invalid JSON") for i in report["issues"])
    assert report["rows"] == 1

    missing = hf.validate_public_jsonl(tmp_path / "absent.jsonl")
    assert missing["ok"] is False
    assert "cannot read" in missing["issues"][0]
    assert missing["rows"] == 0


def test_drift_duplicates_and_missing_rows_are_reported(tmp_path):
    rows = _rows()
    drifted = {**rows[1], "tolerance": rows[1]["tolerance"] + 1.0}
    report = hf.validate_public_jsonl(_write(tmp_path / "x.jsonl", rows[0], drifted, rows[0]))
    assert report["ok"] is False
    joined = "\n".join(report["issues"])
    assert "duplicate task_id values in export" in joined
    assert "differs from the pinned table in: ['tolerance']" in joined
    assert "export is missing" in joined


def test_cli_validate_prints_the_report_and_exits_1_on_issues(tmp_path, capsys):
    rows = _rows()
    good = _write(tmp_path / "good.jsonl", *rows)
    assert hf.main(["--validate", str(good)]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    bad = _write(tmp_path / "bad.jsonl", rows[0], "[1, 2]")
    assert hf.main(["--validate", str(bad)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False
    assert "line 2: not a JSON object (list)" in report["issues"]
