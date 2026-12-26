"""optbench_trace_harvest.load_trace_rows: malformed input JSONL boundaries.

The loader must fail closed with file:line context - a stopped run leaves a
truncated final line, and a wrong-file accident can hand it non-object rows.
Mirrors the refusal contract of optbench_v5_regression_gate.load_rows.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "scripts"))
import optbench_trace_harvest as hv  # noqa: E402


def _trace_row(task_id: str = "oa-pub-040", run: str = "a", solved: bool = True):
    return {
        "task_id": task_id,
        "solved": solved,
        "speedup": 2.0 if solved else None,
        "trace": {
            "task_id": task_id,
            "verdict": "pass" if solved else "fail",
            "prompt_messages": [{"role": "user", "content": f"prompt {task_id}"}],
            "turns_detail": [{"verdict": "pass" if solved else "fail",
                              "response": "def forward(x):\n    return x"}],
        },
        "_run": run,
    }


def test_load_trace_rows_happy_path_and_skip(tmp_path):
    p = tmp_path / "run.jsonl"
    p.write_text(
        json.dumps({"task_id": "oa-pub-001", "solved": True}) + "\n"  # no trace -> skipped
        + "\n"                                                        # blank line ignored
        + json.dumps(_trace_row()) + "\n", encoding="utf-8")
    rows, skipped = hv.load_trace_rows(p, "a")
    assert skipped == 1
    assert len(rows) == 1
    assert rows[0]["_run"] == "a" and rows[0]["_src_line"] == 3


def test_load_trace_rows_truncated_final_line_has_file_context(tmp_path):
    """A stopped run leaves a partial line: refused with path:lineno, not a
    bare JSONDecodeError from deep inside the loader."""
    p = tmp_path / "stopped.jsonl"
    p.write_text(json.dumps(_trace_row()) + "\n" + '{"trace": {"task_id": "b"', encoding="utf-8")
    with pytest.raises(ValueError, match=r"stopped\.jsonl:2: invalid JSON"):
        hv.load_trace_rows(p, "a")


def test_load_trace_rows_rejects_non_object_row(tmp_path):
    p = tmp_path / "wrong_file.jsonl"
    p.write_text('[1, 2, 3]\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"wrong_file\.jsonl:1: trace row must be a JSON object"):
        hv.load_trace_rows(p, "a")
