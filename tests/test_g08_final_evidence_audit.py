"""Tests for scripts/g08_final_evidence_audit.py — row-to-evidence linkage.

Run: python3 -m pytest tests/test_g08_final_evidence_audit.py -q
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import g08_final_evidence_audit as audit_tool  # noqa: E402

SHA = "0123456789abcdef0123456789abcdef01234567"
PROFILE = {"report_sha256": "ab" * 32, "counters": {"gemv_gpu_ms": 4.2, "share_pct": 61}}
GLSL_BASE = "#version 460\nlayout(local_size_x=64) in;\nvoid main() { x[i]=x[i]+1.0; }\n"
GLSL_CAND = "#version 460\nlayout(local_size_x=64) in;\nvoid main() { x[i]=subgroupAdd(x[i]); }\n"


def trace_row(trace_id: str = "aaa111bbb222", **changes):
    row = {
        "trace_id": trace_id, "op": "gemv", "backend": "vulkan", "host": "bench-host-1",
        "baseline_code": GLSL_BASE, "candidate_source": GLSL_CAND,
        "parity_pass": True, "max_abs_err": 0.0, "speedup_vs_prod": 1.35,
        "baseline_median_ms": 0.012, "cand_median_ms": 0.0089, "abba_rounds": 4,
        "hypothesis": "Sum the row with one subgroup add", "commit_sha": SHA,
        "coreglass_profile": PROFILE, "hardware_id": "m4-max",
    }
    row.update(changes)
    return row


@pytest.fixture
def harvested(tmp_path: Path) -> dict[str, Path]:
    """Two real staged trajectories, their input rows, and their ABBA receipts."""
    root = tmp_path / "repo"
    (root / "data").mkdir(parents=True)
    (root / "scripts").symlink_to(ROOT / "scripts")
    (root / "selfforge").symlink_to(ROOT / "selfforge")
    rows = [trace_row(), trace_row(trace_id="bbb222ccc333")]
    input_path = root / "data" / "traces.jsonl"
    input_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    subprocess.run(
        [sys.executable, "scripts/rsi3_stage_verified_wins.py", "--traces", "data/traces.jsonl",
         "--out", "staged", "--trajectory-out", "staged/trajectories.jsonl", "--trajectory-target", "2"],
        cwd=root, check=True, capture_output=True, text=True)
    return {
        "root": root,
        "input": input_path,
        "trajectories": root / "staged" / "trajectories.jsonl",
        "receipts": root / "staged" / "receipts",
    }


def test_every_row_links_to_its_input_and_abba_receipt(harvested):
    report = audit_tool.audit([harvested["input"]], harvested["trajectories"], harvested["receipts"], target=2)
    assert report["ok"] is True
    assert report["problems"] == []
    assert report["trajectory_count"] == 2
    assert report["abba_receipt_rows"] == 2
    assert report["decision_counts"] == {"keep/None": 2}


def test_an_edited_trajectory_or_input_row_is_caught(harvested):
    rows = [json.loads(line) for line in harvested["trajectories"].read_text(encoding="utf-8").splitlines()]
    rows[0]["commit_sha"] = "f" * 40
    edited = harvested["root"] / "edited.jsonl"
    edited.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    report = audit_tool.audit([harvested["input"]], edited, harvested["receipts"], target=2)
    assert report["ok"] is False
    assert any("input commit_sha does not match trajectory" in p for p in report["problems"])

    source_rows = [json.loads(line) for line in harvested["input"].read_text(encoding="utf-8").splitlines()]
    source_rows[0]["cand_median_ms"] = 0.020
    moved = harvested["root"] / "moved-input.jsonl"
    moved.write_text("".join(json.dumps(row) + "\n" for row in source_rows), encoding="utf-8")
    report = audit_tool.audit([moved], harvested["trajectories"], harvested["receipts"], target=2)
    assert report["ok"] is False
    assert any("ABBA after_median" in p for p in report["problems"])


def test_a_rehashed_but_wrong_patch_is_caught(harvested):
    import hashlib

    rows = [json.loads(line) for line in harvested["trajectories"].read_text(encoding="utf-8").splitlines()]
    rows[0]["patch"]["diff"] += "\n# hand edited\n"
    rows[0]["patch"]["sha256"] = hashlib.sha256(rows[0]["patch"]["diff"].encode()).hexdigest()
    edited = harvested["root"] / "edited-patch.jsonl"
    edited.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    report = audit_tool.audit([harvested["input"]], edited, harvested["receipts"], target=2)
    assert report["ok"] is False
    assert any("patch diff does not match input row sources" in p for p in report["problems"])


def test_loop_context_and_hardware_fallback_follow_the_stager(tmp_path):
    root = tmp_path / "repo"
    (root / "data").mkdir(parents=True)
    (root / "scripts").symlink_to(ROOT / "scripts")
    (root / "selfforge").symlink_to(ROOT / "selfforge")
    row = trace_row()
    for key in ("hypothesis", "commit_sha", "coreglass_profile", "hardware_id", "host"):
        del row[key]
    input_path = root / "data" / "traces.jsonl"
    input_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    context_path = root / "data" / "loop.jsonl"
    context_path.write_text(json.dumps({
        "trace_id": row["trace_id"], "hypothesis": "journal hypothesis", "commit_sha": SHA,
        "coreglass_profile": PROFILE, "hardware_id": "journal-hardware",
    }) + "\n", encoding="utf-8")
    subprocess.run(
        [sys.executable, "scripts/rsi3_stage_verified_wins.py", "--traces", "data/traces.jsonl",
         "--out", "staged", "--trajectory-out", "staged/trajectories.jsonl", "--trajectory-target", "1",
         "--loop-context", "data/loop.jsonl"],
        cwd=root, check=True, capture_output=True, text=True)
    report = audit_tool.audit(
        [input_path], root / "staged" / "trajectories.jsonl", root / "staged" / "receipts",
        target=1, loop_context_path=context_path)
    assert report["ok"] is True
    assert report["problems"] == []
    assert report["hardware_counts"] == {"journal-hardware": 1}


def test_a_keep_row_without_an_abba_receipt_is_caught(harvested, tmp_path):
    empty = tmp_path / "empty-receipts"
    empty.mkdir()
    report = audit_tool.audit([harvested["input"]], harvested["trajectories"], empty, target=2)
    assert report["ok"] is False
    assert sum("has no matched ABBA receipt" in p for p in report["problems"]) == 2
