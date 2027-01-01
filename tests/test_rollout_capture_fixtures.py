"""Check the committed G21 control verdicts against the real local verifier."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import g21_rollout_gate as gate
import verify_594b_rollouts as local

CAPTURE = ROOT / "data" / "receipts" / "g21_local_verifier_receipt"
SAMPLES = CAPTURE / "samples.jsonl"
RECEIPTS = CAPTURE / "receipts.jsonl"
EXPECTED = ["pass"] * 6 + ["fail"] * 6


def read_rows(data: bytes) -> list[dict]:
    return [json.loads(line) for line in data.splitlines()]


def assert_test_failure(row: dict) -> None:
    assert row["reason"].startswith("tests fail:")
    assert "AssertionError" in row["reason"] and "FAILED (failures=" in row["reason"]


def test_committed_receipt_binds_every_sample_and_is_not_promotable():
    lines = SAMPLES.read_bytes().splitlines(keepends=True)
    prepared = list(local.prepared_samples(lines))
    rows = read_rows(RECEIPTS.read_bytes())
    assert len(prepared) == len(rows) == len(EXPECTED)
    assert len({response for _, _, response in prepared}) == len(EXPECTED)
    for (binding, task, _), row, verdict in zip(prepared, rows, EXPECTED, strict=True):
        assert task is not None
        assert row["verifier"] == "unit"
        assert {k: v for k, v in row.items() if k != "reason"} == {**binding, "verdict": verdict}
        if verdict == "fail":
            assert_test_failure(row)
    with pytest.raises(ValueError, match="sample line 7: no passing verdict"):
        gate.check(lines, RECEIPTS.read_bytes().splitlines(keepends=True))


def test_generator_reproduces_committed_sample_bytes():
    proc = subprocess.run([sys.executable, str(ROOT / "tools/rollout_capture/grade_local.py")],
                          capture_output=True, check=True, timeout=60)
    assert proc.stdout == SAMPLES.read_bytes()


def test_real_cli_reproduces_verdicts_and_bindings():
    if not local.gauntlet.sandbox_available():
        if os.environ.get("GAUNTLET_REQUIRE_SANDBOX") == "1":
            pytest.fail("G21 CI requires the real grading sandbox")
        pytest.skip("real gauntlet requires user namespaces")
    run = subprocess.run([sys.executable, str(ROOT / "scripts/verify_594b_rollouts.py"), str(SAMPLES)],
                         capture_output=True, timeout=90)
    assert run.returncode == 1, run.stderr.decode()
    fresh = read_rows(run.stdout)
    committed = read_rows(RECEIPTS.read_bytes())
    for got, want in zip(fresh, committed, strict=True):
        assert {k: v for k, v in got.items() if k != "reason"} == {
            k: v for k, v in want.items() if k != "reason"}
        if want["verdict"] == "fail":
            assert_test_failure(got)
        else:
            assert "reason" not in got
