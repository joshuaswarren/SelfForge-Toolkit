"""Tests for tools/rollout_capture/grade_local.py and its committed receipt.

The G21 done condition needs a committed receipt where at least 10 sample
594B rollouts were scored pass/fail by the local verifier. The committed
``data/receipts/g21_local_verifier_receipt/{samples,receipts}.jsonl`` is that
receipt: 12 deterministic sealed samples (synthetic fixtures, no network and
no secret) through the same CLI a real capture takes. The tests pin that the
committed files stay exactly reproducible and that the receipt stays honest
about both verdicts.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import fireworks_594b_client  # noqa: E402
import verify_594b_rollouts as local  # noqa: E402
from selfforge import teacher_rollout_verifier as teacher  # noqa: E402

CAPTURE = ROOT / "data" / "receipts" / "g21_local_verifier_receipt"
SAMPLES = CAPTURE / "samples.jsonl"
RECEIPTS = CAPTURE / "receipts.jsonl"
GENERATOR = ROOT / "tools" / "rollout_capture" / "grade_local.py"
# fixture-good-* pass, fixture-fail-* must fail: 6/6/0 across both backends.
EXPECTED = ["pass"] * 6 + ["fail"] * 6


def _committed() -> list[dict]:
    return [json.loads(line) for line in RECEIPTS.read_text().splitlines() if line.strip()]


def _requires_sandbox() -> None:
    if not local.gauntlet.sandbox_available():
        pytest.skip("real gauntlet requires user namespaces")


def test_committed_receipt_scores_every_sample_with_both_verdicts():
    samples = [json.loads(line) for line in SAMPLES.read_text().splitlines()]
    rows = _committed()
    assert len(samples) == len(rows) == 12
    assert len(rows) >= 10  # the G21 receipt minimum
    assert len(samples) <= fireworks_594b_client.RECEIPT_ROLLOUT_THRESHOLD
    for number, (row, sample) in enumerate(zip(rows, samples), 1):
        assert row["schema"] == local.SCHEMA and row["line"] == number
        assert row["verifier"] == "unit" and row["task_id"] == "py-token-ledger"
        assert row["trace_id"] == sample["trace_id"]
        assert row["trace_sha256"] == sample["trace_sha256"]
        assert row["input_sha256"] == hashlib.sha256(
            SAMPLES.read_bytes().splitlines()[number - 1].rstrip(b"\r\n")).hexdigest()
        assert row["verdict"] == EXPECTED[number - 1]
    assert {r["verdict"] for r in rows} == {"pass", "fail"}  # both directions
    assert {s["target"]["backend"] for s in samples} == {"cuda", "metal"}


def test_sealed_samples_pass_the_teacher_contract():
    for line in SAMPLES.read_text().splitlines():
        trace = json.loads(line)
        report = teacher.verify_teacher_rollout(trace)
        assert report.accepted, [f.code for f in report.findings]
        assert trace["teacher"]["model"] == teacher.INKLING_2_SMALL_594B_MODEL
        assert trace["teacher"]["parameter_count"] == teacher.TEACHER_PARAMETER_COUNT


def test_generator_output_is_byte_stable(tmp_path):
    out1 = subprocess.run([sys.executable, str(GENERATOR)], capture_output=True,
                          check=True, timeout=60).stdout
    out2 = subprocess.run([sys.executable, str(GENERATOR)], capture_output=True,
                          check=True, timeout=60).stdout
    assert out1 == out2 == SAMPLES.read_bytes()


def test_committed_receipt_regenerates_from_the_committed_samples(tmp_path):
    """Regrade the committed samples offline; verdicts must reproduce.

    Only the graded pytest tail carries wall-clock noise, so fail reasons are
    compared up to a duration; every other field must match exactly."""
    _requires_sandbox()
    graded = list(local.receipts(
        SAMPLES.open("rb"), allow_kernel_execution=True))
    rows = _committed()
    assert len(graded) == len(rows)
    for fresh, committed in zip(graded, rows):
        assert {k: v for k, v in fresh.items() if k != "reason"} == \
               {k: v for k, v in committed.items() if k != "reason"}
        if committed["verdict"] == "fail":
            head = committed["reason"].split(" | Ran ")[0]
            assert fresh["reason"].startswith(head)
        else:
            assert "reason" not in fresh


def test_grade_sandbox_binds_host_directories_recursively():
    """The rbind fix that lets hosts with mounted toolchains grade offline."""
    import bugfix_gauntlet as gauntlet

    task = next(t for t in gauntlet.load_tasks(gauntlet.DEFAULT_TASKS)
                if t.id == "py-token-ledger")
    argv = gauntlet.sandbox_grade_argv(task, ROOT / "tmp-wd", ROOT / "tmp-root")
    script = argv[argv.index("-c") + 1]
    assert "mount --make-rprivate /;" in script
    assert "mount --rbind -o ro /usr" in script
    assert "mount --rbind -o ro /opt opt" in script
    assert 'mount --bind "$work" work' in script  # rw workdir stays a plain bind
    assert 'mount --bind "/dev/$d" "dev/$d"' in script


