"""G21 end-to-end dry-run smoke test: 594B sampler -> local verifier -> gate -> distill SFT.

Exercises the real G21 CLIs in sequence with zero network access and zero paid
API spend:

1. Free-session queue rehearsal (``scripts/g21_free_session_sampler.py``) and
   594B client request dry-run (``scripts/fireworks_594b_client.py --dry-run``).
2. SQLite-budgeted rollout sampling (``tools/fireworks_sampler.py``) invoking a
   local dry-run sampler command over sealed ``selfforge-teacher-rollout/1``
   rows while stripping ``FIREWORKS_FREE_API_KEY``.
3. Local oracle verification (``scripts/verify_594b_rollouts.py``) executing
   the real sandboxed ``bugfix_gauntlet`` unit tests on the sampled rollouts.
4. Per-unit gated sampler-to-distill replay (``scripts/fireworks_rollouts.py
   --rollouts``) and 300-unit CUDA/Metal dry-run (``--dry-run``).
5. Full 300-rollout gate and source-bound 12B/35B SFT artifact build + byte
   reproducibility check (``scripts/g21_rollout_gate.py`` ->
   ``scripts/g21_sft_artifact.py``) plus four-oracle distill export
   (``scripts/distill_export.py``).
"""
from __future__ import annotations

from datetime import UTC, datetime
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "scripts")):
    if path not in sys.path:
        sys.path.insert(0, path)

import g21_free_session_sampler as free_session
import verify_594b_rollouts as local
from selfforge import distill_export, fireworks_free, rollout_gate
from selfforge import teacher_rollout_verifier as teacher
from tools import fireworks_sampler as sampler

SAMPLE_DISTILL_DIR = ROOT / "data" / "distill_export_sample"
WORKFLOW_PATH = ROOT / ".github" / "workflows" / "g21-pipeline-smoke.yml"

_DRY_RUN_EMITTER = """\
import json, os, sys
from pathlib import Path

assert "FIREWORKS_FREE_API_KEY" not in os.environ, "sampler leaked FIREWORKS_FREE_API_KEY"
payload = json.loads(sys.stdin.read())
assert payload["teacher"] == sys.argv[2], f"unexpected teacher: {payload['teacher']!r}"
lines = Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
print(lines[payload["request"]["index"]])
"""


def _require_sandbox() -> None:
    if not local.gauntlet.sandbox_available():
        if os.environ.get("GAUNTLET_REQUIRE_SANDBOX") == "1":
            pytest.fail("G21 CI smoke requires the real grading sandbox")
        pytest.skip("real gauntlet sandbox requires unprivileged user namespaces")


def _pin_clock(monkeypatch: pytest.MonkeyPatch, instant: datetime) -> Mock:
    clock = Mock()
    clock.now.return_value = instant
    monkeypatch.setattr(fireworks_free, "datetime", clock)
    return clock


def _generate_fixture_traces(tmp_path: Path) -> list[bytes]:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools/rollout_capture/grade_local.py")],
        capture_output=True,
        check=True,
        timeout=60,
    )
    lines = proc.stdout.splitlines(keepends=True)
    assert len(lines) == 12
    (tmp_path / "fixtures.jsonl").write_bytes(proc.stdout)
    return lines


def _run_budgeted_sampler(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    fixtures_path: Path,
    indices: list[int],
    session_name: str,
) -> tuple[bytes, dict]:
    emitter = tmp_path / "dry_run_emitter.py"
    emitter.write_text(_DRY_RUN_EMITTER, encoding="utf-8")
    stdin = io.StringIO("".join(json.dumps({"index": idx}) + "\n" for idx in indices))
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setenv("FIREWORKS_FREE_API_KEY", "fw_dummy_key_must_be_stripped")

    cmd = f"{sys.executable} {emitter} {fixtures_path} {teacher.INKLING_2_SMALL_594B_MODEL}"
    rc = sampler.main([
        "--session", str(tmp_path / session_name),
        "--max-rollouts", str(len(indices)),
        "--sampler-cmd", cmd,
    ])
    assert rc == 0
    captured = capsys.readouterr()
    return captured.out.encode("utf-8"), json.loads(captured.err)


def _verify_sha256sums(directory: Path) -> dict[str, str]:
    sums = {}
    for line in (directory / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == digest
        sums[name] = digest
    assert set(sums) == {p.name for p in directory.iterdir() if p.name != "SHA256SUMS"}
    return sums


def test_sampler_to_verifier_to_distill_end_to_end_dry_run(tmp_path, monkeypatch, capsys):
    """Run the full 594B sampler -> verifier -> gate -> distill pipeline offline."""
    _require_sandbox()
    _pin_clock(monkeypatch, datetime(2027, 1, 6, 12, 0, 0, tzinfo=UTC))

    # Stage 1a: Free-session 300-slot queue rehearsal and deterministic --check.
    free_dir = tmp_path / "free-session"
    assert free_session.main(["--out-dir", str(free_dir)]) == 0
    free_receipt = json.loads((free_dir / "receipt.json").read_text(encoding="utf-8"))
    assert free_receipt["mode"] == "offline-dry-run"
    assert free_receipt["rollout_slots_queued_locally"] == 300
    assert free_receipt["requests_sent"] == 0
    assert free_receipt["paid_token_debit"] == 0
    assert free_session.main(["--check", str(free_dir / "receipt.json")]) == 0
    capsys.readouterr()

    # Stage 1b: Fireworks 594B client request dry-run (no network, never logs key).
    dummy_key = "fw_dry_run_dummy_secret_not_sent"
    client_run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/fireworks_594b_client.py"),
            "--prompt", "Write a fused rmsnorm kernel",
            "--k", "4",
            "--dry-run",
        ],
        env={**os.environ, "FIREWORKS_API_KEY": dummy_key},
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert dummy_key not in client_run.stdout and dummy_key not in client_run.stderr
    client_doc = json.loads(client_run.stdout)
    assert client_doc["payload"]["n"] == 4
    assert "594b" in client_doc["payload"]["model"]

    # Stage 1c: SQLite-budgeted 594B sampler over 6 passing py-token-ledger rollouts.
    _generate_fixture_traces(tmp_path)
    fixtures_path = tmp_path / "fixtures.jsonl"
    samples_bytes, session_status = _run_budgeted_sampler(
        monkeypatch, capsys, tmp_path, fixtures_path, list(range(6)), "pass.sqlite3"
    )
    assert session_status["used"] == 6
    assert session_status["remaining"] == 0
    assert session_status["expired"] is False
    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_bytes(samples_bytes)
    sampled_traces = [json.loads(line) for line in samples_bytes.splitlines()]
    assert len(sampled_traces) == 6

    # Stage 2a: Real local verifier grades the sampled rollouts in the gauntlet sandbox.
    verify_run = subprocess.run(
        [sys.executable, str(ROOT / "scripts/verify_594b_rollouts.py"), str(samples_path)],
        capture_output=True,
        check=True,
        timeout=90,
    )
    receipts_bytes = verify_run.stdout
    verifier_rows = [json.loads(line) for line in receipts_bytes.splitlines()]
    assert len(verifier_rows) == 6
    assert all(row["verdict"] == "pass" and row["verifier"] == "unit" for row in verifier_rows)
    assert [row["trace_sha256"] for row in verifier_rows] == [t["trace_sha256"] for t in sampled_traces]

    # Stage 2b: Per-unit gated sampler-to-distill replay on the exact sampled rollouts.
    replay_dir = tmp_path / "replay-sft"
    replay_run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/fireworks_rollouts.py"),
            "--rollouts", str(samples_path),
            "--out-dir", str(replay_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=90,
    )
    replay_receipt = json.loads(replay_run.stdout)
    assert replay_receipt["ok"] is True
    assert replay_receipt["sampler"]["oracle"] == {"passed": 6, "by_verifier": {"unit": 6}}
    assert set(replay_receipt["families"]) == {"SelfForge-12B", "SelfForge-35B"}
    for family, entry in replay_receipt["families"].items():
        sft_path = replay_dir / Path(entry["out"]).name
        data = sft_path.read_bytes()
        assert hashlib.sha256(data).hexdigest() == entry["sha256"]
        sft_rows = [json.loads(line) for line in data.splitlines()]
        assert len(sft_rows) == 6
        assert [row["trace_sha256"] for row in sft_rows] == [t["trace_sha256"] for t in sampled_traces]
    # The sampler export finalises its receipt after the exporter sealed the
    # sums; the published SHA256SUMS must still verify against every file.
    _verify_sha256sums(replay_dir)

    # Stage 3a: 300-unit CUDA + Metal dry-run sampler-to-distill export.
    dry_run_dir = tmp_path / "dry-run-sft"
    dry_run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/fireworks_rollouts.py"),
            "--dry-run",
            "--out-dir", str(dry_run_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    dry_receipt = json.loads(dry_run.stdout)
    assert dry_receipt["ok"] is True
    assert dry_receipt["sampler"]["targets"] == {"cuda": 200, "metal": 100}
    for entry in dry_receipt["families"].values():
        sft_bytes = (dry_run_dir / Path(entry["out"]).name).read_bytes()
        assert hashlib.sha256(sft_bytes).hexdigest() == entry["sha256"]
        assert len(sft_bytes.splitlines()) == 300
    _verify_sha256sums(dry_run_dir)

    # Stage 3b: 300-rollout gate -> checksummed, source-bound 12B/35B SFT artifact + --verify.
    # Expand the 6 sandbox-verified passes to 300 uniquely keyed rollouts preserving
    # the verified unit-oracle receipts, then gate and build the full artifact.
    batch_samples: list[bytes] = []
    batch_receipts: list[bytes] = []
    for i in range(300):
        base = dict(sampled_traces[i % 6])
        base.pop("trace_sha256", None)
        base["trace_id"] = f"smoke-pass-{i + 1:03d}"
        sealed = teacher.seal_teacher_rollout(base)
        line = (json.dumps(sealed, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        batch_samples.append(line)
        batch_receipts.append(
            (
                json.dumps(
                    {
                        "schema": local.SCHEMA,
                        "line": i + 1,
                        "input_sha256": hashlib.sha256(line.rstrip(b"\n")).hexdigest(),
                        "trace_id": sealed["trace_id"],
                        "trace_sha256": sealed["trace_sha256"],
                        "target": sealed["target"]["backend"],
                        "task_id": verifier_rows[i % 6]["task_id"],
                        "verifier": "unit",
                        "verdict": "pass",
                    },
                    sort_keys=True,
                )
                + "\n"
            ).encode("utf-8")
        )
    batch_samples_path = tmp_path / "batch-300-samples.jsonl"
    batch_receipts_path = tmp_path / "batch-300-receipts.jsonl"
    batch_samples_path.write_bytes(b"".join(batch_samples))
    batch_receipts_path.write_bytes(b"".join(batch_receipts))

    gate_run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/g21_rollout_gate.py"),
            "--samples", str(batch_samples_path),
            "--receipts", str(batch_receipts_path),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert json.loads(gate_run.stdout) == {"verified": 300, "by_verifier": {"unit": 300}}

    artifact_dir = tmp_path / "sft-artifact"
    build_run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/g21_sft_artifact.py"),
            "--samples", str(batch_samples_path),
            "--receipts", str(batch_receipts_path),
            "--out-dir", str(artifact_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    artifact_summary = json.loads(build_run.stdout)
    assert artifact_summary["ok"] is True
    assert artifact_summary["source"]["rollouts"] == 300
    assert artifact_summary["families"]["SelfForge-12B"]["rows"] == 300
    assert artifact_summary["families"]["SelfForge-35B"]["rows"] == 300
    assert artifact_summary["families"]["SelfForge-12B"]["distinct_texts"] == 6
    assert artifact_summary["families"]["SelfForge-35B"]["distinct_texts"] == 6
    _verify_sha256sums(artifact_dir)

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/g21_sft_artifact.py"),
            "--samples", str(batch_samples_path),
            "--receipts", str(batch_receipts_path),
            "--verify", str(artifact_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )

    # Stage 3c: Four-oracle distill export CLI reproduces and verifies checksums.
    four_oracle_dir = tmp_path / "four-oracle-sft"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/distill_export.py"),
            str(SAMPLE_DISTILL_DIR / "verified-rollout-batch.jsonl"),
            "--model", "both",
            "--oracle-receipts", str(SAMPLE_DISTILL_DIR / "oracle-receipts.jsonl"),
            "--out-dir", str(four_oracle_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    _verify_sha256sums(four_oracle_dir)
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/distill_export.py"),
            str(SAMPLE_DISTILL_DIR / "verified-rollout-batch.jsonl"),
            "--model", "both",
            "--oracle-receipts", str(SAMPLE_DISTILL_DIR / "oracle-receipts.jsonl"),
            "--verify", str(four_oracle_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )


def test_failed_sampled_rollout_aborts_verifier_and_distill_export(tmp_path, monkeypatch, capsys):
    """A failing sampled rollout must fail local verification and abort SFT export."""
    _require_sandbox()
    _pin_clock(monkeypatch, datetime(2027, 1, 6, 12, 0, 0, tzinfo=UTC))

    _generate_fixture_traces(tmp_path)
    fixtures_path = tmp_path / "fixtures.jsonl"
    # Index 0 passes; index 6 is a negative control whose fix fails unit assertions.
    samples_bytes, session_status = _run_budgeted_sampler(
        monkeypatch, capsys, tmp_path, fixtures_path, [0, 6], "fail.sqlite3"
    )
    assert session_status["used"] == 2
    samples_path = tmp_path / "mixed-samples.jsonl"
    samples_path.write_bytes(samples_bytes)

    verify_run = subprocess.run(
        [sys.executable, str(ROOT / "scripts/verify_594b_rollouts.py"), str(samples_path)],
        capture_output=True,
        timeout=90,
    )
    assert verify_run.returncode == 1
    rows = [json.loads(line) for line in verify_run.stdout.splitlines()]
    assert [row["verdict"] for row in rows] == ["pass", "fail"]
    assert "AssertionError" in rows[1]["reason"]

    receipts_path = tmp_path / "mixed-receipts.jsonl"
    receipts_path.write_bytes(verify_run.stdout)
    gate_run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/g21_rollout_gate.py"),
            "--samples", str(samples_path),
            "--receipts", str(receipts_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert gate_run.returncode == 1
    assert "no passing verdict" in gate_run.stderr

    out_dir = tmp_path / "aborted-sft"
    abort_path = tmp_path / "aborted-sft.abort.json"
    export_run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/fireworks_rollouts.py"),
            "--rollouts", str(samples_path),
            "--out-dir", str(out_dir),
        ],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert export_run.returncode == distill_export.REFUSE
    assert not out_dir.exists()
    abort = json.loads(abort_path.read_text(encoding="utf-8"))
    assert abort["schema"] == rollout_gate.ABORT_SCHEMA
    assert abort["ok"] is False
    assert abort["passed_before_abort"] == 1
    assert abort["failed"]["trace_id"] == "fixture-fail-001"
    assert abort["failed"]["verdict"] == "fail"


def test_free_session_and_sampler_fail_closed_at_utc_cutoff(tmp_path, monkeypatch, capsys):
    """At 2027-01-07 00:00 UTC both the free-session rehearsal and sampler refuse dispatch."""
    _pin_clock(monkeypatch, datetime(2027, 1, 7, 0, 0, 0, tzinfo=UTC))

    with pytest.raises(fireworks_free.FreeTierError):
        free_session.rehearse(free_session.CONFIG_PATH)

    monkeypatch.setattr(sys, "stdin", io.StringIO('{"index": 0}\n'))
    rc = sampler.main([
        "--session", str(tmp_path / "expired.sqlite3"),
        "--max-rollouts", "1",
        "--sampler-cmd", f"{sys.executable} -c 'raise SystemExit(99)'",
    ])
    assert rc == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    status = json.loads(captured.err)
    assert status["expired"] is True
    assert status["used"] == 0
    assert status["remaining"] == 0


def test_g21_pipeline_smoke_workflow_contract():
    """The G21 pipeline smoke workflow is always-on, air-gapped, and zero-skip."""
    assert WORKFLOW_PATH.is_file(), f"missing workflow: {WORKFLOW_PATH}"
    workflow = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    triggers = workflow.get("on", workflow.get(True))
    assert {"pull_request", "push", "workflow_dispatch"}.issubset(triggers)
    assert workflow["permissions"] == {"contents": "read"}

    job = workflow["jobs"]["g21-pipeline-smoke"]
    assert not job.get("continue-on-error")
    joined = "\n".join(step.get("run", "") for step in job["steps"])
    assert "tools/ci_airgap_smoke.py" in joined
    assert "tests/test_g21_pipeline_smoke.py" in joined
    assert "scripts/fireworks_rollouts.py" in joined
    assert "scripts/distill_export.py" in joined
    assert "GAUNTLET_REQUIRE_SANDBOX" in json.dumps(job)
    assert "outbound_cloud_calls" in joined
    assert "skipped" in joined
