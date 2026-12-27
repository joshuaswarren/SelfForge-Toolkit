"""G17: the prose-voice canary pass-rate threshold is 95%, defined once, and
the CLI runner refuses a run below it with a non-zero exit."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import prose_voice_canary as runner  # noqa: E402
from selfforge import eval_signal as signal  # noqa: E402
from selfforge.thresholds import PROSE_VOICE_CANARY_PASS_RATE_THRESHOLD  # noqa: E402


def rows(*grades):
    return [{"passed": grade} for grade in grades]


def test_threshold_equals_095():
    assert PROSE_VOICE_CANARY_PASS_RATE_THRESHOLD == 0.95


def test_scoring_module_imports_the_one_threshold():
    assert signal.PROSE_VOICE_CANARY_PASS_RATE_THRESHOLD is PROSE_VOICE_CANARY_PASS_RATE_THRESHOLD


@pytest.mark.parametrize("passed, total, healthy", [
    (19, 20, True),   # exactly 95% passes
    (20, 20, True),
    (18, 20, False),  # 90% is below the threshold
    (0, 1, False),
    (0, 0, False),    # an empty run is not healthy
])
def test_health_cutover(passed, total, healthy):
    assert signal.prose_voice_canary_healthy(passed, total) is healthy


def test_report_counts_and_rates():
    report = signal.prose_voice_canary_report(rows(True, True, False, None))
    assert report["passed"] == 2 and report["failed"] == 1 and report["ungraded"] == 1
    assert report["total"] == 4 and report["pass_rate"] == 0.5
    assert report["threshold"] == 0.95 and report["healthy"] is False
    assert report["schema"] == signal.PROSE_VOICE_CANARY_SCHEMA


def test_an_ungraded_sample_is_not_a_pass():
    # 18 passes of 19 graded, but the 20th sample was never graded: 90%, refused
    report = signal.prose_voice_canary_report(rows(*([True] * 18), False, None))
    assert report["healthy"] is False


@pytest.mark.parametrize("row", [
    {"passed": "yes"},  # not a bool
    {"grade": True},    # no passed key
    {"passed": 1},      # a truthy int is not a bool
])
def test_malformed_rows_raise(row):
    with pytest.raises(ValueError):
        signal.prose_voice_canary_report([row])


def test_extra_keys_ride_along():
    report = signal.prose_voice_canary_report([{"passed": True, "sample_id": "v1", "note": "ok"}])
    assert report["total"] == 1 and report["healthy"] is True


def write_jsonl(tmp_path, grades):
    path = tmp_path / "results.jsonl"
    path.write_text("".join(json.dumps({"passed": g}) + "\n" for g in grades), encoding="utf-8")
    return path


def test_cli_passes_at_exactly_95(tmp_path, capsys):
    path = write_jsonl(tmp_path, [True] * 19 + [False])
    assert runner.main(["--results", str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["healthy"] is True and report["pass_rate"] == 0.95


def test_cli_refuses_below_95(tmp_path, capsys):
    path = write_jsonl(tmp_path, [True] * 18 + [False, False])
    assert runner.main(["--results", str(path)]) == 1
    assert "refused" in capsys.readouterr().err


def test_cli_refuses_an_empty_run(tmp_path):
    path = write_jsonl(tmp_path, [])
    assert runner.main(["--results", str(path)]) == 1


def test_cli_bad_input_exits_2(tmp_path):
    path = tmp_path / "results.jsonl"
    path.write_text('{"passed": "yes"}\n', encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        runner.main(["--results", str(path)])
    assert e.value.code == 2


@pytest.mark.parametrize("passed, total, expected_rc", [
    (19, 20, 0),   # exactly 0.95: the inclusive pass boundary
    (47, 50, 1),   # 0.94: just below the pass boundary
])
def test_ci_gate_boundary_with_mock_scoring_data(tmp_path, passed, total, expected_rc):
    """Run the real CI entrypoint offline against fabricated canary grades."""
    path = write_jsonl(tmp_path, [True] * passed + [False] * (total - passed))
    cmd = [sys.executable, str(ROOT / "scripts" / "prose_voice_canary.py"), "--results", str(path)]

    completed = subprocess.run(cmd, capture_output=True, text=True)

    assert completed.returncode == expected_rc
    report = json.loads(completed.stdout)
    assert report["pass_rate"] == pytest.approx(passed / total)
    assert report["healthy"] is (expected_rc == 0)
    if expected_rc:
        assert "refused" in completed.stderr
    else:
        assert completed.stderr == ""
