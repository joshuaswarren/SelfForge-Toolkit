"""Tests for scripts/rsi3_loop_fields.py — the in-band loop-field stamper.

Run: python3 -m pytest tests/test_rsi3_loop_fields.py -q
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import rsi3_loop_fields as lf  # noqa: E402

BASELINE = "#version 460\nlayout(local_size_x=64) in;\nvoid main() { x[i]=x[i]+1.0; }\n"
RUNNER = f'#!/usr/bin/env python3\nBASELINE = """{BASELINE}"""\n# the loop harness\n'


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def harness(tmp_path: Path) -> Path:
    """A git-tracked harness whose runner file carries the baseline verbatim."""
    repo = tmp_path / "harness"
    repo.mkdir()
    git(repo, "init", "-q")
    # this host's git-identity-guard only permits the owner identity
    git(repo, "config", "user.email", "816217+joshuaswarren@users.noreply.github.com")
    git(repo, "config", "user.name", "Joshua Warren")
    (repo / "run_loop.py").write_text(RUNNER, encoding="utf-8")
    git(repo, "add", "run_loop.py")
    git(repo, "commit", "-qm", "harness")
    return repo


@pytest.fixture
def report(tmp_path: Path) -> Path:
    """A real-file coreglass report: bytes on disk, counters inside."""
    path = tmp_path / "coreglass-report.json"
    path.write_text(json.dumps({
        "schema": "capture/1", "device": "test-device",
        "counters": {"gemv_gpu_ms": 4.2, "share_pct": 61.5},
    }), encoding="utf-8")
    return path


def stamp(harness: Path, report: Path, **kw):
    row = {"trace_id": "t-1", "op": "gemv"}
    args = dict(hypothesis="Sum the row with one subgroup add",
                hardware_id="bench-host-1-m1max-vulkan", harness_repo=harness,
                baseline_path="run_loop.py", baseline_text=BASELINE, coreglass_report=report)
    args.update(kw)
    return lf.stamp(row, **args)


def head(repo: Path) -> str:
    out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                         check=True, capture_output=True, text=True)
    return out.stdout.strip()


# ---- the passing stamp --------------------------------------------------------


def test_stamp_fills_the_four_loop_fields(harness, report):
    row = stamp(harness, report)
    assert row["hypothesis"] == "Sum the row with one subgroup add"
    assert row["commit_sha"] == head(harness)
    assert row["hardware_id"] == "bench-host-1-m1max-vulkan"
    profile = row["coreglass_profile"]
    assert profile["counters"] == {"gemv_gpu_ms": 4.2, "share_pct": 61.5}
    import hashlib
    assert profile["report_sha256"] == hashlib.sha256(report.read_bytes()).hexdigest()
    assert row["trace_id"] == "t-1"  # the row itself passes through


def test_stamp_is_a_copy_and_idempotent(harness, report):
    row = {"trace_id": "t-1"}
    stamped = lf.stamp(row, hypothesis="h", hardware_id="host-1-dev",
                       harness_repo=harness, baseline_path="run_loop.py",
                       baseline_text=BASELINE, coreglass_report=report)
    assert "commit_sha" not in row  # the input is not mutated
    again = lf.stamp(stamped, hypothesis="h", hardware_id="host-1-dev",
                     harness_repo=harness, baseline_path="run_loop.py",
                     baseline_text=BASELINE, coreglass_report=report)
    assert again == stamped


# ---- commit provenance is fail-closed -----------------------------------------


def test_dirty_tracked_file_refuses(harness, report):
    (harness / "run_loop.py").write_text(RUNNER + "# edited after commit\n", encoding="utf-8")
    with pytest.raises(lf.LoopFieldError, match="dirty tracked"):
        stamp(harness, report)


def test_no_git_repo_refuses(tmp_path, report):
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "run_loop.py").write_text(RUNNER, encoding="utf-8")
    with pytest.raises(lf.LoopFieldError, match="no git HEAD"):
        stamp(plain, report)


def test_baseline_not_in_tree_refuses(harness, report):
    with pytest.raises(lf.LoopFieldError, match="not in the harness tree"):
        stamp(harness, report, baseline_path="no_such_file.py")


def test_baseline_text_mismatch_refuses(harness, report):
    with pytest.raises(lf.LoopFieldError, match="does not appear verbatim"):
        stamp(harness, report, baseline_text=BASELINE.replace("1.0", "2.0"))


def test_second_commit_moves_the_stamp(harness, report):
    first = stamp(harness, report)["commit_sha"]
    (harness / "notes.txt").write_text("x", encoding="utf-8")
    git(harness, "add", "notes.txt")
    git(harness, "commit", "-qm", "more")
    assert stamp(harness, report)["commit_sha"] != first


# ---- coreglass report is a real file ------------------------------------------


def test_missing_report_refuses(harness, tmp_path):
    with pytest.raises(lf.LoopFieldError, match="does not exist"):
        stamp(harness, tmp_path / "nope.json")


def test_report_without_counters_refuses(harness, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"device": "x"}), encoding="utf-8")
    with pytest.raises(lf.LoopFieldError, match="no 'counters'"):
        stamp(harness, bad)


def test_report_with_nan_literal_refuses(harness, tmp_path):
    bad = tmp_path / "nan.json"
    bad.write_text('{"counters": {"x": NaN}}', encoding="utf-8")
    # strict json accepts NaN in Python; the stamper must reject it anyway
    with pytest.raises(lf.LoopFieldError):
        stamp(harness, bad)


# ---- hardware id ----------------------------------------------------------------


def test_bare_gpu_model_is_not_a_hardware_id(harness, report):
    with pytest.raises(lf.LoopFieldError, match="bare GPU model"):
        stamp(harness, report, hardware_id="NVIDIA GeForce RTX 5060 Ti")


@pytest.mark.parametrize("label", ["jw16-linux-m1max-vulkan", "macstudio-m1-ultra", "m4-max", "gb10-spark-01"])
def test_real_hardware_labels_pass(harness, report, label):
    assert lf.check_hardware_id(label) is None


def test_empty_hypothesis_refuses(harness, report):
    with pytest.raises(lf.LoopFieldError, match="hypothesis"):
        stamp(harness, report, hypothesis="  ")


def test_conflicting_prior_field_refuses(harness, report):
    row = lf.stamp({"trace_id": "t"}, hypothesis="h", hardware_id="host-1-dev",
                   harness_repo=harness, baseline_path="run_loop.py",
                   baseline_text=BASELINE, coreglass_report=report)
    row["commit_sha"] = "0" * 40
    with pytest.raises(lf.LoopFieldError, match="different commit_sha"):
        lf.stamp(row, hypothesis="h", hardware_id="host-1-dev",
                 harness_repo=harness, baseline_path="run_loop.py",
                 baseline_text=BASELINE, coreglass_report=report)


# ---- CLI ------------------------------------------------------------------------


def test_cli_stamp_roundtrip(harness, report, tmp_path):
    row_file = tmp_path / "row.json"
    row_file.write_text(json.dumps({"trace_id": "t-9"}), encoding="utf-8")
    base_file = tmp_path / "baseline.glsl"
    base_file.write_text(BASELINE, encoding="utf-8")
    out = tmp_path / "stamped.json"
    rc = lf.main(["stamp", "--row", str(row_file), "--hypothesis", "test claim",
                  "--hardware-id", "host-9-device", "--harness-repo", str(harness),
                  "--baseline-path", "run_loop.py", "--baseline-file", str(base_file),
                  "--coreglass-report", str(report), "--out", str(out)])
    assert rc == 0
    stamped = json.loads(out.read_text())
    assert stamped["commit_sha"] == head(harness)
    assert stamped["hypothesis"] == "test claim"


def test_cli_refusal_is_exit_1_and_writes_nothing(harness, report, tmp_path, capsys):
    row_file = tmp_path / "row.json"
    row_file.write_text(json.dumps({"trace_id": "t-9"}), encoding="utf-8")
    base_file = tmp_path / "baseline.glsl"
    base_file.write_text("not the committed baseline", encoding="utf-8")
    out = tmp_path / "stamped.json"
    rc = lf.main(["stamp", "--row", str(row_file), "--hypothesis", "x",
                  "--hardware-id", "host-9-device", "--harness-repo", str(harness),
                  "--baseline-path", "run_loop.py", "--baseline-file", str(base_file),
                  "--coreglass-report", str(report), "--out", str(out)])
    assert rc == 1
    assert not out.exists()
    assert "refused" in capsys.readouterr().err


# ---- end to end into the harvester ----------------------------------------------


def test_stamped_row_closes_a_trajectory_in_the_stager(harness, report, tmp_path):
    """The stamper's output is exactly what the harvester needs: a stamped win row,
    run through the real stager, yields one schema-valid trajectory."""
    sys.path.insert(0, str(ROOT))  # selfforge/
    import rsi3_stage_verified_wins as stager  # noqa: E402
    from selfforge import rd_trajectory as rd  # noqa: E402

    row = {
        "trace_id": "aaa111bbb222", "op": "gemv", "backend": "vulkan",
        "baseline_code": BASELINE,
        "candidate_source": BASELINE.replace("x[i]=x[i]+1.0", "x[i]=subgroupAdd(x[i])"),
        "parity_pass": True, "max_abs_err": 0.0, "speedup_vs_prod": 1.35,
        "baseline_median_ms": 0.012, "cand_median_ms": 0.0089, "abba_rounds": 4,
    }
    stamped = lf.stamp(row, hypothesis="Sum the row with one subgroup add",
                       hardware_id="bench-host-1-m1max", harness_repo=harness,
                       baseline_path="run_loop.py", baseline_text=BASELINE,
                       coreglass_report=report)
    traces = tmp_path / "traces.jsonl"
    traces.write_text(json.dumps(stamped) + "\n", encoding="utf-8")
    traj_out = tmp_path / "trajectories.jsonl"
    manifest = stager.stage_wins([traces], tmp_path / "staged", trajectory_out=traj_out)
    assert manifest["trajectories"]["emitted"] == 1, manifest["trajectories"]
    rows = rd.load(traj_out)
    assert len(rows) == 1
    assert rows[0]["commit_sha"] == head(harness)
    assert rows[0]["hardware_id"] == "bench-host-1-m1max"
    assert rows[0]["hypothesis"]["text"] == "Sum the row with one subgroup add"
    assert rows[0]["decision"]["verdict"] == "keep"
