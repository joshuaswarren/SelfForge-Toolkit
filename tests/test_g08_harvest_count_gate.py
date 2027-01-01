"""Tests for scripts/g08_harvest_count_gate.py — the G08 receipt honesty + count gate.

Run: python3 -m pytest tests/test_g08_harvest_count_gate.py -q
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import g08_harvest_count_gate as gate  # noqa: E402

SHA = "0123456789abcdef0123456789abcdef01234567"
PROFILE = {"report_sha256": "ab" * 32, "counters": {"gemv_gpu_ms": 4.2, "share_pct": 61}}
GLSL_BASE = "#version 460\nlayout(local_size_x=64) in;\nvoid main() { x[i]=x[i]+1.0; }\n"
GLSL_CAND = "#version 460\nlayout(local_size_x=64) in;\nvoid main() { x[i]=subgroupAdd(x[i]); }\n"


def trace_row(trace_id: str = "aaa111bbb222", **changes):
    """A Vulkan gemv win as the harvester writes it, the four loop fields included."""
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
def repo(tmp_path: Path) -> Path:
    """A scratch checkout whose stager and validator are this repository's."""
    root = tmp_path / "repo"
    (root / "data").mkdir(parents=True)
    (root / "scripts").symlink_to(ROOT / "scripts")
    (root / "selfforge").symlink_to(ROOT / "selfforge")
    return root


def record(repo: Path, rows: list[dict], *, target: int = 2) -> tuple[Path, dict]:
    """Write a trace file, run the stager for real, and record its numbers as a receipt."""
    (repo / "data" / "traces.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    command = ("python3 scripts/rsi3_stage_verified_wins.py --traces data/traces.jsonl "
               "--out staged --trajectory-out staged/trajectories.jsonl "
               f"--trajectory-target {target}")
    # Materialize the artifact the receipt describes, just as the harvest finalizer
    # does. The gate separately recomputes it in scratch and binds the bytes.
    subprocess.run(
        [sys.executable, "scripts/rsi3_stage_verified_wins.py", "--traces", "data/traces.jsonl",
         "--out", "staged", "--trajectory-out", "staged/trajectories.jsonl",
         "--trajectory-target", str(target)],
        cwd=repo, check=False, capture_output=True, text=True)
    artifact = repo / gate.TRAJECTORY_ARTIFACT
    artifact.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(repo / "staged" / "trajectories.jsonl", artifact)
    receipt = {"schema": "selfforge-g08-harvest-receipt/1", "goal": "G08",
               "reproduce": command}
    measured = gate.measure(receipt, repo)
    receipt.update({
        "input_traces": {"path": "data/traces.jsonl", "sha256": measured["input_sha256"],
                         "rows": measured["input_rows"],
                         **{f"rows_carrying_{k}": v for k, v in measured["rows_carrying"].items()}},
        "wins": {"staged": measured["staged"], "skipped_ties": measured["skipped_ties"],
                 "runs_executed": measured["runs_executed"],
                 "patches_written": measured["files"]},
        "matched_abba": measured["matched_abba"],
        "bit_parity": measured["bit_parity"],
        "trajectories": measured["trajectories"],
        "manifest_sha256": measured["manifest_sha256"],
    })
    path = repo / "receipt.json"
    path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return path, receipt


def test_a_faithful_receipt_passes_and_counts_the_closed_turns(repo, tmp_path, capsys):
    path, _ = record(repo, [trace_row(), trace_row(trace_id="bbb222ccc333")], target=2)
    report = gate.check(path, repo_root=repo)
    assert report["problems"] == []
    assert (report["verified"], report["target"], report["target_met"], report["shortfall"]) == (2, 2, True, 0)
    assert gate.main(["--receipt", str(path), "--repo-root", str(repo)]) == 0
    out = capsys.readouterr().out
    assert "2 verified trajectories" in out and "target 2 met" in out


def test_turns_without_the_loop_fields_are_counted_not_emitted(repo, capsys):
    missing = trace_row(trace_id="ddd444eee555")
    for key in ("hypothesis", "commit_sha", "coreglass_profile", "hardware_id", "host"):
        del missing[key]
    path, receipt = record(repo, [trace_row(), missing], target=2)
    report = gate.check(path, repo_root=repo)
    assert report["problems"] == []
    assert report["verified"] == 1
    assert receipt["trajectories"]["skipped_reasons"] == {
        "missing_hypothesis+commit_sha+coreglass_profile+hardware_id": 1}
    assert receipt["input_traces"]["rows_carrying_hypothesis"] == 1


def test_the_goal_gate_fails_while_the_target_is_short(repo, capsys):
    path, _ = record(repo, [trace_row()], target=500)
    assert gate.main(["--receipt", str(path), "--repo-root", str(repo)]) == 0  # honesty only
    assert gate.main(["--receipt", str(path), "--repo-root", str(repo),
                      "--require-target"]) == 1
    assert "499 short of target 500" in capsys.readouterr().out
    assert gate.main(["--receipt", str(path), "--repo-root", str(repo),
                      "--require-target", "--target", "1"]) == 0


def test_an_edited_count_is_caught(repo, tmp_path, capsys):
    path, receipt = record(repo, [trace_row(), trace_row(trace_id="bbb222ccc333")], target=2)
    receipt["trajectories"]["verified"] = 500
    path.write_text(json.dumps(receipt), encoding="utf-8")
    assert gate.main(["--receipt", str(path), "--repo-root", str(repo)]) == 1
    err = capsys.readouterr().err
    assert "problem: trajectories.verified: recorded 500, recomputed 2" in err


def test_an_edited_median_or_manifest_hash_is_caught(repo):
    path, receipt = record(repo, [trace_row(), trace_row(trace_id="bbb222ccc333")], target=2)
    for mutate, needle in (
        (lambda r: r["matched_abba"].__setitem__("speedup_median", 9.9), "matched_abba.speedup_median"),
        (lambda r: r.__setitem__("manifest_sha256", "0" * 64), "manifest_sha256"),
        (lambda r: r["wins"].__setitem__("staged", 54), "wins.staged"),
        (lambda r: r["bit_parity"].__setitem__("of", 54), "bit_parity"),
        (lambda r: r["matched_abba"]["by_family"].__setitem__("gemv", {"n": 1, "median": 1.0}),
         "matched_abba.by_family"),
    ):
        edited = json.loads(json.dumps(receipt))
        mutate(edited)
        path.write_text(json.dumps(edited), encoding="utf-8")
        problems = gate.check(path, repo_root=repo)["problems"]
        assert any(p.startswith(needle) for p in problems), (needle, problems)


def test_a_moved_input_makes_the_receipt_stale(repo):
    path, _ = record(repo, [trace_row(), trace_row(trace_id="bbb222ccc333")], target=2)
    with (repo / "data" / "traces.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(trace_row(trace_id="eee666fff777")) + "\n")
    problems = gate.check(path, repo_root=repo)["problems"]
    assert any(p.startswith("input_traces.sha256") for p in problems)
    assert any(p.startswith("input_traces.rows") for p in problems)


def test_an_edited_or_missing_trajectory_artifact_is_caught(repo):
    path, _ = record(repo, [trace_row(), trace_row(trace_id="bbb222ccc333")], target=2)
    artifact = repo / gate.TRAJECTORY_ARTIFACT

    original = artifact.read_bytes()
    artifact.write_bytes(original + b"\n")
    problems = gate.check(path, repo_root=repo)["problems"]
    assert any(p.startswith("trajectories.artifact: committed sha256") for p in problems)

    artifact.unlink()
    problems = gate.check(path, repo_root=repo)["problems"]
    assert any(p.startswith("trajectories.artifact") and "missing" in p for p in problems)


@pytest.mark.parametrize("command", [
    "bash -c 'rm -rf /'",
    "python3 scripts/other_tool.py --traces data/traces.jsonl --out staged",
    "python3 scripts/rsi3_stage_verified_wins.py --traces /etc/passwd --out staged",
    "python3 scripts/rsi3_stage_verified_wins.py --traces ../outside.jsonl --out staged",
    "python3 scripts/rsi3_stage_verified_wins.py --traces data/traces.jsonl --out staged --bogus 1",
    "python3 scripts/rsi3_stage_verified_wins.py --out staged",
    "python3 scripts/rsi3_stage_verified_wins.py --traces data/traces.jsonl",
])
def test_reproduce_must_run_the_stager_inside_the_checkout(command):
    with pytest.raises(gate.Refused):
        gate.parse_reproduce(command)


def test_a_refused_reproduce_exits_2(repo, tmp_path, capsys):
    path = repo / "receipt.json"
    path.write_text(json.dumps({"schema": gate.RECEIPT_SCHEMA,
                                "reproduce": "curl https://example.com"}), encoding="utf-8")
    assert gate.main(["--receipt", str(path), "--repo-root", str(repo)]) == 2
    assert "g08 count gate:" in capsys.readouterr().err


def test_the_committed_receipt_reproduces_and_records_the_shortfall():
    """The receipt in data/receipts must match the checkout and record the honest count.

    The verified count moves as the live loop records in-band turns (0 before the
    stamper shipped, then the first closed turns); what must not move is the
    honesty invariant: the receipt matches the recomputation, and the shortfall
    is exactly what the recomputed count leaves to the receipt's own target."""
    receipt_path = ROOT / "data" / "receipts" / "g08_rsi3_harvest_receipt.json"
    report = gate.check(receipt_path, repo_root=ROOT)
    assert report["problems"] == []
    verified, target = report["verified"], report["target"]
    assert isinstance(verified, int) and verified >= 0
    assert target == json.loads(receipt_path.read_text(encoding="utf-8"))["trajectories"]["target"]
    assert target >= 500  # the G08 goal's target only ever moves up
    assert report["target_met"] == (verified >= target)
    assert report["shortfall"] == max(0, target - verified)
    assert gate.main([]) == 0  # the CI honesty gate passes on the committed receipt
    assert gate.main(["--require-target"]) == (0 if report["target_met"] else 1)


def test_a_matched_abba_only_reproduce_recomputes_and_binds_the_filter(repo):
    """The boolean extension flag is a reproduce flag, and its state is receipt-bound."""
    (repo / "data" / "traces.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in (
            trace_row(trace_id="par-1", parity_pass=False, max_abs_err=0.5),
            trace_row(trace_id="win-1"),
            trace_row(trace_id="win-2"),
        )), encoding="utf-8")
    command = ("python3 scripts/rsi3_stage_verified_wins.py --traces data/traces.jsonl "
               "--out staged --trajectory-out staged/trajectories.jsonl "
               "--trajectory-target 2 --trajectory-require-matched-abba")
    subprocess.run(
        [sys.executable, "scripts/rsi3_stage_verified_wins.py", "--traces", "data/traces.jsonl",
         "--out", "staged", "--trajectory-out", "staged/trajectories.jsonl",
         "--trajectory-target", "2", "--trajectory-require-matched-abba"],
        cwd=repo, check=False, capture_output=True, text=True)
    artifact = repo / gate.TRAJECTORY_ARTIFACT
    artifact.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(repo / "staged" / "trajectories.jsonl", artifact)
    receipt = {"schema": "selfforge-g08-harvest-receipt/1", "goal": "G08",
               "reproduce": command}
    measured = gate.measure(receipt, repo)
    assert measured["trajectories"]["require_matched_abba"] is True
    assert measured["trajectories"]["deferred_no_matched_abba"] == 1
    receipt.update({
        "input_traces": {"path": "data/traces.jsonl", "sha256": measured["input_sha256"],
                         "rows": measured["input_rows"],
                         **{f"rows_carrying_{k}": v for k, v in measured["rows_carrying"].items()}},
        "wins": {"staged": measured["staged"], "skipped_ties": measured["skipped_ties"],
                 "runs_executed": measured["runs_executed"],
                 "patches_written": measured["files"]},
        "matched_abba": measured["matched_abba"],
        "bit_parity": measured["bit_parity"],
        "trajectories": measured["trajectories"],
        "manifest_sha256": measured["manifest_sha256"],
    })
    path = repo / "receipt.json"
    path.write_text(json.dumps(receipt), encoding="utf-8")
    report = gate.check(path, repo_root=repo)
    assert report["problems"] == []
    assert (report["verified"], report["target"]) == (2, 2)

    receipt["trajectories"]["require_matched_abba"] = False
    path.write_text(json.dumps(receipt), encoding="utf-8")
    problems = gate.check(path, repo_root=repo)["problems"]
    assert any(p.startswith("trajectories.require_matched_abba") for p in problems)


def test_ci_runs_the_count_gate():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "scripts/g08_harvest_count_gate.py" in ci
