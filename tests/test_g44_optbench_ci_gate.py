"""CI gate tests: fail if 12B q/o r=6/8 OptBench score drops below 133/157 (G44)."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from scripts import g44_optbench_ci_gate as gate

ROOT = Path(gate.__file__).resolve().parents[1]
CONFIG_SOURCE = ROOT / gate.CONFIG
WORKFLOW_PATH = ROOT / ".github" / "workflows" / "g44-12b-qo-optbench-gate.yml"


def git(repo, *args):
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        capture_output=True, text=True, check=True,
    )


def write(repo, path, value):
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(value if isinstance(value, str) else json.dumps(value) + "\n", encoding="utf-8")


def commit(repo):
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "change")


def config_text(min_combined_157=None):
    config = json.loads(CONFIG_SOURCE.read_text(encoding="utf-8"))
    if min_combined_157 is not None:
        config["policy"]["min_combined_157"] = min_combined_157
    return json.dumps(config) + "\n"


def land_baseline(repo, *, combined=133, fixture=False):
    gate._bundle(
        repo / "data" / "receipts" / "gen83-12b-dense-evidence" / "gen82-12b-dense",
        combined=combined,
        fixture=fixture,
    )


def land_candidate(repo, variant, *, combined=133, family="12B-Dense",
                   lora_rank=None, lora_targets=("q_proj", "o_proj"), fixture=False):
    rank = 6 if variant == "12b-qo-r6" else 8
    gate._bundle(
        repo / "data" / "receipts" / "g44" / variant,
        combined=combined,
        family=family,
        lora_rank=rank if lora_rank is None else lora_rank,
        lora_targets=list(lora_targets),
        fixture=fixture,
    )


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    write(repo, gate.CONFIG, config_text())
    land_baseline(repo, combined=133)
    commit(repo)
    git(repo, "tag", "base")
    return repo


def rows(capsys):
    return [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]


def test_real_repo_baseline_passes_gate(capsys):
    assert gate.main(["check", "--repo", str(ROOT)]) == 0
    parsed = {row["name"]: row for row in rows(capsys)}
    assert parsed["baseline"]["decision"] == "pass"
    assert parsed["baseline"]["combined_157"] == 133
    assert parsed["baseline"]["evidence_kind"] == "measured"


def test_candidates_at_and_above_133_pass(repo, capsys):
    land_candidate(repo, "12b-qo-r6", combined=133)
    land_candidate(repo, "12b-qo-r8", combined=135)
    commit(repo)
    assert gate.main(["check", "--base", "base", "--repo", str(repo)]) == 0
    parsed = {row["name"]: row for row in rows(capsys)}
    assert parsed["12b-qo-r6"]["decision"] == "pass" and parsed["12b-qo-r6"]["combined_157"] == 133
    assert parsed["12b-qo-r8"]["decision"] == "pass" and parsed["12b-qo-r8"]["combined_157"] == 135


@pytest.mark.parametrize("variant", ["12b-qo-r6", "12b-qo-r8"])
def test_score_below_133_fails(repo, capsys, variant):
    land_candidate(repo, variant, combined=132)
    commit(repo)
    assert gate.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert parsed[variant]["decision"] == "fail"
    assert "132/157 < 133/157" in "; ".join(parsed[variant]["reasons"])


def test_regressed_candidate_fails_even_on_unrelated_pr(repo, capsys):
    land_candidate(repo, "12b-qo-r6", combined=132)
    commit(repo)
    git(repo, "tag", "regressed")
    write(repo, "README.md", "unrelated edit\n")
    commit(repo)
    assert gate.main(["check", "--base", "regressed", "--repo", str(repo)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert parsed["12b-qo-r6"]["decision"] == "fail"


def test_tampered_summary_cannot_fake_133(repo, capsys):
    land_candidate(repo, "12b-qo-r6", combined=132)
    summary_path = repo / "data" / "receipts" / "g44" / "12b-qo-r6" / "eval" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["combined_157"]["passed"] = 133
    summary_path.write_text(json.dumps(summary) + "\n", encoding="utf-8")
    commit(repo)
    assert gate.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert parsed["12b-qo-r6"]["decision"] == "fail"
    assert "combined_157" in "; ".join(parsed["12b-qo-r6"]["reasons"])


def test_wrong_family_fails(repo, capsys):
    land_candidate(repo, "12b-qo-r6", combined=140, family="30B-Dense")
    commit(repo)
    assert gate.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert "12B-Dense" in "; ".join(parsed["12b-qo-r6"]["reasons"])


def test_wrong_lora_rank_or_targets_fail(repo, capsys):
    land_candidate(repo, "12b-qo-r6", combined=140, lora_rank=8)
    land_candidate(repo, "12b-qo-r8", combined=140, lora_targets=("q_proj", "k_proj", "v_proj", "o_proj"))
    commit(repo)
    assert gate.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert "lora_rank" in "; ".join(parsed["12b-qo-r6"]["reasons"])
    assert "lora_targets" in "; ".join(parsed["12b-qo-r8"]["reasons"])


def test_pr_cannot_lower_threshold_below_base_or_133(repo, capsys):
    write(repo, gate.CONFIG, config_text(min_combined_157=135))
    land_candidate(repo, "12b-qo-r8", combined=135)
    commit(repo)
    git(repo, "tag", "raised")
    write(repo, gate.CONFIG, config_text(min_combined_157=133))
    land_candidate(repo, "12b-qo-r8", combined=134)
    commit(repo)
    assert gate.main(["check", "--base", "raised", "--repo", str(repo)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert "134/157 < 135/157" in "; ".join(parsed["12b-qo-r8"]["reasons"])


def test_raising_threshold_binds_on_the_raising_pr(repo, capsys):
    land_candidate(repo, "12b-qo-r8", combined=134)
    write(repo, gate.CONFIG, config_text(min_combined_157=135))
    commit(repo)
    assert gate.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert "134/157 < 135/157" in "; ".join(parsed["12b-qo-r8"]["reasons"])


def test_touching_g44_surface_without_valid_receipt_fails(repo, capsys):
    write(repo, "data/receipts/g44/12b-qo-r6/notes.txt", "partial\n")
    commit(repo)
    assert gate.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert parsed["12b-qo-r6"]["decision"] == "fail"


def test_candidate_cannot_borrow_baseline_summary_or_artifact_digest(repo, capsys):
    land_candidate(repo, "12b-qo-r6", combined=133)
    receipt_path = repo / "data" / "receipts" / "g44" / "12b-qo-r6" / "receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["eval_summary"] = "../../gen83-12b-dense-evidence/gen82-12b-dense/eval/summary.json"
    receipt_path.write_text(json.dumps(receipt) + "\n", encoding="utf-8")

    land_candidate(repo, "12b-qo-r8", combined=133)
    r8_path = repo / "data" / "receipts" / "g44" / "12b-qo-r8" / "receipt.json"
    r8 = json.loads(r8_path.read_text(encoding="utf-8"))
    base_receipt = json.loads(
        (repo / "data/receipts/gen83-12b-dense-evidence/gen82-12b-dense/receipt.json").read_text(encoding="utf-8")
    )
    r8["artifact_sha256"] = base_receipt["artifact_sha256"]
    r8_path.write_text(json.dumps(r8) + "\n", encoding="utf-8")
    commit(repo)

    assert gate.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert "inside the receipt directory" in "; ".join(parsed["12b-qo-r6"]["reasons"])
    assert "artifact_sha256 must differ" in "; ".join(parsed["12b-qo-r8"]["reasons"])


def test_retargeting_candidate_path_to_missing_file_fails(repo, capsys):
    land_candidate(repo, "12b-qo-r6", combined=132)
    commit(repo)
    git(repo, "tag", "has-r6")
    cfg = json.loads((repo / gate.CONFIG).read_text(encoding="utf-8"))
    cfg["candidates"]["12b-qo-r6"]["receipt"] = "data/receipts/g44/other/receipt.json"
    write(repo, gate.CONFIG, cfg)
    commit(repo)
    assert gate.main(["check", "--base", "has-r6", "--repo", str(repo)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert "retargeted" in "; ".join(parsed["12b-qo-r6"]["reasons"])


def test_baseline_below_133_fails(repo, capsys):
    land_baseline(repo, combined=132)
    commit(repo)
    assert gate.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert parsed["baseline"]["decision"] == "fail"
    assert "132/157 < 133/157" in "; ".join(parsed["baseline"]["reasons"])


def test_broken_or_missing_config_exits_2(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    bad = tmp_path / "bad"
    bad.mkdir()
    git(bad, "init", "-q")
    write(bad, gate.CONFIG, '{"schema": "g44-12b-qo-optbench-ci/1", "schema": "g44-12b-qo-optbench-ci/1"}')
    commit(bad)
    assert gate.main(["check", "--repo", str(bad)]) == 2

    below = tmp_path / "below"
    below.mkdir()
    git(below, "init", "-q")
    write(below, gate.CONFIG, config_text(min_combined_157=132))
    commit(below)
    assert gate.main(["check", "--repo", str(below)]) == 2

    missing = tmp_path / "missing"
    missing.mkdir()
    git(missing, "init", "-q")
    write(missing, "README.md", "empty\n")
    commit(missing)
    assert gate.main(["check", "--repo", str(missing)]) == 2
    capsys.readouterr()


def test_negative_control_catches_every_planted_violation(capsys):
    assert gate.main(["negative-control"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert any("synthetic fixtures only" in line and "not measured 12B scores" in line for line in lines)
    ok_lines = [line for line in lines if line.startswith("ok ")]
    assert len(ok_lines) >= 22
    assert all("fixture:" in line and "synthetic fixture, not a measured 12B score" in line for line in ok_lines)
    required_cases = {
        "fixture:valid-133": "decision=pass",
        "fixture:score-132": "decision=fail",
        "fixture:missing-receipt": "decision=fail",
        "fixture:skipped-row": "decision=fail",
        "fixture:skipped-summary": "decision=fail",
        "fixture:errored-row": "decision=fail",
        "fixture:errored-summary": "decision=fail",
        "fixture:rejected-as-measured": "decision=fail",
        "fixture:ancestor-symlink-escape": "decision=fail",
        "fixture:copied-eval-rows": "decision=fail",
        "fixture:malformed-fixture-flag": "decision=fail",
        "fixture:cancelled-status": "decision=fail",
    }
    for case_name, want_decision in required_cases.items():
        assert any(f"ok {case_name}: {want_decision}" in line for line in ok_lines), (
            f"missing expected negative-control line for {case_name}"
        )
    assert not [line for line in lines if line.startswith("FAIL ")]


def test_skipped_or_errored_task_rows_fail_even_above_133(repo, capsys):
    land_candidate(repo, "12b-qo-r6", combined=140)
    r6_v4 = repo / "data/receipts/g44/12b-qo-r6/eval/optbench_v4.jsonl"
    v4_rows = [json.loads(line) for line in r6_v4.read_text(encoding="utf-8").splitlines() if line.strip()]
    v4_rows[-1]["skipped"] = True
    r6_v4.write_text("".join(json.dumps(r) + "\n" for r in v4_rows), encoding="utf-8")

    land_candidate(repo, "12b-qo-r8", combined=140)
    r8_v5h = repo / "data/receipts/g44/12b-qo-r8/eval/optbench_v5h.jsonl"
    v5h_rows = [json.loads(line) for line in r8_v5h.read_text(encoding="utf-8").splitlines() if line.strip()]
    v5h_rows[-1]["error"] = "verifier worker timed out"
    r8_v5h.write_text("".join(json.dumps(r) + "\n" for r in v5h_rows), encoding="utf-8")
    commit(repo)

    assert gate.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert parsed["12b-qo-r6"]["decision"] == "fail"
    assert "skipped" in "; ".join(parsed["12b-qo-r6"]["reasons"])
    assert parsed["12b-qo-r8"]["decision"] == "fail"
    assert "errored" in "; ".join(parsed["12b-qo-r8"]["reasons"])


def test_skipped_or_errored_status_verdict_and_summary_counts_fail(repo, capsys):
    land_candidate(repo, "12b-qo-r6", combined=135)
    r6_canary = repo / "data/receipts/g44/12b-qo-r6/eval/coding_canary_50.jsonl"
    c_rows = [json.loads(line) for line in r6_canary.read_text(encoding="utf-8").splitlines() if line.strip()]
    c_rows[0]["status"] = "skipped"
    r6_canary.write_text("".join(json.dumps(r) + "\n" for r in c_rows), encoding="utf-8")

    land_candidate(repo, "12b-qo-r8", combined=135)
    r8_sum_path = repo / "data/receipts/g44/12b-qo-r8/eval/summary.json"
    r8_sum = json.loads(r8_sum_path.read_text(encoding="utf-8"))
    r8_sum["combined_157"]["errored"] = 1
    r8_sum_path.write_text(json.dumps(r8_sum) + "\n", encoding="utf-8")
    commit(repo)

    assert gate.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert parsed["12b-qo-r6"]["decision"] == "fail"
    assert "skipped" in "; ".join(parsed["12b-qo-r6"]["reasons"])
    assert parsed["12b-qo-r8"]["decision"] == "fail"
    assert "errored" in "; ".join(parsed["12b-qo-r8"]["reasons"])


def test_zero_skipped_and_zero_errored_fields_pass(repo, capsys):
    land_candidate(repo, "12b-qo-r6", combined=133)
    sum_path = repo / "data/receipts/g44/12b-qo-r6/eval/summary.json"
    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    summary["combined_157"].update(skipped=0, errored=0, errors=0)
    sum_path.write_text(json.dumps(summary) + "\n", encoding="utf-8")
    v4_path = repo / "data/receipts/g44/12b-qo-r6/eval/optbench_v4.jsonl"
    v4_rows = [json.loads(line) for line in v4_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    v4_rows[0].update(skipped=False, error=None)
    v4_path.write_text("".join(json.dumps(r) + "\n" for r in v4_rows), encoding="utf-8")
    commit(repo)

    assert gate.main(["check", "--base", "base", "--repo", str(repo)]) == 0
    parsed = {row["name"]: row for row in rows(capsys)}
    assert parsed["12b-qo-r6"]["decision"] == "pass"
    assert parsed["12b-qo-r6"]["evidence_kind"] == "measured"


def test_fixture_labelled_receipt_is_rejected_by_check_mode(repo, capsys):
    land_candidate(repo, "12b-qo-r6", combined=140, fixture=True)
    commit(repo)

    assert gate.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert parsed["12b-qo-r6"]["decision"] == "fail"
    assert parsed["12b-qo-r6"]["evidence_kind"] == "fixture"
    assert "fixture receipt cannot be reported as a measured 12B score" in "; ".join(parsed["12b-qo-r6"]["reasons"])


def test_candidates_cannot_share_artifact_sha256(repo, capsys):
    land_candidate(repo, "12b-qo-r6", combined=134)
    land_candidate(repo, "12b-qo-r8", combined=134)
    r6 = json.loads((repo / "data/receipts/g44/12b-qo-r6/receipt.json").read_text(encoding="utf-8"))
    r8_path = repo / "data/receipts/g44/12b-qo-r8/receipt.json"
    r8 = json.loads(r8_path.read_text(encoding="utf-8"))
    r8["artifact_sha256"] = r6["artifact_sha256"]
    r8_path.write_text(json.dumps(r8) + "\n", encoding="utf-8")
    commit(repo)

    assert gate.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert parsed["12b-qo-r6"]["decision"] == "pass"
    assert parsed["12b-qo-r8"]["decision"] == "fail"
    assert "artifact_sha256 must differ" in "; ".join(parsed["12b-qo-r8"]["reasons"])


def test_symlinked_eval_summary_or_suite_escaping_receipt_dir_fails(repo, capsys):
    land_candidate(repo, "12b-qo-r6", combined=133)
    r6_eval = repo / "data/receipts/g44/12b-qo-r6/eval"
    summary_link = r6_eval / "summary.json"
    summary_link.unlink()
    summary_link.symlink_to(repo / "data/receipts/gen83-12b-dense-evidence/gen82-12b-dense/eval/summary.json")

    land_candidate(repo, "12b-qo-r8", combined=133)
    r8_suite = repo / "data/receipts/g44/12b-qo-r8/eval/optbench_v4.jsonl"
    r8_suite.unlink()
    r8_suite.symlink_to(repo / "data/receipts/gen83-12b-dense-evidence/gen82-12b-dense/eval/optbench_v4.jsonl")
    commit(repo)

    assert gate.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert parsed["12b-qo-r6"]["decision"] == "fail"
    assert "symlink" in "; ".join(parsed["12b-qo-r6"]["reasons"])
    assert parsed["12b-qo-r8"]["decision"] == "fail"
    assert "symlink" in "; ".join(parsed["12b-qo-r8"]["reasons"])


def test_wrong_or_missing_receipt_schema_fails(repo, capsys):
    land_candidate(repo, "12b-qo-r6", combined=135)
    r6_path = repo / "data/receipts/g44/12b-qo-r6/receipt.json"
    r6 = json.loads(r6_path.read_text(encoding="utf-8"))
    r6["schema"] = "wrong-schema/1"
    r6_path.write_text(json.dumps(r6) + "\n", encoding="utf-8")
    commit(repo)

    assert gate.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert parsed["12b-qo-r6"]["decision"] == "fail"
    assert "gen83-eval-receipt/1" in "; ".join(parsed["12b-qo-r6"]["reasons"])


def test_config_cannot_alias_candidate_or_baseline_receipt_paths(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    bad = tmp_path / "alias"
    bad.mkdir()
    git(bad, "init", "-q")
    cfg = json.loads(CONFIG_SOURCE.read_text(encoding="utf-8"))
    cfg["candidates"]["12b-qo-r8"]["receipt"] = cfg["candidates"]["12b-qo-r6"]["receipt"]
    write(bad, gate.CONFIG, cfg)
    commit(bad)
    assert gate.main(["check", "--repo", str(bad)]) == 2
    capsys.readouterr()


def test_baseline_retarget_cannot_launder_pinned_baseline_artifact_digest(repo, capsys):
    orig_base = json.loads(
        (repo / "data/receipts/gen83-12b-dense-evidence/gen82-12b-dense/receipt.json").read_text(encoding="utf-8")
    )
    gate._bundle(repo / "data/receipts/alt-baseline", combined=133, fixture=False)
    cfg = json.loads((repo / gate.CONFIG).read_text(encoding="utf-8"))
    cfg["baseline"] = "data/receipts/alt-baseline/receipt.json"
    write(repo, gate.CONFIG, cfg)
    land_candidate(repo, "12b-qo-r6", combined=133)
    r6_path = repo / "data/receipts/g44/12b-qo-r6/receipt.json"
    r6 = json.loads(r6_path.read_text(encoding="utf-8"))
    r6["artifact_sha256"] = orig_base["artifact_sha256"]
    r6_path.write_text(json.dumps(r6) + "\n", encoding="utf-8")
    commit(repo)

    assert gate.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert parsed["12b-qo-r6"]["decision"] == "fail"
    assert "artifact_sha256 must differ" in "; ".join(parsed["12b-qo-r6"]["reasons"])


def test_in_place_baseline_digest_edit_cannot_launder_pinned_digest(repo, capsys):
    base_path = repo / "data/receipts/gen83-12b-dense-evidence/gen82-12b-dense/receipt.json"
    orig_base = json.loads(base_path.read_text(encoding="utf-8"))
    orig_sha = orig_base["artifact_sha256"]
    orig_base["artifact_sha256"] = "b" * 64
    base_path.write_text(json.dumps(orig_base) + "\n", encoding="utf-8")

    land_candidate(repo, "12b-qo-r6", combined=133)
    r6_path = repo / "data/receipts/g44/12b-qo-r6/receipt.json"
    r6 = json.loads(r6_path.read_text(encoding="utf-8"))
    r6["artifact_sha256"] = orig_sha
    r6_path.write_text(json.dumps(r6) + "\n", encoding="utf-8")
    commit(repo)

    assert gate.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert parsed["12b-qo-r6"]["decision"] == "fail"
    assert "artifact_sha256 must differ" in "; ".join(parsed["12b-qo-r6"]["reasons"])


def test_copied_baseline_eval_bundle_fails_even_with_distinct_digest(repo, capsys):
    land_candidate(repo, "12b-qo-r6", combined=133)
    base_eval = repo / "data/receipts/gen83-12b-dense-evidence/gen82-12b-dense/eval"
    r6_eval = repo / "data/receipts/g44/12b-qo-r6/eval"
    shutil.rmtree(r6_eval)
    shutil.copytree(base_eval, r6_eval)
    commit(repo)

    assert gate.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert parsed["12b-qo-r6"]["decision"] == "fail"
    assert "copied bundle" in "; ".join(parsed["12b-qo-r6"]["reasons"])


def test_ancestor_symlink_escaping_checkout_fails(repo, tmp_path, capsys):
    external = tmp_path / "external-g44"
    gate._bundle(external / "12b-qo-r6", combined=133, lora_rank=6, lora_targets=["q_proj", "o_proj"], fixture=False)
    (repo / "data/receipts/g44").symlink_to(external)
    commit(repo)

    assert gate.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert parsed["12b-qo-r6"]["decision"] == "fail"
    assert "symlink" in "; ".join(parsed["12b-qo-r6"]["reasons"])


def test_cannot_lower_floor_across_two_prs_even_when_scores_meet_base(repo, capsys):
    write(repo, gate.CONFIG, config_text(min_combined_157=135))
    land_candidate(repo, "12b-qo-r6", combined=135)
    land_candidate(repo, "12b-qo-r8", combined=135)
    commit(repo)
    git(repo, "tag", "raised-135")

    write(repo, gate.CONFIG, config_text(min_combined_157=133))
    commit(repo)

    assert gate.main(["check", "--base", "raised-135", "--repo", str(repo)]) == 1
    err = capsys.readouterr().err
    assert "cannot lower policy.min_combined_157 from 135 to 133" in err


def test_surface_checks_fail_closed_on_unmapped_file_exact_file_and_empty_base(repo, capsys):
    land_candidate(repo, "12b-qo-r6", combined=133)
    commit(repo)
    git(repo, "tag", "has-r6")

    write(repo, "data/receipts/g44/unmapped/notes.txt", "partial\n")
    commit(repo)
    assert gate.main(["check", "--base", "has-r6", "--repo", str(repo)]) == 1
    assert "unmapped" in capsys.readouterr().err
    # Even with empty base (manual dispatch), the on-disk unmapped surface fails.
    assert gate.main(["check", "--base", "", "--repo", str(repo)]) == 1
    assert "unmapped" in capsys.readouterr().err
    # Unresolved non-empty base exits 2 instead of failing open.
    assert gate.main(["check", "--base", "nonexistent-ref", "--repo", str(repo)]) == 2
    assert "cannot resolve --base ref" in capsys.readouterr().err


def test_exact_surface_path_as_regular_file_fails(repo, capsys):
    write(repo, "data/receipts/g44", "not a directory\n")
    commit(repo)
    assert gate.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    assert "must be a directory" in capsys.readouterr().err


def test_malformed_fixture_flag_and_unrecognized_status_or_verdict_fail(repo, capsys):
    land_candidate(repo, "12b-qo-r6", combined=133)
    r6_path = repo / "data/receipts/g44/12b-qo-r6/receipt.json"
    r6 = json.loads(r6_path.read_text(encoding="utf-8"))
    r6["fixture"] = 1
    r6_path.write_text(json.dumps(r6) + "\n", encoding="utf-8")

    land_candidate(repo, "12b-qo-r8", combined=133)
    r8_sum = repo / "data/receipts/g44/12b-qo-r8/eval/summary.json"
    sd = json.loads(r8_sum.read_text(encoding="utf-8"))
    sd["status"] = {"state": "timeout"}
    r8_sum.write_text(json.dumps(sd) + "\n", encoding="utf-8")
    commit(repo)

    assert gate.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert parsed["12b-qo-r6"]["decision"] == "fail"
    assert "must be a boolean" in "; ".join(parsed["12b-qo-r6"]["reasons"])
    assert parsed["12b-qo-r8"]["decision"] == "fail"
    assert "invalid status" in "; ".join(parsed["12b-qo-r8"]["reasons"])


def test_cancelled_status_and_non_string_verdict_fail(repo, capsys):
    land_candidate(repo, "12b-qo-r6", combined=133)
    r6_sum = repo / "data/receipts/g44/12b-qo-r6/eval/summary.json"
    sd = json.loads(r6_sum.read_text(encoding="utf-8"))
    sd["status"] = "cancelled"
    r6_sum.write_text(json.dumps(sd) + "\n", encoding="utf-8")

    land_candidate(repo, "12b-qo-r8", combined=133)
    r8_v4 = repo / "data/receipts/g44/12b-qo-r8/eval/general_5.jsonl"
    g_rows = [json.loads(line) for line in r8_v4.read_text(encoding="utf-8").splitlines() if line.strip()]
    g_rows[0]["verdict"] = {"unexpected": True}
    r8_v4.write_text("".join(json.dumps(r) + "\n" for r in g_rows), encoding="utf-8")
    commit(repo)

    assert gate.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert parsed["12b-qo-r6"]["decision"] == "fail"
    assert "invalid status" in "; ".join(parsed["12b-qo-r6"]["reasons"])
    assert parsed["12b-qo-r8"]["decision"] == "fail"
    assert "invalid verdict" in "; ".join(parsed["12b-qo-r8"]["reasons"])


def test_pre_g44_base_protects_baseline_digest_and_rows(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    r = tmp_path / "pre_g44"
    r.mkdir()
    git(r, "init", "-q")
    land_baseline(r, combined=133)
    commit(r)
    git(r, "tag", "pre-g44")

    # Introduce G44 config while editing baseline digest in place and copying old rows to r6.
    write(r, gate.CONFIG, config_text())
    base_dir = r / "data/receipts/gen83-12b-dense-evidence/gen82-12b-dense"
    orig_sha = json.loads((base_dir / "receipt.json").read_text(encoding="utf-8"))["artifact_sha256"]
    orig_eval = tmp_path / "orig_eval"
    shutil.copytree(base_dir / "eval", orig_eval)

    # Replace baseline with a new bundle, then assign orig_sha to r6 and orig_eval to r8.
    shutil.rmtree(base_dir)
    gate._bundle(base_dir, combined=134, fixture=False)
    land_candidate(r, "12b-qo-r6", combined=133)
    r6_path = r / "data/receipts/g44/12b-qo-r6/receipt.json"
    r6 = json.loads(r6_path.read_text(encoding="utf-8"))
    r6["artifact_sha256"] = orig_sha
    r6_path.write_text(json.dumps(r6) + "\n", encoding="utf-8")

    land_candidate(r, "12b-qo-r8", combined=133)
    r8_eval = r / "data/receipts/g44/12b-qo-r8/eval"
    shutil.rmtree(r8_eval)
    shutil.copytree(orig_eval, r8_eval)
    commit(r)

    assert gate.main(["check", "--base", "pre-g44", "--repo", str(r)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert parsed["12b-qo-r6"]["decision"] == "fail"
    assert "artifact_sha256 must differ" in "; ".join(parsed["12b-qo-r6"]["reasons"])
    assert parsed["12b-qo-r8"]["decision"] == "fail"
    assert "copied bundle" in "; ".join(parsed["12b-qo-r8"]["reasons"])


def test_crlf_base_rows_and_prior_candidate_rows_cannot_be_copied(repo, capsys):
    # Convert baseline JSONLs to CRLF and commit a prior r6 bundle at base.
    base_eval = repo / "data/receipts/gen83-12b-dense-evidence/gen82-12b-dense/eval"
    for p in base_eval.glob("*.jsonl"):
        p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))
    land_candidate(repo, "12b-qo-r6", combined=133)
    commit(repo)
    git(repo, "tag", "base-with-crlf-and-r6")

    orig_base_crlf = repo.parent / "orig_base_crlf"
    orig_r6_eval = repo.parent / "orig_r6_eval"
    shutil.copytree(base_eval, orig_base_crlf)
    shutil.copytree(repo / "data/receipts/g44/12b-qo-r6/eval", orig_r6_eval)

    # Replace baseline and r6; copy old CRLF baseline to r6 and old r6 to r8.
    shutil.rmtree(base_eval.parent)
    gate._bundle(base_eval.parent, combined=134, fixture=False)
    shutil.rmtree(repo / "data/receipts/g44/12b-qo-r6/eval")
    shutil.copytree(orig_base_crlf, repo / "data/receipts/g44/12b-qo-r6/eval")
    land_candidate(repo, "12b-qo-r8", combined=133)
    shutil.rmtree(repo / "data/receipts/g44/12b-qo-r8/eval")
    shutil.copytree(orig_r6_eval, repo / "data/receipts/g44/12b-qo-r8/eval")
    commit(repo)

    assert gate.main(["check", "--base", "base-with-crlf-and-r6", "--repo", str(repo)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert parsed["12b-qo-r6"]["decision"] == "fail"
    assert "copied bundle" in "; ".join(parsed["12b-qo-r6"]["reasons"])
    assert parsed["12b-qo-r8"]["decision"] == "fail"
    assert "copied bundle" in "; ".join(parsed["12b-qo-r8"]["reasons"])


def test_config_symlink_and_surface_root_candidate_retarget_fail(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)

    # Symlinked configs/ ancestor must exit 2 before reading external config.
    ext_cfg = tmp_path / "ext_configs"
    ext_cfg.mkdir()
    (ext_cfg / "g44-12b-qo-optbench-ci.json").write_text(config_text(), encoding="utf-8")
    sym_repo = tmp_path / "sym_cfg_repo"
    sym_repo.mkdir()
    git(sym_repo, "init", "-q")
    (sym_repo / "configs").symlink_to(ext_cfg)
    land_baseline(sym_repo, combined=133)
    commit(sym_repo)
    assert gate.main(["check", "--repo", str(sym_repo)]) == 2
    assert "symlink" in capsys.readouterr().err

    # Retargeting a candidate directly to data/receipts/g44/receipt.json exits 2.
    bad_repo = tmp_path / "surface_root_retarget"
    bad_repo.mkdir()
    git(bad_repo, "init", "-q")
    cfg = json.loads(CONFIG_SOURCE.read_text(encoding="utf-8"))
    cfg["candidates"]["12b-qo-r6"]["receipt"] = "data/receipts/g44/receipt.json"
    write(bad_repo, gate.CONFIG, cfg)
    land_baseline(bad_repo, combined=133)
    commit(bad_repo)
    assert gate.main(["check", "--repo", str(bad_repo)]) == 2
    assert "dedicated subdirectory" in capsys.readouterr().err


def test_null_fixture_status_verdict_and_verifier_worker_timeout_reason_fail(repo, capsys):
    land_candidate(repo, "12b-qo-r6", combined=133)
    r6_path = repo / "data/receipts/g44/12b-qo-r6/receipt.json"
    r6 = json.loads(r6_path.read_text(encoding="utf-8"))
    r6["fixture"] = None
    r6_path.write_text(json.dumps(r6) + "\n", encoding="utf-8")

    land_candidate(repo, "12b-qo-r8", combined=133)
    r8_v5h = repo / "data/receipts/g44/12b-qo-r8/eval/optbench_v5h.jsonl"
    v5h_rows = [json.loads(line) for line in r8_v5h.read_text(encoding="utf-8").splitlines() if line.strip()]
    fail_row = next(row for row in v5h_rows if not row["passed"])
    fail_row["reason"] = "verifier worker timed out after 2s"
    r8_v5h.write_text("".join(json.dumps(r) + "\n" for r in v5h_rows), encoding="utf-8")
    commit(repo)

    assert gate.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert parsed["12b-qo-r6"]["decision"] == "fail"
    assert "must be a boolean" in "; ".join(parsed["12b-qo-r6"]["reasons"])
    assert parsed["12b-qo-r8"]["decision"] == "fail"
    assert "verifier worker" in "; ".join(parsed["12b-qo-r8"]["reasons"])

    # Also confirm explicit null status/verdict fail.
    for field in ("status", "verdict"):
        r6 = json.loads(r6_path.read_text(encoding="utf-8"))
        r6.pop("fixture", None)
        r6.pop("status", None)
        r6.pop("verdict", None)
        r6[field] = None
        r6_path.write_text(json.dumps(r6) + "\n", encoding="utf-8")
        assert gate.main(["check", "--base", "base", "--repo", str(repo)]) == 1
        parsed = {row["name"]: row for row in rows(capsys)}
        assert parsed["12b-qo-r6"]["decision"] == "fail"
        assert f"invalid {field}" in "; ".join(parsed["12b-qo-r6"]["reasons"])


def test_pre_g44_baseline_retarget_still_protects_default_baseline(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    r = tmp_path / "pre_g44_retarget"
    r.mkdir()
    git(r, "init", "-q")
    land_baseline(r, combined=133)
    commit(r)
    git(r, "tag", "pre-g44")

    base_dir = r / "data/receipts/gen83-12b-dense-evidence/gen82-12b-dense"
    orig_sha = json.loads((base_dir / "receipt.json").read_text(encoding="utf-8"))["artifact_sha256"]
    orig_eval = tmp_path / "orig_eval"
    shutil.copytree(base_dir / "eval", orig_eval)

    # Retarget baseline to a brand-new path on a PR introducing G44 config,
    # then try to give r6 the original baseline digest and r8 its CRLF-reformatted rows.
    gate._bundle(r / "data/receipts/new-baseline", combined=134, fixture=False)
    cfg = json.loads(CONFIG_SOURCE.read_text(encoding="utf-8"))
    cfg["baseline"] = "data/receipts/new-baseline/receipt.json"
    write(r, gate.CONFIG, cfg)

    land_candidate(r, "12b-qo-r6", combined=133)
    r6_path = r / "data/receipts/g44/12b-qo-r6/receipt.json"
    r6 = json.loads(r6_path.read_text(encoding="utf-8"))
    r6["artifact_sha256"] = orig_sha
    r6_path.write_text(json.dumps(r6) + "\n", encoding="utf-8")

    land_candidate(r, "12b-qo-r8", combined=133)
    r8_eval = r / "data/receipts/g44/12b-qo-r8/eval"
    shutil.rmtree(r8_eval)
    shutil.copytree(orig_eval, r8_eval)
    for p in r8_eval.glob("*.jsonl"):
        p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))
    commit(r)

    assert gate.main(["check", "--base", "pre-g44", "--repo", str(r)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert parsed["12b-qo-r6"]["decision"] == "fail"
    assert "artifact_sha256 must differ" in "; ".join(parsed["12b-qo-r6"]["reasons"])
    assert parsed["12b-qo-r8"]["decision"] == "fail"
    assert "copied bundle" in "; ".join(parsed["12b-qo-r8"]["reasons"])


def test_candidate_outside_g44_surface_and_verifier_runtime_error_fail(repo, capsys):
    # Candidate receipt outside data/receipts/g44/ must fail config validation (exit 2).
    cfg = json.loads((repo / gate.CONFIG).read_text(encoding="utf-8"))
    cfg["candidates"]["12b-qo-r6"]["receipt"] = "data/receipts/receipt.json"
    write(repo, gate.CONFIG, cfg)
    assert gate.main(["check", "--base", "base", "--repo", str(repo)]) == 2
    assert "under data/receipts/g44/" in capsys.readouterr().err

    # Restore valid config and verify verifier runtime error reason is rejected.
    write(repo, gate.CONFIG, config_text())
    land_candidate(repo, "12b-qo-r6", combined=133)
    r6_v5h = repo / "data/receipts/g44/12b-qo-r6/eval/optbench_v5h.jsonl"
    v5h_rows = [json.loads(line) for line in r6_v5h.read_text(encoding="utf-8").splitlines() if line.strip()]
    fail_row = next(row for row in v5h_rows if not row["passed"])
    fail_row["reason"] = "verifier runtime error: OSError: device unavailable"
    r6_v5h.write_text("".join(json.dumps(r) + "\n" for r in v5h_rows), encoding="utf-8")
    commit(repo)

    assert gate.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert parsed["12b-qo-r6"]["decision"] == "fail"
    assert "verifier error/timeout" in "; ".join(parsed["12b-qo-r6"]["reasons"])


def test_u2028_in_base_jsonl_still_catches_copied_rows(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    r = tmp_path / "u2028_repo"
    r.mkdir()
    git(r, "init", "-q")
    land_baseline(r, combined=133)
    base_v5h = r / "data/receipts/gen83-12b-dense-evidence/gen82-12b-dense/eval/optbench_v5h.jsonl"
    v5h_rows = [json.loads(line) for line in base_v5h.read_text(encoding="utf-8").split("\n") if line.strip()]
    # Embed a raw U+2028 (ensure_ascii=False) inside a JSON string field.
    v5h_rows[-1]["reason"] = "shape mismatch\u2028detail"
    base_v5h.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in v5h_rows),
        encoding="utf-8",
    )
    commit(r)
    git(r, "tag", "pre-g44")

    orig_eval = tmp_path / "orig_u2028_eval"
    shutil.copytree(base_v5h.parent, orig_eval)
    gate._bundle(r / "data/receipts/alt-baseline", combined=134, fixture=False)
    cfg = json.loads(CONFIG_SOURCE.read_text(encoding="utf-8"))
    cfg["baseline"] = "data/receipts/alt-baseline/receipt.json"
    write(r, gate.CONFIG, cfg)

    land_candidate(r, "12b-qo-r8", combined=133)
    r8_eval = r / "data/receipts/g44/12b-qo-r8/eval"
    shutil.rmtree(r8_eval)
    shutil.copytree(orig_eval, r8_eval)
    commit(r)

    assert gate.main(["check", "--base", "pre-g44", "--repo", str(r)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert parsed["12b-qo-r8"]["decision"] == "fail"
    assert "copied bundle" in "; ".join(parsed["12b-qo-r8"]["reasons"])


def test_v4_verify_error_and_unsolved_or_slow_pass_fail(repo, capsys):
    land_candidate(repo, "12b-qo-r6", combined=133)
    r6_v5h = repo / "data/receipts/g44/12b-qo-r6/eval/optbench_v5h.jsonl"
    v5h_rows = [json.loads(line) for line in r6_v5h.read_text(encoding="utf-8").split("\n") if line.strip()]
    fail_row = next(row for row in v5h_rows if not row["passed"])
    fail_row["reason"] = "verify error: OSError: device unavailable"
    r6_v5h.write_text("".join(json.dumps(r) + "\n" for r in v5h_rows), encoding="utf-8")

    land_candidate(repo, "12b-qo-r8", combined=133)
    r8_v4 = repo / "data/receipts/g44/12b-qo-r8/eval/optbench_v4.jsonl"
    v4_rows = [json.loads(line) for line in r8_v4.read_text(encoding="utf-8").split("\n") if line.strip()]
    v4_rows[0]["solved"] = False
    r8_v4.write_text("".join(json.dumps(r) + "\n" for r in v4_rows), encoding="utf-8")
    commit(repo)

    assert gate.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    parsed = {row["name"]: row for row in rows(capsys)}
    assert parsed["12b-qo-r6"]["decision"] == "fail"
    assert "verifier error/timeout" in "; ".join(parsed["12b-qo-r6"]["reasons"])
    assert parsed["12b-qo-r8"]["decision"] == "fail"
    assert "solved" in "; ".join(parsed["12b-qo-r8"]["reasons"])


def test_workflow_file_structure_and_safety():
    raw = WORKFLOW_PATH.read_text(encoding="utf-8")
    workflow = yaml.safe_load(raw)
    triggers = workflow.get("on", workflow.get(True))
    assert "pull_request" in triggers
    assert "push" in triggers and "main" in triggers["push"]["branches"]
    assert "workflow_dispatch" in triggers
    assert workflow["permissions"] == {"contents": "read"}
    job = workflow["jobs"]["optbench-12b-qo-gate"]
    steps = job["steps"]
    checkout = next(s for s in steps if str(s.get("uses", "")).startswith("actions/checkout@"))
    assert checkout["with"]["persist-credentials"] is False
    assert checkout["with"]["fetch-depth"] == 0
    runs = "\n".join(str(s.get("run", "")) for s in steps)
    assert "scripts/g44_optbench_ci_gate.py negative-control" in runs
    assert "scripts/g44_optbench_ci_gate.py check --base" in runs
    for step in steps:
        assert "${{" not in str(step.get("run", "")), "pass workflow expressions via env, never into run"
