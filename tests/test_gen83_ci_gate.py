"""CI gate tests: publishing is blocked until all three Gen-8.3 sizes pass (G54)."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

from scripts import gen83_compare_and_promote as promote
from scripts import gen83_ci_gate as ci

ROOT = Path(ci.__file__).resolve().parents[1]
CONFIG_SOURCE = ROOT / ci.CONFIG
WORKFLOW = ROOT / ".github" / "workflows" / "gen83-promotion-gate.yml"


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com",
                    *args], capture_output=True, text=True, check=True)


def write(repo, path, value):
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(value if isinstance(value, str) else json.dumps(value) + "\n", encoding="utf-8")


def commit(repo):
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "change")


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    # The tests commit as t@example.com; a global core.hooksPath identity guard refuses that.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    write(repo, ci.CONFIG, config_text())
    commit(repo)
    git(repo, "tag", "base")
    return repo


def config_text(policy=None):
    config = json.loads(CONFIG_SOURCE.read_text(encoding="utf-8"))
    if policy:
        config["policy"].update(policy)
    return json.dumps(config) + "\n"


def land(repo, families=promote.FAMILIES, **params):
    """Candidate + pinned Gen-8.2 baseline bundles at the config's paths."""
    for family in families:
        ci._bundle(repo / "data" / "receipts" / "gen83" / family.lower(), family, "8.3",
                   v4=params.get("v4", 26), v5h=params.get("v5h", 26),
                   canary=params.get("canary", 48), general=params.get("general", 5),
                   leaks=params.get("leaks", 0))
        ci._bundle(repo / "data" / "receipts" / "gen82" / family.lower(), family, "8.2", v4=20, v5h=20)


def rows(capsys):
    return [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]


def blocked_text(capsys):
    out = capsys.readouterr().out
    parsed = (json.loads(line) for line in out.splitlines() if line.startswith("{"))
    return "\n".join(row["family"] + ": " + "; ".join(row["reasons"]) for row in parsed)


def test_a_publishing_change_with_all_three_promoting_passes(repo, capsys):
    land(repo)
    commit(repo)
    assert ci.main(["check", "--base", "base", "--repo", str(repo)]) == 0
    for row in rows(capsys):
        assert row["state"] == "evaluated" and row["decision"] == "promote" and row["reasons"] == []
        assert row["prefix_leaks"] == 0
        for suite in promote.PAIRED:
            assert row["optbench"][suite]["strict_win"] and row["optbench"][suite]["delta_passes"] == 6


def test_a_vacuous_pass_while_the_receipts_are_pending(repo, capsys):
    write(repo, "README.md", "unrelated\n")
    commit(repo)
    assert ci.main(["check", "--base", "base", "--repo", str(repo)]) == 0
    assert all(row["state"] == "unevaluated" for row in rows(capsys))


def test_an_optbench_tie_is_not_a_strict_win(repo, capsys):
    land(repo, v4=20)   # 20 vs 20 on optbench_v4: no regression, but no strict win either
    commit(repo)
    assert ci.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    assert "not a strict win" in blocked_text(capsys)


def test_an_optbench_regression_fails(repo, capsys):
    land(repo, v4=18)
    commit(repo)
    assert ci.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    assert "solve-count regression" in blocked_text(capsys)


def test_a_canary_below_the_floor_fails(repo, capsys):
    land(repo, canary=47)
    commit(repo)
    assert ci.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    assert "47/50 below 48/50" in blocked_text(capsys)


def test_a_nonzero_prefix_leak_count_fails(repo, capsys):
    land(repo, leaks=1)
    commit(repo)
    assert ci.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    assert "zero hits" in blocked_text(capsys)


def test_a_missing_size_blocks_a_publishing_change(repo, capsys):
    land(repo, families=promote.FAMILIES[:2])
    commit(repo)
    assert ci.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    text = blocked_text(capsys)
    assert "35B-A3B" in text and "no candidate receipt" in text


def test_holding_evidence_fails_an_unrelated_pr(repo, capsys):
    land(repo, canary=47)
    commit(repo)
    git(repo, "tag", "broken")
    write(repo, "README.md", "unrelated\n")
    commit(repo)
    assert ci.main(["check", "--base", "broken", "--repo", str(repo)]) == 1
    assert "below 48/50" in blocked_text(capsys)


def test_a_pr_cannot_lower_the_bar_it_is_judged_by(repo, capsys):
    write(repo, ci.CONFIG, config_text({"min_coding_canary_50": 50}))
    commit(repo)
    git(repo, "tag", "raised")
    write(repo, ci.CONFIG, config_text({"min_coding_canary_50": 48}))   # the PR lowers it back
    land(repo, canary=49)   # above the release floor, below the base's CI floor
    commit(repo)
    assert ci.main(["check", "--base", "raised", "--repo", str(repo)]) == 1
    assert "meets the release floor but not the CI floor 50/50" in blocked_text(capsys)


def test_raising_a_floor_binds_on_the_raising_pr(repo, capsys):
    land(repo, canary=49)
    write(repo, ci.CONFIG, config_text({"min_coding_canary_50": 50}))
    commit(repo)
    assert ci.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    assert "not the CI floor 50/50" in blocked_text(capsys)


def test_an_unresolvable_base_verifies_the_tree_only(repo, capsys):
    land(repo)
    commit(repo)
    assert ci.main(["check", "--base", "no-such-ref", "--repo", str(repo)]) == 0
    assert all(row["decision"] == "promote" for row in rows(capsys))


def test_a_broken_config_fails_closed(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    write(repo, ci.CONFIG, '{"schema": "gen83-promotion-ci/1", "schema": "gen83-promotion-ci/1"}')
    commit(repo)
    git(repo, "tag", "base")
    assert ci.main(["check", "--base", "base", "--repo", str(repo)]) == 2
    capsys.readouterr()


def test_a_missing_config_cannot_run(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    write(repo, "README.md", "no gate here\n")
    commit(repo)
    git(repo, "tag", "base")
    assert ci.main(["check", "--base", "base", "--repo", str(repo)]) == 2
    capsys.readouterr()


def test_negative_control_plants_one_broken_bundle_per_rule(capsys):
    assert ci.main(["negative-control"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert sum(line.startswith("ok ") for line in lines) >= 12
    assert not [line for line in lines if line.startswith("FAIL ")]


def _parse_github_output(path: Path) -> dict[str, str]:
    return dict(line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines() if "=" in line)


def test_require_all_blocks_pending_and_partial_and_sets_promoted_false(repo, tmp_path, monkeypatch, capsys):
    out_file = tmp_path / "github_output.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out_file))
    bundle_dir = tmp_path / "bundle-pending"
    assert ci.main(["check", "--require-all", "--repo", str(repo), "--bundle-out", str(bundle_dir)]) == 1
    assert _parse_github_output(out_file) == {"decision": "hold", "promoted": "false"}
    assert not bundle_dir.exists()
    capsys.readouterr()

    out_file.write_text("", encoding="utf-8")
    land(repo, families=promote.FAMILIES[:2])
    commit(repo)
    bundle_partial = tmp_path / "bundle-partial"
    assert ci.main(["check", "--require-all", "--repo", str(repo), "--bundle-out", str(bundle_partial)]) == 1
    assert _parse_github_output(out_file) == {"decision": "hold", "promoted": "false"}
    assert not bundle_partial.exists()
    assert "35B-A3B" in blocked_text(capsys)


@pytest.mark.parametrize("bad_params", [
    {"v4": 20},       # OptBench tie on v4 (must beat Gen-8.2)
    {"v5h": 20},      # OptBench tie on v5h
    {"v4": 18},       # OptBench regression
    {"canary": 47},   # Coding canary < 48/50
    {"leaks": 1},     # Non-zero prefix leak
])
def test_require_all_blocks_publish_when_any_gate_fails_on_any_size(repo, tmp_path, monkeypatch, capsys, bad_params):
    out_file = tmp_path / "github_output.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out_file))
    # Two sizes pass, one size (35B-A3B) violates the rule under test.
    land(repo, families=promote.FAMILIES[:2])
    land(repo, families=(promote.FAMILIES[2],), **bad_params)
    commit(repo)
    bundle_dir = tmp_path / "bundle-blocked"
    assert ci.main(["check", "--require-all", "--repo", str(repo), "--bundle-out", str(bundle_dir)]) == 1
    assert _parse_github_output(out_file) == {"decision": "hold", "promoted": "false"}
    assert not bundle_dir.exists()
    capsys.readouterr()


def test_require_all_promotes_and_writes_bundle_when_all_three_pass(repo, tmp_path, monkeypatch, capsys):
    out_file = tmp_path / "github_output.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out_file))
    land(repo)
    commit(repo)
    bundle_dir = tmp_path / "bundle-ok"
    assert ci.main(["check", "--require-all", "--repo", str(repo), "--bundle-out", str(bundle_dir)]) == 0
    assert _parse_github_output(out_file) == {"decision": "promote", "promoted": "true"}
    receipt = json.loads((bundle_dir / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["schema"] == promote.OUTPUT_SCHEMA and receipt["decision"] == "promote"
    assert set(receipt["models"]) == set(promote.FAMILIES)
    assert (bundle_dir / "comparison.md").is_file()
    capsys.readouterr()

    # Existing bundle_out fails closed (exit 2) without emitting promoted=true.
    out_file.write_text("", encoding="utf-8")
    assert ci.main(["check", "--require-all", "--repo", str(repo), "--bundle-out", str(bundle_dir)]) == 2
    assert out_file.read_text(encoding="utf-8") == ""
    capsys.readouterr()


def test_vacuous_pr_pass_never_sets_promoted_true(repo, tmp_path, monkeypatch, capsys):
    out_file = tmp_path / "github_output.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out_file))
    write(repo, "README.md", "unrelated\n")
    commit(repo)
    assert ci.main(["check", "--base", "base", "--repo", str(repo)]) == 0
    assert _parse_github_output(out_file) == {"decision": "pending", "promoted": "false"}
    capsys.readouterr()


def test_workflow_gates_publish_job_on_all_three_gen83_promotion_gates():
    wf = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    triggers = wf.get("on", wf.get(True))
    assert {"pull_request", "push", "workflow_dispatch", "workflow_call"} <= set(triggers)
    assert wf["permissions"] == {"contents": "read"}

    gate_job = wf["jobs"]["promotion-gate"]
    assert gate_job["outputs"] == {
        "decision": "${{ steps.gate.outputs.decision }}",
        "promoted": "${{ steps.gate.outputs.promoted }}",
    }
    gate_step = next(s for s in gate_job["steps"] if s.get("id") == "gate")
    assert "scripts/gen83_ci_gate.py check --require-all" in gate_step["run"]
    assert 'scripts/gen83_ci_gate.py check --base "$BASE"' in gate_step["run"]

    publish_job = wf["jobs"]["publish"]
    assert publish_job["needs"] == "promotion-gate"
    cond = publish_job["if"]
    assert "needs.promotion-gate.result == 'success'" in cond
    assert "needs.promotion-gate.outputs.promoted == 'true'" in cond
    assert "workflow_dispatch" in cond and "workflow_call" in cond
    assert "pull_request" not in cond
    assert "joshuaswarren/SelfForge-Toolkit" in cond

    publish_runs = "\n".join(s.get("run", "") for s in publish_job["steps"])
    assert "scripts/gen83_ci_gate.py negative-control" in publish_runs
    assert "scripts/gen83_ci_gate.py check --require-all --bundle-out" in publish_runs
    assert "scripts/release_tag.py cards" in publish_runs

    for job in (gate_job, publish_job):
        for step in job["steps"]:
            assert "${{" not in step.get("run", ""), step
            if str(step.get("uses", "")).startswith("actions/checkout"):
                assert step["with"]["persist-credentials"] is False
