"""G09: CI refuses an RSI-2 promotion whose PAWL holdout score is below the
configured threshold, and logs the score of one that passes."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import rsi2_holdout_gate as gate  # noqa: E402

SETTINGS = {"threshold": 0.05, "min_samples_per_arm": 8, "max_age_days": 14}


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com",
                    "-c", "commit.gpgsign=false", *args], check=True, capture_output=True)


def commit(repo):
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "change")


def write(repo, rel, text):
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    # The tests commit as t@example.com; a global core.hooksPath identity guard refuses that.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    write(repo, gate.CONFIG, json.dumps(SETTINGS))
    commit(repo)
    git(repo, "tag", "base")
    return repo


def outcomes(treatment, control, age_days=0.0):
    """(passed, total) per arm, all dated age_days ago."""
    at = (datetime.now(timezone.utc) - timedelta(days=age_days)).isoformat()
    return [{"task_id": f"{arm}-{i}", "arm": arm, "passed": i < passed, "at": at}
            for arm, (passed, total) in (("treatment", treatment), ("control", control))
            for i in range(total)]


def request(repo, kind="skill", name="triage"):
    return gate.main(["--repo", str(repo), "request", "--kind", kind, "--name", name,
                      "--outcomes", str(repo.parent / "outcomes.jsonl")])


@pytest.fixture
def origin(repo):
    """The test repo on a bare remote, its branch named main, as a runner sees origin."""
    git(repo, "branch", "-M", "main")
    url = repo.parent / "origin.git"
    git(repo, "clone", "-q", "--bare", str(repo), str(url))
    git(repo, "remote", "add", "origin", str(url))
    return url


def pull_request_check(url, capsys, branch, runner):
    """What the workflow runs: a fresh clone, the merge of branch into main, base origin/main."""
    git(url.parent, "clone", "-q", str(url), str(runner))
    git(runner, "checkout", "-q", "--detach", "origin/main")
    git(runner, "merge", "-q", "--no-ff", "--no-edit", f"origin/{branch}")
    return run(runner, capsys, base="origin/main")


def promote(repo, rows, kind="skill", name="triage", body="do the thing\n"):
    write(repo, f"rsi2/{gate.DIRS[kind]}/{name}/BODY.md", body)
    write(repo.parent, "outcomes.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    assert request(repo, kind, name) == 0
    commit(repo)


def run(repo, capsys, base="base"):
    capsys.readouterr()
    code = gate.main(["--repo", str(repo), "check", "--base", base])
    return code, [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]


@pytest.mark.parametrize("kind", ["skill", "harness"])
def test_a_score_below_the_threshold_is_rejected(repo, capsys, kind):
    promote(repo, outcomes((10, 20), (10, 20)), kind)
    code, [row] = run(repo, capsys)
    assert code == 1
    assert (row["action"], row["kind"], row["eval_score"], row["threshold"]) == ("reject", kind, 0.0, 0.05)


@pytest.mark.parametrize("kind", ["skill", "harness"])
def test_a_passing_promotion_proceeds_and_logs_its_score(repo, capsys, monkeypatch, tmp_path, kind):
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    promote(repo, outcomes((18, 20), (4, 8)), kind)
    code, [row] = run(repo, capsys)
    assert code == 0
    assert (row["action"], row["skill_id"], row["kind"]) == ("promote", "triage", kind)
    assert row["eval_score"] == pytest.approx(19 / 22 - 5 / 10, abs=1e-6)
    assert row["treatment"] == {"passed": 18, "total": 20}
    assert f"| {kind} | triage | +0.3636 | +0.0500 | promote |" in (tmp_path / "summary.md").read_text()


def test_pawl_retirement_writes_the_receipt_and_removes_only_evaluated_files(tmp_path):
    files = ["rsi2/skills/triage/BODY.md"]
    body = write(tmp_path, files[0], "do the thing\n")
    promoted = {"schema": gate.SCHEMA, "kind": "skill", "name": "triage",
                "artifact_sha256": gate.artifact_sha256(tmp_path, "skill", "triage", files),
                "outcomes": outcomes((8, 8), (2, 8), age_days=1)}
    ledger = write(tmp_path, "rsi2/promotions/skills/triage.json", json.dumps(promoted))
    failed = {**promoted, "outcomes": outcomes((3, 8), (7, 8))}
    result = gate.evaluate(gate.parse_request(failed, "skill", "triage"),
                           gate.parse_request(promoted, "skill", "triage"),
                           gate.parse_settings(json.dumps(SETTINGS), gate.CONFIG), datetime.now(timezone.utc))
    assert result["action"] == "retire"

    # A file created after evaluation wasn't part of the promoted skill.
    notes = write(tmp_path, "rsi2/skills/triage/notes.txt", "local work\n")
    gate.record_request(tmp_path, failed, result, files)
    assert json.loads(ledger.read_text()) == {
        **failed, "status": "retired", "eval_score": -0.4, "threshold": 0.05,
        "timestamp": failed["outcomes"][0]["at"],
    }
    assert not body.exists()
    assert notes.read_text() == "local work\n"
    assert gate.active_skills(tmp_path) == []


def test_regression_retires_the_promoted_skill_across_cycles(repo, capsys):
    promote(repo, outcomes((11, 18), (10, 18), age_days=1))  # exactly at threshold
    assert run(repo, capsys)[0] == 0
    git(repo, "tag", "promoted")

    failed = outcomes((3, 8), (7, 8))
    promote(repo, failed)
    code, [row] = run(repo, capsys, base="promoted")
    assert (code, row["action"], row["eval_score"]) == (0, "retire", -0.4)
    assert run(repo, capsys, base="promoted") == (code, [row])

    # A fresh checkout has only the committed promotion ledger, not the CI log.
    cycle = repo.parent / "next"
    git(repo, "clone", "-q", str(repo), str(cycle))
    git(cycle, "tag", "retired")
    path = cycle / "rsi2/promotions/skills/triage.json"
    record = json.loads(path.read_text())
    assert record["status"] == "retired"
    assert record["eval_score"] == -0.4
    assert record["timestamp"] == row["timestamp"] == failed[0]["at"]
    assert record["threshold"] == 0.05

    promote(cycle, outcomes((8, 8), (2, 8)), name="other")
    promote(cycle, outcomes((8, 8), (2, 8)), kind="harness")
    assert request(cycle) == 2
    assert "retired" in capsys.readouterr().err
    assert json.loads(path.read_text()) == record
    code, rows = run(cycle, capsys, base="retired")
    assert code == 0
    assert [(r["kind"], r["skill_id"], r["action"]) for r in rows] == [
        ("harness", "triage", "promote"), ("skill", "other", "promote")]

    # Restoring passing evidence by hand must not bypass candidate exclusion.
    git(cycle, "checkout", "promoted", "--", "rsi2/promotions/skills/triage.json")
    commit(cycle)
    code, rows = run(cycle, capsys, base="retired")
    assert code == 1
    assert rows[-1]["action"] == "reject" and "retired" in rows[-1]["reason"]


def active(repo, capsys):
    capsys.readouterr()
    assert gate.main(["--repo", str(repo), "active"]) == 0
    return capsys.readouterr().out.splitlines()


def test_cli_retirement_removes_skill_from_active_listing_even_in_a_fresh_clone(repo, capsys):
    def cli(checkout, *args):
        return subprocess.check_output(
            [sys.executable, gate.__file__, "--repo", str(checkout), *args], text=True
        ).splitlines()

    write(repo, "rsi2/skills/triage/steps/one.md", "nested\n")
    promote(repo, outcomes((8, 8), (2, 8), age_days=1))
    promote(repo, outcomes((8, 8), (2, 8), age_days=1), name="healthy")
    git(repo, "tag", "promoted")
    assert cli(repo, "active") == ["healthy", "triage"]

    failed = outcomes((3, 8), (7, 8))
    source = write(repo.parent, "outcomes.jsonl", "".join(json.dumps(r) + "\n" for r in failed))
    path, line = cli(repo, "request", "--kind", "skill", "--name", "triage", "--outcomes", str(source))
    assert Path(path) == Path("rsi2/promotions/skills/triage.json")
    receipt = json.loads(line)
    expected = {"status": "retired", "eval_score": -0.4, "threshold": 0.05, "timestamp": failed[0]["at"]}
    assert (receipt["skill_id"], receipt["action"], receipt["retirement"]) == ("triage", "retire", expected)
    ledger = json.loads(gate.request_path(repo, "skill", "triage").read_text())
    assert {key: ledger[key] for key in expected} == expected

    # Gone for a consumer that asks the gate and for one that lists the directory.
    assert cli(repo, "active") == ["healthy"]
    assert [p.name for p in (repo / "rsi2/skills").iterdir()] == ["healthy"]

    commit(repo)
    code, [row] = run(repo, capsys, base="promoted")
    assert (code, row["skill_id"], row["action"], row["retirement"]) == (0, "triage", "retire", expected)
    assert run(repo, capsys, base="HEAD") == (0, [])
    clone = repo.parent / "clone"
    git(repo, "clone", "-q", str(repo), str(clone))
    assert cli(clone, "active") == ["healthy"]
    assert json.loads((clone / path).read_text()) == ledger


@pytest.mark.parametrize("treatment,age", [((8, 8), 0), ((3, 7), 0), ((3, 8), 20)])
def test_a_skill_that_passes_or_is_held_stays_in_the_active_pool(repo, capsys, treatment, age):
    promote(repo, outcomes((8, 8), (2, 8), age_days=30))
    promote(repo, outcomes(treatment, (5, 8), age_days=age))
    assert active(repo, capsys) == ["triage"]
    assert (repo / "rsi2/skills/triage/BODY.md").exists()


def test_a_failed_receipt_write_leaves_the_skill_in_place(repo, capsys, monkeypatch):
    promote(repo, outcomes((8, 8), (2, 8), age_days=1))
    write(repo.parent, "outcomes.jsonl", "".join(json.dumps(r) + "\n" for r in outcomes((3, 8), (7, 8))))

    ledger = gate.request_path(repo, "skill", "triage")
    previous = ledger.read_bytes()

    def full_disk(path, *args, **kwargs):
        path.write_bytes(b'{"schema":')
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", full_disk)
    assert request(repo) == 2
    assert ledger.read_bytes() == previous
    assert active(repo, capsys) == ["triage"]


def test_retiring_keeps_files_git_ignores_but_not_the_skill(repo, capsys):
    write(repo, ".gitignore", "*.log\n")
    promote(repo, outcomes((8, 8), (2, 8), age_days=1))
    log = write(repo, "rsi2/skills/triage/run.log", "mine\n")
    promote(repo, outcomes((3, 8), (7, 8)))
    assert log.read_text() == "mine\n"
    assert active(repo, capsys) == []


def test_a_receipt_without_the_removal_is_blocked_until_the_files_go(repo, capsys):
    promote(repo, outcomes((8, 8), (2, 8), age_days=1))
    git(repo, "tag", "promoted")
    promote(repo, outcomes((3, 8), (7, 8)))
    git(repo, "checkout", "promoted", "--", "rsi2/skills/triage")
    commit(repo)
    git(repo, "tag", "landed")
    assert active(repo, capsys) == []  # the receipt alone takes it out of the pool
    for base in ("promoted", "landed"):  # in the pull request, and once it is on main
        code, [row] = run(repo, capsys, base=base)
        assert (code, row["action"]) == (1, "reject")
        assert "delete rsi2/skills/triage/" in row["reason"]

    git(repo, "rm", "-rq", "rsi2/skills/triage")
    commit(repo)
    assert run(repo, capsys, base="promoted")[0] == 0
    code, [row] = run(repo, capsys, base="landed")
    assert (code, row["action"]) == (0, "remove")


def test_deleting_only_the_files_of_an_active_skill_is_not_a_retirement(repo, capsys):
    write(repo, ".gitignore", "*.log\n")
    promote(repo, outcomes((8, 8), (2, 8)))
    git(repo, "tag", "promoted")
    write(repo, "rsi2/skills/triage/run.log", "left behind\n")
    git(repo, "rm", "-rq", "rsi2/skills/triage")
    commit(repo)
    assert active(repo, capsys) == []
    code, [row] = run(repo, capsys, base="promoted")
    assert (code, row["action"]) == (1, "reject")


def test_a_retired_skill_cannot_be_put_back(repo, capsys):
    promote(repo, outcomes((8, 8), (2, 8), age_days=1))
    git(repo, "tag", "promoted")
    promote(repo, outcomes((3, 8), (7, 8)))
    git(repo, "tag", "retired")
    git(repo, "checkout", "promoted", "--", "rsi2/skills/triage")
    commit(repo)
    code, [row] = run(repo, capsys, base="retired")
    assert (code, row["action"]) == (1, "reject")
    assert "retired" in row["reason"]


def test_a_pull_request_with_an_unrecorded_regression_is_blocked_and_logs_the_retirement(
        repo, origin, capsys, monkeypatch, tmp_path):
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    promote(repo, outcomes((8, 8), (2, 8), age_days=1))
    git(repo, "push", "-q", "origin", "main")

    # New PAWL outcomes for the same skill files, committed without running request.
    git(repo, "checkout", "-q", "-b", "pr")
    failed = outcomes((3, 8), (7, 8))
    path = gate.request_path(repo, "skill", "triage")
    path.write_text(json.dumps({**json.loads(path.read_text()), "outcomes": failed}))
    commit(repo)
    git(repo, "push", "-q", "origin", "pr")

    code, [row] = pull_request_check(origin, capsys, "pr", repo.parent / "runner")
    assert (code, row["kind"], row["skill_id"], row["action"]) == (1, "skill", "triage", "reject")
    assert row["eval_score"] == -0.4
    assert row["timestamp"] == failed[0]["at"]
    assert row["retirement"] == {"status": "retired", "eval_score": -0.4, "threshold": 0.05,
                                 "timestamp": failed[0]["at"]}
    assert row["reason"] == ("promoted skill regressed below the holdout threshold, but the ledger "
                             "entry does not record this retirement; regenerate with request")
    summary = (tmp_path / "summary.md").read_text()
    assert ("| skill | triage | -0.4000 | +0.0500 | reject | promoted skill regressed below the "
            "holdout threshold, but the ledger entry does not record this retirement; "
            "regenerate with request |") in summary
    assert "retire |" not in summary


def test_a_recorded_regression_verifies_through_a_pull_request_and_the_skill_stays_retired(
        repo, origin, capsys):
    promote(repo, outcomes((8, 8), (2, 8), age_days=1))
    git(repo, "tag", "promoted")
    git(repo, "push", "-q", "origin", "main")

    # request finds the promoted record on the branch and writes the retirement.
    git(repo, "checkout", "-q", "-b", "pr")
    failed = outcomes((3, 8), (7, 8))
    promote(repo, failed)
    git(repo, "push", "-q", "origin", "pr")

    code, [row] = pull_request_check(origin, capsys, "pr", repo.parent / "runner")
    assert (code, row["action"], row["eval_score"], row["reason"]) == (
        0, "retire", -0.4, "promoted skill regressed below the holdout threshold")
    assert row["timestamp"] == row["retirement"]["timestamp"] == failed[0]["at"]
    assert row["retirement"] == {"status": "retired", "eval_score": -0.4, "threshold": 0.05,
                                 "timestamp": failed[0]["at"]}
    git(repo, "push", "-q", "origin", "pr:main")  # the retirement merges

    # A later pull request restores the passing evidence by hand.
    git(repo, "checkout", "-q", "-b", "again", "origin/main")
    git(repo, "checkout", "promoted", "--", "rsi2/promotions/skills/triage.json")
    commit(repo)
    git(repo, "push", "-q", "origin", "again")
    code, [row] = pull_request_check(origin, capsys, "again", repo.parent / "runner-again")
    assert (code, row["action"], row["eval_score"]) == (1, "reject", None)
    assert "retired" in row["reason"] and "retirement" not in row


@pytest.mark.parametrize("kind,body,score,age,action", [
    ("skill", "new revision", (3, 8), 0, "reject"),
    ("harness", "original", (3, 8), 0, "reject"),
    ("skill", "original", (3, 7), 0, "hold"),
    ("skill", "original", (3, 8), 20, "hold"),
    ("skill", "original", (3, 8), -1, "reject"),
    ("skill", "original", (3, 8), 2, "reject"),
    ("skill", "original", (11, 18), 0, "promote"),
])
def test_only_a_new_valid_failure_of_the_promoted_skill_retires(repo, capsys, kind, body, score, age, action):
    promote(repo, outcomes((8, 8), (2, 8), age_days=1), kind, body="original")
    git(repo, "tag", "promoted")
    promote(repo, outcomes(score, (10, 18), age_days=age), kind, body=body)
    _, [row] = run(repo, capsys, base="promoted")
    assert row["action"] == action
    assert "status" not in json.loads(gate.request_path(repo, kind, "triage").read_text())


def test_the_promotion_window_cannot_be_relabelled_as_a_regression(repo, capsys):
    rows = outcomes((8, 8), (2, 8))
    promote(repo, rows)
    git(repo, "tag", "promoted")
    for row in rows:
        row["passed"] = False
    promote(repo, rows)
    code, [row] = run(repo, capsys, base="promoted")
    assert (code, row["action"]) == (1, "reject")


def test_regression_at_the_freshness_and_clock_skew_limits(repo):
    promote(repo, outcomes((8, 8), (2, 8), age_days=30))
    git(repo, "tag", "promoted")
    now = datetime.now(timezone.utc)
    rows = outcomes((3, 8), (7, 8))
    rows[0]["at"] = now.isoformat()
    rows[-1]["at"] = (now + timedelta(minutes=5)).isoformat()
    promote(repo, rows)
    for checked_at in (now, now + timedelta(days=14)):
        [row] = gate.check(repo, "promoted", checked_at)
        assert row["action"] == "retire"


@pytest.mark.parametrize("treatment", [(1, 8), (7, 7)])
def test_a_rejected_or_held_request_does_not_establish_a_promotion(repo, capsys, treatment):
    promote(repo, outcomes(treatment, (2, 8), age_days=1))
    assert run(repo, capsys)[0] == 1
    git(repo, "tag", "attempt")
    promote(repo, outcomes((3, 8), (7, 8)))
    code, [row] = run(repo, capsys, base="attempt")
    assert (code, row["action"]) == (1, "reject")


@pytest.mark.parametrize("bad", [None, {"extra": 1}, {"schema": "unknown"}, {"artifact_sha256": None}, {"outcomes": []}])
def test_a_corrupt_ledger_is_not_overwritten(repo, capsys, bad):
    promote(repo, outcomes((8, 8), (2, 8)))
    path = repo / "rsi2/promotions/skills/triage.json"
    record = None if bad is None else {**json.loads(path.read_text()), **bad}
    path.write_text(json.dumps(record))
    commit(repo)
    assert request(repo) == 2
    assert "error:" in capsys.readouterr().err
    assert json.loads(path.read_text()) == record


def test_retirement_preserves_a_score_that_rounds_above_the_threshold(repo, capsys):
    write(repo, gate.CONFIG, json.dumps({**SETTINGS, "threshold": 0.6666669}))
    promote(repo, outcomes((8, 8), (0, 8), age_days=1))
    git(repo, "tag", "promoted")
    promote(repo, outcomes((9, 10), (1, 10)))
    _, [row] = run(repo, capsys, base="promoted")
    record = json.loads((repo / "rsi2/promotions/skills/triage.json").read_text())
    assert row["action"] == "retire"
    assert record["eval_score"] == row["eval_score"] == 2 / 3 < record["threshold"]


@pytest.mark.parametrize("change", [
    {"eval_score": 0.9}, {"eval_score": False}, {"timestamp": "2020-01-01T00:00:00Z"}, {"threshold": 0.3},
])
def test_ci_recomputes_the_retirement_record(repo, capsys, change):
    promote(repo, outcomes((8, 8), (2, 8), age_days=1))
    git(repo, "tag", "promoted")
    rows = outcomes((7, 8), (7, 8))
    promote(repo, rows)
    path = repo / "rsi2/promotions/skills/triage.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **change}))
    commit(repo)
    code, [row] = run(repo, capsys, base="promoted")
    assert (code, row["action"], row["eval_score"]) == (1, "reject", 0.0)
    # The forged receipt never reaches the log; the one CI computed does.
    assert row["retirement"] == {"status": "retired", "eval_score": 0.0, "threshold": 0.05,
                                 "timestamp": rows[0]["at"]}
    assert "does not record this retirement" in row["reason"]

    # A forged receipt that reached main must also fail the untouched-skill audit.
    code, [row] = run(repo, capsys, base="HEAD")
    assert (code, row["action"]) == (1, "reject")
    assert "retirement" in row["reason"]


def test_a_retirement_cannot_be_claimed_for_a_skill_that_still_passes(repo, capsys):
    promote(repo, outcomes((8, 8), (2, 8), age_days=1))
    git(repo, "tag", "promoted")
    promote(repo, outcomes((8, 8), (2, 8)))
    path = repo / "rsi2/promotions/skills/triage.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "status": "retired", "eval_score": -0.4,
                                "threshold": 0.05, "timestamp": "2020-01-01T00:00:00Z"}))
    commit(repo)
    code, [row] = run(repo, capsys, base="promoted")
    assert (code, row["action"], row["eval_score"]) == (1, "reject", None)
    assert "retirement" not in row
    assert row["reason"] == "unexpected or missing retirement fields; regenerate with request"


@pytest.mark.parametrize("passed,action", [(11, "promote"), (10, "reject")])
def test_a_score_equal_to_the_threshold_passes(repo, capsys, passed, action):
    # 12/20 - 11/20 is exactly 0.05, but 0.6 - 0.55 < 0.05 in floats.
    promote(repo, outcomes((passed, 18), (10, 18)))
    _, [row] = run(repo, capsys)
    assert row["action"] == action


@pytest.mark.parametrize("treatment,control,arm", [((7, 7), (0, 8), "treatment"), ((8, 8), (0, 7), "control")])
def test_too_few_outcomes_in_either_arm_hold(repo, capsys, treatment, control, arm):
    promote(repo, outcomes(treatment, control))
    code, [row] = run(repo, capsys)
    assert (code, row["action"], row["eval_score"]) == (1, "hold", None)
    assert arm in row["reason"]


def test_old_outcomes_hold(repo, capsys):
    promote(repo, outcomes((18, 20), (4, 8), age_days=14.1))
    code, [row] = run(repo, capsys)
    assert (code, row["action"]) == (1, "hold")


def test_a_future_outcome_is_rejected(repo, capsys):
    promote(repo, outcomes((18, 20), (4, 8), age_days=-1))
    code, [row] = run(repo, capsys)
    assert (code, row["action"]) == (1, "reject")
    assert "future" in row["reason"]


def test_an_artifact_without_evidence_is_rejected(repo, capsys):
    write(repo, "rsi2/skills/triage/BODY.md", "x")
    commit(repo)
    code, [row] = run(repo, capsys)
    assert (code, row["action"]) == (1, "reject")
    assert "no holdout evidence" in row["reason"]


@pytest.mark.parametrize("rel", ["rsi2/skills/triage/BODY.md", "rsi2/skills/triage/extra.md"])
def test_evidence_does_not_carry_over_to_an_edited_artifact(repo, capsys, rel):
    promote(repo, outcomes((18, 20), (4, 8)))
    git(repo, "tag", "promoted")
    write(repo, rel, "something else\n")
    commit(repo)
    code, [row] = run(repo, capsys, base="promoted")
    assert (code, row["action"]) == (1, "reject")
    assert "different version" in row["reason"]


def test_a_pull_request_cannot_lower_its_own_threshold(repo, capsys):
    write(repo, gate.CONFIG, json.dumps({**SETTINGS, "threshold": 0.0}))
    promote(repo, outcomes((10, 20), (10, 20)))
    code, [row] = run(repo, capsys)
    assert (code, row["action"], row["threshold"]) == (1, "reject", 0.05)


def test_the_threshold_comes_from_the_config(repo, capsys):
    write(repo, gate.CONFIG, json.dumps({**SETTINGS, "threshold": 0.5}))
    commit(repo)
    git(repo, "tag", "stricter")
    promote(repo, outcomes((18, 20), (4, 8)))
    code, [row] = run(repo, capsys, base="stricter")
    assert (code, row["action"], row["threshold"]) == (1, "reject", 0.5)


def test_one_bad_promotion_fails_the_check_and_both_are_logged(repo, capsys):
    promote(repo, outcomes((18, 20), (4, 8)), name="good")
    promote(repo, outcomes((10, 20), (10, 20)), name="bad")
    code, rows = run(repo, capsys)
    assert code == 1
    assert {r["skill_id"]: r["action"] for r in rows} == {"good": "promote", "bad": "reject"}


@pytest.mark.parametrize("kind", ["skill", "harness"])
def test_an_untouched_promotion_is_not_judged_again(repo, capsys, kind):
    promote(repo, outcomes((18, 20), (4, 8), age_days=30), kind)
    git(repo, "tag", "later")
    write(repo, "README.md", "x")
    commit(repo)
    assert run(repo, capsys, base="later") == (0, [])


def land_regression(repo):
    """A promoted skill regresses and the failing outcomes reach main with no retirement."""
    promote(repo, outcomes((8, 8), (2, 8), age_days=1))
    failed = outcomes((3, 8), (7, 8))
    path = gate.request_path(repo, "skill", "triage")
    path.write_text(json.dumps({**json.loads(path.read_text()), "outcomes": failed}))
    commit(repo)
    git(repo, "tag", "landed")
    return failed


def test_a_regressed_skill_left_active_blocks_every_change_until_its_retirement_is_recorded(repo, capsys):
    failed = land_regression(repo)
    write(repo, "README.md", "x")
    commit(repo)
    code, [row] = run(repo, capsys, base="landed")
    assert (code, row["kind"], row["skill_id"], row["action"], row["eval_score"]) == (
        1, "skill", "triage", "reject", -0.4)
    assert "active" in row["reason"] and "retire" in row["reason"]

    promote(repo, failed)
    code, [row] = run(repo, capsys, base="landed")
    assert (code, row["action"], row["eval_score"]) == (0, "retire", -0.4)
    git(repo, "tag", "retired")
    write(repo, "README.md", "y")
    commit(repo)
    assert run(repo, capsys, base="retired") == (0, [])


@pytest.mark.parametrize("body", ["new", "old"])
def test_a_landed_failure_of_a_new_version_does_not_retire_either_version(repo, capsys, body):
    promote(repo, outcomes((8, 8), (2, 8), age_days=2), body="old")
    promote(repo, outcomes((3, 8), (7, 8), age_days=1), body="new")
    git(repo, "tag", "landed")
    promote(repo, outcomes((3, 8), (7, 8)), body=body)
    code, [row] = run(repo, capsys, base="landed")
    assert (code, row["action"]) == (1, "reject")
    assert "retirement" not in row


def test_a_pass_that_was_only_ever_on_a_branch_is_not_a_promotion(repo, capsys):
    git(repo, "branch", "-M", "main")
    git(repo, "checkout", "-q", "-b", "side")
    land_regression(repo)
    git(repo, "checkout", "-q", "main")
    git(repo, "merge", "-q", "--no-ff", "--no-edit", "side")
    git(repo, "tag", "merged")
    promote(repo, outcomes((3, 8), (7, 8)))
    code, [row] = run(repo, capsys, base="merged")
    assert (code, row["action"]) == (1, "reject")
    assert "retirement" not in row


def test_removal_ends_the_promotion_a_retirement_is_judged_against(repo, capsys):
    promote(repo, outcomes((8, 8), (2, 8), age_days=2))
    git(repo, "rm", "-rq", "rsi2")
    commit(repo)
    promote(repo, outcomes((3, 8), (7, 8), age_days=1))
    git(repo, "tag", "landed")
    promote(repo, outcomes((3, 8), (7, 8)))
    code, [row] = run(repo, capsys, base="landed")
    assert (code, row["action"]) == (1, "reject")
    assert "retirement" not in row


@pytest.mark.parametrize("threshold,code", [(0.1, 0), (0.2, 1)])
def test_raising_the_threshold_rejudges_active_skills(repo, capsys, threshold, code):
    promote(repo, outcomes((11, 18), (9, 18), age_days=30))  # scores 0.1
    git(repo, "tag", "promoted")
    write(repo, gate.CONFIG, json.dumps({**SETTINGS, "threshold": threshold}))
    commit(repo)
    got, rows = run(repo, capsys, base="promoted")
    assert (got, [(r["skill_id"], r["eval_score"], r["threshold"]) for r in rows]) == (
        code, [("triage", 0.1, 0.2)] if code else [])


def test_a_skill_can_retire_after_the_threshold_is_raised(repo, capsys):
    promote(repo, outcomes((11, 18), (9, 18), age_days=1))
    assert run(repo, capsys)[0] == 0
    git(repo, "tag", "promoted")
    write(repo, gate.CONFIG, json.dumps({**SETTINGS, "threshold": 0.2}))
    commit(repo)
    git(repo, "tag", "raised")

    fresh = outcomes((11, 18), (9, 18))  # still +0.1, now below the bar
    promote(repo, fresh)
    for base in ("raised", "promoted"):
        code, [row] = run(repo, capsys, base=base)
        assert (code, row["action"]) == (0, "retire")
        assert row["retirement"] == {"status": "retired", "eval_score": 0.1, "threshold": 0.2,
                                     "timestamp": fresh[0]["at"]}

    # A later threshold change does not invalidate a genuine receipt.
    write(repo, gate.CONFIG, json.dumps(SETTINGS))
    commit(repo)
    assert run(repo, capsys, base="HEAD") == (0, [])


def test_lowering_the_threshold_does_not_turn_a_rejection_into_a_promotion(repo, capsys):
    write(repo, gate.CONFIG, json.dumps({**SETTINGS, "threshold": 0.2}))
    commit(repo)
    write(repo, gate.CONFIG, json.dumps(SETTINGS))
    promote(repo, outcomes((11, 18), (9, 18), age_days=1))
    assert run(repo, capsys, base="HEAD^")[0] == 1
    promote(repo, outcomes((3, 8), (7, 8)))
    code, [row] = run(repo, capsys, base="HEAD^")
    assert (code, row["action"]) == (1, "reject")
    assert "retirement" not in row


@pytest.mark.parametrize("treatment,control", [((1, 1), (0, 1)), ((7, 7), (0, 8)), ((8, 8), (0, 7))])
def test_an_untouched_skill_needs_enough_samples_in_each_arm(repo, capsys, treatment, control):
    promote(repo, outcomes(treatment, control))
    code, [row] = run(repo, capsys, base="HEAD")
    assert (code, row["action"], row["eval_score"]) == (1, "hold", None)
    assert "8 required" in row["reason"]


@pytest.mark.parametrize("prior_pass,passed,score", [
    (True, 2, None),    # status only
    (False, 2, -0.4),   # matching fields, but never promoted
    (True, 11, 0.05),   # matching fields, but still passes
])
def test_an_untouched_retirement_requires_a_real_regression_and_receipt(
        repo, capsys, prior_pass, passed, score):
    promote(repo, outcomes((8 if prior_pass else 1, 8), (2, 8), age_days=1))
    path = gate.request_path(repo, "skill", "triage")
    rows = outcomes((passed, 18), (10, 18))
    ledger = {**json.loads(path.read_text()), "outcomes": rows, "status": "retired"}
    if score is not None:
        ledger.update(eval_score=score, threshold=0.05, timestamp=rows[0]["at"])
    path.write_text(json.dumps(ledger))
    commit(repo)
    code, [row] = run(repo, capsys, base="HEAD")
    assert (code, row["action"]) == (1, "reject")
    assert "retirement" in row["reason"]


def test_a_local_receipt_cannot_retire_a_skill_with_no_committed_ledger(repo, capsys):
    promote(repo, outcomes((8, 8), (2, 8), age_days=1))
    promote(repo, outcomes((3, 8), (7, 8)))
    git(repo, "checkout", "HEAD^", "--", "rsi2/skills/triage")
    git(repo, "rm", "--cached", "rsi2/promotions/skills/triage.json")
    git(repo, "commit", "-qm", "leave the receipt only in the working tree")
    code, [row] = run(repo, capsys, base="HEAD")
    assert (code, row["action"]) == (1, "reject")
    assert "retirement" in row["reason"]


@pytest.mark.parametrize("lose", ["rsi2/promotions/skills/triage.json", "rsi2/skills/triage/BODY.md"])
def test_an_active_skill_without_matching_evidence_blocks_every_change(repo, capsys, lose):
    promote(repo, outcomes((8, 8), (2, 8)))
    git(repo, "rm", "-q", lose)
    commit(repo)
    git(repo, "tag", "landed")
    write(repo, "README.md", "x")
    commit(repo)
    code, [row] = run(repo, capsys, base="landed")
    assert (code, row["skill_id"], row["action"], row["eval_score"]) == (1, "triage", "reject", None)


def test_removing_an_artifact_and_its_evidence_passes(repo, capsys):
    promote(repo, outcomes((18, 20), (4, 8)))
    git(repo, "tag", "promoted")
    git(repo, "rm", "-rq", "rsi2")
    commit(repo)
    code, [row] = run(repo, capsys, base="promoted")
    assert (code, row["action"]) == (0, "remove")


@pytest.mark.parametrize("rel", ["rsi2/loose.md", "rsi2/skills/loose.md", "rsi2/tools/x/BODY.md",
                                 "rsi2/skills/Bad Name/BODY.md", "rsi2/promotions/skills/triage.txt"])
def test_a_path_outside_the_layout_is_rejected(repo, capsys, rel):
    write(repo, rel, "x")
    commit(repo)
    code, [row] = run(repo, capsys)
    assert (code, row["action"], row["skill_id"]) == (1, "reject", rel)


def test_a_symlink_in_an_artifact_is_rejected(repo, capsys):
    promote(repo, outcomes((18, 20), (4, 8)))
    (repo / "rsi2/skills/triage/link").symlink_to("/etc/hostname")
    commit(repo)
    code, [row] = run(repo, capsys)
    assert (code, row["action"]) == (1, "reject")
    assert "regular files" in row["reason"]


@pytest.mark.parametrize("change", [
    {"passed": None}, {"passed": 1}, {"arm": "withheld"}, {"task_id": "treatment-1"}, {"task_id": " "},
    {"at": "2026-12-27T10:00:00"}, {"at": None}, {"prompt": "private text"},
])
def test_a_malformed_outcome_is_rejected(repo, capsys, change):
    promote(repo, outcomes((18, 20), (4, 8)))
    path = repo / "rsi2/promotions/skills/triage.json"
    request = json.loads(path.read_text())
    request["outcomes"][0].update(change)
    path.write_text(json.dumps(request))
    commit(repo)
    code, [row] = run(repo, capsys)
    assert (code, row["action"]) == (1, "reject")
    assert "outcome " in row["reason"]


def test_a_request_cannot_state_its_own_score(repo, capsys):
    promote(repo, outcomes((10, 20), (10, 20)))
    path = repo / "rsi2/promotions/skills/triage.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "eval_score": 0.9}))
    commit(repo)
    code, [row] = run(repo, capsys)
    assert (code, row["action"], row["eval_score"]) == (1, "reject", None)


def test_an_unknown_base_stops_the_gate(repo, capsys):
    assert run(repo, capsys, base="0" * 40) == (2, [])


@pytest.mark.parametrize("change", [{"threshold": float("nan")}, {"threshold": True}, {"threshold": -0.1},
                                    {"min_samples_per_arm": 0}, {"max_age_days": "14"}, {"extra": 1}])
def test_bad_settings_stop_the_gate(change):
    with pytest.raises(gate.GateError):
        gate.parse_settings(json.dumps({**SETTINGS, **change}), "config")


def test_the_shipped_settings_are_valid():
    gate.parse_settings((ROOT / gate.CONFIG).read_text(), gate.CONFIG)


def run_retire(repo, capsys, outcomes_dir, receipt_out=None):
    capsys.readouterr()
    args = ["--repo", str(repo), "retire", "--outcomes-dir", str(outcomes_dir)]
    if receipt_out is not None:
        args += ["--receipt-out", str(receipt_out)]
    code = gate.main(args)
    out = capsys.readouterr().out
    rows = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
    return code, rows, out


def write_outcomes_dir(base, mapping):
    outcomes_dir = base / "pawl-outcomes"
    outcomes_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in mapping.items():
        (outcomes_dir / f"{name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )
    return outcomes_dir


def test_retire_removes_failing_skills_from_active_pool_and_emits_receipts(repo, capsys, monkeypatch, tmp_path):
    summary_file = tmp_path / "summary.md"
    receipt_file = tmp_path / "receipts.jsonl"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_file))

    promote(repo, outcomes((8, 8), (2, 8), age_days=1), name="healthy")
    write(repo, "rsi2/skills/triage/steps/one.md", "nested\n")
    promote(repo, outcomes((8, 8), (2, 8), age_days=1), name="triage")
    git(repo, "tag", "promoted")
    assert active(repo, capsys) == ["healthy", "triage"]

    failed = outcomes((3, 8), (7, 8))
    passed = outcomes((8, 8), (2, 8))
    outcomes_dir = write_outcomes_dir(repo.parent, {"healthy": passed, "triage": failed})

    code, rows, _ = run_retire(repo, capsys, outcomes_dir, receipt_out=receipt_file)
    assert code == 0
    by_skill = {r["skill_id"]: r for r in rows}
    assert by_skill["healthy"]["action"] == "promote"
    triage = by_skill["triage"]
    expected_receipt = {"status": "retired", "eval_score": -0.4, "threshold": 0.05, "timestamp": failed[0]["at"]}
    assert triage["action"] == "retire"
    assert triage["retirement"] == expected_receipt
    assert triage["removed_files"] == ["rsi2/skills/triage/BODY.md", "rsi2/skills/triage/steps/one.md"]
    assert triage["ledger_path"] == "rsi2/promotions/skills/triage.json"
    assert not (repo / "rsi2/skills/triage").exists()
    assert active(repo, capsys) == ["healthy"]

    receipt_rows = [json.loads(line) for line in receipt_file.read_text(encoding="utf-8").splitlines()]
    assert len(receipt_rows) == 1
    assert receipt_rows[0]["skill_id"] == "triage"
    assert receipt_rows[0]["retirement"] == expected_receipt
    assert "| skill | triage | -0.4000 | +0.0500 | retire |" in summary_file.read_text(encoding="utf-8")

    commit(repo)
    check_code, check_rows = run(repo, capsys, base="promoted")
    assert check_code == 0
    assert {r["skill_id"]: r["action"] for r in check_rows} == {"healthy": "promote", "triage": "retire"}


def test_retire_is_idempotent_before_and_after_commit(repo, capsys):
    promote(repo, outcomes((8, 8), (2, 8), age_days=1), name="triage")
    failed = outcomes((3, 8), (7, 8))
    outcomes_dir = write_outcomes_dir(repo.parent, {"triage": failed})

    code1, [row1], _ = run_retire(repo, capsys, outcomes_dir)
    assert (code1, row1["action"], row1["removed_files"]) == (0, "retire", ["rsi2/skills/triage/BODY.md"])
    ledger_bytes = gate.request_path(repo, "skill", "triage").read_text(encoding="utf-8")

    # Second run before committing the retirement must be a clean idempotent no-op.
    code2, [row2], _ = run_retire(repo, capsys, outcomes_dir)
    assert (code2, row2["action"], row2["removed_files"]) == (0, "retire", [])
    assert row2["retirement"] == row1["retirement"]
    assert gate.request_path(repo, "skill", "triage").read_text(encoding="utf-8") == ledger_bytes

    # Third run after committing must also be idempotent.
    commit(repo)
    code3, [row3], _ = run_retire(repo, capsys, outcomes_dir)
    assert (code3, row3["action"], row3["removed_files"]) == (0, "retire", [])
    assert row3["retirement"] == row1["retirement"]
    assert gate.request_path(repo, "skill", "triage").read_text(encoding="utf-8") == ledger_bytes


def test_retire_refuses_repromoting_a_retired_skill(repo, capsys):
    promote(repo, outcomes((8, 8), (2, 8), age_days=2), name="triage")
    outcomes_dir = write_outcomes_dir(repo.parent, {"triage": outcomes((3, 8), (7, 8), age_days=1)})
    assert run_retire(repo, capsys, outcomes_dir)[0] == 0
    commit(repo)
    ledger_bytes = gate.request_path(repo, "skill", "triage").read_text(encoding="utf-8")

    retry_dir = write_outcomes_dir(repo.parent / "retry", {"triage": outcomes((8, 8), (2, 8))})
    code, [row], _ = run_retire(repo, capsys, retry_dir)
    assert (code, row["action"]) == (1, "reject")
    assert "retired" in row["reason"]
    assert gate.request_path(repo, "skill", "triage").read_text(encoding="utf-8") == ledger_bytes


def test_retire_rejects_unknown_skill_and_holds_undersampled_without_mutating(repo, capsys):
    promote(repo, outcomes((8, 8), (2, 8), age_days=1), name="triage")
    ledger_before = gate.request_path(repo, "skill", "triage").read_text(encoding="utf-8")
    outcomes_dir = write_outcomes_dir(repo.parent, {
        "ghost": outcomes((3, 8), (7, 8)),
        "triage": outcomes((7, 7), (0, 8)),
    })

    code, rows, _ = run_retire(repo, capsys, outcomes_dir)
    assert code == 1
    by_skill = {r["skill_id"]: r for r in rows}
    assert by_skill["ghost"]["action"] == "reject"
    assert "active pool" in by_skill["ghost"]["reason"]
    assert by_skill["triage"]["action"] == "hold"
    assert active(repo, capsys) == ["triage"]
    assert gate.request_path(repo, "skill", "triage").read_text(encoding="utf-8") == ledger_before


def test_retire_audits_untouched_regressed_active_skills(repo, capsys):
    promote(repo, outcomes((8, 8), (2, 8), age_days=1), name="healthy")
    land_regression(repo)
    outcomes_dir = write_outcomes_dir(repo.parent, {"healthy": outcomes((8, 8), (2, 8))})

    code, rows, _ = run_retire(repo, capsys, outcomes_dir)
    assert code == 1
    by_skill = {r["skill_id"]: r for r in rows}
    assert by_skill["healthy"]["action"] == "promote"
    assert by_skill["triage"]["action"] == "reject"
    assert "below the holdout threshold" in by_skill["triage"]["reason"]


def test_retire_handles_empty_pool_and_bad_outcomes_dir(repo, capsys, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    code, rows, out = run_retire(repo, capsys, empty)
    assert (code, rows) == (0, [])
    assert "no active RSI-2 skills" in out

    assert run_retire(repo, capsys, tmp_path / "missing")[0] == 2

    stray = tmp_path / "stray"
    stray.mkdir()
    (stray / "notes.txt").write_text("x", encoding="utf-8")
    assert run_retire(repo, capsys, stray)[0] == 2

    bad_name = tmp_path / "bad_name"
    bad_name.mkdir()
    (bad_name / "Bad Name.jsonl").write_text("{}\n", encoding="utf-8")
    assert run_retire(repo, capsys, bad_name)[0] == 2

    link_dir = tmp_path / "link_dir"
    link_dir.mkdir()
    target = tmp_path / "target.jsonl"
    target.write_text("{}\n", encoding="utf-8")
    (link_dir / "triage.jsonl").symlink_to(target)
    assert run_retire(repo, capsys, link_dir)[0] == 2


def test_retire_cannot_be_weakened_by_uncommitted_threshold_lowering_but_applies_raises(repo, capsys):
    promote(repo, outcomes((8, 8), (2, 8), age_days=1), name="triage")
    # Working tree tries to lower threshold to 0.0; HEAD threshold 0.05 still retires a 0.0 score.
    write(repo, gate.CONFIG, json.dumps({**SETTINGS, "threshold": 0.0}))
    outcomes_dir = write_outcomes_dir(repo.parent, {"triage": outcomes((10, 20), (10, 20))})
    code, [row], _ = run_retire(repo, capsys, outcomes_dir)
    assert (code, row["action"], row["threshold"]) == (0, "retire", 0.05)
    assert active(repo, capsys) == []


def test_retire_applies_raised_threshold_immediately(repo, capsys):
    promote(repo, outcomes((8, 8), (2, 8), age_days=1), name="triage")
    write(repo, gate.CONFIG, json.dumps({**SETTINGS, "threshold": 0.5}))
    outcomes_dir = write_outcomes_dir(repo.parent, {"triage": outcomes((18, 20), (4, 8))})
    code, [row], _ = run_retire(repo, capsys, outcomes_dir)
    assert (code, row["action"], row["threshold"]) == (0, "retire", 0.5)
    assert active(repo, capsys) == []


def test_retire_rejects_retired_skill_with_leftover_files_or_tampered_receipt(repo, capsys):
    promote(repo, outcomes((8, 8), (2, 8), age_days=1), name="triage")
    failed = outcomes((3, 8), (7, 8))
    outcomes_dir = write_outcomes_dir(repo.parent, {"triage": failed})
    assert run_retire(repo, capsys, outcomes_dir)[0] == 0

    # Leftover file in rsi2/skills/triage/ must be rejected even with matching outcomes.
    leftover = write(repo, "rsi2/skills/triage/BODY.md", "leftover\n")
    code, [row], _ = run_retire(repo, capsys, outcomes_dir)
    assert (code, row["action"]) == (1, "reject")
    assert "active pool" in row["reason"]
    leftover.unlink()

    # Tampering with the retirement receipt score must be rejected on re-run.
    path = gate.request_path(repo, "skill", "triage")
    tampered = {**json.loads(path.read_text(encoding="utf-8")), "eval_score": -0.99}
    path.write_text(json.dumps(tampered), encoding="utf-8")
    code, [row], _ = run_retire(repo, capsys, outcomes_dir)
    assert (code, row["action"]) == (1, "reject")
    assert "invalid retirement receipt" in row["reason"]


def test_negative_control_proves_live_retirement_and_blocks_all_controls(capsys, monkeypatch, tmp_path):
    summary_file = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_file))
    capsys.readouterr()
    code = gate.main(["--repo", str(ROOT), "negative-control"])
    out = capsys.readouterr().out
    assert code == 0
    rows = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
    retire_rows = [r for r in rows if r.get("action") == "retire"]
    assert len(retire_rows) == 1
    receipt = retire_rows[0]
    assert receipt["skill_id"] == "regressed"
    assert receipt["retirement"]["status"] == "retired"
    assert receipt["removed_files"] == ["rsi2/skills/regressed/BODY.md"]
    assert "| skill | regressed |" in summary_file.read_text(encoding="utf-8")
