"""Tests for scripts/trace_check.py (WB #295 — requirement traceability gate).

Run: python3 -m pytest tests/test_trace_check.py
Network-free: every case builds a small git repository under tmp_path.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import trace_check as tc

TESTS = """\
import pytest

def test_adds():
    assert 1 + 1 == 2

async def test_async():
    pass

def helper():
    pass

class TestGroup:
    def test_method(self):
        pass

class Helper:
    def test_hidden(self):
        pass
"""
REQUIREMENTS = "| ID | Requirement | Source |\n|---|---|---|\n| R1 | adds | brief |\n"
HEADER = "| ID | Criterion | Test | Commit | Verdict |\n|---|---|---|---|---|\n"


def git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@invalid",
         "-c", "commit.gpgsign=false", *args],
        check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "tests/test_demo.py").write_text(TESTS)
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "demo")
    return tmp_path


def row(repo, rid="R1", criterion="1 + 1 is 2", test="tests/test_demo.py::test_adds",
        commit=None, verdict="pass"):
    commit = git(repo, "rev-parse", "HEAD") if commit is None else commit
    return f"| {rid} | {criterion} | {test} | {commit} | {verdict} |\n"


def run(repo, verify, requirements=REQUIREMENTS, junit=None):
    (repo / "docs/REQUIREMENTS.md").write_text(requirements)
    (repo / "docs/VERIFY.md").write_text(verify)
    report = tc.check(repo, repo / "docs/REQUIREMENTS.md", repo / "docs/VERIFY.md", junit)
    kinds = [f["kind"] for f in report["findings"]]
    assert report["verdict"] == ("fail" if kinds else "pass")
    return report, kinds


# ---- the intact chain ---------------------------------------------------------------


def test_intact_chain_resolves_to_the_full_sha(repo):
    sha = git(repo, "rev-parse", "HEAD")
    report, kinds = run(repo, HEADER + row(repo, commit=f"`{sha[:7]}`",
                                           test="`tests/test_demo.py::test_adds`"))
    assert kinds == []
    assert report["requirements"] == 1
    assert report["chains"] == [{"id": "R1", "criterion": "1 + 1 is 2",
                                 "tests": ["tests/test_demo.py::test_adds"], "commit": sha}]


def test_several_tests_and_several_criteria(repo):
    verify = HEADER + row(repo, test="tests/test_demo.py::test_async, "
                                     "tests/test_demo.py::TestGroup::test_method") \
        + row(repo, criterion="again", verdict="PASS")
    report, kinds = run(repo, verify)
    assert kinds == []
    assert [len(c["tests"]) for c in report["chains"]] == [2, 1]


# ---- orphans and unverified rows ------------------------------------------------------


def test_requirement_without_verify_row(repo):
    report, kinds = run(repo, HEADER + row(repo), REQUIREMENTS + "| R2 | subtracts | brief |\n")
    assert kinds == ["orphan_requirement"]
    assert report["findings"][0]["id"] == "R2"


def test_verify_row_without_requirement(repo):
    report, kinds = run(repo, HEADER + row(repo) + row(repo, rid="R7"))
    assert kinds == ["orphan_verify"]
    assert [c["id"] for c in report["chains"]] == ["R1"]


def test_duplicate_requirement_id(repo):
    _, kinds = run(repo, HEADER + row(repo), REQUIREMENTS + "| R1 | other text | brief |\n")
    assert kinds == ["duplicate_id"]


@pytest.mark.parametrize("verdict", ["pending", "fail", "", "not passed", "bypass", "ok"])
def test_only_the_exact_word_pass_verifies(repo, verdict):
    report, kinds = run(repo, HEADER + row(repo, verdict=verdict))
    assert kinds == ["unverified"]
    assert report["chains"] == []


def test_one_failed_criterion_fails_the_requirement(repo):
    _, kinds = run(repo, HEADER + row(repo) + row(repo, criterion="b", verdict="fail"))
    assert kinds == ["unverified"]


@pytest.mark.parametrize("criterion", ["", "TBD", "-"])
def test_placeholder_criterion(repo, criterion):
    _, kinds = run(repo, HEADER + row(repo, criterion=criterion))
    assert kinds == ["unverified"]


# ---- broken test references ---------------------------------------------------------------


@pytest.mark.parametrize("ref", [
    "",
    "tests/test_demo.py",
    "tests/test_demo.py::test_gone",
    "tests/test_demo.py::helper",
    "tests/test_demo.py::test_method",
    "tests/test_demo.py::TestGroup",
    "tests/test_demo.py::Helper::test_hidden",
    "tests/test_demo.py::TestGone::test_method",
    "tests/test_missing.py::test_adds",
    "tests/demo.py::test_adds",
    "../{name}/tests/test_demo.py::test_adds",
    "{root}/tests/test_demo.py::test_adds",
])
def test_broken_test_reference(repo, ref):
    (repo / "tests/demo.py").write_text(TESTS)
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "not a test file name")
    ref = ref.format(name=repo.name, root=repo)
    _, kinds = run(repo, HEADER + row(repo, test=ref))
    assert kinds == ["broken_test"]


def test_every_listed_test_must_resolve(repo):
    _, kinds = run(repo, HEADER + row(repo, test="tests/test_demo.py::test_adds, "
                                                 "tests/test_demo.py::test_gone"))
    assert kinds == ["broken_test"]


@pytest.mark.parametrize("source", ["def test_adds(:\n", "def test_adds(): pass\n\0"])
def test_unparsable_test_file(repo, source):
    (repo / "tests/test_demo.py").write_text(source)
    _, kinds = run(repo, HEADER + row(repo))
    assert kinds == ["broken_test"]


def test_test_must_exist_in_the_named_commit(repo):
    before = git(repo, "rev-parse", "HEAD")
    (repo / "tests/test_demo.py").write_text(TESTS + "\ndef test_new():\n    pass\n")
    (repo / "tests/test_other.py").write_text(TESTS)
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "more tests")
    for ref in ("tests/test_demo.py::test_new", "tests/test_other.py::test_adds"):
        report, kinds = run(repo, HEADER + row(repo, test=ref, commit=before))
        assert kinds == ["broken_test"]
        assert before[:12] in report["findings"][0]["detail"]
        assert run(repo, HEADER + row(repo, test=ref))[1] == []


def test_test_removed_after_the_commit(repo):
    (repo / "tests/test_demo.py").write_text("def test_other():\n    pass\n")
    report, kinds = run(repo, HEADER + row(repo))
    assert kinds == ["broken_test"]
    assert "working tree" in report["findings"][0]["detail"]


# ---- broken commit references ----------------------------------------------------------------


@pytest.mark.parametrize("ref", ["", "HEAD", "main", "0" * 40, "abc123", "deadbeef"])
def test_broken_commit_reference(repo, ref):
    git(repo, "branch", "deadbeef")
    _, kinds = run(repo, HEADER + row(repo, commit=ref))
    assert kinds == ["broken_commit"]


def test_commit_must_be_reachable_from_head(repo):
    git(repo, "checkout", "-q", "-b", "side")
    git(repo, "commit", "-q", "--allow-empty", "-m", "side")
    side = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-q", "main")
    report, kinds = run(repo, HEADER + row(repo, commit=side))
    assert kinds == ["broken_commit"]
    assert "not reachable" in report["findings"][0]["detail"]


def test_a_blob_is_not_a_commit(repo):
    blob = git(repo, "rev-parse", "HEAD:tests/test_demo.py")
    assert run(repo, HEADER + row(repo, commit=blob))[1] == ["broken_commit"]


def test_hook_environment_does_not_redirect_git(repo, tmp_path_factory, monkeypatch):
    other = tmp_path_factory.mktemp("other")
    git(other, "init", "-q")
    verify = HEADER + row(repo)
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    assert run(repo, verify)[1] == []


# ---- documents that cannot be trusted ----------------------------------------------------------


@pytest.mark.parametrize("requirements", [
    "",
    "R1 adds numbers\n",
    "| ID | Requirement |\n|---|---|\n",
    "| Requirement |\n|---|\n| adds |\n",
    "| ID | Text |\n|---|---|\n| R1 | adds |\n",
    "```\n" + REQUIREMENTS + "```\n",
    "<!--\n" + REQUIREMENTS + "-->\n",
])
def test_no_requirements_is_a_failure(repo, requirements):
    _, kinds = run(repo, HEADER + row(repo), requirements)
    assert kinds[0] == "malformed"


@pytest.mark.parametrize("extra", [
    "R2 subtracts\n",
    "| R2 | subtracts |\n",
    "| | subtracts | brief |\n",
    "| - | - | - |\n",
    "\n| R2 | subtracts | brief |\n",
    "\n```\n| R2 | subtracts | brief |\n",
    "\n<!-- | R2 | subtracts | brief |\n",
    "\n| ID | Requirement | Source |\n| R2 | subtracts | brief |\n",
    "| R2 |  | brief |\n",
])
def test_a_damaged_row_is_reported_not_dropped(repo, extra):
    _, kinds = run(repo, HEADER + row(repo), REQUIREMENTS + extra)
    assert "malformed" in kinds


def test_missing_documents_and_undecodable_documents(repo):
    report = tc.check(repo, repo / "docs/NONE.md", repo / "docs/NONE.md")
    assert [f["kind"] for f in report["findings"]] == ["malformed", "malformed"]
    (repo / "docs/BAD.md").write_bytes(b"\xff\xfe\xff")
    report = tc.check(repo, repo / "docs/BAD.md", repo / "docs/BAD.md")
    assert [f["kind"] for f in report["findings"]] == ["malformed", "malformed"]


@pytest.mark.parametrize("fence", ["~~~~md\n~~~\n{}~~~~\n", "```\n~~~\n{}```\n",
                                   "```\n```md\n{}```\n"])
def test_only_a_matching_fence_ends_a_fenced_example(repo, fence):
    example = fence.format("| ID | Requirement |\n|---|---|\n| R9 | an example |\n")
    assert run(repo, HEADER + row(repo), example + "\n" + REQUIREMENTS)[1] == []


def test_tables_without_outer_pipes(repo):
    requirements = "ID | Requirement\n---|---\nR1 | adds\n"
    assert run(repo, HEADER + row(repo), requirements)[1] == []
    assert run(repo, HEADER + row(repo), requirements + "R2 | subtracts\n")[1] == [
        "orphan_requirement"]


def test_other_tables_headings_comments_and_escaped_pipes(repo):
    requirements = (
        "<!-- | R8 | hidden | x | -->\n"
        "| File | Place |\n|---|---|\n| report | docs |\n\n"
        "Requirements\n---\n" + REQUIREMENTS + "\ntrailing text\n")
    report, kinds = run(repo, HEADER + row(repo, criterion=r"a \| b"), requirements)
    assert kinds == []
    assert report["requirements"] == 1
    assert report["chains"][0]["criterion"] == "a | b"


# ---- JUnit evidence ---------------------------------------------------------------------------------


def junit(repo, cases):
    path = repo / "report.xml"
    path.write_text("<testsuites><testsuite>" + "".join(
        f'<testcase classname="{classname}" name="{name}">{body}</testcase>'
        for classname, name, body in cases) + "</testsuite></testsuites>")
    return path


def test_junit_pass_counts_every_parameter(repo):
    verify = HEADER + row(repo, test="tests/test_demo.py::test_adds, "
                                     "tests/test_demo.py::TestGroup::test_method")
    method = ("tests.test_demo.TestGroup", "test_method", "<system-out>x</system-out>")
    good = [("tests.test_demo", "test_adds[1]", ""), ("tests.test_demo", "test_adds[2]", ""), method]
    report, kinds = run(repo, verify, junit=junit(repo, good))
    assert (kinds, report["junit"]) == ([], str(repo / "report.xml"))
    good[1] = ("tests.test_demo", "test_adds[2]", "<failure/>")
    assert run(repo, verify, junit=junit(repo, good))[1] == ["unverified"]


@pytest.mark.parametrize("cases", [
    [],
    [("tests.test_demo", "test_adds", "<skipped/>")],
    [("tests.test_demo", "test_adds", "<error/>")],
    [("tests.test_demo", "test_adds", "<failure/>")],
    [("tests.other", "test_adds", "")],
])
def test_junit_without_a_pass_overrules_the_verdict(repo, cases):
    report, kinds = run(repo, HEADER + row(repo), junit=junit(repo, cases))
    assert kinds == ["unverified"]
    assert report["chains"] == []


def test_undefined_test_is_reported_once_with_a_junit_report(repo):
    verify = HEADER + row(repo, test="tests/test_demo.py::test_gone")
    assert run(repo, verify, junit=junit(repo, []))[1] == ["broken_test"]


def test_unreadable_junit_report_fails(repo):
    (repo / "broken.xml").write_text("<testsuites>")
    assert run(repo, HEADER + row(repo), junit=repo / "broken.xml")[1] == ["malformed"]
    assert run(repo, HEADER + row(repo), junit=repo / "none.xml")[1] == ["malformed"]


def test_junit_names_match_a_real_pytest_report(repo):
    report = repo / "report.xml"
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir",
                    str(repo), "tests", f"--junitxml={report}", "-k", "adds or method"],
                   cwd=repo, check=True, capture_output=True)
    verify = HEADER + row(repo, test="tests/test_demo.py::test_adds, "
                                     "tests/test_demo.py::TestGroup::test_method")
    assert run(repo, verify, junit=report)[1] == []


# ---- CLI and negative control ---------------------------------------------------------------------------


def test_script_exits_nonzero_when_nothing_can_be_traced(repo):
    done = subprocess.run([sys.executable, tc.__file__, "--root", str(repo)], capture_output=True)
    assert done.returncode == 1
    assert json.loads(done.stdout)["verdict"] == "fail"


def test_cli_exit_codes(repo, capsys):
    run(repo, HEADER + row(repo))
    assert tc.main(["--root", str(repo)]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "pass"
    run(repo, HEADER + row(repo, verdict="pending"))
    assert tc.main(["--root", str(repo)]) == 1
    assert json.loads(capsys.readouterr().out)["verdict"] == "fail"


def test_negative_control_passes_and_notices_a_gate_that_lets_everything_through(
        monkeypatch, capsys):
    assert tc.main(["--negative-control"]) == 0
    assert json.loads(capsys.readouterr().out)["gate_caught"] is True
    monkeypatch.setattr(tc, "check", lambda *args: {"findings": []})
    assert tc.main(["--negative-control"]) == 1
    assert json.loads(capsys.readouterr().out)["gate_caught"] is False
