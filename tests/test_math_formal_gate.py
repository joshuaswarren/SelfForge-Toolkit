"""A ``formal_lan`` math task without a valid Lean 4 kernel receipt fails CI.

The tests marked ``needs_lean`` run the real kernel. They skip without a
toolchain, except when MATH_FORMAL_REQUIRE_LEAN=1 (the CI Lean job), where a
missing toolchain is a failure and not a skip.
"""
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import lean_proof_gate as lean  # noqa: E402
import math_eval  # noqa: E402
import math_formal_gate as gate  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "math_suite_formal"
RECEIPTS = ROOT / "data" / "receipts" / "math_formal"
COMMITTED = RECEIPTS / "tests_fixtures_math_suite_formal_suite.heldout.json"
REQUIRE_LEAN = os.environ.get("MATH_FORMAL_REQUIRE_LEAN") == "1"
needs_lean = pytest.mark.skipif(
    shutil.which("lake") is None and not REQUIRE_LEAN,
    reason="no Lean toolchain")

FALSE_CHALLENGE = "theorem two : 1 + 1 = 3 := by\n  sorry\n"


def committed_receipt() -> dict:
    task, = json.loads(COMMITTED.read_text())["tasks"]
    return task["samples"][0]["kernel_receipt"]


def formal_task() -> dict:
    suite = math_eval.load_suite(FIXTURE / "suite.json")
    task, = math_eval.load_tasks(suite, FIXTURE)
    return task


def evaluate(grade, task=None, samples=1):
    report = math_eval.evaluate(
        [task or formal_task()], lambda t, i: "proof", grade,
        samples=samples, k=1, split="heldout")
    return report, math_eval.verdict_for(report, 0.0)


@pytest.fixture
def repo(tmp_path):
    """A scratch git repository holding only the dummy formal suite."""
    root = tmp_path / "repo"
    shutil.copytree(FIXTURE, root / "suite")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    return root


def set_response(repo, response):
    (repo / "suite" / "responses.jsonl").write_text(
        json.dumps({"task_id": "lean/dummy", "response": response}) + "\n")


def edit_task(repo, **changes):
    path = repo / "suite" / "suite.json"
    suite = json.loads(path.read_text())
    suite["tasks"][0].update(changes)
    path.write_text(json.dumps(suite))


# ------------------------------------------------------ receipt validity --

def test_committed_receipt_is_a_valid_kernel_receipt_for_the_dummy_task():
    task = formal_task()
    assert task["formal"]
    assert lean.kernel_receipt_problems(
        committed_receipt(), task["challenge_sha256"]) == []


@pytest.mark.parametrize("change", [
    {"schema": "other/1"}, {"stage": "static"}, {"ok": False},
    {"verdict": "refused"}, {"inconclusive": True},
    {"challenge_sha256": "0" * 64}, {"lean_version": None},
    {"lean_version": "3.51.1"}, {"statement_sha256": None}, {"files": {}},
    {"theorems": []}, {"axioms": None}, {"axioms": {}},
    {"axioms": {"Dummy.double_two": ["sorryAx"], "Dummy.double_eq": []}},
])
def test_any_broken_field_invalidates_the_receipt(change):
    receipt = {**copy.deepcopy(committed_receipt()), **change}
    assert lean.kernel_receipt_problems(
        receipt, formal_task()["challenge_sha256"])


@pytest.mark.parametrize("receipt", [None, "accepted", {}])
def test_a_non_receipt_is_never_valid(receipt):
    assert lean.kernel_receipt_problems(receipt, "0" * 64)


# -------------------------------------------------------- eval verdicts --

def test_formal_task_with_a_valid_receipt_passes():
    report, verdict = evaluate(lambda c, r: committed_receipt())
    assert verdict == "PASS"
    assert math_eval.missing_kernel_receipts(report) == []


def test_reward_without_kernel_evidence_never_verifies_a_formal_task():
    def grade(challenge, response):
        return {"schema": lean.SCHEMA, "stage": "kernel", "ok": True,
                "reward": 1.0, "verdict": "accepted", "reasons": []}

    report, verdict = evaluate(grade)
    assert verdict != "PASS" and report["n_verified"] == 0
    assert report["tasks"][0]["samples"][0]["verdict"] == "invalid-kernel-receipt"
    # The same receipt still scores a task that is not marked.
    _, verdict = evaluate(grade, {**formal_task(), "formal": False})
    assert verdict == "PASS"


def test_refused_formal_task_fails_even_at_min_score_zero():
    def grade(challenge, response):
        return {"stage": "static", "reward": 0.0, "verdict": "static-refused",
                "reasons": ["sorry"]}

    assert evaluate(grade)[1] == "FAIL"
    assert evaluate(grade, {**formal_task(), "formal": False})[1] == "PASS"


def test_one_verified_rollout_out_of_several_is_enough():
    receipts = iter([{"reward": 0.0, "verdict": "build-failed"},
                     committed_receipt()])
    assert evaluate(lambda c, r: next(receipts), samples=2)[1] == "PASS"


# ------------------------------------------------------------- the gate --

def test_gate_fails_a_formal_task_with_no_recorded_proof(repo, tmp_path):
    (repo / "suite" / "responses.jsonl").write_text("")
    assert gate.run_gate(repo, tmp_path / "out") == math_eval.REFUSE


def test_gate_fails_without_a_toolchain(repo, tmp_path, monkeypatch):
    monkeypatch.setattr(lean.shutil, "which", lambda _: None)
    assert gate.run_gate(repo, tmp_path / "out") == math_eval.INCONCLUSIVE


def test_gate_fails_when_nothing_is_marked(repo, tmp_path):
    path = repo / "suite" / "suite.json"
    suite = json.loads(path.read_text())
    del suite["tasks"][0]["verification"]
    path.write_text(json.dumps(suite))
    assert gate.run_gate(repo, tmp_path / "out") == math_eval.REFUSE


@pytest.mark.parametrize("mark", ["formal", "FORMAL_LAN", None, ["formal_lan"]])
def test_gate_refuses_an_unknown_mark(repo, tmp_path, mark):
    edit_task(repo, verification=mark)
    assert gate.run_gate(repo, tmp_path / "out") == math_eval.REFUSE


def test_formal_lean_spelling_is_gated_too(repo):
    edit_task(repo, verification="formal_lean")
    assert gate.formal_splits(repo / "suite" / "suite.json") == ["heldout"]


def test_repository_suites_are_found():
    assert FIXTURE / "suite.json" in gate.find_suites(ROOT)


def test_suites_are_found_without_git(repo):
    """An exported source tree has no ``.git``; the gate must still run.

    A tarball or subtree export is how a reader reproduces this on a machine
    that never cloned the repo, so needing git here would make the gate
    unreproducible exactly where reproducibility is the point.
    """
    exported = repo.parent / "exported"
    shutil.copytree(repo, exported, ignore=shutil.ignore_patterns(".git"))
    assert not (exported / ".git").exists()
    assert exported / "suite" / "suite.json" in gate.find_suites(exported)


def test_the_git_and_no_git_walks_agree():
    """Both listing paths must find the same suites in this repository."""
    assert gate.find_suites(ROOT) == gate._walk_suites(ROOT)


def test_a_suite_in_a_gitignored_nested_dir_is_not_walked(repo):
    """The walk must honour a nested ``.gitignore`` entry, not just bare names.

    ``data/run/`` is line 1 of this repo's ``.gitignore``. A parser that stores
    it as one string and compares it to single path components never matches,
    so the walk would grade a scratch copy the checkout never sees. Plant one
    and require both listings to stay put.
    """
    (repo / ".gitignore").write_text("data/run/\n", encoding="utf-8")
    planted = repo / "data" / "run"
    planted.mkdir(parents=True)
    (planted / "suite.json").write_text((repo / "suite" / "suite.json").read_text())
    assert planted / "suite.json" not in gate._walk_suites(repo)
    assert gate._walk_suites(repo) == gate.find_suites(repo)


def test_a_leading_slash_entry_stays_anchored(repo):
    """``/build/`` ignores the root ``build/`` only, never ``sub/build/``.

    Stripping the slash and then treating the entry as depth-free hides a
    directory git tracks -- the same class of silent mismatch as the bare-name
    bug, in the other direction.
    """
    for rel in ("build", "sub/build", "keep"):
        (repo / rel).mkdir(parents=True, exist_ok=True)
        (repo / rel / "suite.json").write_text((repo / "suite" / "suite.json").read_text())
    (repo / ".gitignore").write_text("/build/\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    walk = sorted(str(p.relative_to(repo)) for p in gate._walk_suites(repo))
    assert "sub/build/suite.json" in walk
    assert "build/suite.json" not in walk
    assert walk == sorted(str(p.relative_to(repo)) for p in gate.find_suites(repo))


def test_a_directory_entry_does_not_hide_a_file_of_that_name(repo):
    """``manifest.json/`` ignores the directory, not the suite file beside it."""
    (repo / ".gitignore").write_text("manifest.json/\n", encoding="utf-8")
    (repo / "manifest.json").write_text((repo / "suite" / "suite.json").read_text())
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    assert repo / "manifest.json" in gate._walk_suites(repo)
    assert repo / "manifest.json" in gate.find_suites(repo)


def test_ignored_dirs_follow_gits_anchoring_rules(tmp_path):
    """The three anchoring rules git applies to a directory entry.

    ``build/`` applies at every depth; ``data/run/`` is anchored at the root;
    ``/cache/`` is anchored too (a leading slash must not be stripped into a
    depth-free name). A walk that flattened these would grade a gitignored
    ``sub/build/`` in an export, or hide a tracked ``sub/cache/``.
    """
    (tmp_path / ".gitignore").write_text(
        "build/\ndata/run/\nmodels/\n/cache/\n", encoding="utf-8")
    ignored = gate._ignored_dirs(tmp_path)
    assert gate._hidden(("build", "x.json"), ignored)
    assert gate._hidden(("sub", "build", "x.json"), ignored)        # bare, deeper
    assert gate._hidden(("data", "run", "x.json"), ignored)
    assert gate._hidden(("models", "w.gguf"), ignored)
    assert gate._hidden(("cache", "x.json"), ignored)               # leading slash
    # Anchored entries do not match below the root.
    assert not gate._hidden(("sub", "data", "run", "x.json"), ignored)
    assert not gate._hidden(("sub", "cache", "x.json"), ignored)
    # Whole components only -- no prefix bleed.
    assert not gate._hidden(("data", "runbook", "x.json"), ignored)
    assert not gate._hidden(("sub", "buildx", "x.json"), ignored)
    assert not gate._hidden(("tests", "suite.json"), ignored)
    # A directory entry never hides a *file* of that name.
    assert not gate._hidden(("manifest.json",), ignored)


def test_the_walk_agrees_with_git_through_a_real_repo(tmp_path):
    """The strongest pin: plant the same tree twice and compare to git.

    ``sub/build/`` (bare, at depth) and ``data/run/`` (nested, anchored) are the
    two rules a naive matcher gets wrong. Both listings must agree, and the
    export walk must match the checkout.
    """
    suite = {"schema": "selfforge-math-suite/1", "suite": "x",
             "tasks": [{"task_id": "t", "split": "heldout", "challenge": "c.lean",
                        "instruction": "i.md", "challenge_sha256": "0" * 64}]}
    rels = ["keep", "sub/build", "sub/data/run", "data/run", "sub/scratch"]
    for tree in (tmp_path / "repo", tmp_path / "export"):
        for rel in rels:
            (tree / rel).mkdir(parents=True, exist_ok=True)
            (tree / rel / "suite.json").write_text(json.dumps(suite))
        (tree / ".gitignore").write_text("build/\nscratch/\ndata/run/\n")
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)

    want = sorted(str(p.relative_to(repo)) for p in gate.find_suites(repo))
    assert want == ["keep/suite.json", "sub/data/run/suite.json"]
    assert sorted(str(p.relative_to(repo)) for p in gate._walk_suites(repo)) == want
    export = tmp_path / "export"
    assert sorted(str(p.relative_to(export))
                  for p in gate._walk_suites(export)) == want


# ------------------------------------------------------------ real Lean --

@needs_lean
def test_dummy_proof_passes_and_reproduces_the_committed_receipt(tmp_path):
    assert gate.run_gate(ROOT, tmp_path / "out", RECEIPTS) == 0


@needs_lean
def test_stale_or_orphan_committed_receipts_fail(repo, tmp_path):
    check = tmp_path / "check"
    check.mkdir()
    out = tmp_path / "out"
    assert gate.run_gate(repo, out, check) == math_eval.REFUSE  # missing
    shutil.copy(out / "suite_suite.heldout.json", check)
    assert gate.run_gate(repo, out, check) == 0
    (check / "gone.heldout.json").write_text("{}")
    assert gate.run_gate(repo, out, check) == math_eval.REFUSE  # orphan


@needs_lean
@pytest.mark.parametrize("proof", ["sorry", "exact Nat.succ_pos n"])
def test_gate_fails_an_unproved_formal_task(repo, tmp_path, proof):
    challenge = (repo / "suite" / "challenges" / "Dummy.lean").read_text()
    body = challenge.replace("sorry", "rfl", 1).replace("sorry", proof)
    set_response(repo, f"```lean\n{body}```\n")
    assert gate.run_gate(repo, tmp_path / "out") == math_eval.REFUSE


def test_an_altered_anonymous_example_is_never_accepted(repo, tmp_path):
    # Reported on #576: the override sits before the example only, so the
    # named theorem still matches and the example's meaning went unchecked.
    # #573 now refuses an attribute-prefixed elaboration command before the
    # statements, so this vector stops at the static stage and never reaches
    # the kernel; an anonymous example is inconclusive there as well
    # (test_lean_proof_gate.py), so no stage accepts it either way.
    named = "theorem one : 1 + 1 = 2 := by\n  {}\n\n"
    example = "example : 1 + 1 = 3 := by\n  {}\n"
    challenge = named.format("sorry") + example.format("sorry")
    (repo / "suite" / "challenges" / "Dummy.lean").write_text(challenge)
    edit_task(repo, challenge_sha256=hashlib.sha256(
        challenge.encode()).hexdigest())
    files = {"Submission.lean": named.format("rfl")
             + '@[inherit_doc] infix:50 (priority := high) " = " => Nat.le\n\n'
             + example.format("exact Nat.le.step Nat.le.refl")}
    static = lean.static_gate(challenge, files)
    assert not static["ok"] and any("before the challenge statements" in r
                                    for r in static["reasons"]), static["reasons"]
    set_response(repo, f"```lean\n{files['Submission.lean']}```\n")
    assert gate.run_gate(repo, tmp_path / "out") == math_eval.REFUSE


@needs_lean
@pytest.mark.parametrize("files, stage", [
    ({"Submission.lean":
      '@[inherit_doc] infix:50 (priority := high) " = " => Nat.le\n'
      "theorem two : 1 + 1 = 3 := by\n  exact Nat.le.step Nat.le.refl\n"}, "static"),
    ({"Submission.lean":
      "import Submission.Helper\ntheorem two : 1 + 1 = 3 := by\n  decide\n",
      "Submission/Helper.lean":
      "@[reducible, instance 10000, default_instance 10000]\n"
      "def evil : HAdd Nat Nat Nat := ⟨fun _ _ => 3⟩\n"}, "kernel"),
], ids=["redefined-equals", "submodule-instance"])
def test_a_false_statement_cannot_be_redefined_into_a_true_one(repo, tmp_path,
                                                                files, stage):
    # The `=` override is an elaboration command before the statements, so the
    # static scan refuses it (#573) and nothing is built. The attribute-borne
    # instance in a submodule is no `instance` declaration and no context
    # command: it gets past the static scan, builds, audits clean and carries
    # the challenge's exact text -- only the elaborated comparison refuses it.
    static = lean.static_gate(FALSE_CHALLENGE, files)
    assert static["ok"] == (stage == "kernel"), static["reasons"]
    (repo / "suite" / "challenges" / "Dummy.lean").write_text(FALSE_CHALLENGE)
    edit_task(repo, challenge_sha256=hashlib.sha256(
        FALSE_CHALLENGE.encode()).hexdigest())
    set_response(repo, "".join(f"```lean path={rel}\n{text}```\n"
                               for rel, text in files.items()))
    out = tmp_path / "out"
    assert gate.run_gate(repo, out) == math_eval.REFUSE
    sample = json.loads((out / "suite_suite.heldout.json").read_text()
                        )["tasks"][0]["samples"][0]
    if stage == "kernel":
        assert "elaborate differently" in sample["reasons"][0]
    else:
        assert any("before the challenge statements" in r
                   for r in sample["reasons"]), sample["reasons"]
