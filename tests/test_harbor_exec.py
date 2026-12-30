"""Tests for scripts/harbor_exec.py: the real FineEnvs/Harbor
test-execution verify= plug-in.

The unit half pins artifact extraction, patch application, diff similarity
and bundle/limits resolution. The real-execution half runs the fixture
bundles through the actual userns+chroot sandbox: real verify.py /
pytest subprocesses, real reward.txt, zero fakes.
"""
import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import harbor_exec as he


FIXTURE = Path(__file__).parent / "fixtures" / "harbor"

EQ_TASK = {"task_id": "equivalence_tests/eq-add", "family":
           "equivalence_tests",
           "verifier": {"kind": "harbor",
                        "reward_kinds": ["test_execution"]}}
PATCH_TASK = {"task_id": "pr_runtime/patch-cfg", "family": "pr_runtime",
              "verifier": {"kind": "harbor",
                           "reward_kinds": ["test_execution",
                                            "diff_similarity"]}}
HANG_TASK = {"task_id": "pr_runtime/hang-task", "family": "pr_runtime",
             "verifier": {"kind": "harbor",
                          "reward_kinds": ["test_execution"]}}

GOOD_PATCH = """--- a/config.txt
+++ b/config.txt
@@ -1 +1 @@
-mode = broken
+mode = fixed
"""

GOOD_CODE = """```python
def reference_add(a, b):
    return a + b


def add(a, b):
    return a + b
```
"""


# ---------------- bundle + limits ----------------

def test_bundle_dir_resolves_task_leaf():
    b = he.bundle_dir(FIXTURE, EQ_TASK)
    assert b.name == "eq-add"
    assert (b / "tests").is_dir()


def test_bundle_dir_missing_raises_ungradable():
    with pytest.raises(he.UngradableTask):
        he.bundle_dir(FIXTURE, {"task_id": "x/nope",
                                "verifier": {"kind": "harbor"}})


def test_task_limits_from_task_toml():
    lim = he.task_limits(he.bundle_dir(FIXTURE, EQ_TASK))
    assert lim["verifier_timeout"] == 30
    assert lim["memory_mb"] == 512
    hang = he.task_limits(he.bundle_dir(FIXTURE, HANG_TASK))
    assert hang["verifier_timeout"] == 3


# ---------------- artifact extraction ----------------

def test_extract_fenced_diff():
    a = he.extract_artifacts("Here is the fix\n```diff\n" + GOOD_PATCH
                             + "```\n")
    assert a["patch"] is not None and "+mode = fixed" in a["patch"]


def test_extract_raw_unfenced_diff():
    a = he.extract_artifacts(GOOD_PATCH)
    assert a["patch"] is not None


def test_extract_path_tagged_files():
    resp = ("```python path=src/foo.py\nprint(1)\n```\n"
            "```python file=bar.py\nprint(2)\n```")
    a = he.extract_artifacts(resp)
    assert a["patch"] is None
    assert set(a["files"]) == {"src/foo.py", "bar.py"}


def test_extract_prose_only_has_no_artifacts():
    a = he.extract_artifacts("I would fix it like this...")
    assert a["patch"] is None and a["files"] == {}


# ---------------- patch application ----------------

def test_apply_patch_mode(tmp_path):
    (tmp_path / "config.txt").write_text("mode = broken\n")
    out = he.apply_artifacts(
        tmp_path, {"patch": GOOD_PATCH, "files": {}})
    assert out["applied"] and "fixed" in (tmp_path / "config.txt").read_text()


def test_unappliable_patch_is_fail_not_ungradable(tmp_path):
    out = he.apply_artifacts(
        tmp_path, {"patch": GOOD_PATCH, "files": {}}, GOOD_PATCH)
    assert out["applied"] is False
    assert out["mode"] == "patch"


def test_file_write_rejects_path_escape(tmp_path):
    out = he.apply_artifacts(
        tmp_path, {"patch": None,
                   "files": {"../../etc/evil.py": "x=1\n"}})
    assert out["applied"] is False


def test_single_py_overwrite(tmp_path):
    (tmp_path / "task_module.py").write_text("stub\n")
    out = he.apply_artifacts(tmp_path, {"patch": None, "files": {}},
                             GOOD_CODE)
    assert out["applied"] and out["mode"] == "overwrite"
    assert "def add" in (tmp_path / "task_module.py").read_text()


# ---------------- diff similarity ----------------

def test_diff_similarity_identical_is_one():
    sol = (FIXTURE / "tasks/patch-cfg/solution/patch.diff").read_text()
    assert he.diff_similarity(GOOD_PATCH, sol) == 1.0


def test_diff_similarity_different_is_low():
    sol = (FIXTURE / "tasks/patch-cfg/solution/patch.diff").read_text()
    other = GOOD_PATCH.replace("fixed", "different-thing-entirely")
    assert he.diff_similarity(other, sol) < 0.95


# ---------------- real execution (userns sandbox) ----------------

needs_ns = pytest.mark.skipif(
    shutil.which("unshare") is None or not he.namespaces_available(),
    reason="user+mount namespaces unavailable")


@needs_ns
def test_real_grade_passing_patch():
    g = he.harbor_verify(FIXTURE, PATCH_TASK, GOOD_PATCH)
    assert g.reward == 1.0
    assert g.detail["applied"]["applied"]
    assert g.detail["shape"] == "verifier"


@needs_ns
def test_real_grade_failing_patch():
    bad = GOOD_PATCH.replace("+mode = fixed", "+mode = stillbroken")
    g = he.harbor_verify(FIXTURE, PATCH_TASK, bad)
    assert g.reward == 0.0
    assert g.detail["applied"]["applied"]


@needs_ns
def test_real_grade_unapplied_patch_is_zero_not_ungradable():
    g = he.harbor_verify(FIXTURE, PATCH_TASK, "no diff here at all")
    assert g.reward == 0.0
    assert g.detail["applied"]["applied"] is False


@needs_ns
def test_real_grade_pytest_style_correct_code():
    g = he.harbor_verify(FIXTURE, EQ_TASK, GOOD_CODE)
    assert g.reward == 1.0
    assert g.detail["shape"] == "pytest"


@needs_ns
def test_real_grade_pytest_style_wrong_code():
    wrong = GOOD_CODE.replace("def add(a, b):\n    return a + b",
                              "def add(a, b):\n    return a - b")
    g = he.harbor_verify(FIXTURE, EQ_TASK, wrong)
    assert g.reward == 0.0


@needs_ns
def test_diff_similarity_reported_on_two_kind_task():
    g = he.harbor_verify(FIXTURE, PATCH_TASK, GOOD_PATCH)
    assert g.detail.get("diff_similarity") == 1.0


@needs_ns
def test_verifier_timeout_kills_hang():
    appliable = ("--- a/config.txt\n+++ b/config.txt\n"
                 "@@ -1 +1 @@\n-x = 1\n+x = 2\n")
    g = he.harbor_verify(FIXTURE, HANG_TASK, appliable)
    assert g.reward == 0.0
    assert g.detail.get("timeout") is True


@needs_ns
def test_missing_bundle_raises_ungradable():
    with pytest.raises(he.UngradableTask):
        he.harbor_verify(FIXTURE,
                         {"task_id": "multiharness/nothing",
                          "verifier": {"kind": "harbor",
                                       "reward_kinds": ["test_execution"]}},
                         GOOD_CODE)


# ---------------- verify= adapter ----------------

@needs_ns
def test_make_verify_returns_float_and_records():
    rec = []
    fn = he.make_verify(FIXTURE, record=rec)
    r = fn(PATCH_TASK, GOOD_PATCH)
    assert isinstance(r, float) and r == 1.0
    assert rec and rec[0]["task_id"] == "pr_runtime/patch-cfg"


# ---------------- gen6_rl_dryrun --grader harbor ----------------

@needs_ns
def test_dryrun_harbor_grader_end_to_end(tmp_path, capsys):
    """The Stage-2 dry-run with --grader harbor: fixture bundles graded by
    the real sandboxed verifiers, zero ungradable, smoke passes."""
    import gen6_rl_dryrun as dr

    recs = []
    for tid, fam in (("equivalence_tests/eq-add", "equivalence_tests"),
                     ("pr_runtime/patch-cfg", "pr_runtime")):
        recs.append({
            "schema": "gen5-task/1", "task_id": tid, "family": fam,
            "split": "train", "difficulty": "medium", "validated": True,
            "source": "fixture",
            "prompt": [{"role": "user", "content": tid}],
            "verifier": {"kind": "harbor",
                         "reward_kinds": ["test_execution"]},
            "rollouts": {"n": 4}})
    p = tmp_path / "rl_prompts.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    assert dr.main(["--prompts", str(p), "--grader", "harbor",
                    "--harbor-root", str(FIXTURE)]) == 0
    out = capsys.readouterr().out
    rep = json.loads(out[out.rindex("\n{") + 1:])
    assert rep["grader"] == "harbor"
    assert rep["harbor_graded"] > 0
    assert rep["ungradable"] == 0
    assert rep["ok"] is True
