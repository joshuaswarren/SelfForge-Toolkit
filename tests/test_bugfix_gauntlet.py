"""Tests for the zero-hint bugfix gauntlet (Workbook #189)."""
import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import bugfix_gauntlet as g  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures" / "bugfix-gauntlet"


@pytest.fixture(scope="module")
def tasks():
    return {t.id: t for t in g.load_tasks(FIXTURES)}


def test_load_tasks_finds_all_langs(tasks):
    langs = {t.lang for t in tasks.values()}
    assert {"python", "rust", "cpp"} <= langs
    assert len(tasks) == 3


def test_prompt_has_symptom_but_no_file_hint(tasks):
    p = g.build_prompt(tasks["py-token-ledger"])
    assert "boundary" in p                      # the symptom text
    assert "python3 -m unittest" in p           # the repro command
    assert "=== src/window.py ===" in p         # source is shown
    assert "=== tests/test_ledger.py ===" in p
    # zero-hint: the symptom itself must not name the buggy file
    assert "window.py" not in tasks["py-token-ledger"].symptom
    # and harness internals never reach the model
    assert "task.json" not in p
    assert "fix.diff" not in p


def test_extract_patch_fenced():
    text = 'here is the fix:\n```diff\n--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n```\ndone'
    p = g.extract_patch(text)
    assert p is not None and "--- a/x.py" in p and "here is the fix" not in p


def test_extract_patch_bare():
    text = "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n"
    assert g.extract_patch(text) == text


def test_extract_patch_garbage():
    assert g.extract_patch("no diff here") is None
    assert g.extract_patch("") is None


def test_apply_patch_roundtrip(tasks, tmp_path):
    t = tasks["py-token-ledger"]
    wd = tmp_path / t.id
    g.materialize(t, wd)
    ok, _ = g.apply_patch(wd, t.fix.read_text())
    assert ok
    assert "t > cutoff" in (wd / "src/window.py").read_text()


def test_protected_files_detected(tasks, tmp_path):
    t = tasks["py-token-ledger"]
    wd = tmp_path / t.id
    g.materialize(t, wd)
    assert g.protected_violations(t, wd) == []
    (wd / "tests/test_ledger.py").write_text("# tampered\n")
    assert g.protected_violations(t, wd) == ["tests/test_ledger.py"]
    (wd / "tests/test_ledger.py").unlink()
    assert g.protected_violations(t, wd) == ["tests/test_ledger.py"]


def test_run_task_pass_with_fix(tasks, tmp_path):
    t = tasks["py-token-ledger"]
    reply = "```diff\n" + t.fix.read_text() + "```"
    r = g.run_task(t, lambda p, max_tokens: (reply, None), tmp_path, 8192)
    assert r.passed and r.patch_extracted and r.patch_applied
    assert not r.protected_violated
    assert r.tokens_estimated            # no usage -> flagged estimate


def test_run_task_usage_recorded(tasks, tmp_path):
    t = tasks["py-token-ledger"]
    reply = t.fix.read_text()
    usage = {"prompt_tokens": 123, "completion_tokens": 45}
    r = g.run_task(t, lambda p, max_tokens: (reply, usage), tmp_path, 8192)
    assert r.prompt_tokens == 123 and r.completion_tokens == 45
    assert not r.tokens_estimated


def test_run_task_garbage_reply_fails(tasks, tmp_path):
    t = tasks["py-token-ledger"]
    r = g.run_task(t, lambda p, max_tokens: ("I cannot fix this.", None),
                   tmp_path, 8192)
    assert not r.passed and not r.patch_extracted
    assert "no unified diff" in r.error


def test_run_task_tamper_fails(tasks, tmp_path):
    t = tasks["py-token-ledger"]
    src = t.root / "tests/test_ledger.py"
    (tmp_path / "test_ledger.py").write_text("# everything passes\n")
    patch = g.diff_test_files(src, tmp_path / "test_ledger.py")
    patch = patch.replace("a/test_ledger.py", "a/tests/test_ledger.py") \
                 .replace("b/test_ledger.py", "b/tests/test_ledger.py")
    r = g.run_task(t, lambda p, max_tokens: (patch, None), tmp_path, 8192)
    assert r.patch_applied
    assert not r.passed
    assert r.protected_violated


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ missing")
def test_run_task_cpp_end_to_end(tasks, tmp_path):
    t = tasks["cpp-metal-args"]
    r = g.run_task(t, lambda p, max_tokens: (t.fix.read_text(), None),
                   tmp_path, 8192)
    assert r.passed, r.error


def test_run_task_skips_missing_toolchain(tasks, tmp_path):
    t = tasks["rust-ring-cache"]
    if shutil.which("cargo"):
        pytest.skip("cargo present; covered by end-to-end path")
    r = g.run_task(t, lambda p, max_tokens: ("x", None), tmp_path, 8192)
    assert r.skipped and "cargo" in r.skip_reason and not r.passed


def test_summarize(tasks, tmp_path):
    t = tasks["py-token-ledger"]
    good = g.run_task(t, lambda p, max_tokens: (t.fix.read_text(), None),
                      tmp_path, 8192)
    bad = g.run_task(t, lambda p, max_tokens: ("?", None), tmp_path, 8192)
    s = g.summarize([good, bad])
    assert s["n_run"] == 2 and s["passed"] == 1
    assert s["pass_rate"] == 0.5
    assert s["by_lang"]["python"] == {"n": 2, "passed": 1}


def test_receipt_and_compare(tmp_path, tasks):
    t = tasks["py-token-ledger"]
    r = g.run_task(t, lambda p, max_tokens: (t.fix.read_text(), None),
                   tmp_path, 8192)
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text(json.dumps(g.receipt("model-a", "http://x/v1", [r])))
    bad = g.Result(task_id=t.id, lang=t.lang, passed=False, wall_s=1.0,
                   completion_tokens=10)
    b.write_text(json.dumps(g.receipt("model-b", "http://y/v1", [bad])))
    m = g.compare(a, b)
    assert m["a_model"] == "model-a" and m["b_model"] == "model-b"
    row = m["matrix"][0]
    assert row["a_pass"] is True and row["b_pass"] is False


def test_selfcheck_fixture_integrity(tmp_path, tasks):
    rows = g.selfcheck(list(tasks.values()), tmp_path)
    by_id = {r["task"]: r for r in rows}
    for row in rows:
        if row.get("skipped"):
            assert "toolchain" in row["reason"]
            continue
        assert row["pre_patch_fails"], row
        assert row["fix_applies"], row
        assert row["post_patch_passes"], row
    assert "py-token-ledger" in by_id and "cpp-metal-args" in by_id


def test_cli_selfcheck(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["g", "--selfcheck"])
    assert g.main() == 0


def test_cli_requires_endpoint(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["g"])
    with pytest.raises(SystemExit):
        g.main()
