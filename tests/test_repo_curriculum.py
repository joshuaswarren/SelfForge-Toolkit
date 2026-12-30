"""Repo-as-curriculum slicer: five formats, kernel granularity, and the joint long/short mix (WB #347)."""
from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import repo_curriculum as rc  # noqa: E402

DIFF = """diff --git a/mix.cu b/mix.cu
index 1111111..2222222 100644
--- a/mix.cu
+++ b/mix.cu
@@ -1,4 +1,5 @@
 __global__ void mix(float *x, int n) {
-    x[0] = 0;
+    for (int i = 0; i < n; i++)
+        x[i] = 0;
 }
+// tail comment
diff --git a/readme.md b/readme.md
index 3333333..4444444 100644
--- a/readme.md
+++ b/readme.md
@@ -1 +1 @@
-old words
+new words
"""

DEL = """diff --git a/old.py b/old.py
index 5555555..0000000 100644
--- a/old.py
+++ /dev/null
@@ -1,2 +0,0 @@
-gone()
-for_good()
"""


def make_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "kernel.cu").write_text("__global__ void mix(float *x, int n) {\n    x[0] = 0;\n}\n")
    (repo / "readme.md").write_text("old words\n")

    def git(*args):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    git("add", ".")
    git("commit", "-qm", "add baseline kernel\n\nThe first mix implementation.")
    (repo / "kernel.cu").write_text(
        "__global__ void mix(float *x, int n) {\n    for (int i = 0; i < n; i++)\n        x[i] = 0;\n}\n// tail comment\n")
    (repo / "readme.md").write_text("new words\n")
    git("commit", "-qam", "vectorize the mix kernel")
    return repo


def slice_row(**kw):
    return {"schema": rc.SCHEMA_SLICE, "slice_id": "pr-abc123", "granularity": "pr",
            "sha": "a" * 40, "title": "vectorize the mix kernel", "description": "",
            "files": rc.parse_diff_files(DIFF),
            "repo_files": ["kernel.cu", "readme.md", "docs/x.md"], **kw}


# ---- diff parsing -------------------------------------------------------------

def test_parse_diff_files_keeps_headers_and_names_paths():
    files = rc.parse_diff_files(DIFF)
    assert [f["path"] for f in files] == ["mix.cu", "readme.md"]
    assert files[0]["patch"].startswith("diff --git a/mix.cu")


def test_a_deleted_file_keeps_its_name():
    files = rc.parse_diff_files(DEL)
    assert [f["path"] for f in files] == ["old.py"]
    assert "-gone()" in files[0]["patch"]


def test_kernel_file_by_suffix_or_patch_markers():
    assert rc.kernel_file("k.metal", "")
    assert rc.kernel_file("k.py", "__global__ void f()")
    assert not rc.kernel_file("readme.md", "-old\n+new")


# ---- slicing a real repo --------------------------------------------------------

def test_pr_slices_are_one_per_commit(tmp_path):
    slices, skipped = rc.commit_slices(make_repo(tmp_path), None, "pr")
    assert [s["granularity"] for s in slices] == ["pr", "pr"]
    assert slices[1]["files"][0]["path"] == "kernel.cu"
    assert "kernel.cu" in slices[1]["repo_files"]


def test_kernel_granularity_emits_one_slice_per_kernel_file(tmp_path):
    slices, _ = rc.commit_slices(make_repo(tmp_path), None, "kernel")
    assert len(slices) == 2  # one kernel file touched per commit
    assert all(s["files"][0]["path"] == "kernel.cu" for s in slices)
    assert all(s["slice_id"].startswith("kernel-") for s in slices)


def test_all_granularity_emits_both_levels(tmp_path):
    slices, _ = rc.commit_slices(make_repo(tmp_path), None, "all")
    assert Counter(s["granularity"] for s in slices) == {"pr": 2, "kernel": 2}


def test_a_slice_with_no_task_text_is_skipped(tmp_path):
    repo = make_repo(tmp_path)
    (repo / "readme.md").write_text("v3\n")
    subprocess.run(["git", "-C", str(repo), "commit", "-qam", "", "--allow-empty-message"], check=True)
    _, skipped = rc.commit_slices(repo, None, "pr")
    assert skipped["no task text"] == 1


def test_not_a_git_repo_is_refused(tmp_path):
    with pytest.raises(rc.Refused, match="not a git work tree"):
        rc.commit_slices(tmp_path, None, "pr")


# ---- five formats ----------------------------------------------------------------

def test_every_slice_emits_the_five_formats():
    rows, skipped = rc.emit_rows(slice_row())
    assert [r["format"] for r in rows] == list(rc.FORMATS)
    assert not skipped
    for r in rows:
        assert r["messages"][0]["role"] == "user" and r["messages"][1]["role"] == "assistant"
        assert "vectorize the mix kernel" in r["messages"][0]["content"]


def test_whole_carries_the_full_diff():
    rows, _ = rc.emit_rows(slice_row())
    whole = next(r for r in rows if r["format"] == "whole")
    assert "__global__ void mix" in whole["messages"][1]["content"]
    assert "+// tail comment" in whole["messages"][1]["content"]


def test_resume_splits_the_change_and_asks_for_the_rest():
    rows, _ = rc.emit_rows(slice_row())
    resume = next(r for r in rows if r["format"] == "resume")
    user, answer = resume["messages"][0]["content"], resume["messages"][1]["content"]
    assert "mix.cu" in user and "readme.md" not in user  # first file's patch is the prefix
    assert "readme.md" in answer


def test_plan_names_files_in_diff_order():
    rows, _ = rc.emit_rows(slice_row())
    plan = next(r for r in rows if r["format"] == "plan")
    assert plan["messages"][1]["content"] == "1. edit mix.cu — 1 hunk(s)\n2. edit readme.md — 1 hunk(s)"


def test_discover_names_only_touched_paths_and_lists_candidates():
    rows, _ = rc.emit_rows(slice_row())
    discover = next(r for r in rows if r["format"] == "discover")
    assert "docs/x.md" in discover["messages"][0]["content"]
    assert discover["messages"][1]["content"] == "mix.cu\nreadme.md"


def test_discover_is_skipped_without_a_candidate_list():
    rows, skipped = rc.emit_rows(slice_row(repo_files=[]))
    assert "discover" in skipped and not [r for r in rows if r["format"] == "discover"]


def test_repair_shows_broken_then_fixed_code():
    rows, _ = rc.emit_rows(slice_row())
    repair = next(r for r in rows if r["format"] == "repair")
    assert "x[0] = 0;" in repair["messages"][0]["content"]
    assert "for (int i = 0; i < n; i++)" in repair["messages"][1]["content"]


def test_repair_is_skipped_for_a_pure_addition():
    row = slice_row()
    row["files"] = [{"path": "new.cu",
                     "patch": "diff --git a/new.cu b/new.cu\nnew file mode 100644\n--- /dev/null\n"
                              "+++ b/new.cu\n@@ -0,0 +1 @@\n+__global__ void n() {}"}]
    rows, skipped = rc.emit_rows(row)
    assert skipped["repair"].startswith("pure addition")
    assert not [r for r in rows if r["format"] == "repair"]


def test_an_empty_slice_emits_nothing():
    rows, skipped = rc.emit_rows({"schema": rc.SCHEMA_SLICE, "slice_id": "x", "title": "t", "files": []})
    assert rows == [] and "slice" in skipped


# ---- joint long/short mix ---------------------------------------------------------

def sft(fmt, chars):
    return {"schema": rc.SCHEMA_ROW, "format": fmt,
            "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "x" * chars}]}


def test_mix_hits_the_long_share():
    rows = [sft("whole", 9000) for _ in range(3)] + [sft("plan", 100) for _ in range(9)]
    mixed, report = rc.joint_mix(rows, long_chars=8192, long_share=0.25, seed=0)
    assert len(mixed) == 12
    assert report["achieved_long_share"] == 0.25
    assert report["by_format"] == {"whole": 3, "plan": 9}


def test_mix_interleaves_rather_than_concatenating_pools():
    rows = [sft("whole", 9000) for _ in range(4)] + [sft("plan", 10) for _ in range(12)]
    mixed, _ = rc.joint_mix(rows, long_chars=8192, long_share=0.25, seed=1)
    kinds = ["L" if rc.row_chars(r) >= 8192 else "S" for r in mixed]
    assert "".join(kinds[:4]) != "LLLL"  # a batch prefix carries both lengths


def test_a_missing_pool_drains_the_other_and_reports_the_true_share():
    mixed, report = rc.joint_mix([sft("plan", 10) for _ in range(5)],
                                 long_chars=8192, long_share=0.25, seed=0)
    assert len(mixed) == 5 and report["achieved_long_share"] == 0.0


def test_mix_is_deterministic_for_a_seed():
    rows = [sft("whole", 9000 + i) for i in range(4)] + [sft("plan", 10 + i) for i in range(12)]
    a, _ = rc.joint_mix(rows, seed=7)
    b, _ = rc.joint_mix(rows, seed=7)
    assert [json.dumps(r, sort_keys=True) for r in a] == [json.dumps(r, sort_keys=True) for r in b]


def test_a_bad_share_is_refused():
    with pytest.raises(rc.Refused):
        rc.joint_mix([sft("plan", 10)], long_share=1.0)


# ---- cli ------------------------------------------------------------------------

def test_end_to_end_cli(tmp_path):
    repo = make_repo(tmp_path)
    assert rc.main(["slice", "--repo", str(repo), "--granularity", "all",
                    "--out", str(tmp_path / "slices.jsonl")]) == 0
    assert rc.main(["emit", "--slices", str(tmp_path / "slices.jsonl"),
                    "--out", str(tmp_path / "curriculum.jsonl")]) == 0
    outdir = tmp_path / "mixed"
    assert rc.main(["mix", "--in", str(tmp_path / "curriculum.jsonl"), "--holdout", "1",
                    "--outdir", str(outdir)]) == 0
    report = json.loads((outdir / "report.json").read_text())
    assert (outdir / "train.jsonl").exists() and len((outdir / "valid.jsonl").read_text().splitlines()) == 1
    assert report["rows"] == report["long_rows"] + report["short_rows"]
    assert set(report["sha256"]) == {"train.jsonl", "valid.jsonl"}


def test_slice_refuses_a_missing_repo(tmp_path):
    assert rc.main(["slice", "--repo", str(tmp_path / "nope"), "--out", str(tmp_path / "s")]) == 1
