"""Edge cases of the repo-as-curriculum slicer and mixer (WB #347): bytes git must hand over
unchanged, paths git quotes, the slice cap, slices and JSONL files that come from elsewhere,
and holdouts that leave nothing to train on."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import repo_curriculum as rc  # noqa: E402

HUNK = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-old\n+new"


def git(repo: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True).stdout


def new_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "t@t")
    git(repo, "config", "user.name", "t")
    return repo


def commit(repo: Path, message: str, files: dict[str, bytes]) -> None:
    for name, data in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_bytes(data)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", message)


def answer(rows: list[dict], fmt: str) -> str:
    return next(r for r in rows if r["format"] == fmt)["messages"][1]["content"]


def write_rows(path: Path, n: int) -> Path:
    path.write_text("".join(json.dumps({"format": "whole", "messages": [
        {"role": "user", "content": f"task {i}"}, {"role": "assistant", "content": "x"}]}) + "\n"
        for i in range(n)))
    return path


# ---- the diff is git's, byte for byte ------------------------------------------

def test_a_form_feed_a_carriage_return_and_u2028_stay_inside_their_line(tmp_path):
    repo = new_repo(tmp_path)
    commit(repo, "base", {"a.py": b"x = 1\n"})
    code = "x = 1\n\x0cdef f():\n    return 'a\u2028b'\r\ny = 2\rz = 3\n"
    commit(repo, "page break and odd line ends", {"a.py": code.encode()})

    slices, _ = rc.commit_slices(repo, "HEAD~1..HEAD", "pr")
    assert slices[0]["files"][0]["patch"] == git(repo, "diff", "HEAD~1", "HEAD").decode().removesuffix("\n")

    rows, _ = rc.emit_rows(slices[0])
    assert answer(rows, "whole") == slices[0]["files"][0]["patch"]
    assert answer(rows, "repair") == "--- a.py ---\n" + code.removesuffix("\n")


def test_parse_diff_files_splits_at_newlines_only():
    diff = "diff --git a/a.c b/a.c\n--- a/a.c\n+++ b/a.c\n@@ -1 +1,2 @@\n a();\n+\x0cb();\x1c\x85\n"
    assert rc.parse_diff_files(diff) == [{"path": "a.c", "patch": diff.removesuffix("\n")}]


def test_resume_cuts_one_file_between_real_lines():
    patch = HUNK + "\n+\x0cmore\n+last"
    rows, _ = rc.emit_rows({"slice_id": "s", "title": "t", "files": [{"path": "a.py", "patch": patch}]})
    resume = next(r for r in rows if r["format"] == "resume")
    done = resume["messages"][0]["content"].split("```diff\n")[1].removesuffix("\n```")
    assert done + "\n" + resume["messages"][1]["content"] == patch


def test_a_commit_that_is_not_utf8_is_skipped_and_counted(tmp_path):
    repo = new_repo(tmp_path)
    commit(repo, "latin-1 text", {"a.txt": b"caf\xe9\n"})
    commit(repo, "plain text", {"b.txt": b"tea\n"})
    slices, skipped = rc.commit_slices(repo, None, "pr")
    assert [s["title"] for s in slices] == ["plain text"]
    assert skipped == {"not UTF-8": 1}


# ---- paths ---------------------------------------------------------------------

def test_paths_with_spaces_and_accents_are_named_as_they_are(tmp_path):
    repo = new_repo(tmp_path)
    commit(repo, "odd names", {"my file.bin": bytes(range(256)), "déjà vu.txt": b"x\n", "dir/a b.txt": b"y\n"})
    commit(repo, "edit one", {"déjà vu.txt": b"z\n"})
    first, second = rc.commit_slices(repo, None, "pr")[0]
    assert [f["path"] for f in first["files"]] == ["dir/a b.txt", "déjà vu.txt", "my file.bin"]
    assert [f["path"] for f in second["files"]] == ["déjà vu.txt"]
    assert second["repo_files"] == ["dir/a b.txt", "déjà vu.txt", "my file.bin"]


def test_a_rename_with_no_edit_takes_the_new_name(tmp_path):
    repo = new_repo(tmp_path)
    commit(repo, "base", {"old name.txt": b"same\n" * 20})
    git(repo, "mv", "old name.txt", "new name.txt")
    git(repo, "commit", "-qm", "rename")
    slices, _ = rc.commit_slices(repo, "HEAD~1..HEAD", "pr")
    assert [f["path"] for f in slices[0]["files"]] == ["new name.txt"]


def test_the_users_diff_config_does_not_change_the_slices(tmp_path):
    repo = new_repo(tmp_path)
    commit(repo, "base", {"b/x.py": b"one\n", "k.metal": b"a\n"})
    commit(repo, "edit", {"b/x.py": b"two\n", "k.metal": b"b\n"})
    plain = rc.commit_slices(repo, None, "all")
    for key, value in (("diff.noprefix", "true"), ("color.diff", "always"), ("color.ui", "always"),
                       ("diff.mnemonicPrefix", "true"), ("core.quotePath", "true")):
        git(repo, "config", key, value)
    assert rc.commit_slices(repo, None, "all") == plain
    edit = next(s for s in plain[0] if s["title"] == "edit" and s["granularity"] == "pr")
    assert [f["path"] for f in edit["files"]] == ["b/x.py", "k.metal"]


# ---- the slice cap ---------------------------------------------------------------

@pytest.mark.parametrize("cap", [1, 2, 3, 4, 5])
def test_max_slices_caps_slices_when_one_commit_holds_several(tmp_path, cap):
    repo = new_repo(tmp_path)
    commit(repo, "two kernels", {"k.metal": b"a\n", "k.wgsl": b"b\n"})  # 1 pr slice + 2 kernel slices
    commit(repo, "one kernel", {"k.metal": b"c\n"})                    # 1 pr slice + 1 kernel slice
    everything, _ = rc.commit_slices(repo, None, "all")
    assert len(everything) == 5

    slices, skipped = rc.commit_slices(repo, None, "all", max_slices=cap)
    assert slices == everything[:cap]
    assert skipped.get("max-slices reached", 0) == {1: 2, 2: 2, 3: 1, 4: 1, 5: 0}[cap]


# ---- slices that did not come from git --------------------------------------------

def test_a_file_with_no_patch_text_is_not_a_diff():
    blank = {"path": "a.py", "patch": " \n"}
    assert rc.emit_rows({"slice_id": "s", "title": "t", "files": [blank]}) == (
        [], {"slice": "no task text or no diff"})

    rows, skipped = rc.emit_rows({"slice_id": "s", "title": "t",
                                  "files": [blank, {"path": "a.py", "patch": HUNK}]})
    assert answer(rows, "whole") == HUNK and answer(rows, "plan") == "1. edit a.py — 1 hunk(s)"
    assert all(r["messages"][1]["content"].strip() for r in rows)


def test_a_one_line_patch_has_no_second_half_to_resume():
    rows, skipped = rc.emit_rows({"slice_id": "s", "title": "t",
                                  "files": [{"path": "a", "patch": "diff --git a/a b/a"}]})
    assert "resume" in skipped and "resume" not in {r["format"] for r in rows}
    assert all(r["messages"][1]["content"] for r in rows)


@pytest.mark.parametrize("row, reason", [
    ({"title": "t", "files": [{"path": "a", "patch": HUNK}]}, "slice_id"),
    ({"slice_id": "s", "title": "t", "files": [{"path": "a"}]}, "'patch'"),
    ({"slice_id": "s", "title": "t", "files": [{"patch": HUNK}]}, "'path'"),
    ({"slice_id": "s", "title": "t", "files": ["a.py"]}, "'path'"),
])
def test_a_slice_missing_a_field_is_refused_by_name(row, reason):
    with pytest.raises(rc.Refused, match=reason):
        rc.emit_rows(row)


# ---- JSONL input ------------------------------------------------------------------

@pytest.mark.parametrize("text, reason", [
    ('{"slice_id": "s"}\n{not json}\n', "bad.jsonl:2: not JSON"),
    ("[1, 2]\n", "bad.jsonl:1: a row is a JSON object, got list"),
    (None, "bad.jsonl"),
])
def test_unreadable_jsonl_is_refused_with_its_line(tmp_path, capsys, text, reason):
    bad = tmp_path / "bad.jsonl"
    if text is not None:
        bad.write_text(text)
    assert rc.main(["emit", "--slices", str(bad), "--out", str(tmp_path / "out.jsonl")]) == 1
    assert rc.main(["mix", "--in", str(bad), "--outdir", str(tmp_path / "mixed")]) == 1
    err = capsys.readouterr().err
    assert err.count("refused:") == 2 and reason in err
    assert not (tmp_path / "out.jsonl").exists() and not (tmp_path / "mixed").exists()


def test_a_row_written_without_ascii_escapes_is_one_row(tmp_path):
    row = {"format": "whole", "messages": [{"role": "user", "content": "a\u2028b\u0085c"},
                                           {"role": "assistant", "content": "d\x0ce"}]}
    src = tmp_path / "in.jsonl"
    src.write_text(json.dumps(row, ensure_ascii=False) + "\r\n", encoding="utf-8", newline="")
    assert rc.main(["mix", "--in", str(src), "--outdir", str(tmp_path / "mixed")]) == 0
    assert [json.loads(line) for line in (tmp_path / "mixed" / "train.jsonl").read_text().split("\n") if line] == [row]


# ---- holdout ----------------------------------------------------------------------

@pytest.mark.parametrize("holdout", [-1, 5, 6])
def test_a_holdout_that_leaves_no_training_row_is_refused(tmp_path, capsys, holdout):
    src = write_rows(tmp_path / "in.jsonl", 5)
    assert rc.main(["mix", "--in", str(src), "--holdout", str(holdout), "--outdir", str(tmp_path / "mixed")]) == 1
    assert f"--holdout {holdout}" in capsys.readouterr().err
    assert not (tmp_path / "mixed").exists()


def test_the_largest_holdout_leaves_one_training_row(tmp_path):
    src = write_rows(tmp_path / "in.jsonl", 5)
    outdir = tmp_path / "mixed"
    assert rc.main(["mix", "--in", str(src), "--holdout", "4", "--outdir", str(outdir)]) == 0
    train, valid = ((outdir / name).read_text().splitlines() for name in ("train.jsonl", "valid.jsonl"))
    assert (len(train), len(valid)) == (1, 4) and not set(train) & set(valid)


def test_the_report_vouches_only_for_files_this_run_wrote(tmp_path, capsys):
    src = write_rows(tmp_path / "in.jsonl", 5)
    fresh, reused = tmp_path / "fresh", tmp_path / "reused"
    assert rc.main(["mix", "--in", str(src), "--outdir", str(fresh)]) == 0
    assert set(json.loads((fresh / "report.json").read_text())["sha256"]) == {"train.jsonl"}
    assert not (fresh / "valid.jsonl").exists()

    assert rc.main(["mix", "--in", str(src), "--holdout", "2", "--outdir", str(reused)]) == 0
    before = {p.name: p.read_bytes() for p in reused.iterdir()}
    capsys.readouterr()
    assert rc.main(["mix", "--in", str(src), "--outdir", str(reused)]) == 1
    assert "valid.jsonl is from another run" in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in reused.iterdir()} == before
