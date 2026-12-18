"""Tests for scripts/build_applesilicon_corpus.py: the #13975 corpus builder.

Commit/receipt rows are exercised against a real throwaway git repo and a
fake receipts tree; refusal and dedup logic as pure functions.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import build_applesilicon_corpus as bc


@pytest.fixture()
def git_repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
           "PATH": "/usr/bin:/bin"}
    def git(*args):
        subprocess.run(["git", *args], cwd=root, check=True,
                       capture_output=True, env=env)
    git("init", "-q", "-b", "main")
    (root / "a.md").write_text("hello\n")
    git("add", "-A")
    git("commit", "-q", "-m", "fix ane exec on M6\n\nbody line about the M6 die")
    (root / "a.md").write_text("hello 2\n")
    git("add", "-A")
    git("commit", "-q", "-m", "mesa-1: winograd G13 path")
    return root


def test_commit_rows_carry_message_and_title(git_repo):
    rows = bc.commit_rows(git_repo, since="1970-01-01")
    assert [r["title"] for r in rows] == \
        ["mesa-1: winograd G13 path", "fix ane exec on M6"]
    assert rows[0]["repo"] == git_repo.name
    assert rows[1]["kind"] == "commit" and rows[1]["id"]
    assert "body line about the M6 die" in rows[1]["text"]


def test_receipt_rows_cap_bytes(tmp_path):
    rec = tmp_path / "receipts"
    rec.mkdir()
    (rec / "small.md").write_text("x" * 50)
    (rec / "big.md").write_text("x" * (bc.DEFAULT_RECEIPT_CAP + 1))
    rows, skipped = bc.receipt_rows(tmp_path, cap=bc.DEFAULT_RECEIPT_CAP)
    assert [r["path"] for r in rows] == ["receipts/small.md"]
    assert rows[0]["kind"] == "receipt"
    assert skipped == 1


def test_receipt_rows_skip_binary_files(tmp_path):
    """A .npy-style binary must be skipped, never dumped into the JSONL."""
    rec = tmp_path / "receipts"
    rec.mkdir()
    (rec / "arr.npy").write_bytes(b"\x93NUMPY\x01\x00" + bytes(range(256)))
    (rec / "ok.md").write_text("plain text\n")
    rows, skipped = bc.receipt_rows(tmp_path, cap=bc.DEFAULT_RECEIPT_CAP)
    assert [r["path"] for r in rows] == ["receipts/ok.md"]
    assert skipped == 1


def test_match_filter_drops_non_matching_rows():
    rows = [{"title": "fix ane exec on M6", "text": ""},
            {"title": "chore: bump", "text": ""}]
    kept = bc.filter_rows(rows, "M6")
    assert len(kept) == 1 and kept[0]["title"].endswith("M6")
    assert bc.filter_rows(rows, "") == rows


def test_dedup_by_key():
    rows = [{"repo": "r", "kind": "commit", "id": "a"},
            {"repo": "r", "kind": "commit", "id": "a"},
            {"repo": "r", "kind": "commit", "id": "b"}]
    assert len(bc.dedup(rows)) == 2


def test_refuses_missing_roots(tmp_path, capsys):
    rc = bc.main(["--repo", "ghost=" + str(tmp_path / "nope"),
                  "--out", str(tmp_path / "c.jsonl")])
    assert rc == 2
    out = capsys.readouterr().err
    assert "ghost" in out and "not a git repo" in out


def test_main_writes_jsonl_summary(git_repo, tmp_path, capsys):
    (git_repo / "receipts").mkdir()
    (git_repo / "receipts" / "r.md").write_text("receipt body")
    out = tmp_path / "c.jsonl"
    rc = bc.main(["--repo", f"{git_repo.name}={git_repo}",
                  "--since", "1970-01-01", "--out", str(out)])
    assert rc == 0
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    kinds = {r["kind"] for r in rows}
    assert kinds == {"commit", "receipt"}
    assert "3 rows" in capsys.readouterr().out
