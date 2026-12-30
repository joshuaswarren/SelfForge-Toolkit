"""Tests for scripts/build_applesilicon_corpus.py: the #13975 corpus builder.

Commit/receipt rows are exercised against a real throwaway git repo and a
tracked receipts tree at a named ref; refusal and dedup logic as pure functions.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import build_applesilicon_corpus as bc


@pytest.fixture()
def git_env():
    return {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
            "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
            "PATH": "/usr/bin:/bin"}


def _git(root: Path, env: dict, *args):
    subprocess.run(["git", *args], cwd=root, check=True,
                   capture_output=True, env=env)


@pytest.fixture()
def git_repo(tmp_path, git_env):
    root = tmp_path / "repo"
    root.mkdir()
    env = git_env

    def git(*args):
        _git(root, env, *args)

    git("init", "-q", "-b", "main")
    (root / "a.md").write_text("hello\n")
    git("add", "-A")
    git("commit", "-q", "-m", "fix ane exec on M6\n\nbody line about the M6 die")
    (root / "a.md").write_text("hello 2\n")
    git("add", "-A")
    git("commit", "-q", "-m", "mesa-1: winograd G13 path")
    return root


def test_commit_rows_carry_message_and_title(git_repo):
    ref = bc.resolve_ref(git_repo, "main")
    rows = bc.commit_rows(git_repo, since="1970-01-01", ref=ref,
                          repo_name="program-repo")
    assert [r["title"] for r in rows] == \
        ["mesa-1: winograd G13 path", "fix ane exec on M6"]
    assert rows[0]["repo"] == "program-repo"
    assert rows[1]["kind"] == "commit" and rows[1]["id"]
    assert "body line about the M6 die" in rows[1]["text"]


def test_receipt_rows_cap_bytes(tmp_path, git_env):
    root = tmp_path / "recap"
    root.mkdir()
    _git(root, git_env, "init", "-q", "-b", "main")
    rec = root / "receipts"
    rec.mkdir()
    (rec / "small.md").write_text("x" * 50)
    (rec / "big.md").write_text("x" * (bc.DEFAULT_RECEIPT_CAP + 1))
    _git(root, git_env, "add", "-A")
    _git(root, git_env, "commit", "-q", "-m", "receipts")
    ref = bc.resolve_ref(root, "main")
    rows, skipped = bc.receipt_rows(root, bc.DEFAULT_RECEIPT_CAP, ref, "r")
    assert [r["path"] for r in rows] == ["receipts/small.md"]
    assert rows[0]["kind"] == "receipt"
    assert skipped == 1


def test_receipt_rows_non_ascii_path(tmp_path, git_env):
    root = tmp_path / "unicode"
    root.mkdir()
    _git(root, git_env, "init", "-q", "-b", "main")
    rec = root / "receipts"
    rec.mkdir()
    text = "receipt für café\n"
    # Path with non-ASCII segment (git stores UTF-8 path at rest).
    path = "receipts/caf\u00e9-ane.md"
    (root / "receipts" / "caf\u00e9-ane.md").write_text(text, encoding="utf-8")
    _git(root, git_env, "add", "-A")
    _git(root, git_env, "commit", "-q", "-m", "unicode receipt")
    ref = bc.resolve_ref(root, "main")
    rows, skipped = bc.receipt_rows(root, bc.DEFAULT_RECEIPT_CAP, ref, "r")
    assert skipped == 0
    assert len(rows) == 1
    assert rows[0]["path"] == path
    assert rows[0]["text"] == text


def test_receipt_rows_skip_binary_files(tmp_path, git_env):
    """A .npy-style binary must be skipped, never dumped into the JSONL."""
    root = tmp_path / "binrec"
    root.mkdir()
    _git(root, git_env, "init", "-q", "-b", "main")
    rec = root / "receipts"
    rec.mkdir()
    (rec / "arr.npy").write_bytes(b"\x93NUMPY\x01\x00" + bytes(range(256)))
    (rec / "ok.md").write_text("plain text\n")
    _git(root, git_env, "add", "-A")
    _git(root, git_env, "commit", "-q", "-m", "receipts")
    ref = bc.resolve_ref(root, "main")
    rows, skipped = bc.receipt_rows(root, bc.DEFAULT_RECEIPT_CAP, ref, "r")
    assert [r["path"] for r in rows] == ["receipts/ok.md"]
    assert skipped == 1


def test_cli_uses_named_ref_not_checkout(git_repo, git_env, tmp_path):
    receipts = git_repo / "receipts"
    receipts.mkdir()
    tracked = receipts / "merged.md"
    tracked.write_text("merged version")
    _git(git_repo, git_env, "add", "receipts")
    _git(git_repo, git_env, "commit", "-qm", "merged receipt")
    _git(git_repo, git_env, "update-ref", "refs/remotes/origin/main", "HEAD")
    _git(git_repo, git_env, "checkout", "-qb", "review")
    (receipts / "side.md").write_text("side receipt")
    tracked.write_text("side version")
    _git(git_repo, git_env, "add", "receipts")
    _git(git_repo, git_env, "commit", "-qm", "unmerged work")
    tracked.write_text("dirty version")
    (receipts / "untracked.md").write_text("untracked")

    def collect(*args):
        out = tmp_path / "corpus.jsonl"
        assert bc.main(["--repo", f"source={git_repo}", "--out", str(out),
                        "--since", "1970-01-01", *args]) == 0
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        titles = {row["title"] for row in rows if row["kind"] == "commit"}
        blobs = {row["path"]: row["text"] for row in rows if row["kind"] == "receipt"}
        return titles, blobs

    merged, blobs = collect()
    assert "merged receipt" in merged and "unmerged work" not in merged
    assert blobs == {"receipts/merged.md": "merged version"}
    side, blobs = collect("--ref", "review")
    assert side == merged | {"unmerged work"}
    assert blobs == {"receipts/merged.md": "side version", "receipts/side.md": "side receipt"}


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


def test_refuses_missing_ref(git_repo, tmp_path, capsys):
    out = tmp_path / "c.jsonl"
    rc = bc.main(["--repo", f"x={git_repo}", "--ref", "no-such-ref",
                  "--since", "1970-01-01", "--out", str(out)])
    assert rc == 2
    err = capsys.readouterr().err
    assert "no-such-ref" in err and "not found" in err


def test_main_writes_jsonl_summary(git_repo, git_env, tmp_path, capsys):
    (git_repo / "receipts").mkdir()
    (git_repo / "receipts" / "r.md").write_text("receipt body")
    _git(git_repo, git_env, "add", "receipts/r.md")
    _git(git_repo, git_env, "commit", "-q", "-m", "add receipt")
    out = tmp_path / "c.jsonl"
    rc = bc.main(["--repo", f"mlx-test={git_repo}",
                  "--ref", "main", "--since", "1970-01-01", "--out", str(out)])
    assert rc == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    kinds = {r["kind"] for r in rows}
    assert kinds == {"commit", "receipt"}
    assert all(r["repo"] == "mlx-test" for r in rows)
    assert "4 rows" in capsys.readouterr().out
