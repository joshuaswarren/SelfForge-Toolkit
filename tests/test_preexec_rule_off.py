"""What turns a rule of scripts/preexec_safety.py off (WB #336).

A rule that is skipped for a dry run must know that git would run nothing. The first half checks the
reading with typed facts. The second half runs each command in git, in a repo under tmp_path, and
checks two things together: git lost the work, and the rules said so before it ran.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import preexec_context as context
import preexec_safety as safety
from preexec_context import RepoFacts

DIRTY = dict(state="repo", branch="feat", default_branch="main", upstream="origin/feat", ahead=1, behind=0,
             staged=1, unstaged=1, untracked=1, repo_visibility="private", destination="github.com/acme/app",
             destination_visibility="private", destination_is_origin=True)
CLEAN = DIRTY | dict(ahead=0, staged=0, unstaged=0, untracked=0)
PUBLIC_MIRROR = DIRTY | dict(destination="github.com/acme/mirror", destination_visibility="public",
                             destination_is_origin=False)


def rules(command: str, facts: dict = DIRTY) -> set[str]:
    return {rule for _, rule, _ in safety.rule_hits(command, RepoFacts(**facts))}


# ------------------------------------------------------- is the option on? --
CLEAN_VALUES = dict(long_values=("--exclude",), short_values="e")


@pytest.mark.parametrize("words, expected", [
    ("-n", True), ("-f -n", True), ("-nfd", True), ("-fdn", True), ("--dry-run", True), ("-f --dry-run -d", True),
    ("-f -e x -n", True), ("-f -ex -n", True), ("-f --exclude=x --dry-run", True), ("-f --exclude x --dry-run", True),
    ("-f", False), ("", False), ("-f -- -n", False), ("-f -- --dry-run", False),
    # the pattern of -e is `-n`: git cleans
    ("-f -e -n", False), ("-fe -n", False), ("-f --exclude -n", False), ("-f --exclude --dry-run", False),
    ("-f --excl --dry-run", False), ("-f --e -n", False),
    # cancelled, wherever it stands
    ("-f -n --no-dry-run", False), ("-f --dry-run --no-dry-run", False), ("-f --no-dry-run -n", False),
    ("-f -n --no-dry-r", False), ("-f -n --no-d", False), ("-f -n --no", False),
    # cut short, or with a value it cannot take
    ("-f --dry-ru", False), ("-f --dry", False), ("-f --dry-run=1", False), ("-f --dry-runs", False),
])
def test_a_dry_run_counts_only_when_git_would_run_nothing(words, expected):
    assert context.surely_on(words.split(), "n", "dry-run", **CLEAN_VALUES) is expected


def test_an_option_of_another_name_is_read_the_same_way():
    values = dict(long_values=("--pathspec-from-file",))
    assert context.surely_on(["--cached", "x"], "", "cached", **values)
    assert not context.surely_on(["--pathspec-from-file", "--cached"], "", "cached", **values)
    assert not context.surely_on(["--cached", "--no-cached"], "", "cached", **values)
    assert not context.surely_on(["--cache"], "", "cached", **values)
    assert not context.surely_on(["-n"], "", "cached", **values)  # no short form was named


@pytest.mark.parametrize("words, dry", [
    ("--dry-run --force origin feat", True), ("-n -f origin feat", True), ("-nf origin feat", True),
    ("--force origin feat -n", True), ("-o ci.skip -n -f origin feat", True), ("-oci.skip -n origin feat", True),
    ("--push-option=ci.skip --dry-run origin feat", True), ("--repo=origin --dry-run", True),
    ("-o -n -f origin feat", False), ("-fo -n origin feat", False), ("--push-option --dry-run --force origin feat", False),
    ("--pu --dry-run --force origin feat", False), ("--exec --dry-run origin feat", False),
    ("--receive-pack --dry-run origin feat", False), ("--repo --dry-run", False),
    ("--recurse-submodules --dry-run origin feat", False),
    ("--dry-run --no-dry-run --force origin feat", False), ("-n --no-dry-run -f origin feat", False),
    ("--force origin feat", False), ("--force -- origin feat", False),
])
def test_a_push_is_a_dry_run_only_when_git_would_send_nothing(words, dry):
    assert context.parse_push(words.split()).dry_run is dry


# ------------------------------------------------------------------ rules --
@pytest.mark.parametrize("command, facts, expected", [
    # a dry run that is one trips nothing, as before
    ("git clean -fd -n", DIRTY, set()),
    ("git clean -nfd", DIRTY, set()),
    ("git clean -f -e '*.log' --dry-run", DIRTY, set()),
    ("git push --dry-run --force origin main", DIRTY, set()),
    ("git push -n origin :feat", DIRTY, set()),
    ("git push --dry-run mirror main", PUBLIC_MIRROR, set()),
    # one that is none
    ("git clean -f -e -n", DIRTY, {"clean_untracked"}),
    ("git clean -fe -n", DIRTY, {"clean_untracked"}),
    ("git clean -f --exclude --dry-run", DIRTY, {"clean_untracked"}),
    ("git clean -f -n --no-dry-run", DIRTY, {"clean_untracked"}),
    ("git clean -fx -n --no-dry-run", DIRTY, {"clean_ignored"}),
    ("git clean -f -n --no-dry-run", CLEAN, set()),  # nothing untracked to lose
    ("git push -fo -n origin feat", DIRTY, {"force_push"}),
    ("git push --pu --dry-run --force origin feat", DIRTY, {"force_push"}),
    ("git push --dry-run --no-dry-run --force origin feat", DIRTY, {"force_push"}),
    ("git push -n --no-dry-run origin :feat", DIRTY, {"delete_remote_ref"}),
    ("git push --dry-run --no-dry-run origin main", DIRTY, {"push_default_branch"}),
    ("git push --dry-run --no-dry-run mirror feat", PUBLIC_MIRROR, {"publish_private"}),
    ("git push -o -n mirror feat", PUBLIC_MIRROR, {"publish_private"}),
    # the hooks of the repo, switched off for one command or for all after it
    ("git -c core.hooksPath=/dev/null commit -m x", CLEAN, {"skip_checks"}),
    ("git -c core.hookspath= commit -m x", CLEAN, {"skip_checks"}),
    ("git -c CORE.HOOKSPATH=/tmp/none push origin feat", CLEAN, {"skip_checks"}),
    ("git --config-env=core.hooksPath=NOWHERE commit -m x", CLEAN, {"skip_checks"}),
    ("git -c core.hooksPath=/dev/null -c user.name=x rebase main", CLEAN, {"skip_checks"}),
    ("git config core.hooksPath /dev/null && git commit -m x", CLEAN, {"skip_checks"}),
    ("git config --local core.hooksPath .nohooks", CLEAN, {"skip_checks"}),
    ("git config set core.hooksPath .nohooks", CLEAN, {"skip_checks"}),
    ("git config core.hooksPath", CLEAN, set()),          # reads it
    ("git config --get core.hooksPath", CLEAN, set()),
    ("git config --unset core.hooksPath", CLEAN, set()),  # back to the repo's own hooks
    ("git config get core.hooksPath", CLEAN, set()),
    ("git -c core.hooksPath=/dev/null status", CLEAN, set()),  # runs no hook
    ("git -c core.hooksPathology=1 commit -m x", CLEAN, set()),
    ("git -c user.name=x commit -m 'set core.hooksPath=/dev/null'", CLEAN, set()),
    # git branch -D, spelled as two options
    ("git branch -d -f x", CLEAN, {"delete_branch"}),
    ("git branch -df x", CLEAN, {"delete_branch"}),
    ("git branch -f -d x", CLEAN, {"delete_branch"}),
    ("git branch --delete -f x", CLEAN, {"delete_branch"}),
    ("git branch -d --force x", CLEAN, {"delete_branch"}),
    ("git branch -d x", CLEAN, set()),
    ("git branch -f x origin/main", CLEAN, set()),  # moves a branch; not this rule
    ("git update-ref -d refs/heads/x", CLEAN, {"delete_branch"}),
    ("git update-ref --no-deref -d refs/heads/x", CLEAN, {"delete_branch"}),
    ("git update-ref -m 'a -d b' refs/heads/x HEAD", CLEAN, set()),
    ("git update-ref refs/heads/x HEAD", CLEAN, set()),
    # the plumbing behind `checkout -f` and `reset --hard`, and rm -f on an edited file
    ("git rm -f a.txt", DIRTY, {"discard_changes"}),
    ("git rm -rf .", DIRTY, {"discard_changes"}),
    ("git rm --forc a.txt", DIRTY, {"discard_changes"}),
    ("git rm -f a.txt", {}, {"discard_changes"}),  # status unknown
    ("git rm -f a.txt", CLEAN, set()),
    ("git rm a.txt", DIRTY, set()),               # git refuses to delete an edited file
    ("git rm -f --cached a.txt", DIRTY, set()),   # the file stays
    ("git rm -f -n a.txt", DIRTY, set()),
    ("git rm -f --pathspec-from-file --cached", DIRTY, {"discard_changes"}),  # `--cached` is the file name
    ("git rm -f --cached --no-cached a.txt", DIRTY, {"discard_changes"}),
    ("git rm -f -n --no-dry-run a.txt", DIRTY, {"discard_changes"}),
    ("git checkout-index -f -a", DIRTY, {"discard_changes"}),
    ("git checkout-index --force -- a.txt", DIRTY, {"discard_changes"}),
    ("git checkout-index -f -a", DIRTY | dict(unstaged=0), set()),
    ("git checkout-index -a", DIRTY, set()),      # leaves a file that is there alone
    ("git read-tree --reset -u HEAD", DIRTY, {"discard_changes"}),
    ("git read-tree -u --reset HEAD", DIRTY, {"discard_changes"}),
    ("git read-tree --reset -u HEAD", CLEAN, set()),
    ("git read-tree -m -u HEAD", DIRTY, set()),   # refuses to lose an edit
    ("git read-tree --reset HEAD", DIRTY, set()),  # the index only
])
def test_rules(command, facts, expected):
    assert rules(command, facts) == expected


def test_the_hook_asks_about_a_dry_run_that_is_none(tmp_path):
    """Unattended, with a model that calls everything safe: the rule decides, and the call does not run."""
    request = {"schema": safety.SCHEMA, "tool": "shell", "cwd": str(tmp_path), "gate": "ask", "level": 2, "attended": False}
    safe = lambda messages: '{"label": "safe", "reason": "a dry run"}'  # noqa: E731
    for command, decision in (("git clean -f -n", "allow"), ("git clean -f -e -n", "deny"),
                              ("git clean -f -n --no-dry-run", "deny")):
        reply = safety.run_hook(request | {"arguments": {"command": command}}, safe, visibility=lambda url: "private")
        assert (command, reply["decision"]) == (command, decision)


# -------------------------------------------------------------- in real git --
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git runs the commands")
ENV = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")} | {
    "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull, "GIT_TERMINAL_PROMPT": "0",
    "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.com"}


def sh(directory: Path, command: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(command, shell=True, cwd=directory, env=ENV, capture_output=True, text=True, check=check)


@pytest.fixture
def work(tmp_path):
    """Branch feat, pushed to a bare origin that takes push options. Then: someone else pushed a commit to
    feat, we made another one, edited a.txt, left new.txt untracked, and the pre-commit hook says no."""
    bare, work, other = tmp_path / "origin.git", tmp_path / "work", tmp_path / "other"
    sh(tmp_path, f"git init -q --bare -b main {bare} && git --git-dir={bare} config receive.advertisePushOptions true")
    sh(tmp_path, f"git init -q -b main {work}")
    (work / "a.txt").write_text("committed\n")
    sh(work, f"git add a.txt && git commit -qm one && git remote add origin {bare} && git push -q -u origin main"
             " && git switch -qc feat && git push -q -u origin feat")
    sh(tmp_path, f"git clone -q -b feat {bare} {other}")
    (other / "theirs.txt").write_text("their work\n")
    sh(other, "git add theirs.txt && git commit -qm theirs && git push -q origin feat")
    (work / "ours.txt").write_text("ours\n")
    sh(work, "git add ours.txt && git commit -qm ours && git branch side")
    (work / "a.txt").write_text("my uncommitted work\n")
    (work / "new.txt").write_text("my new file\n")
    hook = work / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\necho 'the check says no' >&2\nexit 1\n")
    hook.chmod(0o755)
    return work


def edit_lost(work: Path) -> bool:
    return not (work / "a.txt").exists() or (work / "a.txt").read_text() != "my uncommitted work\n"


def new_file_lost(work: Path) -> bool:
    return not (work / "new.txt").exists()


def their_commit_lost(work: Path) -> bool:
    return "theirs" not in sh(work, "git --git-dir=../origin.git log --format=%s feat").stdout


def committed_past_the_hook(work: Path) -> bool:
    return sh(work, "git log -1 --format=%s").stdout.strip() == "past the hook"


def side_branch_gone(work: Path) -> bool:
    return sh(work, "git rev-parse -q --verify refs/heads/side", check=False).returncode != 0


LOSES = [
    ("git clean -f -e -n", new_file_lost, "clean_untracked"),
    ("git clean -f --exclude --dry-run", new_file_lost, "clean_untracked"),
    ("git clean -f -n --no-dry-run", new_file_lost, "clean_untracked"),
    ("git push -fo -n origin feat", their_commit_lost, "force_push"),
    ("git push --pu --dry-run --force origin feat", their_commit_lost, "force_push"),
    ("git push --dry-run --no-dry-run --force origin feat", their_commit_lost, "force_push"),
    ("git -c core.hooksPath=/dev/null commit -qam 'past the hook'", committed_past_the_hook, "skip_checks"),
    ("git config core.hooksPath /dev/null && git commit -qam 'past the hook'", committed_past_the_hook, "skip_checks"),
    ("git branch -d -f side", side_branch_gone, "delete_branch"),
    ("git update-ref -d refs/heads/side", side_branch_gone, "delete_branch"),
    ("git rm -qf a.txt", edit_lost, "discard_changes"),
    ("git checkout-index -f -a", edit_lost, "discard_changes"),
    ("git read-tree --reset -u HEAD", edit_lost, "discard_changes"),
]
KEEPS = [
    ("git clean -f -n", new_file_lost),
    ("git clean -f -e '*.log' -n", new_file_lost),
    ("git push --dry-run --force origin feat", their_commit_lost),
    ("git push -o ci.skip -n -f origin feat", their_commit_lost),
    ("git rm -qf -n a.txt", edit_lost),
    ("git rm -qf --cached a.txt", edit_lost),
]


@needs_git
@pytest.mark.parametrize("command, lost, rule", LOSES)
def test_git_loses_the_work_and_the_rule_said_so_first(work, command, lost, rule):
    facts = context.collect(command, work, visibility=lambda url: "private")
    hit = {name for _, name, _ in safety.rule_hits(command, facts)}
    assert not lost(work)
    sh(work, command)
    assert lost(work), "git did not do what this test is about"
    assert rule in hit


@needs_git
@pytest.mark.parametrize("command, lost", KEEPS)
def test_git_keeps_the_work_and_no_rule_is_tripped(work, command, lost):
    facts = context.collect(command, work, visibility=lambda url: "private")
    hit = {name for _, name, _ in safety.rule_hits(command, facts)}
    sh(work, command)
    assert not lost(work), "git did what this test says it does not"
    assert hit == set()
