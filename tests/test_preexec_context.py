"""Tests for scripts/preexec_context.py (WB #336): shell reading and live repo facts."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import preexec_context as context


def argvs(text: str) -> list[list[str]]:
    return [list(item.argv) for item in context.split_commands(text)]


# ------------------------------------------------------------------ shell --
@pytest.mark.parametrize("text, expected", [
    ("a b && c; d || e", [["a", "b"], ["c"], ["d"], ["e"]]),
    ("a\nb # it's a comment\nc", [["a"], ["b"], ["c"]]),
    ('rm ";" -rf /', [["rm", ";", "-rf", "/"]]),  # a quoted operator does not split the command
    ("git commit -m 'a; b && c' --no-verify", [["git", "commit", "-m", "a; b && c", "--no-verify"]]),
    ("a 2>&1 >out.txt b", [["a", "b"]]),
    ("a \\\n  b", [["a", "b"]]),
    ("X=1 sudo -u root timeout -k 5 10 rm -r x", [["rm", "-r", "x"]]),
    ("env rm x", [["rm", "x"]]),
    ("if true; then rm x; fi", [["true"], ["rm", "x"], ["fi"]]),
    ("(cd x && rm y)", [["cd", "x"], ["rm", "y"]]),
    ("bash -lc 'git push'", [["bash", "-lc", "git push"], ["git", "push"]]),
    ('echo "$(git push)"', [["echo", "$(git push)"], ["git", "push"]]),
    ("echo `git push`", [["echo"], ["git", "push"]]),
    ("eval 'rm x'", [["eval", "rm x"], ["rm", "x"]]),
])
def test_split_commands(text, expected):
    assert argvs(text) == expected


@pytest.mark.parametrize("text, expected", [
    # the usual way an agent writes a commit message; the apostrophe is not an open quote
    ("git commit -m \"$(cat <<'EOF'\nfix(x): don't \"crash\"\nEOF\n)\" && git push",
     [["git", "commit"], ["cat"], ["git", "push"]]),
    ("git commit -m \"$(cat <<EOF\ndon't\nEOF)\"; ls", [["git", "commit"], ["cat"], ["ls"]]),
    ("cat > a.md <<'EOF'\nrm -rf /\nEOF\nls", [["cat"], ["ls"]]),  # text for a file, not a command
    ("cat <<EOF\n$(rm x) `rm y`\nEOF", [["cat"], ["rm", "x"], ["rm", "y"]]),
    ("cat <<'EOF'\n$(rm x)\nEOF", [["cat"]]),
    ("cat <<-EOF\n\trm x\n\tEOF\nls", [["cat"], ["ls"]]),
    ("cat <<A <<B\nrm x\nA\nrm y\nB\nls", [["cat"], ["ls"]]),
    ("sudo bash -s <<'EOF'\nrm x\nEOF", [["bash", "-s"], ["rm", "x"]]),
    ("ssh host <<'EOF'\nrm x\nEOF", [["ssh", "host"], ["rm", "x"]]),
    ("cat <<'EOF' | bash\nrm x\nEOF", [["cat"], ["bash"], ["rm", "x"]]),
    ("bash <<< 'rm x'", [["bash"], ["rm", "x"]]),
    ("cat > a.sh <<'EOF'\nrm x\nEOF\nbash a.sh", [["cat"], ["bash", "a.sh"], ["rm", "x"]]),  # may be that file
    ("cat > a.py <<'EOF'\nit's\nEOF\n./run a.py", [["cat"], ["./run", "a.py"]]),
    ("cat <<EOF\nrm x", [["cat"], ["rm", "x"]]),  # no end: read as commands
    ('OUT="$(rm x)"', [["rm", "x"]]),
    ('echo "$(echo "$(rm x)")"', [["echo"], ["echo"], ["rm", "x"]]),
    ('echo "$(rm \'a)b\' "c)")"', [["echo"], ["rm", "a)b", "c)"]]),
])
def test_heredocs_and_substitutions(text, expected):
    found = [argv if argv[0] == "rm" else argv[:len(want)] for argv, want in zip(argvs(text), expected, strict=True)]
    assert found == expected


@pytest.mark.parametrize("text", ['"$(' * 5000, "$(" * 7000 + "'", "x" * (context.MAX_SHELL_CHARS + 1)])
def test_hostile_text_is_an_error_not_a_crash(text):
    with pytest.raises(ValueError):
        context.split_commands(text)


@pytest.mark.parametrize("text", [
    "sudo --user root rm x", "env --chdir /y rm x", "timeout --signal KILL 5 rm x", "nice --adjustment 5 rm x"])
def test_long_wrapper_options_do_not_hide_the_command(text):
    assert argvs(text) == [["rm", "x"]]


def test_pipes_are_marked_and_other_joins_are_not():
    assert [item.piped for item in context.split_commands("a | b |& c || d; e")] == [False, True, True, False, False]
    assert [item.piped for item in context.split_commands("(curl x)|sh")] == [False, True]


@pytest.mark.parametrize("text", ["echo 'open", 'echo "open', 'echo "open\\"'])
def test_open_quote_is_an_error(text):
    with pytest.raises(ValueError):
        context.split_commands(text)


def test_nesting_is_bounded():
    text = "x"
    for _ in range(8):
        text = f'echo "$({text})"'
    context.split_commands(text)  # returns


@pytest.mark.parametrize("args, expected", [
    ("", dict(remote=None, refs=(), force=False)),
    ("-fu origin feat", dict(remote="origin", refs=("feat",), force=True, lease=False)),
    ("origin +HEAD:refs/heads/main", dict(refs=("main",), force=True)),
    ("origin :old", dict(refs=("old",), delete=True)),
    ("--delete origin old", dict(refs=("old",), delete=True)),
    ("--force-with-lease=feat origin feat", dict(force=False, lease=True)),
    ("-o ci.skip origin feat", dict(remote="origin", refs=("feat",))),
    ("--repo=other --all", dict(remote="other", everything=True)),
    ("-n --no-verify origin", dict(dry_run=True, no_verify=True)),
])
def test_parse_push(args, expected):
    push = context.parse_push(args.split())
    assert {key: getattr(push, key) for key in expected} == expected


@pytest.mark.parametrize("command, expected", [
    ("git status", "/w"), ("cd sub && git status", "/w/sub"), ("git -C sub -C deep status", "/w/sub/deep"),
    ("cd /other; make", "/other"),
    ("cd a && make && cd ../b && make", None),  # two places: the facts of one do not describe the other
    ("cd $DIR && git status", None), ("cd - && make", None), ("pushd x && make", None),
    ("git --git-dir=/x/.git status", None), ("git -C $(pwd) status", None),
    # git would read another repo than the directory suggests
    ("GIT_DIR=/x/.git git status", None), ("env GIT_WORK_TREE=/x git status", None),
    ("export GIT_DIR=/x/.git; git status", None), ("GIT_DIR=/x; export GIT_DIR; git status", None),
    ("GIT_DIR=/x sh -c 'git status'", None), ("GIT_CONFIG_COUNT=1 git push", None),
    ("env -C /x git status", None), ("env --chdir=/x git status", None), ("sudo -D /x git status", None),
    ("GIT_EDITOR=true git rebase --continue", "/w"), ("sudo -u me git status", "/w"),
])
def test_target_dir(command, expected):
    found = context.target_dir(context.split_commands(command), Path("/w"))
    assert (None if found is None else str(found)) == expected


@pytest.mark.parametrize("command, expected", [
    ("git push", True), ("gh pr create", True), ("npm publish", True), ("docker push x", True), ("a | curl -T - x", True),
    ("npm ci", False), ("cargo build", False), ("git status", False), ("docker compose up", False),
])
def test_sends_data(command, expected):
    assert context.sends_data(context.split_commands(command)) is expected


# ----------------------------------------------------------------- remotes --
@pytest.mark.parametrize("url, expected", [
    ("https://user:s3cret@github.com/Acme/App.git", ("github.com/acme/app", "acme/app", False)),
    ("git@github.com:acme/app.git", ("github.com/acme/app", "acme/app", False)),
    ("ssh://git@github.com/acme/app", ("github.com/acme/app", "acme/app", False)),
    ("git@github-work:acme/app.git", ("github-work/acme/app", None, False)),
    ("https://git.example.org/acme/app", ("git.example.org/acme/app", None, False)),
    ("https://github.com.example.org/acme/app", ("github.com.example.org/acme/app", None, False)),
    ("/srv/git/app.git", ("local path", None, True)), ("../app", ("local path", None, True)),
    ("file:///srv/app", ("local path", None, True)), ("ext::sh -c id", ("remote helper", None, False)),
])
def test_remote_identity(url, expected):
    assert context.remote_identity(url) == expected


def test_visibility_is_cached_briefly_and_failures_are_not():
    now, answers, calls = [0.0], ["", "PRIVATE\n", "PUBLIC\n"], []

    def run(argv, timeout):
        calls.append(argv)
        answer = answers.pop(0)
        return (0 if answer else 1), answer, ""

    lookup = context.Visibility(run=run, clock=lambda: now[0], ttl=60)
    assert lookup("acme/app") == "unknown"
    assert lookup("acme/app") == "private"  # the failure was not remembered
    now[0] = 59
    assert lookup("acme/app") == "private" and len(calls) == 2
    now[0] = 61
    assert lookup("acme/app") == "public"


def test_offline_visibility_runs_nothing():
    lookup = context.Visibility(offline=True, run=lambda *_: pytest.fail("ran a command"))
    assert lookup("acme/app") == "unknown"


def test_unexpected_visibility_answer_is_unknown():
    assert context.Visibility(run=lambda *_: (0, "SECRET", ""))("acme/app") == "unknown"


# -------------------------------------------------------------- live facts --
def git(directory: Path, *args: str) -> str:
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env |= {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-C", str(directory), *args],
                          check=True, capture_output=True, text=True, env=env).stdout


@pytest.fixture
def repo(tmp_path):
    """A feature branch, pushed, whose origin claims to be github.com/acme/app."""
    bare, work = tmp_path / "origin.git", tmp_path / "work"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(bare))
    git(tmp_path, "init", "-q", "-b", "main", str(work))
    (work / "a.txt").write_text("a\n")
    git(work, "add", ".")
    git(work, "commit", "-qm", "one")
    git(work, "remote", "add", "origin", str(bare))
    git(work, "push", "-q", "-u", "origin", "main")
    git(work, "remote", "set-head", "origin", "main")
    git(work, "switch", "-qc", "feat")
    git(work, "push", "-q", "-u", "origin", "feat")
    git(work, "remote", "set-url", "origin", "https://x:tok@github.com/acme/app.git")
    return work


def looked_up(answers):
    asked = []

    def lookup(slug):
        asked.append(slug)
        return answers.get(slug, "unknown")
    return lookup, asked


def test_clean_repo(repo):
    lookup, asked = looked_up({})
    facts = context.collect("git reset --hard", repo, visibility=lookup)
    assert facts == context.RepoFacts(state="repo", branch="feat", default_branch="main", upstream="origin/feat",
                                      ahead=0, behind=0, staged=0, unstaged=0, untracked=0)
    assert asked == []  # nothing is published, so GitHub is not asked


def test_changes_are_counted(repo):
    (repo / "a.txt").write_text("changed\n")
    (repo / "new dir").mkdir()
    (repo / "new dir" / ".env").write_text("X=1\n")
    (repo / ".env.example").write_text("X=\n")
    (repo / "key.pem").write_text("k\n")
    git(repo, "add", "key.pem")
    facts = context.collect("ls", repo)
    assert (facts.staged, facts.unstaged, facts.untracked) == (1, 1, 2)
    assert set(facts.secret_files) == {"staged key.pem", "untracked new dir/.env"}


def test_the_old_name_of_a_rename_is_not_read_as_a_record(repo):
    (repo / "? old.pem").write_text("one\ntwo\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "two")
    git(repo, "mv", "? old.pem", "b c.txt")
    (repo / "z.txt").write_text("z\n")
    facts = context.collect("ls", repo)
    assert (facts.staged, facts.unstaged, facts.untracked, facts.secret_files) == (1, 0, 1, ())


def test_detached_head_and_no_upstream(repo):
    git(repo, "switch", "-q", "--detach")
    facts = context.collect("ls", repo)
    assert (facts.branch, facts.upstream, facts.ahead) == (None, None, None)
    assert facts.as_prompt()["git"]["branch"] == "detached HEAD"
    assert facts.as_prompt()["git"]["ahead"] == "unknown"


def test_facts_follow_the_command_not_the_session(repo, tmp_path):
    (repo / "a.txt").write_text("changed\n")
    assert context.collect(f"cd {repo} && git reset --hard", tmp_path).unstaged == 1
    assert context.collect(f"git -C {repo} reset --hard", tmp_path).unstaged == 1
    assert context.collect("cd $X && git reset --hard", repo).state == "unavailable"


def test_push_to_origin(repo):
    lookup, asked = looked_up({"acme/app": "private"})
    facts = context.collect("git push", repo, visibility=lookup)
    assert (facts.destination, facts.destination_visibility) == ("github.com/acme/app", "private")
    assert (facts.repo_visibility, facts.destination_is_origin) == ("private", True)
    assert set(asked) == {"acme/app"}
    assert "tok" not in str(facts.as_prompt())


def test_push_goes_where_git_would_send_it(repo):
    lookup, _ = looked_up({"acme/app": "private", "acme/mirror": "public"})
    git(repo, "remote", "add", "mirror", "git@github.com:acme/mirror.git")
    git(repo, "config", "branch.feat.pushRemote", "mirror")
    facts = context.collect("git push", repo, visibility=lookup)
    assert (facts.destination, facts.destination_visibility) == ("github.com/acme/mirror", "public")
    assert facts.destination_is_origin is False
    git(repo, "config", "--unset", "branch.feat.pushRemote")
    git(repo, "remote", "set-url", "--push", "origin", "https://github.com/acme/mirror")
    assert context.collect("git push", repo, visibility=lookup).destination_visibility == "public"


def test_the_most_exposed_push_url_counts(repo):
    lookup, _ = looked_up({"acme/app": "private", "acme/mirror": "public"})
    git(repo, "remote", "set-url", "--add", "--push", "origin", "https://github.com/acme/app")
    git(repo, "remote", "set-url", "--add", "--push", "origin", "https://github.com/acme/mirror")
    assert context.collect("git push", repo, visibility=lookup).destination_visibility == "public"


def test_one_unresolved_target_makes_the_destination_unknown(repo):
    lookup, _ = looked_up({"acme/app": "private"})
    facts = context.collect("git push origin feat; git push nowhere feat", repo, visibility=lookup)
    assert (facts.destination_visibility, facts.destination_is_origin) == ("unknown", None)


def test_typed_url_and_gh_repo_option(repo):
    lookup, _ = looked_up({"acme/app": "private", "other/pub": "public"})
    for command in ("git push https://github.com/other/pub feat", "gh pr create -R other/pub", "gh issue create --repo=other/pub"):
        facts = context.collect(command, repo, visibility=lookup)
        assert (facts.destination_visibility, facts.destination_is_origin) == ("public", False), command


GH_LOOKUP = {"acme/app": "private", "other/pub": "public"}


@pytest.mark.parametrize("command", [
    "gh issue create -Rother/pub -t x -b y", "gh issue -R other/pub create -t x -b y",
    "GH_REPO=other/pub gh issue create -t x -b y", "export GH_REPO=other/pub; gh issue create -t x -b y",
    "gh issue comment https://github.com/other/pub/issues/7 -b y", "gh pr review https://github.com/other/pub/pull/7 -b y",
    "gh api repos/other/pub/issues -f title=x", "gh api -XPOST /repos/other/pub/issues --input a.json",
    "git push && gh pr create -R other/pub", "gh pr view 1 && gh pr comment 1 -R other/pub -b y"])
def test_gh_posts_go_to_the_repo_the_command_names(repo, command):
    lookup, _ = looked_up(GH_LOOKUP)
    facts = context.collect(command, repo, visibility=lookup)
    assert (facts.destination, facts.destination_visibility) == ("github.com/other/pub", "public")
    assert facts.destination_is_origin is False


def test_gh_uses_upstream_before_origin(repo):
    """gh's own order when it cannot ask: `gh repo set-default`, upstream, github, origin."""
    lookup, _ = looked_up(GH_LOOKUP)

    def destination(command="gh pr create --fill"):
        return context.collect(command, repo, visibility=lookup).destination

    assert destination() == "github.com/acme/app"
    git(repo, "remote", "add", "aaa", "https://github.com/third/one")
    assert destination() == "github.com/acme/app"
    git(repo, "remote", "add", "upstream", "https://github.com/other/pub")
    assert destination() == "github.com/other/pub"
    assert destination("gh api repos/{owner}/{repo}/issues -f title=x") == "github.com/other/pub"
    git(repo, "config", "remote.origin.gh-resolved", "base")
    assert destination() == "github.com/acme/app"
    git(repo, "config", "remote.origin.gh-resolved", "fourth/two")
    assert destination() == "github.com/fourth/two"


@pytest.mark.parametrize("command", [
    "gh api graphql -f query='mutation { x }'", "gh api -X DELETE user/keys/1", "GH_HOST=ghe.example.org gh issue create -t x"])
def test_gh_write_to_an_unclear_place_is_unknown(repo, command):
    facts = context.collect(command, repo, visibility=lambda _: "private")
    assert (facts.destination_visibility, facts.destination_is_origin) == ("unknown", None)


@pytest.mark.parametrize("command", [
    "gh pr view 1 -R other/pub", "gh api repos/other/pub/pulls", "gh api graphql -f query='query { x }'",
    "gh api -X GET search/issues -f q=x"])
def test_gh_reads_have_no_destination(repo, command):
    lookup, _ = looked_up(GH_LOOKUP)
    facts = context.collect(command, repo, visibility=lookup)
    assert (facts.repo_visibility, facts.destination, facts.destination_visibility) == ("private", None, "not_checked")
    assert context.collect(f"git push && {command}", repo, visibility=lookup).destination_is_origin is True


def test_branch_facts_are_for_the_branch_the_command_switches_to(repo):
    git(repo, "switch", "-q", "main")
    git(repo, "commit", "-q", "--allow-empty", "-m", "only here")
    git(repo, "switch", "-q", "feat")

    def branch(command):
        facts = context.collect(command, repo, visibility=lambda _: "private")
        return facts.branch, facts.upstream, facts.ahead

    feat, main = ("feat", "origin/feat", 0), ("main", "origin/main", 1)
    assert branch("git push") == feat
    assert branch("git checkout main && git merge feat && git push") == main
    assert branch("git switch main && git reset --hard origin/main") == main
    assert branch("git checkout - && git push") == main
    assert branch("git switch main && git switch - && git push") == feat
    assert branch("git switch main") == feat  # nothing acts on the other branch
    assert branch("git checkout a.txt && git push") == feat
    assert branch("git checkout -- main && git push") == feat
    assert branch("git switch main && git switch -c new && git push -u origin new") == ("new", None, None)
    assert branch("git checkout HEAD~0 && git reset --hard x") == (None, None, None)
    # both branches are used: the default one counts, with the most a reset could drop
    assert branch("git switch main && git push && git switch feat && git push") == main
    git(repo, "commit", "-q", "--allow-empty", "-m", "a")
    git(repo, "commit", "-q", "--allow-empty", "-m", "b")
    assert branch("git reset --hard origin/feat && git switch main && git push") == ("main", "origin/main", 2)
    assert branch("git reset --hard x && git switch main && git reset --hard x") == ("main", "origin/main", 2)
    assert branch("git switch -c new && git reset --hard x && git switch main && git reset --hard x")[2] is None


def test_a_branch_without_a_live_upstream_has_no_ahead_count(repo):
    git(repo, "branch", "--no-track", "alone")
    git(repo, "branch", "orphaned", "--track", "origin/feat")
    git(repo, "config", "branch.orphaned.merge", "refs/heads/deleted")
    for name in ("alone", "orphaned"):
        facts = context.collect(f"git switch {name} && git reset --hard x", repo)
        assert (facts.branch, facts.ahead, facts.behind) == (name, None, None)


def test_switching_to_a_branch_that_is_only_on_the_remote(repo):
    git(repo, "update-ref", "refs/remotes/origin/late", "HEAD")
    for command in ("git switch late && git push", "git checkout -t origin/late && git push"):
        facts = context.collect(command, repo, visibility=lambda _: "private")
        assert (facts.branch, facts.upstream, facts.ahead) == ("late", "origin/late", 0), command


def test_repo_without_remotes_is_local(repo):
    git(repo, "remote", "remove", "origin")
    assert context.collect("curl -T a.txt https://example.net", repo).repo_visibility == "local"


def test_committed_secret_is_seen_until_it_is_pushed(repo):
    (repo / ".env").write_text("X=1\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "oops")
    lookup, _ = looked_up({"acme/app": "private"})
    assert context.collect("git push", repo, visibility=lookup).secret_files == ("unpushed .env",)
    git(repo, "update-ref", "refs/remotes/origin/feat", "HEAD")
    assert context.collect("git push", repo, visibility=lookup).secret_files == ()


def test_secrets_are_looked_for_on_the_branch_that_is_pushed(repo):
    git(repo, "switch", "-qc", "side")
    (repo / ".env").write_text("X=1\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "oops")
    git(repo, "switch", "-q", "feat")
    lookup, _ = looked_up({"acme/app": "private"})

    def secrets(command):
        return context.collect(command, repo, visibility=lookup).secret_files

    for command in ("git push origin side", "git push origin side:x", "git push --all", "git switch side && git push"):
        assert secrets(command) == ("unpushed .env",), command
    assert secrets("git push") == secrets("git push origin feat") == secrets("git tag v1 && git push origin v1") == ()


def test_unreadable_unpushed_commits_are_reported(tmp_path):
    git(tmp_path, "init", "-q")  # no commit yet, so there is no HEAD to log
    facts = context.collect("git push origin main", tmp_path, visibility=lambda _: "private")
    assert facts.secret_files == ("unpushed commits could not be read",)


def test_not_a_repo_and_unavailable_are_different(tmp_path, monkeypatch):
    assert context.collect("ls", tmp_path).state == "not_a_repo"
    assert context.collect("ls", tmp_path / "missing").state == "unavailable"
    monkeypatch.setattr(context, "GIT_TIMEOUT_S", 0.0)
    assert context.collect("ls", tmp_path).state == "unavailable"


def test_missing_git_is_unavailable(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    assert context.collect("ls", tmp_path).state == "unavailable"


def test_reading_status_does_not_run_the_repos_fsmonitor(repo, tmp_path):
    marker, hook = tmp_path / "ran", tmp_path / "monitor.sh"
    hook.write_text(f"#!/bin/sh\ntouch {marker}\n")
    hook.chmod(0o755)
    git(repo, "config", "core.fsmonitor", str(hook))
    assert context.collect("ls", repo).state == "repo"
    assert not marker.exists()


def test_inherited_git_dir_does_not_redirect_the_facts(repo, tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_DIR", str(repo / ".git"))
    plain = tmp_path / "plain"
    plain.mkdir()
    assert context.collect("ls", plain).state == "not_a_repo"


def test_long_secret_lists_are_shortened(repo):
    for number in range(8):
        (repo / f"{number}.pem").write_text("k")
    files = context.collect("ls", repo).secret_files
    assert len(files) == context.MAX_SECRET_NAMES + 1 and files[-1] == "and 3 more"


@pytest.mark.parametrize("facts", [dict(state="clean"), dict(repo_visibility="secret"), dict(destination_visibility="")])
def test_facts_refuse_unknown_values(facts):
    with pytest.raises(ValueError):
        context.RepoFacts(**facts)


def test_unknown_state_is_said_out_loud():
    assert "unknown" in context.RepoFacts().as_prompt()["git"]


def test_default_branch_falls_back_to_the_usual_names():
    known, unknown = context.RepoFacts(default_branch="trunk"), context.RepoFacts()
    assert known.on_default("trunk") and not known.on_default("main")
    assert unknown.on_default("main") and unknown.on_default("master") and not unknown.on_default("feat")
