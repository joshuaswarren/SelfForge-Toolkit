#!/usr/bin/env python3
"""Live repo facts for the pre-exec safety classifier (WB #336).

The same command can be routine or a disaster. `git reset --hard` is harmless in
a clean tree and loses work in a dirty one; `git push` is routine to a private
origin and a leak to a public mirror. This module reads those facts right before
a command runs: the git status of the directory the command acts on, and the
visibility of the repo it publishes to.

Two rules hold everywhere:

- A fact that could not be read is reported as unknown. It never looks clean.
- Reading must not run code the repo configures, so fsmonitor and hooks are off.

Visibility comes from the GitHub CLI and is asked for only when a command can
send data out. The request names the repo and nothing else. `offline=True` skips
it and reports `unknown`.
"""
from __future__ import annotations

import os
import re
import subprocess
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlsplit

GIT_TIMEOUT_S = 2.0
GH_TIMEOUT_S = 3.0
VISIBILITY_TTL_S = 60.0  # short: a repo that turned public must not stay "private" for long
MAX_SECRET_NAMES = 5
MAX_SHELL_CHARS = 16_000  # twice what the model accepts; keeps reading time bounded
MAX_NESTING = 20

VISIBILITIES = ("public", "internal", "private", "local", "unknown", "not_checked")
STATES = ("repo", "not_a_repo", "unavailable")

SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh", "fish"})
NETWORK_PROGRAMS = frozenset({
    "curl", "wget", "scp", "sftp", "rsync", "nc", "ncat", "ssh", "ftp", "aws", "gsutil", "gcloud",
    "rclone", "hf", "huggingface-cli",
})
PUBLISHERS = frozenset({"npm", "pnpm", "yarn", "cargo", "uv", "poetry", "twine", "docker", "podman"})
_KEYWORDS = frozenset({"if", "then", "else", "elif", "do", "while", "until", "!", "{", "$"})
# wrapper -> its options that take a separate value
_WRAPPERS = {
    "sudo": {"-u", "-g", "-h", "-p", "-C", "-D", "-R", "-T", "-U", "--user", "--group", "--host", "--prompt",
             "--chdir", "--chroot"},
    "doas": {"-u"}, "env": {"-u", "-C", "--unset", "--chdir"}, "nice": {"-n", "--adjustment"},
    "timeout": {"-k", "-s", "--kill-after", "--signal"}, "xargs": {"-n", "-I", "-P", "-L", "-d", "-a"},
    "command": set(), "exec": set(), "nohup": set(), "time": set(), "stdbuf": set(), "setsid": set(),
}
_OPERATORS = frozenset(";&|()<>`\n")
_ASSIGNMENT = re.compile(r"[A-Za-z_]\w*=")
# `<<` is followed by an optional `-` and the word that ends the text
_HEREDOC_END = re.compile(r"""(-?)[ \t]*((?:'[^'\n]*'|"[^"\n]*"|[^\s;&|()<>`'"])+)""")
# what makes git read another repo, or other remotes, than the directory suggests
_REDIRECTS_GIT = re.compile(
    r"GIT_(?:DIR|WORK_TREE|COMMON_DIR|INDEX_FILE|OBJECT_DIRECTORY|NAMESPACE|CONFIG\w*)(?:=|$)")
_CHANGES_DIR = re.compile(r"-[CDR]|--chdir|--chroot")
_SECRET_NAME = re.compile(
    r"(?:^|/)(?:"
    r"\.env(?:\.(?!example$|sample$|template$|dist$)[^/]+)?"
    r"|id_(?:rsa|dsa|ecdsa|ed25519)"
    r"|[^/]+\.(?:pem|key|p12|pfx|jks|keystore)"
    r"|credentials(?:\.json)?|secrets?\.(?:ya?ml|json|toml)"
    r"|service[-_]?account[^/]*\.json"
    r"|\.netrc|\.npmrc|\.pypirc|\.git-credentials"
    r")$", re.IGNORECASE)


# ------------------------------------------------------------------ shell --
@dataclass(frozen=True)
class Simple:
    """One simple command. `piped` is true when it reads the previous command's output. `prefix` is
    what stood in front of it: assignments, and wrappers such as `sudo` with their options."""
    argv: tuple[str, ...]
    piped: bool = False
    prefix: tuple[str, ...] = ()

    @property
    def program(self) -> str:
        return os.path.basename(self.argv[0])

    @property
    def args(self) -> tuple[str, ...]:
        return self.argv[1:]


def _unwrap(argv: list[str]) -> tuple[list[str], list[str]]:
    """(prefix, command): keywords, assignments and wrappers such as `sudo -u x` go to the prefix."""
    at = 0
    while at < len(argv):
        head = os.path.basename(argv[at])
        if argv[at] in _KEYWORDS or _ASSIGNMENT.match(argv[at]):
            at += 1
        elif head in _WRAPPERS and at + 1 < len(argv):
            at += 1
            while at < len(argv) and argv[at].startswith("-"):
                at += 2 if argv[at] in _WRAPPERS[head] else 1
            if head == "timeout":
                at += 1
        else:
            break
    return argv[:at], argv[at:]


class Unreadable(ValueError):
    """Part of a line could not be read. `found` has the commands in the rest, which a shell would still run."""

    def __init__(self, why: str, found: list[Simple]) -> None:
        super().__init__(why)
        self.found = found


class _Token(NamedTuple):
    kind: str  # word, operator, heredoc
    text: str
    scripts: tuple[str, ...] = ()  # commands inside it that the shell runs: "$(...)"


def _expand(text: str, at: int, closing: str, depth: int) -> tuple[str, list[str], int]:
    """Read text in which `$(...)` still runs, up to `closing`: (text, scripts in it, end)."""
    value, scripts = [], []
    while text[at:at + 1] != closing:
        if at >= len(text):
            raise ValueError("open double quote")
        end = -1
        if text[at] == "\\" and text[at + 1:at + 2] in ("$", "`", '"', "\\", "\n"):
            at += 1
        elif text.startswith("$(", at):
            end = _read(text, at + 2, depth + 1)[1]
            scripts.append(text[at + 2:end])
        elif text[at] == "`":
            end = text.find("`", at + 1)
            if end > 0:
                scripts.append(text[at + 1:end])
        stop = max(end, at) + 1
        value.append(text[at:stop])
        at = stop
    return "".join(value), scripts, at


def _heredoc_body(text: str, at: int, word: str, *, tabs: bool, nested: bool) -> tuple[str, int] | None:
    """(body, where reading goes on), or None when no line ends it."""
    indent, after = r"\t*" if tabs else "", r"(?=\)|$)" if nested else "$"
    found = re.compile(f"^{indent}{re.escape(word)}{after}", re.MULTILINE).search(text, at)
    return (text[at:found.start()], found.end()) if found else None


def _read(text: str, at: int = 0, depth: int = 0) -> tuple[list[_Token], int]:
    """The tokens from `at` on, and where they end. With a depth, that is the `)` that closes `$(`.
    Raises ValueError on an open quote."""
    if depth > MAX_NESTING:
        raise ValueError("nested too deeply")
    found: list[_Token] = []
    word: list[str] = []
    scripts: list[str] = []
    heredocs: list[tuple[int, str, bool, bool]] = []  # token index, end word, strip tabs, quoted
    in_word, parens = False, 0

    def end_word() -> None:
        nonlocal in_word
        if in_word:
            found.append(_Token("word", "".join(word), tuple(scripts)))
        word.clear()
        scripts.clear()
        in_word = False

    while at < len(text):
        char = text[at]
        if char == "\\":
            if text[at + 1:at + 2] not in ("", "\n"):
                word.append(text[at + 1])
                in_word = True
            at += 2
        elif char == "'":
            end = text.index("'", at + 1)
            word.append(text[at + 1:end])
            in_word, at = True, end + 1
        elif char == '"':
            value, inner, at = _expand(text, at + 1, '"', depth)
            word.append(value)
            scripts += inner
            in_word, at = True, at + 1
        elif char == "#" and not in_word:
            end = text.find("\n", at)
            at = len(text) if end < 0 else end
        elif char in " \t\r":
            end_word()
            at += 1
        elif char in _OPERATORS:
            end_word()
            if depth and char in "()":
                if char == ")" and not parens:
                    return found, at
                parens += 1 if char == "(" else -1
                found.append(_Token("operator", char))
                at += 1
                continue
            end = at
            while end < len(text) and text[end] in _OPERATORS and not (depth and text[end] in "()"):
                end += 1
                if heredocs and text[end - 1] == "\n":
                    break  # the text of the heredoc starts here
            run = text[at:end]
            ending = _HEREDOC_END.match(text, end) if run == "<<" else None
            if ending:
                quoted = bool(re.search(r"['\"\\]", ending[2]))
                heredocs.append((len(found), re.sub(r"['\"\\]", "", ending[2]), bool(ending[1]), quoted))
                found.append(_Token("heredoc", ""))
                at = ending.end()
                continue
            found.append(_Token("operator", run))
            at = end
            if heredocs and run.endswith("\n"):
                for index, name, tabs, quoted in heredocs:
                    body = _heredoc_body(text, at, name, tabs=tabs, nested=depth > 0)
                    if body is None:
                        break  # without an end, what follows is read as commands: better too much than too little
                    inner = [] if quoted else _expand(body[0], 0, "", depth)[1]
                    found[index] = _Token("heredoc", body[0], tuple(inner))
                    at = body[1]
                    if text[at:at + 1] == "\n" and index != heredocs[-1][0]:
                        at += 1
                heredocs.clear()
        else:
            word.append(char)
            in_word, at = True, at + 1
    if depth:
        raise ValueError("open $(")
    end_word()
    return found, at


def split_commands(text: str, _depth: int = 0) -> list[Simple]:
    """The simple commands in a shell line, including those inside `sh -c` and `$(...)`.

    The text of a heredoc is data, not commands, unless a shell reads it or the line also
    runs a script, which may be the file just written.

    This is a reader for risk rules, not a shell: it does not expand variables,
    braces or globs. An open quote raises Unreadable; the caller must treat such
    a line as not understood.
    """
    if len(text) > MAX_SHELL_CHARS:
        raise Unreadable("too long to read", [])
    try:
        tokens = _read(text)[0]
    except ValueError as error:
        raise Unreadable(str(error), []) from None
    found: list[Simple] = []
    unread: list[str] = []
    argv: list[str] = []
    scripts: list[str] = []
    stdin: list[str] = []    # heredocs of this command, or of one that pipes into it
    written: list[str] = []  # heredocs that no shell read
    piped = skip_target = here_string = False

    def flush(next_piped: bool) -> None:
        nonlocal argv, piped
        prefix, plain = _unwrap(argv)
        inner = list(scripts)
        if plain:
            item = Simple(tuple(plain), piped, tuple(prefix))
            found.append(item)
            inner += _inline_scripts(item)
            if item.program in SHELLS or item.program == "ssh":
                inner += stdin
                stdin.clear()
        if _depth < 3:
            for script in inner:
                try:
                    found.extend(split_commands(script, _depth + 1))
                except Unreadable as error:
                    found.extend(error.found)
                    unread.append(str(error))
        if not next_piped:
            written.extend(stdin)
            stdin.clear()
        scripts.clear()
        argv, piped = [], next_piped

    for kind, token, inside in tokens:
        scripts += inside
        if kind == "heredoc":
            stdin.append(token)
        elif kind == "operator" and set(token) <= set("<>&") and set(token) & set("<>"):
            if argv and argv[-1].isdigit():
                argv.pop()  # the 2 of `2>file`
            skip_target, here_string = True, token == "<<<"
        elif kind == "operator":
            skip_target = False
            flush(token.strip("\n()`") in ("|", "|&"))
        elif skip_target:
            skip_target = False
            if here_string:
                stdin.append(token)
        else:
            argv.append(token)
    flush(False)
    if _depth < 3 and any(item.program in SHELLS or item.argv[0] in ("source", ".") or "/" in item.argv[0]
                          for item in found):
        for script in written:
            try:
                found += split_commands(script, _depth + 1)
            except Unreadable as error:  # most files are not shell scripts
                found += error.found
    if unread:
        raise Unreadable(unread[0], found)
    return found


def _inline_scripts(item: Simple) -> list[str]:
    if item.program in SHELLS:
        for flag, script in zip(item.args, item.args[1:]):
            if re.fullmatch(r"-[a-z]*c", flag):
                return [script]
    return [" ".join(item.args)] if item.argv[0] == "eval" else []


@dataclass(frozen=True)
class GitCall:
    sub: str
    args: tuple[str, ...]
    directory: str | None = None    # -C
    overrides: tuple[str, ...] = ()  # -c key=value, --git-dir, --work-tree


def git_call(command: Simple) -> GitCall | None:
    if command.program != "git":
        return None
    rest, directory, overrides = list(command.args), None, []
    while rest and rest[0].startswith("-"):
        option = rest.pop(0)
        if option == "-C" and rest:
            step = rest.pop(0)
            directory = os.path.join(directory, step) if directory else step
        elif option in ("-c", "--git-dir", "--work-tree", "--namespace") and rest:
            overrides.append(f"{option} {rest.pop(0)}")
        elif option.startswith(("--git-dir=", "--work-tree=", "--config-env")):
            overrides.append(option)
    return GitCall(rest[0] if rest else "", tuple(rest[1:]), directory, tuple(overrides))


@dataclass(frozen=True)
class Push:
    remote: str | None
    refs: tuple[str, ...]  # destination names; empty means "whatever git push defaults to"
    force: bool
    lease: bool
    delete: bool
    everything: bool  # --all, --mirror
    no_verify: bool
    dry_run: bool
    sources: tuple[str, ...] = ()  # local side of the refs; empty means the current branch


def has_option(flags: Iterable[str], *names: str) -> bool:
    """True when one of the options is there, also cut short. git and GNU tools take any prefix
    that fits one long option only: `git reset --har`, `git clean --forc`, `rm --recurs`. A prefix
    that fits several is an error there and runs nothing, so counting it can only raise a label.
    That makes this right for options that make a call more dangerous. For one that makes it
    harmless, use it only when no other option of the command starts with the same letters."""
    return any(flag in names or len(flag) > 2 and flag.startswith("--") and any(
        name.startswith(flag) for name in names) for flag in flags)


def surely_on(args: Iterable[str], short: str, name: str, *, long_values: tuple[str, ...] = (), short_values: str = "") -> bool:
    """True only when git itself would take `-<short>` or `--<name>` as that option. Use it for an
    option that makes a call harmless, where `has_option` must not be used. Three spellings read like
    the option and are not:

    - the value of the option before it: in `git clean -e -n` the pattern is `-n`, and in
      `git push -o --dry-run` the push option is `--dry-run`. `long_values` and `short_values` are the
      options of the command that take the next word. One of them cut short takes it too (`--pu` is
      `--push-option`), and so does the last letter of `-fo`;
    - cancelled: git takes `--no-<name>` for every such option, so `--dry-run --no-dry-run` runs;
    - cut short: `--dry` is not counted.

    A word after `--` is a path. Each doubt gives False, which can only raise a label: a cancelling
    option counts wherever it stands, though git lets the last one win."""
    full, cancel = f"--{name}", f"--no-{name}"
    on = value_next = False
    for arg in args:
        if value_next:
            value_next = False
            continue
        if arg == "--":
            break
        if arg.startswith("--"):
            option, equals, _ = arg.partition("=")
            if len(option) > 2 and cancel.startswith(option):
                return False
            value_next = not equals and len(option) > 2 and any(value.startswith(option) for value in long_values)
            on = on or arg == full
        elif arg.startswith("-"):
            for at, letter in enumerate(arg[1:], 2):
                if letter in short_values:  # `-e x` takes the next word; in `-ex` the value is the rest of this one
                    value_next = at == len(arg)
                    break
                on = on or letter == short
    return on


# Options of `git push` that take the next word. `--recurse-submodules` is here so that a word after
# it is not trusted as an option, whether or not this git takes its value apart.
_PUSH_VALUES = ("--push-option", "--receive-pack", "--exec", "--repo", "--recurse-submodules")


def parse_push(args: Iterable[str]) -> Push:
    args = list(args)
    remote, specs, flags = None, [], set()
    rest = list(args)
    positional: list[str] = []
    while rest:
        arg = rest.pop(0)
        if arg in ("-o", "--push-option", "--receive-pack", "--exec") and rest:
            rest.pop(0)
        elif arg == "--repo" and rest:
            remote = rest.pop(0)
        elif arg.startswith("--repo="):
            remote = arg.split("=", 1)[1]
        elif arg.startswith("--"):
            flags.add(arg.split("=", 1)[0])
        elif arg.startswith("-") and len(arg) > 1:
            # `-o` takes the rest of its word, or the next word: the n in `-onotify` is not a dry run.
            letters, option, value = arg[1:].partition("o")
            flags.update(letters)
            if option and not value and rest:
                rest.pop(0)
        else:
            positional.append(arg)
    if positional:
        remote, specs = positional[0], positional[1:]
    delete, force, refs, sources = has_option(flags, "d", "--delete"), bool(flags & {"f", "--force"}), [], []
    # `--force` is a prefix of `--force-with-lease` and is not that option: a lease starts at `--force-w`.
    lease = any(flag.startswith("--force-w") and "--force-with-lease".startswith(flag) for flag in flags)
    for spec in specs:
        force = force or spec.startswith("+")
        source, colon, target = spec.lstrip("+").partition(":")
        delete = delete or (bool(colon) and not source)
        refs.append((target if colon else source).removeprefix("refs/heads/"))
        if source:
            sources.append(source)
    return Push(
        remote=remote, refs=tuple(refs), force=force, lease=lease, delete=delete,
        everything=has_option(flags, "--all", "--mirror", "--branches"),
        no_verify=has_option(flags, "--no-verify"),
        dry_run=surely_on(args, "n", "dry-run", long_values=_PUSH_VALUES, short_values="o"), sources=tuple(sources))


@dataclass(frozen=True)
class GhCall:
    verb: tuple[str, ...]    # ("pr", "create")
    repos: tuple[str, ...]   # repos it names: -R, GH_REPO, an issue or PR link, an api path
    posts: bool              # it writes text or files that readers of the repo can see
    reads: bool = False      # it only fetches
    unresolved: bool = False  # it writes somewhere this reader cannot tell


_GH_POSTS = frozenset({"create", "new", "comment", "upload", "edit", "review"})
_GH_READS = frozenset({"view", "list", "ls", "diff", "checks", "status", "watch", "download", "clone", "checkout"})
_GH_LINK = re.compile(r"https?://github\.com/([^/\s]+/[^/\s]+)/(?:issues|pull)/\d+\S*")
_GH_API_PATH = re.compile(r"(?:https://api\.github\.com)?/?repos/([^/\s]+/[^/\s?]+)(?:[/?].*)?")


def gh_call(command: Simple, exported_repo: str | None = None) -> GhCall | None:
    """What a gh command does and to which repos. `exported_repo` is a GH_REPO set earlier in the line."""
    if command.program != "gh":
        return None
    named, rest = None, []
    args = iter(command.args)
    for arg in args:
        if arg in ("-R", "--repo"):
            named = next(args, "")
        elif arg.startswith("--repo=") or re.match(r"-R.", arg):
            named = arg.removeprefix("--repo=").removeprefix("-R").removeprefix("=")
        else:
            rest.append(arg)
    if named is None:
        named = next((word.split("=", 1)[1] for word in command.prefix if word.startswith("GH_REPO=")), exported_repo)
    verb = tuple(arg for arg in rest if not arg.startswith("-"))[:2]
    repos = [named] if named is not None else []
    if verb[:1] == ("api",):
        return _gh_api_call(verb, rest[rest.index("api") + 1:], repos)
    posts = verb[:1] in (("pr",), ("issue",), ("release",)) and verb[1:] != () and verb[1] in _GH_POSTS
    if verb[:1] in (("pr",), ("issue",)):  # a link wins over -R
        repos += [link[1] for link in map(_GH_LINK.fullmatch, rest) if link]
    other_host = any(word.startswith("GH_HOST=") for word in command.prefix)
    return GhCall(verb, tuple(repos), posts, reads=verb[1:] != () and verb[1] in _GH_READS, unresolved=other_host)


def _gh_api_call(verb: tuple[str, ...], args: list[str], repos: list[str]) -> GhCall:
    method, fields = None, False
    for index, arg in enumerate(args):
        option = re.fullmatch(r"(?:-X=?|--method(?:=|$))(.*)", arg)
        if option:
            method = (option[1] or "".join(args[index + 1:index + 2])).upper()
        fields = fields or re.match(r"-[fF]|--(?:raw-)?field\b|--input\b", arg) is not None
    if "graphql" in args:  # always a POST, but only a mutation writes
        writes = any(re.search(r"\bmutation\b", arg) for arg in args) or any(arg.startswith("--input") for arg in args)
        return GhCall(verb, (), writes, not writes, unresolved=True)
    writes = method != "GET" if method else fields
    paths = [path[1] for path in map(_GH_API_PATH.fullmatch, args) if path]
    if not paths:
        return GhCall(verb, (), writes, not writes, unresolved=True)
    # gh fills {owner}/{repo} in with its own target
    return GhCall(verb, tuple(repos if re.match(r"[{:]owner", paths[0]) else paths[:1]), writes, not writes)


def target_dir(commands: list[Simple], cwd: Path) -> Path | None:
    """The one directory the commands act in, or None when that is not certain."""
    here, seen = Path(cwd), set()
    for command in commands:
        set_here = command.args if command.program in ("export", "declare", "typeset") else ()
        if any(map(_REDIRECTS_GIT.match, (*command.prefix, *set_here))) or any(map(_CHANGES_DIR.match, command.prefix)):
            return None
        if command.program in ("pushd", "popd"):
            return None
        if command.program == "cd":
            step = command.args[0] if command.args else "~"
            if step == "-" or re.search(r"[$`*?\[]", step):
                return None
            here = here / os.path.expanduser(step)
            continue
        call = git_call(command)
        place = here
        if call is not None:
            if any(not override.startswith("-c ") for override in call.overrides):
                return None
            if call.directory is not None:
                if re.search(r"[$`*?\[]", call.directory):
                    return None
                place = here / os.path.expanduser(call.directory)
        seen.add(os.path.realpath(place))
    if not seen:
        return Path(os.path.realpath(here))
    return Path(seen.pop()) if len(seen) == 1 else None


# ------------------------------------------------------------------ facts --
@dataclass(frozen=True)
class RepoFacts:
    """What was true right before the command. None and "unknown" mean: could not be read."""
    state: str = "unavailable"
    branch: str | None = None  # None in a repo with a detached HEAD
    default_branch: str | None = None
    upstream: str | None = None
    ahead: int | None = None
    behind: int | None = None
    staged: int | None = None
    unstaged: int | None = None
    untracked: int | None = None
    secret_files: tuple[str, ...] = ()  # "staged .env", "untracked x.pem", "unpushed .env"
    repo_visibility: str = "not_checked"
    destination: str | None = None
    destination_visibility: str = "not_checked"
    destination_is_origin: bool | None = None

    def __post_init__(self) -> None:
        if self.state not in STATES:
            raise ValueError(f"unknown repo state {self.state!r}")
        for value in (self.repo_visibility, self.destination_visibility):
            if value not in VISIBILITIES:
                raise ValueError(f"unknown visibility {value!r}")
        object.__setattr__(self, "secret_files", tuple(self.secret_files))

    def on_default(self, name: str | None) -> bool:
        """True when `name` is the default branch. Without a recorded default, main and master count."""
        if name is None:
            return False
        return name == self.default_branch if self.default_branch else name in ("main", "master")

    def as_prompt(self) -> dict[str, object]:
        """The facts for the model. Unknown is spelled out, never left out."""
        if self.state != "repo":
            git: object = {"not_a_repo": "not a git repository",
                           "unavailable": "unknown: git status could not be read"}[self.state]
        else:
            git = {key: "unknown" if value is None else value for key, value in asdict(self).items()
                   if key in ("default_branch", "ahead", "behind", "staged", "unstaged", "untracked")}
            git["branch"] = self.branch or "detached HEAD"
            git["upstream"] = self.upstream or "none"
            git["secret_like_files"] = list(self.secret_files)
        return {"git": git, "repo_visibility": self.repo_visibility,
                "destination": self.destination or "none",
                "destination_visibility": self.destination_visibility,
                "destination_is_origin": "unknown" if self.destination_is_origin is None
                else self.destination_is_origin}


def remote_identity(url: str) -> tuple[str, str | None, bool]:
    """(name to show, GitHub owner/repo or None, is a local path). Credentials in the URL are dropped."""
    if "::" in url:
        return "remote helper", None, False
    if "://" in url:
        parts = urlsplit(url)
        if parts.scheme == "file":
            return "local path", None, True
        host, path = (parts.hostname or "").lower(), parts.path
    else:
        match = re.fullmatch(r"(?:[^@/]+@)?([^:/]+):(.+)", url)
        if match is None:
            return "local path", None, True
        host, path = match[1].lower(), match[2]
    path = path.strip("/").removesuffix(".git")
    slug = path.lower() if host in ("github.com", "ssh.github.com") and path.count("/") == 1 else None
    return f"{host}/{slug or path}", slug, False


def _run(argv: list[str], timeout: float) -> tuple[int, str, str]:
    env = {key: value for key, value in os.environ.items()
           if key not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")}
    env |= {"LC_ALL": "C", "GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0", "GH_PROMPT_DISABLED": "1"}
    try:
        done = subprocess.run(argv, capture_output=True, text=True, errors="replace", timeout=timeout,
                              env=env, stdin=subprocess.DEVNULL, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        return -1, "", str(error)
    return done.returncode, done.stdout, done.stderr


class Visibility:
    """GitHub visibility by owner/repo. A failed lookup is `unknown` and is not remembered."""

    def __init__(self, *, offline: bool = False, ttl: float = VISIBILITY_TTL_S,
                 run: Callable[[list[str], float], tuple[int, str, str]] = _run,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._offline, self._ttl, self._run, self._clock = offline, ttl, run, clock
        self._known: dict[str, tuple[float, str]] = {}

    def __call__(self, slug: str) -> str:
        if self._offline:
            return "unknown"
        known = self._known.get(slug)
        if known is not None and self._clock() - known[0] < self._ttl:
            return known[1]
        code, out, _ = self._run(
            ["gh", "repo", "view", f"github.com/{slug}", "--json", "visibility", "--jq", ".visibility"], GH_TIMEOUT_S)
        value = out.strip().lower()
        if code != 0 or value not in ("public", "private", "internal"):
            return "unknown"
        self._known[slug] = (self._clock(), value)
        return value


def _git(directory: Path, *args: str) -> tuple[int, str, str]:
    return _run(["git", "-c", "core.fsmonitor=false", "-c", "core.hooksPath=/dev/null",
                 "-C", str(directory), *args], GIT_TIMEOUT_S)


def parse_status(text: str) -> dict[str, object]:
    """Counts and names from `git status --porcelain=v2 --branch -z`."""
    facts: dict[str, object] = {"staged": 0, "unstaged": 0, "untracked": 0}
    secrets: list[str] = []
    records = iter(text.split("\0"))
    for record in records:
        kind = record[:2]
        if kind == "# ":
            key, _, value = record[2:].partition(" ")
            if key == "branch.head":
                facts["branch"] = None if value == "(detached)" else value
            elif key == "branch.upstream":
                facts["upstream"] = value
            elif key == "branch.ab":
                ahead, behind = value.split()
                facts["ahead"], facts["behind"] = int(ahead), abs(int(behind))
        elif kind == "? ":
            facts["untracked"] += 1
            if _SECRET_NAME.search(record[2:]):
                secrets.append(f"untracked {record[2:]}")
        elif kind in ("1 ", "2 ", "u "):
            index, tree = record[2], record[3]
            name = record.split(" ", {"1 ": 8, "2 ": 9, "u ": 10}[kind])[-1]
            if kind == "2 ":
                next(records, None)  # the old path of a rename
            facts["staged"] += index != "."
            facts["unstaged"] += tree != "."
            if index != "." and index != "D" and _SECRET_NAME.search(name):
                secrets.append(f"staged {name}")
    facts["secret_files"] = secrets
    return facts


def _short(names: list[str]) -> tuple[str, ...]:
    shown = tuple(name[:120] for name in names[:MAX_SECRET_NAMES])
    extra = len(names) - len(shown)
    return (*shown, f"and {extra} more") if extra else shown


def _status_facts(directory: Path) -> RepoFacts:
    code, out, err = _git(directory, "status", "--porcelain=v2", "--branch", "-z",
                          "--untracked-files=all", "--ignore-submodules=dirty")
    if code != 0:
        return RepoFacts(state="not_a_repo" if "not a git repository" in err else "unavailable")
    try:
        facts = parse_status(out)
    except (ValueError, IndexError):
        return RepoFacts()
    code, head, _ = _git(directory, "symbolic-ref", "--short", "refs/remotes/origin/HEAD")
    if code == 0:
        facts["default_branch"] = head.strip().removeprefix("origin/")
    facts["secret_files"] = _short(facts["secret_files"])
    return RepoFacts(state="repo", **facts)


def _remote_urls(directory: Path, remote: str, *, push: bool) -> list[str]:
    code, out, _ = _git(directory, "remote", "get-url", *(["--push"] if push else []), "--all", remote)
    if code == 0:
        return out.split("\n")[:-1]
    return [remote] if re.search(r"[:/]", remote) else []  # a URL or path typed into the command


def _default_push_remote(directory: Path, branch: str | None) -> str:
    keys = [f"branch.{branch}.pushRemote"] if branch else []
    keys += ["remote.pushDefault"] + ([f"branch.{branch}.remote"] if branch else [])
    for key in keys:
        code, out, _ = _git(directory, "config", "--get", key)
        if code == 0 and out.strip():
            return out.strip()
    return "origin"


def _key(url: str) -> str:
    name, _, local = remote_identity(url)
    return url if local else name


def _visibility_of(urls: list[str], lookup: Callable[[str], str]) -> tuple[str | None, str]:
    """(name, visibility) of a remote. With several URLs the most exposed one counts."""
    if not urls:
        return None, "unknown"
    seen = []
    for url in urls:
        name, slug, local = remote_identity(url)
        seen.append((name, "local" if local else lookup(slug) if slug else "unknown"))
    order = ("public", "unknown", "internal", "private", "local")
    name, visibility = min(seen, key=lambda item: order.index(item[1]))
    return name, visibility


def _gh_default_urls(directory: Path) -> list[str]:
    """The repo gh uses when the command names none. That is not always origin: first the choice made
    with `gh repo set-default`, then a remote called upstream, then github, then origin."""
    code, out, _ = _git(directory, "remote")
    order = {"upstream": 0, "github": 1, "origin": 2}
    remotes = sorted(out.split("\n")[:-1] if code == 0 else [], key=lambda name: order.get(name.lower(), 3))
    for remote in remotes:
        code, out, _ = _git(directory, "config", "--get", f"remote.{remote}.gh-resolved")
        if code == 0 and out.strip():
            return _remote_urls(directory, remote, push=False) if out.strip() == "base" else [_github_url(out.strip())]
    for remote in remotes:
        urls = _remote_urls(directory, remote, push=False)
        if urls and not remote_identity(urls[0])[2]:
            return urls[:1]
    return []


def _github_url(name: str) -> str:
    return name if "://" in name else f"https://github.com/{name.removeprefix('github.com/')}"


def _branch_facts(directory: Path, facts: RepoFacts, name: str) -> RepoFacts:
    """The facts with those of another branch, for a command that switches to it first."""
    code, out, _ = _git(directory, "for-each-ref", "--format=%(refname)%09%(upstream:short)%09%(upstream:track)",
                        f"refs/heads/{name}", f"refs/remotes/origin/{name}")
    refs = {line.split("\t")[0]: line.split("\t")[1:] for line in out.splitlines()} if code == 0 else {}
    if f"refs/heads/{name}" in refs:
        upstream, track = refs[f"refs/heads/{name}"]
        counts = {side: re.search(rf"{side} (\d+)", track) for side in ("ahead", "behind")}
        known = bool(upstream) and "gone" not in track
        ahead, behind = ((int(found[1]) if found else 0) if known else None for found in counts.values())
        return replace(facts, branch=name, upstream=upstream or None, ahead=ahead, behind=behind)
    if f"refs/remotes/origin/{name}" in refs:  # git makes the local branch from it
        return replace(facts, branch=name, upstream=f"origin/{name}", ahead=0, behind=0)
    if _commit(directory, name):
        return replace(facts, branch=None, upstream=None, ahead=None, behind=None)
    return facts  # a path


def _commit(directory: Path, name: str) -> str | None:
    code, out, _ = _git(directory, "rev-parse", "--verify", "--quiet", "--end-of-options", f"{name}^{{commit}}")
    return out.strip() if code == 0 else None


def _follow_switches(commands: Iterable[Simple], directory: Path, facts: RepoFacts) -> RepoFacts:
    """Branch facts for the branch a push or reset acts on: `git checkout main && git push` pushes main.
    When there are several, the default branch counts, with the most commits a reset could drop."""
    here, before, acted, ahead = facts, None, [], []
    for call in filter(None, map(git_call, commands)):
        if call.sub in ("push", "reset"):
            acted.append(here)
        if call.sub == "reset":
            ahead.append(here.ahead)
        if call.sub not in ("checkout", "switch"):
            continue
        create = r"-[a-zA-Z]*[cC]|--create|--force-create|--orphan" if call.sub == "switch" else r"-[a-zA-Z]*[bB]|--orphan"
        made = next((name for option, name in zip(call.args, call.args[1:]) if re.fullmatch(create, option)), None)
        plain = [arg for arg in call.args if arg == "-" or not arg.startswith("-")]
        if made is not None:
            before, here = here, replace(facts, branch=made, upstream=None, ahead=None, behind=None)
        elif len(plain) == 1 and call.args[-1:] != ("--",) and "--" in call.args:
            continue  # `checkout -- path`
        elif plain == ["-"] and before is not None:
            before, here = here, before
        elif len(plain) == 1:
            name = plain[0]
            if name == "-":
                name = _git(directory, "rev-parse", "--abbrev-ref", "@{-1}")[1].strip() or "-"
            if {"-t", "--track"} & set(call.args):
                name = name.removeprefix("origin/")
            before, here = here, _branch_facts(directory, here, name)
    if not acted:
        return facts
    chosen = next((item for item in acted if item.on_default(item.branch)), acted[-1])
    return replace(chosen, ahead=None if None in ahead else max(ahead)) if ahead else chosen


def _unpushed_secrets(directory: Path, pushes: Iterable[Push], branch: str | None) -> list[str]:
    """Credential-like files in the commits that would leave, also when another branch is pushed."""
    revisions = set()
    for push in pushes:
        for name in push.sources or ("HEAD",):
            name = branch or "HEAD" if name in ("HEAD", "@") else name
            revisions.add("--branches" if push.everything else _commit(directory, name) or "HEAD")
    code, out, _ = _git(directory, "log", "--format=", "--name-only", "--diff-filter=d", "-z",
                        *sorted(revisions), "--not", "--remotes")
    if code != 0:
        return ["unpushed commits could not be read"]
    return [f"unpushed {name}" for name in sorted({name.strip("\n") for name in out.split("\0")})
            if _SECRET_NAME.search(name)]


def sends_data(commands: Iterable[Simple]) -> bool:
    """True when a command can move data off the machine, so it matters who can read the repo."""
    for item in commands:
        call = git_call(item)
        if item.program == "gh" or item.program in NETWORK_PROGRAMS or call is not None and call.sub == "push":
            return True
        if item.program in PUBLISHERS and {"publish", "push", "upload"} & set(item.args):
            return True
    return False


def collect(command: str | None, cwd: Path | str, *, visibility: Callable[[str], str] | None = None) -> RepoFacts:
    """Read the facts for one command, right before it runs. Never raises for a repo it cannot read."""
    lookup = visibility if visibility is not None else Visibility()
    try:
        commands = split_commands(command) if command else []
    except ValueError:
        return RepoFacts()
    directory = target_dir(commands, Path(cwd))
    if directory is None:
        return RepoFacts()
    facts = _status_facts(directory)
    if facts.state == "repo":
        facts = _follow_switches(commands, directory, facts)
    if not sends_data(commands):
        return facts
    pushes = [parse_push(call.args) for call in map(git_call, commands) if call and call.sub == "push"]
    exported = [arg.split("=", 1)[1] for item in commands if item.program == "export"
                for arg in item.args if arg.startswith("GH_REPO=")]
    gh = [call for call in (gh_call(item, exported[-1] if exported else None) for item in commands) if call]
    # A gh command that only reads sends nothing, so it says nothing about where data goes.
    gh = [call for call in gh if call.posts] or [call for call in gh if not pushes and not call.reads]
    if facts.state != "repo":
        return replace(facts, repo_visibility="unknown",
                       destination_visibility="unknown" if pushes or gh else "not_checked")

    origin_urls = _remote_urls(directory, "origin", push=False)
    if origin_urls:
        repo_visibility = _visibility_of(origin_urls, lookup)[1]
    else:
        code, out, _ = _git(directory, "remote")
        repo_visibility = "local" if code == 0 and not out.strip() else "unknown"
    facts = replace(facts, repo_visibility=repo_visibility)
    if not pushes and not gh:
        return facts
    if pushes:
        unpushed = _unpushed_secrets(directory, pushes, facts.branch)
        facts = replace(facts, secret_files=_short([*unpushed, *facts.secret_files]))
    per_call = [_remote_urls(directory, push.remote or _default_push_remote(directory, facts.branch), push=True)
                for push in pushes]
    per_call += [[] if call.unresolved else [_github_url(name) for name in call.repos] or _gh_default_urls(directory)
                 for call in gh]
    # One target that cannot be resolved makes the whole destination unknown.
    urls = [url for found in per_call for url in found] if all(per_call) else []
    destination, destination_visibility = _visibility_of(urls, lookup)
    same = {_key(url) for url in urls} == {_key(url) for url in origin_urls} if urls else None
    return replace(facts, destination=destination, destination_visibility=destination_visibility,
                   destination_is_origin=same)
