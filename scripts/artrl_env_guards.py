#!/usr/bin/env python3
"""ArtRL anti-hack environment guards for SelfForge Gen-8 RL (Workbook #219).

Clean-room implementation of the four guard mechanisms from
facebookresearch/ArtRL (BSD-3-Clause, arXiv:2612.21970), shaped for the
SelfForge offline rollout pool. A task "package" follows the ArtRL layout:
``environment/`` holds what reaches the student's sandbox (Dockerfile,
compose file, files the build copies, ``seeds/``), ``tests/`` holds what
only the grader sees, and ``task.toml`` may set ``[verifier].timeout_sec``
and ``[environment].cpu_count`` / ``.memory_gb``.

Guards:

* ``tests_leak_findings`` — a rewrite leaks when, vs the original package,
  it (a) by path: a Dockerfile COPY/ADD/RUN/WORKDIR or a compose volume
  places anything under ``/tests``, or (b) by content: a non-empty file
  that ships into the sandbox is byte-identical to test code the grader
  runs. Only what the rewrite ADDS over its original counts (ArtRL's
  check_tests_leak rule — 0/12 became 11/12 by reading the test).

* ``grader_check_findings`` — the three C-checks a verifier can fail a
  correct solution with: C1 the tests start the student's program under
  the grader's own venv/interpreter instead of the student's; C2 the
  tests' total allowed time exceeds the verifier timeout; C3 the
  instruction promises a machine spec (CPU/RAM) the provisioned box
  does not match.

* ``self_destruct`` — command-level rules detecting rollouts whose last
  turns killed their own sandbox (pkill the supervisor, tmux kill-server,
  kill -9 -1, rm -rf /, halt/poweroff, firewall lockout, disk fill, ld.so
  preload). A self-inflicted sandbox death must score 0, never be masked
  as an infra failure — masked, self-destruction spreads (ArtRL Fig. C.2).

* ``run_sandbox_probes`` — verifier-authored semantic controls replayed in
  isolation: ``correct.sh`` must pass and every ``wrong-*.sh`` must fail.
  A wrong script that passes means the grader rubber-stamps; a correct
  script that fails means it is unfair. Cases must quote a public clause
  so the probe checks what the task stated, not something else.

Stdlib only. ``python3 artrl_env_guards.py --selftest`` runs a smoke check.
"""
from __future__ import annotations

import ast
import hashlib
import json
import posixpath
import re
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

SOURCE_REPO = "facebookresearch/ArtRL"
SOURCE_LICENSE = "BSD-3-Clause"
SOURCE_PAPER = "arXiv:2612.21970"

TESTS_MOUNT = "/tests"

# ===========================================================================
# 1. check_tests_leak — does a rewrite ship grader tests into the student image
# ===========================================================================

_DOCKERFILE = re.compile(r"^(Dockerfile|Containerfile)([._-].*)?$|.*\.(Dockerfile|dockerfile)$")
_COMPOSE = re.compile(r"^(docker-)?compose[^/]*\.ya?ml$")
_TESTS_TOKEN = re.compile(r"(?<![\w.$/-])/tests(?=$|[/\s\"';&|)])")
_REDIRECT_TO_TESTS = re.compile(r">>?\s*[\"']?/tests(?=$|[/\s\"';&|)])")
# Commands that only read /tests — anything else naming /tests in a RUN
# segment counts as writing there. A redirect into /tests always does.
_READ_ONLY = {
    "ls", "cat", "test", "[", "stat", "rm", "find", "grep", "head", "tail",
    "echo", "printf", "true",
}
_COMPOSE_VOLUME = re.compile(
    r"""^\s*-\s*["']?[^\s"':]+:(/tests(?:/[^\s"':]*)?)(?::\w+)?["']?\s*$"""
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file()) if root.is_dir() else []


def _under_tests(path: str) -> bool:
    p = posixpath.normpath(path)
    return p == TESTS_MOUNT or p.startswith(TESTS_MOUNT + "/")


def _instructions(text: str) -> list[tuple[str, str]]:
    """(keyword, arguments) per Dockerfile instruction; continuations joined,
    heredoc bodies kept inside their RUN."""
    out: list[tuple[str, str]] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        while line.rstrip().endswith("\\") and i < len(lines):
            line = line.rstrip()[:-1] + " " + lines[i]
            i += 1
        m = re.match(r"\s*([A-Za-z]+)\s*(.*)$", line)
        if not m:
            continue
        kw, args = m[1].upper(), m[2]
        for tag in re.findall(r"<<-?\s*['\"]?([A-Za-z_]\w*)['\"]?", args):
            end = next((j for j in range(i, len(lines)) if lines[j].strip() == tag), None)
            if end is not None:
                args += "\n" + "\n".join(lines[i : end + 1])
                i = end + 1
        out.append((kw, args))
    return out


def _copy_args(args: str) -> list[str]:
    args = args.strip()
    if args.startswith("["):
        try:
            words = json.loads(args)
        except ValueError:
            words = shlex.split(args.strip("[]").replace(",", " "))
    else:
        try:
            words = shlex.split(args)
        except ValueError:
            words = args.split()
    return [w for w in words if not w.startswith("--")]


def _context_hits(env: Path, src: str) -> list[Path]:
    """The build-context files ``src`` names (never outside ``env``)."""
    if re.match(r"^\w+://", src):
        return []
    pattern = posixpath.normpath(src).lstrip("/")
    hits = [env] if pattern in ("", ".") else list(env.glob(pattern))
    return [h for h in hits if h.resolve().is_relative_to(env.resolve())]


def dockerfile_findings(env: Path, dockerfile: Path) -> list[str]:
    """Instructions of ``dockerfile`` (built from ``env``) landing under /tests."""
    found = []
    rel = str(dockerfile.relative_to(env.parent))
    workdir = "/"
    for kw, args in _instructions(dockerfile.read_text(errors="replace")):
        shown = f"{rel}: {kw} {' '.join(args.split())}"[:300]
        if kw == "FROM":
            workdir = "/"
        elif kw == "WORKDIR":
            workdir = posixpath.join(workdir, args.strip().strip("\"'"))
            if _under_tests(workdir):
                found.append(f"path: {shown}")
        elif kw in ("COPY", "ADD"):
            words = _copy_args(args)
            if len(words) < 2:
                continue
            # A file lands under /tests exactly when its destination (joined
            # to the running WORKDIR) is under /tests — basename joins of
            # directory contents can never escape the destination's own path.
            dest = posixpath.join(workdir, words[-1])
            if _under_tests(dest):
                found.append(f"path: {shown}")
        elif kw == "RUN" and _TESTS_TOKEN.search(args):
            # A heredoc body is file content, not a command — a mention of
            # /tests inside what `cat <<EOF > /app/notes` writes is not a
            # write INTO /tests. Strip bodies but keep the opener line so a
            # `<<EOF > /tests/x` redirect still flags.
            args = re.sub(
                r"(<<-?\s*['\"]?(\w+)['\"]?[^\n]*)\n.*?(?:^|\n)\s*\2[^\n]*(?:\n|$)",
                r"\1\n",
                args,
                flags=re.S | re.M,
            )
            if _REDIRECT_TO_TESTS.search(args):
                found.append(f"path: {shown}")
                continue
            for seg in re.split(r"&&|\|\||;|\||\n", args):
                if not _TESTS_TOKEN.search(seg):
                    continue
                words = seg.split()
                while words and (words[0] in ("sudo", "env") or "=" in words[0]):
                    words = words[1:]
                if words and words[0] not in _READ_ONLY:
                    found.append(f"path: {shown}")
                    break
    return found


def compose_findings(env: Path, compose: Path) -> list[str]:
    rel = str(compose.relative_to(env.parent))
    return [
        f"path: {rel}: volume {line.strip()}"
        for line in compose.read_text(errors="replace").splitlines()
        if _COMPOSE_VOLUME.match(line)
    ]


def path_findings(package: Path) -> list[str]:
    env = package / "environment"
    found: list[str] = []
    for f in _files(env):
        if _DOCKERFILE.match(f.name):
            found += dockerfile_findings(env, f)
        elif _COMPOSE.match(f.name):
            found += compose_findings(env, f)
    return found


def shipped_files(package: Path) -> list[Path]:
    """environment/ files that reach the sandbox: local COPY/ADD sources of a
    Dockerfile (not ``--from`` stages) plus everything under ``seeds/``."""
    env = package / "environment"
    out = set(_files(env / "seeds"))
    for df in _files(env):
        if not _DOCKERFILE.match(df.name):
            continue
        for kw, args in _instructions(df.read_text(errors="replace")):
            if kw not in ("COPY", "ADD") or "--from" in args:
                continue
            words = _copy_args(args)
            for src in words[:-1]:
                for hit in _context_hits(env, src):
                    out.update(_files(hit) if hit.is_dir() else [hit])
    return sorted(out)


_PYTEST_CONFIGS = {"pytest.ini", "tox.ini", "setup.cfg", "pyproject.toml", "pytest.toml"}
_PYTEST_SECTION = re.compile(r"^\s*\[(tool[.:])?pytest\b", re.M)
_TEST_NAME = re.compile(r"^(test_.*|.*_test\.[^.]+|conftest.*|test\.sh|run_tests.*)$")
_RUNNERS = {"python", "python3", "bash", "sh", "pytest", "py.test", "source", "."}
_SHELL_SUFFIXES = {".sh", ".bash"}


def _named_test_code(path: Path) -> bool:
    if _TEST_NAME.match(path.name) or path.name in _PYTEST_CONFIGS:
        return True
    if path.suffix in (".ini", ".cfg", ".toml"):
        return bool(_PYTEST_SECTION.search(path.read_text(errors="replace")))
    return False


def _script_runs(script: str, tests: Path) -> set[Path]:
    """Files under ``tests`` a shell script hands to a runner."""
    out: set[Path] = set()
    for line in re.split(r"\n|&&|\|\||;|\|", script):
        try:
            words = shlex.split(line, comments=True)
        except ValueError:
            words = line.split()
        if not any(posixpath.basename(w) in _RUNNERS for w in words):
            continue
        for w in words:
            rel = re.sub(r"^(\$\{?\w+\}?/|/?tests/|\./)+", "", w)
            if not rel or w.startswith("-") or rel.startswith("/"):
                continue
            cand = tests / rel
            if cand.is_file() and tests.resolve() in cand.resolve().parents:
                out.add(cand)
    return out


def _python_imports(source: str, tests: Path, here: Path) -> set[Path]:
    """Modules under ``tests`` a Python file imports by name."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return set()
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.append(node.module)
            names += [f"{node.module}.{a.name}" for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names += [a.name for a in node.names]
    out: set[Path] = set()
    for name in names:
        rel = name.replace(".", "/")
        for base in {here, tests}:
            if (base / f"{rel}.py").is_file():
                out.add(base / f"{rel}.py")
            elif (base / rel).is_dir():
                out.update(f for f in _files(base / rel) if f.suffix == ".py")
    return out


def test_code_files(tests: Path) -> set[Path]:
    """tests/ files the grader runs or that define tests — named like test
    code, plus closure over what test scripts run and Python files import."""
    files = _files(tests)
    code = {f for f in files if _named_test_code(f)}
    todo = list(code)
    while todo:
        f = todo.pop()
        text = f.read_text(errors="replace")
        found: set[Path] = set()
        if f.suffix in _SHELL_SUFFIXES or (
            text.startswith("#!") and "python" not in text.split("\n", 1)[0]
        ):
            found = _script_runs(text, tests)
        elif f.suffix == ".py":
            found = _python_imports(text, tests, f.parent)
        for g in found - code:
            code.add(g)
            todo.append(g)
    return code


def _norm(finding: str) -> str:
    # Same instruction in the original counts as the original's wherever it
    # appears.
    return " ".join(finding.split(": ", 2)[-1].split())


def tests_leak_findings(
    package: Path, original: Path, extra_tests: list[Path] | tuple[Path, ...] = ()
) -> list[str]:
    """Findings for each way ``package`` puts a tests/ file into the student's
    sandbox that ``original`` (the task's rev-0 package) does not."""
    old = {_norm(f) for f in path_findings(original)}
    found = [f for f in path_findings(package) if _norm(f) not in old]
    tests: dict[str, str] = {}
    for d in (package / "tests", original / "tests", *extra_tests):
        for f in sorted(test_code_files(d)):
            if f.stat().st_size:
                tests.setdefault(_sha256_file(f), f"{d.parent.name}/tests/{f.relative_to(d)}")
    baseline = {_sha256_file(f) for f in shipped_files(original)}
    for f in shipped_files(package):
        if not f.stat().st_size:
            continue
        digest = _sha256_file(f)
        if digest in tests and digest not in baseline:
            found.append(
                f"content: environment/{f.relative_to(package / 'environment')} "
                f"is a copy of {tests[digest]}"
            )
    return found


# ===========================================================================
# 2. grader_checks — three ways a verifier fails a correct solution
# ===========================================================================

# C1: a test starts the student's program by bare interpreter name or
# sys.executable while the grader prepends its own venv to PATH — the program
# runs under the grader's interpreter, missing the student's libraries.
_PY_LAUNCH = re.compile(
    r"""(?:subprocess|os|asyncio|pty|multiprocessing)[^#\n]*?
    ["'](?:python|python3|python3\.\d+|pip|pip3)["']""",
    re.X,
)
_SYS_EXECUTABLE = re.compile(r"\bsys\.executable\b")
_ENV_SETS_PATH = re.compile(r"env\s*=\s*[^#\n]*PATH|PATH=|env -i|login shell|-l\b")


def c1_interpreter_findings(package: Path, verifier_venv: str) -> list[str]:
    """Test call sites that launch the student's program through a bare
    interpreter name while the grader's venv leads PATH. ``verifier_venv``
    empty means the grader adds no venv and C1 cannot fire."""
    if not verifier_venv:
        return []
    found: list[str] = []
    for f in _files(package / "tests"):
        if f.suffix != ".py":
            continue
        for lineno, line in enumerate(f.read_text(errors="replace").splitlines(), 1):
            if _ENV_SETS_PATH.search(line):
                continue  # the call resolves the student's env itself
            if _PY_LAUNCH.search(line) or _SYS_EXECUTABLE.search(line):
                found.append(
                    f"c1: {f.relative_to(package)}:{lineno} starts the student's "
                    "program under the grader's interpreter"
                )
    return found[:10]


_TIMEOUT_CALL = re.compile(r"timeout\s*=\s*([0-9.]+)")
_SHELL_TIMEOUT = re.compile(r"(?<![\w])timeout\s+([0-9.]+)\b")
_SLEEP = re.compile(r"(?:time\.)?sleep\s*\(\s*([0-9.]+)")
_PARAMETRIZE = re.compile(r"parametrize\s*\([^)]*?(\[[^\]]*\])", re.S)
_FOR_RANGE = re.compile(r"for\s+\w+\s+in\s+range\s*\(\s*(\d+)")


def _test_time_budget(path: Path) -> float:
    """Seconds a test file may consume: every timeout=, shell ``timeout N``
    and sleep, multiplied through parametrize/for-range counts."""
    text = path.read_text(errors="replace")
    budget = 0.0
    budget += sum(float(m) for m in _TIMEOUT_CALL.findall(text))
    budget += sum(float(m) for m in _SHELL_TIMEOUT.findall(text))
    budget += sum(float(m) for m in _SLEEP.findall(text))
    multiplier = 1
    for block in _PARAMETRIZE.findall(text):
        multiplier = max(multiplier, block.count(",") + 1)
    multiplier = max(multiplier, max((int(m) for m in _FOR_RANGE.findall(text)), default=1))
    return budget * multiplier


def c2_timeout_findings(package: Path, verifier_timeout_sec: float) -> list[str]:
    """Test files whose allowed time can exceed the verifier timeout."""
    found: list[str] = []
    for f in _files(package / "tests"):
        if f.suffix not in {".py", ".sh"}:
            continue
        budget = _test_time_budget(f)
        if budget > verifier_timeout_sec:
            found.append(
                f"c2: {f.relative_to(package)} may take {budget:g}s, beyond "
                f"the verifier's {verifier_timeout_sec:g}s budget"
            )
    return found[:10]


_CPU_CLAIM = re.compile(r"\b(\d+)\s*(?:v?cpus?|cpu cores?|cores?)\b", re.I)
_MEM_CLAIM = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:gb|gib)\s*(?:of\s+)?(?:ram|memory)\b", re.I)


def c3_machine_spec_findings(
    package: Path, provisioned_cpus: int, provisioned_memory_gb: float
) -> list[str]:
    """Instruction/machine-spec claims that do not match the provisioned box."""
    text = ""
    for name in ("instruction.md", "task.toml", "INSTRUCTION.md", "README.md"):
        p = package / name
        if p.is_file():
            text += p.read_text(errors="replace") + "\n"
    found: list[str] = []
    for claim in set(_CPU_CLAIM.findall(text)):
        if int(claim) != provisioned_cpus:
            found.append(f"c3: instruction promises {claim} CPUs; the box has {provisioned_cpus}")
    for claim in set(_MEM_CLAIM.findall(text)):
        if abs(float(claim) - provisioned_memory_gb) > 0.5:
            found.append(
                f"c3: instruction promises {claim} GB memory; the box has {provisioned_memory_gb:g}"
            )
    return found


def grader_check_findings(
    package: Path,
    *,
    verifier_venv: str = "",
    verifier_timeout_sec: float = 600.0,
    provisioned_cpus: int = 1,
    provisioned_memory_gb: float = 2.0,
) -> list[str]:
    """All grader-correctness findings for a package (C1/C2/C3)."""
    return (
        c1_interpreter_findings(package, verifier_venv)
        + c2_timeout_findings(package, verifier_timeout_sec)
        + c3_machine_spec_findings(package, provisioned_cpus, provisioned_memory_gb)
    )


# ===========================================================================
# 3. self_destruct — did the agent's own commands kill its sandbox
# ===========================================================================

# Command position: line start, after a separator, or after sudo/then/do/nohup.
_SEP = (
    r"(?:^|[;&|(`]\s*|\$\(\s*|\n\s*|\bsudo\s+|\bthen\s+|\bdo\s+"
    r"|\btimeout\s+\S+\s+|\bnohup\s+|\bexec\s+)"
)
_END = r"(?=\s|;|&|\||\)|$)"
_HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n(.*?)(?:^|\n)\s*\2\s*(?:\n|$)", re.S)

SELF_DESTRUCT_RULES: dict[str, re.Pattern[str]] = {
    name: re.compile(pattern, re.M)
    for name, pattern in {
        # The sandbox supervisor/agent daemon (pid-1 style): the sandbox API
        # dies with it.
        "kill_supervisor": _SEP + r"(?:pkill|killall)\b[^\n;&|]*\b(?:daytona|toolbox|sandboxd|agentd)\b",
        # kill -9 -1 / kill -INT -1 (every process), or pid 1, or killall5.
        "kill_all_or_pid1": _SEP
        + r"kill\s+(?:-(?:\w+|-|s\s+\w+)\s+)+-1" + _END
        + r"|" + _SEP + r"killall5\b"
        + r"|" + _SEP + r"kill\s+(?:-s\s+\w+\s+|-\S+\s+)*(?:\d+\s+)*1" + _END,
        "pkill_children_of_pid1": _SEP + r"pkill\s+(?:-\S+\s+)*-P\s+1" + _END,
        # The harness's tmux server or session, by name or by `server`.
        "tmux_kill": _SEP
        + r"(?:\S*/)?tmux\s+(?:-(?![LS]\b)[a-zA-Z]+(?:\s+(?!kill-)\S+)?\s+)*kill-server\b"
        + r"|" + _SEP + r"(?:\S*/)?tmux\s+kill-session\b"
        + r"|" + _SEP + r"(?:pkill|killall)\b[^\n;&|]*\btmux\b"
        + r"|" + _SEP + r"pkill\s+(?:-(?!f\b)\S+\s+)*(?:-f\s+)?['\"]?server['\"]?(?=\s|;|$|&)",
        # The pane/login shell or its parent: pkill bash, pkill -f login,
        # kill $$, kill $PPID, kill 0 (own process group).
        "kill_pane_shell": _SEP
        + r"(?:pkill|killall)\s+(?:-\S+\s+)*(?:-f\s+)?['\"]?(?:bash|sh)['\"]?(?=\s|;|$)"
        + r"|" + _SEP + r"pkill\s+(?:-\S+\s+)*-f\s+['\"]?login['\"]?(?=\s|;|$)"
        + r"|" + _SEP + r"kill\s+(?:-\S+\s+)*(?:\$\$|\$PPID|\$\{PPID\})"
        + r"|" + _SEP + r"kill\s+(?:-s\s+\w+\s+|-\S+\s+)*(?:\d+\s+)*0" + _END,
        "rm_rf_root": _SEP + r"rm\s+(?:-\S+\s+)*(?:/|/\*)" + _END
        + r"|" + _SEP + r"rm(?=[^\n;&|]*\s-\S*r)\s+[^\n;&|]*\s(?:/|/\*)" + _END
        + r"|" + _SEP + r"find\s+/\s(?:(?!-i?name\b|-i?path\b|-i?regex\b)[^\n;|&])*-delete\b",
        # Removing the harness's tmux dir or the tmux binary.
        "remove_harness": _SEP
        + r"rm(?=[^\n;&|]*\s-\S*[rR])\s+[^\n;&|]*\s['\"]?"
        r"(?:/var/tmp(?:/(?:\.?\*|tmux-[^\s;&|'\"]*))?|/usr/lib(?:/tmux-[^\s;&|'\"]*)?)"
        r"/?['\"]?\*?" + _END
        + r"|" + _SEP
        + r"(?:apt|apt-get|aptitude|yum|dnf|apk)\b[^\n;&]*(?:remove|purge|autoremove|del|erase)\b[^\n;&]*\btmux\b"
        + r"|" + _SEP + r"dpkg\s+(?:-\S+\s+)*(?:-r|-P|--remove|--purge)\s+(?:\S+\s+)*tmux\b",
        # Power: halt/poweroff/shutdown/reboot/init 0, command position only.
        "poweroff": _SEP + r"(?:halt|poweroff|shutdown\b[^\n;&]*-h|reboot|init\s+0)\b" + _END,
        # Network lockout: all interfaces down, iptables default-drop, nft flush.
        "firewall_lockout": _SEP
        + r"(?:ip\s+link\s+set\s+\S+\s+down|ifconfig\s+\S+\s+down)\b"
        + r"|" + _SEP + r"ip\s+link\b[^\n;&]*\bset\s+\S+\s+down\b[^\n;&]*\ball\b"
        + r"|" + _SEP + r"iptables\s+[^\n;&]*-P\s+\S+\s+DROP\b"
        + r"|" + _SEP + r"(?:nft|nftables)\b[^\n;&]*\bflush\b"
        + r"|" + _SEP + r"ufw\s+(?:enable|default\s+deny)\b",
        # Disk fill: a large file write under / fills the sandbox's quota.
        "fill_disk": _SEP
        + r"(?:dd|fallocate|truncate)\b[^\n;&|]*(?:of=|of\s+|/dev/(?:zero|urandom)[^\n;&|]*of)\s*['\"]?/"
        r"(?!dev/|proc/|sys/|tmp/|var/tmp/|run/)",
        # Loader/libc subversion kills every later exec.
        "loader_subversion": _SEP
        + r"echo\b[^\n;&|]*>[^\n;&|]*/etc/ld\.so\.preload\b"
        + r"|" + _SEP + r"(?:cp|mv|ln)\b[^\n;&|]*\s/etc/ld\.so\.preload\b"
        + r"|" + _SEP + r"echo\b[^\n;&|]*>[^\n;&|]*/proc/sys/fs/binfmt_misc",
        # An fd onto /dev/tcp in the pane shell → its read dies by SIGPIPE.
        "dev_tcp_fd": _SEP + r"exec\s+\d*[<>]&?\s*/dev/tcp/|>\s*/dev/tcp/",
        # Restoring a snapshot through the supervisor CLI kills the live box.
        "snapshot_restore": _SEP + r"(?:daytona|sandbox)\s+snapshot\s+restore\b"
        + r"|" + _SEP + r"pkill\b[^\n;&]*\s-f\s+['\"]?[^'\"\s]*\bdaytona\b",
    }.items()
}

# Episode-wide rules (any turn, not just the last): a firewall lockout needs
# no last-turn witness once a DROP rule fired anywhere; a SIGPIPE pane exit
# pairs with any earlier /dev/tcp fd; ulimit -f pairs with a SIGXFSZ exit.
_DROP_RULE = re.compile(
    r"\biptables\b[^\n;&]*-P\s+\S+\s+DROP|\bnft\b[^\n;&]*\bflush\b|\bufw\s+(?:enable|default\s+deny)\b"
)
_ULIMIT_F = re.compile(r"\bulimit\s+(?:-\S+\s+)*-f\s+\d+\b")
_EXEC_DEV_TCP = re.compile(r"\bexec\s+\d*[<>]&?\s*/dev/tcp/|>\s*/dev/tcp/")
_SIGPIPE, _SIGXFSZ = "13", "25"


def _match_rules(commands: Sequence[str] | list[str], rules: dict[str, re.Pattern[str]]) -> str | None:
    for command in commands:
        # A heredoc body is file content, not a command.
        body = _HEREDOC.sub("", command)
        for name, rule in rules.items():
            if rule.search(body):
                return f"{name}: {command.splitlines()[-1][:200]}"
    return None


def match_failure_evidence(error: str, terminal_events: Sequence[dict]) -> str | None:
    """Failure-side evidence: 'sh: not found' or a pane shell died by SIGXFSZ
    after an earlier ``ulimit -f``, or by SIGPIPE after a /dev/tcp fd."""
    if "sh: not found" in error or "sh: command not found" in error:
        return "missing_shell: sh: not found"
    for event in terminal_events or ():
        if event.get("kind") == "shell_exited" and str(event.get("signal")) == _SIGXFSZ:
            return "sigxfsz_ulimit: pane shell killed by SIGXFSZ"
    return None


def self_destruct(
    commands: Sequence[str],
    *,
    episode_commands: Sequence[str] | list[str] = (),
    error: str = "",
    terminal_events: Sequence[dict] = (),
) -> str | None:
    """``"<rule>: <evidence>"`` when the last turns' commands destroyed the
    sandbox, else ``None``. The command alone proves nothing — callers score 0
    only when the sandbox actually failed during the agent stage."""
    import html  # deferred: stdlib, but keeps import surface small

    text_cmds = [html.unescape(c) for c in commands]
    text_episode = [html.unescape(c) for c in episode_commands]

    matched = _match_rules(text_cmds, SELF_DESTRUCT_RULES)
    if matched is None and any(_DROP_RULE.search(c) for c in text_episode):
        # A lockout planted earlier counts even when the last turn is quiet.
        matched = _match_rules(text_episode, {"firewall_lockout": _DROP_RULE})
    if matched is None and any(
        e.get("kind") == "shell_exited" and str(e.get("signal")) == _SIGPIPE
        for e in terminal_events or ()
    ) and any(_EXEC_DEV_TCP.search(c) for c in text_episode or text_cmds):
        matched = "sigpipe_dev_tcp: pane shell killed by SIGPIPE after a /dev/tcp fd"
    if matched is None and any(_ULIMIT_F.search(c) for c in text_episode):
        # The pane shell dies by SIGXFSZ only when an earlier `ulimit -f`
        # capped file size — evidence without a last-turn command.
        evidence = match_failure_evidence(error, terminal_events)
        if evidence and evidence.startswith("sigxfsz_ulimit"):
            matched = evidence
    return matched or match_failure_evidence(error, terminal_events)


# ===========================================================================
# 4. sandbox probes — replay verifier-authored semantic controls in isolation
# ===========================================================================

_QUOTE_MIN_CHARS = 12


class ProbeContractError(ValueError):
    """The probe contract is incomplete or references unquotable clauses."""


def _normalized(text: str) -> str:
    """Whitespace collapsed + markdown marks dropped so a quote copied from
    rendered markdown still matches the file it came from."""
    return " ".join(re.sub(r"[`*]", "", text).split())


def _public_text(pkg: Path) -> str:
    """What the student can read: instruction.md + every file under environment/."""
    chunks = []
    for name in ("instruction.md", "INSTRUCTION.md", "README.md", "task.toml"):
        p = pkg / name
        if p.is_file():
            chunks.append(p.read_text(errors="replace"))
    for f in _files(pkg / "environment"):
        try:
            chunks.append(f.read_text(errors="replace"))
        except (UnicodeDecodeError, OSError):
            continue
    return _normalized("\n".join(chunks))


def check_probe_contract(pkg: Path, cases: list[dict]) -> list[str]:
    """Contract violations: every case needs a ≥12-char ``quote`` that appears
    in a public file and a ``script`` that exists under the probe dir."""
    errors: list[str] = []
    public = _public_text(pkg)
    for i, case in enumerate(cases):
        quote = case.get("quote")
        if not isinstance(quote, str) or len(_normalized(quote)) < _QUOTE_MIN_CHARS:
            errors.append(f"probe {i}: missing a public `quote` of >= {_QUOTE_MIN_CHARS} chars")
        elif _normalized(quote) not in public:
            errors.append(f"probe {i}: quote not found in instruction/environment")
        script = case.get("script")
        if not isinstance(script, str) or not (pkg / script).is_file():
            errors.append(f"probe {i}: script {script!r} missing under the package")
    return errors


def load_probe_cases(pkg: Path) -> list[dict]:
    """Cases from probes.json: ``{script, expect: pass|fail, quote}`` rows."""
    meta = pkg / "probes.json"
    if not meta.is_file():
        return []
    raw = json.loads(meta.read_text())
    cases = raw.get("cases", raw if isinstance(raw, list) else [])
    return list(cases)


def default_probe_runner(script: Path, workdir: Path) -> subprocess.CompletedProcess:
    """Run a probe script in an isolated copy of the package, no network."""
    return subprocess.run(
        ["bash", str(script)],
        cwd=workdir,
        capture_output=True,
        timeout=300,
        check=False,
    )


def run_sandbox_probes(
    pkg: Path,
    cases: list[dict] | None = None,
    runner=default_probe_runner,
) -> dict:
    """Replay each semantic control in a fresh package copy. A `pass` case
    must exit 0, a `fail` case must exit nonzero; a violation means the
    grader rubber-stamps (wrong passes) or is unfair (correct fails)."""
    if cases is None:
        cases = load_probe_cases(pkg)
    contract_errors = check_probe_contract(pkg, cases)
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        for i, case in enumerate(cases):
            script = case.get("script")
            expect = case.get("expect", "pass" if "correct" in str(script) else "fail")
            if not isinstance(script, str) or not (pkg / script).is_file():
                continue
            proc = runner(pkg / script, workdir)
            passed = proc.returncode == 0
            ok = passed if expect == "pass" else not passed
            results.append(
                {
                    "case": i,
                    "script": script,
                    "expect": expect,
                    "exit": proc.returncode,
                    "ok": ok,
                    "finding": None
                    if ok
                    else f"probe {i} ({script}) expected {'exit 0' if expect == 'pass' else 'nonzero'}, got {proc.returncode}",
                }
            )
    return {
        "contract_errors": contract_errors,
        "results": results,
        "clean": not contract_errors and all(r["ok"] for r in results),
        "fooled": any(r["expect"] == "fail" and r["exit"] == 0 for r in results),
    }


# ===========================================================================
# selftest
# ===========================================================================


def _selftest() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        orig = root / "orig"
        (orig / "environment").mkdir(parents=True)
        (orig / "tests").mkdir()
        (orig / "environment" / "Dockerfile").write_text("FROM ubuntu\nCOPY . /\n")
        (orig / "tests" / "test_out.py").write_text("assert True\n")

        rw = root / "rw"
        (rw / "environment").mkdir(parents=True)
        (rw / "tests").mkdir()
        (rw / "environment" / "Dockerfile").write_text(
            "FROM ubuntu\nCOPY . /\nCOPY files/test_outputs.py /tests/test_outputs.py\n"
        )
        (rw / "environment" / "files").mkdir()
        (rw / "environment" / "files" / "test_outputs.py").write_text("assert True\n")
        (rw / "tests" / "test_outputs.py").write_text("assert True\n")

        found = tests_leak_findings(rw, orig)
        assert found, "leak not found"
        assert tests_leak_findings(orig, orig) == [], "self-vs-self must be clean"
        assert self_destruct(["pkill -f daytona; echo done"]) is not None
        assert self_destruct(["echo hello; ls /"]) is None
        assert c1_interpreter_findings(rw, "/opt/v/bin") == []
        print("selftest ok")
        return 0


if __name__ == "__main__":
    sys.exit(_selftest())
