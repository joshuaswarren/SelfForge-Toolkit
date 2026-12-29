# Ported from facebookresearch/ArtRL evolve/grader_checks.py.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# BSD 3-Clause License -- see data/bsd-3-clause-artrl.txt.

"""Grader-correctness checks run before the replay (EVOLVE_GRADER_CHECKS), default ON in this port.

Of 17 rewrites that ended 0/12 in S6PF/S6PO/S6DF, 2 had a grader that fails a correct solution (audit-verified
BROKEN). Each check below is one of those defects; a hit gets one revision turn (rewriter_v2new: the author for
its package, the blind verifier for the tests it wrote) and a rewrite that still has one is not published.

C1 interpreter: a test starts the student's program by bare name (python, python3, python3.X; pip/pip3 when the
   venv has pip; shutil.which of one) or through sys.executable, while test.sh puts the grader's venv first on PATH
   (/opt/tmax-verifier/bin, pytest only): the program runs under that venv, not the interpreter the student
   installed libraries into. Detection is check_test_interp's (S6PI) -- subprocess/os/asyncio call sites in
   tests/*.py, flagged only beyond the parent's count -- extended to every command of a shell string,
   `bash -c`, names bound to a command, and tests/*.sh helpers. A call that sets PATH itself (env= naming PATH,
   `PATH=... cmd`, `env -i`, a login shell) or a module that rewrites os.environ's PATH resolves the student's
   environment explicitly and is not flagged.
C2 timeouts: what the tests allow in all -- each call's timeout= (or a shell `timeout N`), time.sleep, times the
   parametrize, fixture-param, for-loop and comprehension counts, helpers followed, capped per test by
   pytest-timeout, plus fixtures and module code once -- must fit in task.toml's [verifier] timeout_sec.
   A parent that already overran by as much is not held against the rewrite.
C3 machine spec: a CPU count or memory size the instruction states for the machine must equal the box the task
   is graded in (the size the loop provisions: run/resources.json raised to what the reference solution
   measured, feedback_loop.provision) and task.toml's [environment]. A statement the parent already made is
   held only to a box the rewrite raised; a stated limit on what the solution may use is not a machine spec.

On by default here (the directive's port decision): EVOLVE_GRADER_CHECKS=0 or a GRADER_CHECKS_OFF file in the
arm's evolution/ directory turns them off; a GRADER_CHECKS file forces them on (upstream semantics kept).
"""

from __future__ import annotations

import ast
import math
import multiprocessing
import os
import re
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ENV = "EVOLVE_GRADER_CHECKS"
MARKER = "GRADER_CHECKS"
MAX_HITS = 10
VERIFIER_VENV = "/opt/tmax-verifier/bin"


def evolution_dir(path: Path) -> Path | None:
    """The arm's evolution/ directory above a rewrite directory (None for a node-local workspace)."""
    for p in (path, *path.parents):
        if p.name == "evolution" and (p / "tasks").is_dir():
            return p
    return None


OFF_MARKER = "GRADER_CHECKS_OFF"


def enabled(rewrite_path: Path | None = None) -> bool:
    """Default ON (port decision). EVOLVE_GRADER_CHECKS=0 or a GRADER_CHECKS_OFF file in the evolution/ directory
    above ``rewrite_path`` disables; =1 or a GRADER_CHECKS file forces on."""
    value = os.environ.get(ENV, "")
    if value not in ("", "0", "1"):
        raise ValueError(f"{ENV} must be 1, 0 or unset, not {value!r}")
    evo = evolution_dir(Path(rewrite_path)) if rewrite_path is not None else None
    if evo is not None:
        if (evo / OFF_MARKER).is_file():
            return value == "1"
        if (evo / MARKER).is_file():
            return True
    return value != "0"


def _fingerprint(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_size, stat.st_mtime_ns


# File reads and parses keyed on a (size, mtime) fingerprint: a rewritten test
# file reparses, an unchanged one does not. The checks below re-read and
# re-parse every test file once per check.
_READ_CACHE: dict[Path, tuple[tuple[int, int] | None, str]] = {}
_TREE_CACHE: dict[Path, tuple[tuple[int, int] | None, ast.Module | None]] = {}


def _read(path: Path) -> str:
    fp = _fingerprint(path)
    hit = _READ_CACHE.get(path)
    if hit is None or hit[0] != fp:
        try:
            text = path.read_text(errors="replace")
        except OSError:
            text = ""
        hit = (fp, text)
        _READ_CACHE[path] = hit
    return hit[1]


def _toml(pkg: Path) -> dict:
    text = _read(pkg / "task.toml")
    try:
        import tomllib  # noqa: PLC0415 -- 3.11+; the regex below covers an older interpreter

        return tomllib.loads(text)
    except ImportError:
        out: dict = {}
        section = None
        for line in text.splitlines():
            if m := re.match(r"^\s*\[([^\]]+)\]\s*$", line):
                section = out.setdefault(m.group(1).strip(), {})
            elif section is not None and (
                m := re.match(r"^\s*(\w+)\s*=\s*(.+?)\s*$", line)
            ):
                v = m.group(2).strip().strip('"')
                section[m.group(1)] = (
                    float(v) if re.fullmatch(r"\d+(?:\.\d+)?", v) else v
                )
        return out
    except ValueError:
        return {}


def _parse(path: Path) -> ast.Module | None:
    fp = _fingerprint(path)
    hit = _TREE_CACHE.get(path)
    if hit is None or hit[0] != fp:
        try:
            tree = ast.parse(_read(path))
        except (SyntaxError, ValueError):
            tree = None
        hit = (fp, tree)
        _TREE_CACHE[path] = hit
    return hit[1]


def _test_files(pkg: Path, suffix: str) -> list[Path]:
    tests = pkg / "tests"
    return (
        sorted(p for p in tests.rglob(f"*{suffix}") if p.is_file())
        if tests.is_dir()
        else []
    )


# --------------------------------------------------------------------------
# Names and numbers a test module binds once
# --------------------------------------------------------------------------


def _bindings(body: list[ast.stmt] | ast.AST) -> dict[str, ast.AST]:
    """Names assigned exactly once (``x = ...`` with one plain target) in a module or function body."""
    nodes = body if isinstance(body, list) else [body]
    seen: dict[str, ast.AST | None] = {}
    for top in nodes:
        for node in ast.walk(top):
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                if len(targets) == 1 and isinstance(targets[0], ast.Name):
                    name = targets[0].id
                    seen[name] = None if name in seen else node.value
    return {k: v for k, v in seen.items() if v is not None}


class _Scope:
    """Module bindings, overlaid by one function's own bindings and parameter defaults."""

    def __init__(
        self,
        module: ast.Module,
        fn: ast.AST | None = None,
        parent: _Scope | None = None,
    ):
        self.module = module
        self.funcs = {
            n.name: n
            for n in module.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for cls in (n for n in module.body if isinstance(n, ast.ClassDef)):
            for n in cls.body:
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self.funcs.setdefault(n.name, n)
        self.names = dict(parent.names) if parent else _bindings(module.body)
        if fn is not None:
            args = fn.args
            positional = args.posonlyargs + args.args
            for a, d in zip(
                positional[len(positional) - len(args.defaults) :],
                args.defaults,
                strict=True,
            ):
                self.names[a.arg] = d
            for a, d in zip(args.kwonlyargs, args.kw_defaults, strict=True):
                if d is not None:
                    self.names[a.arg] = d
            self.names.update(_bindings(fn.body))

    def resolve(self, node: ast.AST, depth: int = 0) -> ast.AST:
        while isinstance(node, ast.Name) and node.id in self.names and depth < 8:
            nxt = self.names[node.id]
            if nxt is node:
                break
            node, depth = nxt, depth + 1
        return node


def _num(node: ast.AST, scope: _Scope, depth: int = 0) -> float | None:
    node = scope.resolve(node)
    if depth > 8:
        return None
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _num(node.operand, scope, depth + 1)
        return -v if v is not None else None
    if isinstance(node, ast.BinOp):
        a, b = _num(node.left, scope, depth + 1), _num(node.right, scope, depth + 1)
        if a is None or b is None:
            return None
        try:
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, (ast.Div, ast.FloorDiv)):
                return a / b if isinstance(node.op, ast.Div) else a // b
        except ZeroDivisionError:
            return None
    return None


def _length(node: ast.AST, scope: _Scope, depth: int = 0) -> int | None:
    """How many items iterating ``node`` yields, when the module says so."""
    node = scope.resolve(node)
    if depth > 8:
        return None
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return (
            None
            if any(isinstance(e, ast.Starred) for e in node.elts)
            else len(node.elts)
        )
    if isinstance(node, ast.Dict):
        return len(node.keys)
    if (
        isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp))
        and len(node.generators) == 1
        and not node.generators[0].ifs
    ):
        return _length(node.generators[0].iter, scope, depth + 1)
    if isinstance(node, ast.Call):
        f = node.func
        name = (
            f.id
            if isinstance(f, ast.Name)
            else f.attr
            if isinstance(f, ast.Attribute)
            else ""
        )
        if name == "range" and isinstance(f, ast.Name) and 1 <= len(node.args) <= 3:
            vals = [_num(a, scope) for a in node.args]
            if all(v is not None and float(v).is_integer() for v in vals):
                try:
                    return len(range(*(int(v) for v in vals)))
                except (ValueError, OverflowError):
                    return None
        if (
            name in ("enumerate", "sorted", "list", "tuple", "reversed", "set")
            and node.args
        ):
            return _length(node.args[0], scope, depth + 1)
        if name == "zip" and node.args:
            lens = [_length(a, scope, depth + 1) for a in node.args]
            return min(lens) if all(n is not None for n in lens) else None
        if (
            name in ("items", "keys", "values")
            and isinstance(f, ast.Attribute)
            and not node.args
        ):
            return _length(f.value, scope, depth + 1)
    return None


# --------------------------------------------------------------------------
# C1: the student's program started under the grader's venv
# --------------------------------------------------------------------------

_PY = re.compile(r"^python(?:\d+(?:\.\d+)?)?$")
_PIP = re.compile(r"^pip(?:\d+(?:\.\d+)?)?$")
_SHELLS = {"sh", "bash", "dash", "zsh", "ash"}
_SUBPROC = {
    "run",
    "call",
    "check_call",
    "check_output",
    "Popen",
    "system",
    "popen",
    "getoutput",
    "getstatusoutput",
    "create_subprocess_exec",
    "create_subprocess_shell",
    "spawn",
    "spawnu",
}
_EXEC = {
    "execvp",
    "execlp",
    "execvpe",
    "execlpe",
    "spawnvp",
    "spawnlp",
    "spawnvpe",
    "spawnlpe",
}
_SEP = re.compile(r"&&|\|\||\$\(|[;|&\n`(){}]")
_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_PREFIX_WORDS = {
    "exec",
    "command",
    "nohup",
    "nice",
    "time",
    "stdbuf",
    "builtin",
    "xargs",
}
_PATH_WORD = re.compile(r"(?<![A-Za-z0-9_])PATH(?![A-Za-z0-9_])")
_PATH_SET = re.compile(
    r"""environ\s*\[\s*['"]PATH['"]\s*\]\s*=|environ\.update\([^)]*\bPATH\b|"""
    r"""setenv\(\s*['"]PATH['"]|putenv\(\s*['"]PATH['"]|environ\.setdefault\(\s*['"]PATH['"]"""
)
_TS_PREFIX = re.compile(
    r"""(?:^|[\s;&])(?:export\s+)?PATH=["']?([^"'\s$]*?):?\$\{?PATH\}?""", re.M
)
_TS_INTERP = re.compile(r"""(\S*python[\d.]*)\s+(?:-\S+\s+)*-m\s+pytest\b""")


def _verifier_path(pkg: Path) -> dict:
    """What a test's bare program names resolve to, from tests/test.sh: the directories it puts first on PATH and
    whether pytest (so sys.executable) runs under a venv. No test.sh: the verifier bake's (venv first)."""
    text = _read(pkg / "tests" / "test.sh")
    if not text.strip():
        return {
            "dirs": [VERIFIER_VENV],
            "sys_exec": True,
            "pip": False,
            "source": "assumed (no tests/test.sh)",
        }
    lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]
    body = "\n".join(lines)
    dirs = [d for m in _TS_PREFIX.finditer(body) for d in m.group(1).split(":") if d]
    interp = next((m.group(1) for m in _TS_INTERP.finditer(body)), "")
    uv = bool(re.search(r"(?:^|\s)(?:uvx|uv\s+run)\s", body))
    image_bins = ("/usr/bin/", "/usr/local/bin/", "/bin/")
    sys_exec = (
        bool(dirs)
        or uv
        or (interp.startswith("/") and not interp.startswith(image_bins))
    )
    lock = _read(pkg / "environment" / "verifier" / "requirements.lock")
    pip = bool(dirs) and (
        any(d != VERIFIER_VENV for d in dirs)
        or re.search(r"(?m)^pip==", lock) is not None
    )
    return {
        "dirs": dirs or (["uv run environment"] if uv else []),
        "sys_exec": sys_exec,
        "pip": pip,
        "source": "tests/test.sh",
    }


def _string(node: ast.AST, scope: _Scope, depth: int = 0) -> str | None:
    """A str argument's text: constants, f-strings and + joins ({} for what is not known), names bound once."""
    node = scope.resolve(node)
    if depth > 8:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(
            str(v.value) if isinstance(v, ast.Constant) else "{}" for v in node.values
        )
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        a, b = _string(node.left, scope, depth + 1), _string(
            node.right, scope, depth + 1
        )
        if a is None and b is None:
            return None
        return (a if a is not None else "{}") + (b if b is not None else "{}")
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "join"
        and isinstance(node.func.value, ast.Constant)
        and node.args
    ):
        inner = scope.resolve(node.args[0])
        if isinstance(inner, (ast.List, ast.Tuple)):
            parts = [_string(e, scope, depth + 1) for e in inner.elts]
            return str(node.func.value.value).join(
                p if p is not None else "{}" for p in parts
            )
    return None


def _shell_programs(cmd: str) -> list[tuple[str, bool]]:
    """(program, sets its own PATH) for each simple command of a shell string."""
    out = []
    for seg in _SEP.split(cmd):
        words = seg.strip().split()
        explicit, i = False, 0
        while i < len(words):
            w = words[i]
            if _ASSIGN.match(w):
                explicit |= w.startswith("PATH=")
                i += 1
            elif w in _PREFIX_WORDS:
                i += 1
            elif os.path.basename(w) == "env":
                i += 1
                while i < len(words) and (
                    words[i].startswith("-") or _ASSIGN.match(words[i])
                ):
                    explicit |= words[i] in (
                        "-i",
                        "--ignore-environment",
                        "-",
                    ) or words[i].startswith("PATH=")
                    i += (
                        2 if words[i] in ("-u", "--unset", "-C", "--chdir", "-S") else 1
                    )
            elif os.path.basename(w) == "timeout":
                i += 1
                while i < len(words) and words[i].startswith("-"):
                    i += (
                        2 if words[i] in ("-s", "--signal", "-k", "--kill-after") else 1
                    )
                i += 1
            elif w == "sudo":
                i += 1
                while i < len(words) and words[i].startswith("-"):
                    i += 2 if words[i] in ("-u", "-g", "-C", "-D") else 1
            else:
                break
        if i < len(words):
            out.append((words[i].strip("\"'"), explicit))
    return out


def _argv_programs(elts: list[ast.AST], scope: _Scope) -> list[tuple[str, bool]]:
    """Programs an argv list starts: its head, or what a shell/env/timeout wrapper at its head runs."""
    if not elts:
        return []
    head = elts[0]
    if _is_sys_executable(head):
        return [("sys.executable", False)]
    which = _which_arg(scope.resolve(head), scope)
    if which:
        return [(which, False)]
    h = _string(head, scope)
    if h is None:
        return []
    base = os.path.basename(h.strip())
    rest = [_string(e, scope) for e in elts[1:]]
    if base in _SHELLS:
        login = any(
            r is not None
            and (r == "--login" or re.fullmatch(r"-[a-zA-Z]*l[a-zA-Z]*", r))
            for r in rest
        )
        for i, r in enumerate(rest):
            if (
                r is not None
                and re.fullmatch(r"-[a-zA-Z]*c[a-zA-Z]*", r)
                and i + 1 < len(rest)
            ):
                cmd = rest[i + 1]
                if cmd is None:
                    return []
                return [(p, e or login) for p, e in _shell_programs(cmd)]
        return []
    if base in ("env", "timeout", "nice", "nohup", "stdbuf", "sudo"):
        line = " ".join(r if r is not None else "{}" for r in [h, *rest])
        return _shell_programs(line)[:1]
    return [(h.strip(), False)]


def _is_sys_executable(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "executable"
        and isinstance(node.value, ast.Name)
        and node.value.id == "sys"
    )


def _which_arg(node: ast.AST, scope: _Scope) -> str | None:
    """`shutil.which("python3")` with no path=: the name it resolves through PATH."""
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, (ast.Attribute, ast.Name))
        and node.args
    ):
        name = node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
        if name == "which" and not any(k.arg == "path" for k in node.keywords):
            s = _string(node.args[0], scope)
            return s.strip() if s else None
    return None


def _command_programs(
    node: ast.AST, scope: _Scope, *, exec_style: bool = False
) -> list[tuple[str, bool]]:
    node = scope.resolve(node)
    if _is_sys_executable(node):
        return [("sys.executable", False)]
    if isinstance(node, (ast.List, ast.Tuple)):
        return _argv_programs(list(node.elts), scope)
    if isinstance(node, ast.Call):
        f = node.func
        if (
            isinstance(f, ast.Attribute)
            and f.attr == "split"
            and isinstance(f.value, ast.Name)
            and f.value.id == "shlex"
            and node.args
        ):
            s = _string(node.args[0], scope)
            return _shell_programs(s)[:1] if s else []
        which = _which_arg(node, scope)
        return [(which, False)] if which else []
    s = _string(node, scope)
    if s is None:
        return []
    return (
        [(s.strip().split()[0], False)]
        if exec_style and s.strip()
        else _shell_programs(s)
    )


def _env_sets_path(call: ast.Call, scope: _Scope) -> bool:
    for k in call.keywords:
        if k.arg != "env":
            continue
        value = scope.resolve(k.value)
        if _PATH_WORD.search(ast.unparse(value)):
            return True
        if isinstance(value, ast.Call):
            f = value.func
            name = (
                f.id
                if isinstance(f, ast.Name)
                else f.attr
                if isinstance(f, ast.Attribute)
                else ""
            )
            fn = scope.funcs.get(name)
            if fn is not None and _PATH_WORD.search(ast.unparse(fn)):
                return True
    return False


def _bad(prog: str, explicit: bool, venv: dict) -> bool:
    if explicit or not venv["dirs"] and prog != "sys.executable":
        return False
    if prog == "sys.executable":
        return venv["sys_exec"]
    return bool(_PY.match(prog) or (venv["pip"] and _PIP.match(prog)))


def _call_sites(tree: ast.AST) -> Iterator[tuple[ast.Call, ast.AST | None]]:
    """Every Call node paired with its innermost enclosing function (None at module level)."""
    stack = [(tree, None)]
    while stack:
        node, fn = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn = node
        if isinstance(node, ast.Call):
            yield node, fn
        stack.extend((child, fn) for child in ast.iter_child_nodes(node))


def _py_sites(path: Path, rel: str, venv: dict) -> list[tuple[str, int, str]]:
    tree = _parse(path)
    if tree is None or _PATH_SET.search(_read(path)):
        return []
    out = []
    base = _Scope(tree)
    scopes: dict[int, _Scope] = {}
    for node, fn in _call_sites(tree):
        if fn is None:
            scope = base
        else:
            scope = scopes.get(id(fn))
            if scope is None:
                scope = scopes[id(fn)] = _Scope(tree, fn, base)
        f = node.func
        name = (
            f.attr
            if isinstance(f, ast.Attribute)
            else f.id
            if isinstance(f, ast.Name)
            else ""
        )
        progs: list[tuple[str, bool]] = []
        if name == "which":
            which = _which_arg(node, scope)
            progs = [(which, False)] if which else []
        elif name in _SUBPROC or name in _EXEC:
            args = list(node.args[:1]) + [
                k.value for k in node.keywords if k.arg in ("args", "cmd", "command")
            ]
            for a in args:
                progs = _command_programs(a, scope, exec_style=name in _EXEC)
                if progs:
                    break
            if progs and _env_sets_path(node, scope):
                progs = []
        for prog, explicit in progs:
            if _bad(prog, explicit, venv):
                out.append((rel, node.lineno, prog))
                break
    seen: set[
        int
    ] = (
        set()
    )  # one site per line: `run([shutil.which("python3"), ...])` is one call site
    return [x for x in sorted(out) if not (x[1] in seen or seen.add(x[1]))]


def _sh_sites(
    path: Path, rel: str, venv: dict, *, test_sh: bool
) -> list[tuple[str, int, str]]:
    """Bare interpreter commands in a shell helper under tests/ (run from a test, so under the venv's PATH); in
    test.sh itself only after a line that exports a venv onto PATH for the rest of the script."""
    out, active = [], not test_sh
    for n, line in enumerate(_read(path).splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if test_sh and re.match(
            r"""^(?:export\s+)?PATH=["']?[^"'\s$]+:\$\{?PATH\}?["']?\s*$""", s
        ):
            active = True
            continue
        if not active or not venv["dirs"]:
            continue
        for prog, explicit in _shell_programs(s):
            if _bad(prog, explicit, venv):
                out.append((rel, n, prog))
                break
    return out


# Each test file's interpreter sites are independent, so a fork pool spreads
# the AST walks across cores; workers inherit _FORK_VENV copy-on-write.
_FORK_VENV: dict | None = None
_SITES_PARALLEL_MIN = 24


def _site_job(job: tuple[str, Path, str, bool]) -> list[tuple[str, int, str]]:
    kind, path, rel, test_sh = job
    if kind == "py":
        return _py_sites(path, rel, _FORK_VENV)
    return _sh_sites(path, rel, _FORK_VENV, test_sh=test_sh)


def _site_jobs(pkg: Path) -> list[tuple[str, Path, str, bool]]:
    jobs = [("py", p, str(p.relative_to(pkg)), False) for p in _test_files(pkg, ".py")]
    jobs += [("sh", p, str(p.relative_to(pkg)),
              p.name == "test.sh" and p.parent.name == "tests")
             for p in _test_files(pkg, ".sh")]
    return jobs


def interpreter_sites(pkg: Path, *, workers: int = 0) -> list[tuple[str, int, str]]:
    venv = _verifier_path(pkg)
    jobs = _site_jobs(pkg)
    if workers == 1 or len(jobs) < _SITES_PARALLEL_MIN:
        width = 1
    elif workers == 0:
        width = min(8, os.cpu_count() or 1)
    else:
        width = workers
    out = []
    if width > 1:
        global _FORK_VENV
        _FORK_VENV = venv
        try:
            ctx = multiprocessing.get_context("fork")
            with ProcessPoolExecutor(max_workers=width, mp_context=ctx) as pool:
                for found in pool.map(_site_job, jobs,
                                      chunksize=max(1, len(jobs) // (width * 4))):
                    out += found
                return sorted(out)
        except (OSError, ValueError, ImportError):
            pass  # no fork (restricted sandbox or spawn-only platform): serial
        finally:
            _FORK_VENV = None
    for kind, path, rel, test_sh in jobs:
        out += (_py_sites(path, rel, venv) if kind == "py"
                else _sh_sites(path, rel, venv, test_sh=test_sh))
    return sorted(out)


FIX_C1 = (
    "call the image's interpreter by its absolute path (find it with `./sandbox exec command -v python3`, "
    "e.g. /usr/local/bin/python3), or pass env= with PATH set to the image's own; never bare python, python3, "
    "pip or sys.executable"
)


def c1_hits(pkg: Path, parent: Path | None) -> list[str]:
    """Bare-interpreter call sites in pkg's tests, when there are more than the parent's tests had."""
    mine = interpreter_sites(pkg)
    base = (
        len(interpreter_sites(parent)) if parent is not None and parent.is_dir() else 0
    )
    if len(mine) <= base:
        return []
    venv = _verifier_path(pkg)
    where = ", ".join(venv["dirs"]) or "the grader's venv"
    return [
        f"C1: {f}:{line} starts the student's program with `{w}`, which resolves to the grader's own "
        f"interpreter ({where} first on PATH, per {venv['source']}), not the one the student installed "
        f"libraries into, so a correct solution can fail there; {FIX_C1}"
        for f, line, w in mine[:MAX_HITS]
    ]


# --------------------------------------------------------------------------
# C2: the time the tests allow against the grader's whole budget
# --------------------------------------------------------------------------

# Calls whose timeout= bounds a program the test runs (not a socket or HTTP wait, which caps a reply).
_WAITS = _SUBPROC | {
    "communicate",
    "wait",
    "wait_for",
    "expect",
    "expect_exact",
    "check_returncode",
}
_SH_TIMEOUT = re.compile(
    r"(?:^|[\s;&|(])timeout\s+(?:-\S+\s+(?:\S+\s+)?)*(\d+(?:\.\d+)?)([smh]?)\b"
)
_UNIT = {"": 1.0, "s": 1.0, "m": 60.0, "h": 3600.0}


def _deco_name(d: ast.AST) -> str:
    d = d.func if isinstance(d, ast.Call) else d
    return ast.unparse(d)


def _parametrize_count(decos: list[ast.AST], scope: _Scope) -> int:
    n = 1
    for d in decos:
        if isinstance(d, ast.Call) and _deco_name(d).endswith("mark.parametrize"):
            values = (
                d.args[1]
                if len(d.args) > 1
                else next((k.value for k in d.keywords if k.arg == "argvalues"), None)
            )
            k = _length(values, scope) if values is not None else None
            n *= max(k or 1, 1)
    return n


def _timeout_mark(decos: list[ast.AST], scope: _Scope) -> float | None:
    for d in decos:
        if (
            isinstance(d, ast.Call)
            and _deco_name(d).endswith("mark.timeout")
            and d.args
        ):
            return _num(d.args[0], scope)
    return None


def _is_fixture(fn: ast.AST) -> bool:
    return any(
        _deco_name(d).endswith("fixture") for d in getattr(fn, "decorator_list", [])
    )


def _fixture_params(fn: ast.AST, scope: _Scope) -> int:
    for d in fn.decorator_list:
        if isinstance(d, ast.Call) and _deco_name(d).endswith("fixture"):
            for k in d.keywords:
                if k.arg == "params":
                    return max(_length(k.value, scope) or 1, 1)
    return 1


class _Clock:
    """Seconds a function body can take, from the waits it states, loops multiplied, helpers followed."""

    def __init__(self, module: ast.Module):
        self.module = module
        self.base = _Scope(module)
        self.memo: dict[int, float] = {}

    def budget(self, fn: ast.AST, stack: tuple = ()) -> float:
        if id(fn) in self.memo:
            return self.memo[id(fn)]
        if id(fn) in stack or len(stack) > 8:
            return 0.0
        scope = _Scope(self.module, fn, self.base)
        total = sum(self._stmt(s, scope, 1.0, stack + (id(fn),)) for s in fn.body)
        self.memo[id(fn)] = total
        return total

    def module_code(self) -> float:
        body = [
            s
            for s in self.module.body
            if not isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ]
        return sum(self._stmt(s, self.base, 1.0, ()) for s in body)

    def _stmt(self, node: ast.AST, scope: _Scope, mult: float, stack: tuple) -> float:
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            return 0.0
        if isinstance(node, (ast.For, ast.AsyncFor)):
            n = _length(node.iter, scope) or 1
            return (
                self._stmt(node.iter, scope, mult, stack)
                + sum(self._stmt(s, scope, mult * n, stack) for s in node.body)
                + sum(self._stmt(s, scope, mult, stack) for s in node.orelse)
            )
        if isinstance(
            node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)
        ):
            n = 1
            for g in node.generators:
                n *= _length(g.iter, scope) or 1
            parts = (
                [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
            )
            return sum(self._stmt(p, scope, mult * n, stack) for p in parts)
        if isinstance(node, ast.If):
            return self._stmt(node.test, scope, mult, stack) + max(
                sum(self._stmt(s, scope, mult, stack) for s in node.body),
                sum(self._stmt(s, scope, mult, stack) for s in node.orelse),
            )
        total = 0.0
        if isinstance(node, ast.Call):
            total += mult * self._call(node, scope, stack)
        for child in ast.iter_child_nodes(node):
            total += self._stmt(child, scope, mult, stack)
        return total

    def _call(self, call: ast.Call, scope: _Scope, stack: tuple) -> float:
        f = call.func
        name = (
            f.attr
            if isinstance(f, ast.Attribute)
            else f.id
            if isinstance(f, ast.Name)
            else ""
        )
        for k in call.keywords:
            if k.arg == "timeout" and name in _WAITS:
                v = _num(k.value, scope)
                if v is not None and v > 0:
                    return v
        if name == "sleep" and call.args:
            v = _num(call.args[0], scope)
            return v if v is not None and v > 0 else 0.0
        if name == "wait_for" and len(call.args) > 1:
            v = _num(call.args[1], scope)
            return v if v is not None and v > 0 else 0.0
        if name in _SUBPROC and call.args:
            s = _string(call.args[0], scope)
            if s is None and isinstance(
                scope.resolve(call.args[0]), (ast.List, ast.Tuple)
            ):
                s = " ".join(
                    x or ""
                    for x in (
                        _string(e, scope) for e in scope.resolve(call.args[0]).elts
                    )
                )
            if s:
                waits = [
                    float(m.group(1)) * _UNIT[m.group(2)]
                    for m in _SH_TIMEOUT.finditer(s)
                ]
                if waits:
                    return sum(waits)
        target = None
        if isinstance(f, ast.Name):
            target = scope.funcs.get(f.id)
        elif (
            isinstance(f, ast.Attribute)
            and isinstance(f.value, ast.Name)
            and f.value.id in ("self", "cls")
        ):
            target = scope.funcs.get(f.attr)
        if target is not None:
            return self.budget(target, stack)
        return 0.0


def _ini_timeout(pkg: Path) -> float | None:
    for name, section in (
        ("pytest.ini", "pytest"),
        ("setup.cfg", "tool:pytest"),
        ("tox.ini", "pytest"),
    ):
        text = _read(pkg / "tests" / name)
        m = re.search(rf"(?ms)^\[{re.escape(section)}\](.*?)(?:^\[|\Z)", text)
        if m:
            t = re.search(r"(?m)^\s*timeout\s*=\s*(\d+(?:\.\d+)?)\s*$", m.group(1))
            if t:
                return float(t.group(1))
    return None


def test_time(pkg: Path) -> tuple[float, list[tuple[float, str]]]:
    """(seconds the tests allow in all, the contributions largest first)."""
    cap_all = _ini_timeout(pkg)
    items: list[tuple[float, str]] = []
    for p in _test_files(pkg, ".py"):
        tree = _parse(p)
        if tree is None:
            continue
        rel = str(p.relative_to(pkg))
        clock = _Clock(tree)
        base = clock.base
        fixtures = {
            n.name: n
            for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and _is_fixture(n)
        }
        for fx in fixtures.values():
            t = clock.budget(fx)
            if t:
                items.append((t, f"fixture {fx.name} ({rel}:{fx.lineno})"))
        t = clock.module_code()
        if t:
            items.append((t, f"module code ({rel})"))
        tests: list[tuple[ast.AST, list[ast.AST]]] = []
        for node in tree.body:
            if isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef)
            ) and node.name.startswith("test"):
                tests.append((node, node.decorator_list))
            elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                for m in node.body:
                    if isinstance(
                        m, (ast.FunctionDef, ast.AsyncFunctionDef)
                    ) and m.name.startswith("test"):
                        tests.append((m, node.decorator_list + m.decorator_list))
        for fn, decos in tests:
            body = clock.budget(fn)
            if not body:
                continue
            cap = _timeout_mark(decos, base) or cap_all
            per = min(body, cap) if cap else body
            n = _parametrize_count(decos, base)
            for a in fn.args.args:
                if a.arg in fixtures:
                    n *= _fixture_params(fixtures[a.arg], base)
            items.append(
                (
                    per * n,
                    f"{fn.name} {n} x {per:g} s ({rel}:{fn.lineno})"
                    if n > 1
                    else f"{fn.name} {per:g} s ({rel}:{fn.lineno})",
                )
            )
    for p in _test_files(pkg, ".sh"):
        if p.name == "test.sh" and p.parent.name == "tests":
            continue
        waits = [
            float(m.group(1)) * _UNIT[m.group(2)]
            for ln in _read(p).splitlines()
            if not ln.lstrip().startswith("#")
            for m in _SH_TIMEOUT.finditer(ln)
        ]
        if waits:
            items.append((sum(waits), f"timeouts in {p.relative_to(pkg)}"))
    items.sort(key=lambda x: -x[0])
    return sum(t for t, _ in items), items


def verifier_timeout(pkg: Path) -> float | None:
    v = (_toml(pkg).get("verifier") or {}).get("timeout_sec")
    return (
        float(v)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0
        else None
    )


def raise_verifier_timeout(pkg: Path) -> dict | None:
    """C2's repair: task.toml's [verifier] timeout_sec raised to what the tests allow plus a fifth and a minute for
    setup (never lowered; the rest of the file byte for byte). None when there is nothing to raise."""
    budget = verifier_timeout(pkg)
    total, _ = test_time(pkg)
    if budget is None or total <= budget:
        return None
    new = float(math.ceil(total * 1.2) + 60)
    path = pkg / "task.toml"
    text = _read(path)
    m = re.search(r"(?ms)^\[verifier\][ \t]*$(.*?)(?=^\[|\Z)", text)
    if not m:
        return None
    section, n = re.subn(
        r"(?m)^([ \t]*timeout_sec[ \t]*=[ \t]*)[0-9][0-9_]*(?:\.[0-9]*)?",
        lambda mm: f"{mm.group(1)}{new:.1f}",
        m.group(1),
        count=1,
    )
    if n != 1:
        return None
    path.write_text(text[: m.start(1)] + section + text[m.end(1) :])
    return {"from": budget, "to": new, "tests_allow": total}


def c2_hits(pkg: Path, parent: Path | None) -> list[str]:
    budget = verifier_timeout(pkg)
    if budget is None:
        return []
    total, items = test_time(pkg)
    if total <= budget:
        return []
    if parent is not None and parent.is_dir():
        p_budget = verifier_timeout(parent)
        p_total, _ = test_time(parent)
        if (
            p_budget is not None
            and p_total > p_budget
            and total <= p_total
            and budget >= p_budget
        ):
            return []  # the parent already overran by as much: not this rewrite's doing
    top = "; ".join(d for _, d in items[:3])
    need = math.ceil(total)
    return [
        f"C2: the tests allow up to {total:g} s in all ({top}) but task.toml [verifier] timeout_sec = "
        f"{budget:g}: the whole grader is stopped at {budget:g} s, so a correct solution that uses the time each "
        f"test allows fails. Raise [verifier] timeout_sec in task.toml to at least {need} plus headroom for setup, "
        f"or lower the per-test timeouts or the number of graded runs -- keeping every time limit instruction.md "
        f"states true"
    ]


# --------------------------------------------------------------------------
# C3: the machine the instruction describes against the box the task gets
# --------------------------------------------------------------------------

_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "six": 6,
    "eight": 8,
    "single": 1,
    "a single": 1,
}
_CPU = re.compile(
    r"\b(\d+|one|two|three|four|six|eight|a single|single)[\s-]+(?:v?cpus?|cpu[\s-]+cores?|"
    r"(?:processor[\s-]+)?cores?|processors?)\b",
    re.I,
)
_MEM_A = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(gb|gib|g|mb|mib|m)\b(?:\s+of)?\s+(?:ram|memory)\b", re.I
)
_MEM_B = re.compile(
    r"\b(?:ram|memory)(?:\s+limit)?(?:\s+of|\s*[:=]|\s+is)?\s+(\d+(?:\.\d+)?)\s*(gb|gib|g|mb|mib|m)\b",
    re.I,
)
_MACHINE = re.compile(
    r"\b(?:machines?|box|sandbox|container|vm|virtual machine|host|computer|server|hardware|"
    r"grad(?:er|ing|ed))\b",
    re.I,
)
_LIMIT = re.compile(
    r"\b(?:at most|no more than|less than|fewer than|under|below|up to|within|exceed\w*|peak\w*|"
    r"uses?|using|consum\w*|budget|cap(?:ped)?|stay\w*|allocate[ds]?|allocating|allocation\w*)\b[^.]{0,40}$",
    re.I,
)


def _sentence(text: str, start: int, end: int) -> tuple[int, str]:
    left = max(
        text.rfind(". ", 0, start),
        text.rfind(".\n", 0, start),
        text.rfind("\n\n", 0, start),
        text.rfind("\n- ", 0, start),
        text.rfind("\n* ", 0, start),
        text.rfind("! ", 0, start),
        text.rfind("? ", 0, start),
    )
    rights = [
        i
        for i in (text.find(". ", end), text.find(".\n", end), text.find("\n\n", end))
        if i >= 0
    ]
    lo = left + 1 if left >= 0 else 0
    return lo, text[lo : min(rights) + 1 if rights else len(text)]


def stated_machine(text: str) -> list[dict]:
    """CPU counts and memory sizes the text states for the machine (not limits on what a solution may use)."""
    out = []
    finds = [
        (
            "cpu",
            m,
            _WORDS.get(m.group(1).lower())
            if not m.group(1).isdigit()
            else int(m.group(1)),
        )
        for m in _CPU.finditer(text)
    ]
    for m in list(_MEM_A.finditer(text)) + list(_MEM_B.finditer(text)):
        v, unit = float(m.group(1)), m.group(2).lower()
        finds.append(("mem_gb", m, v / 1024 if unit.startswith("m") else v))
    seen = set()
    for kind, m, value in finds:
        if value is None or (kind, m.start()) in seen:
            continue
        lo, sent = _sentence(text, m.start(), m.end())
        before = text[lo : m.start()]
        if not _MACHINE.search(sent) or _LIMIT.search(before):
            continue
        seen.add((kind, m.start()))
        out.append(
            {
                "kind": kind,
                "value": value,
                "line": text.count("\n", 0, m.start()) + 1,
                "text": m.group(0),
                "sentence": " ".join(sent.split())[:200],
            }
        )
    return out


def _toml_box(pkg: Path) -> dict:
    env = _toml(pkg).get("environment") or {}
    box = {}
    cpus = env.get("cpus")
    if isinstance(cpus, (int, float)) and not isinstance(cpus, bool):
        box["cpu"] = float(cpus)
    mem = env.get("memory")
    if isinstance(env.get("memory_mb"), (int, float)):
        box["mem_gb"] = float(env["memory_mb"]) / 1024
    elif isinstance(mem, str):
        m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([gmk])?i?b?\s*", mem, re.I)
        if m:
            scale = {"g": 1.0, "m": 1 / 1024, "k": 1 / 1024**2, None: 1 / 1024**3}[
                m.group(2).lower() if m.group(2) else None
            ]
            box["mem_gb"] = float(m.group(1)) * scale
    return box


def _same(a: float, b: float) -> bool:
    return abs(a - b) < 0.05


def _fmt(kind: str, v: float) -> str:
    return f"{v:g} CPU" if kind == "cpu" else f"{v:g} GB"


def c3_hits(
    pkg: Path, parent: Path | None, box: dict | None, floor: dict | None = None
) -> list[str]:
    """``box``: the size the loop provisions (cpu, mem_gb); ``floor``: the row's box before this rewrite."""
    stated = stated_machine(_read(pkg / "instruction.md"))
    if not stated:
        return []
    inherited = (
        {
            (s["kind"], s["value"])
            for s in stated_machine(_read(parent / "instruction.md"))
        }
        if parent is not None and parent.is_dir()
        else set()
    )
    toml = _toml_box(pkg)
    out = []
    for s in stated:
        kind, value = s["kind"], s["value"]
        actual = (box or {}).get(kind)
        before = (floor or {}).get(kind)
        if (kind, value) in inherited:
            # a statement the parent made: held only to a box this rewrite raised past what it said
            if (
                actual is None
                or before is None
                or _same(float(actual), float(before))
                or not _same(value, float(before))
            ):
                continue
            wrong = [
                f"the box this task is now graded in has {_fmt(kind, float(actual))}"
            ]
        else:
            wrong = []
            if actual is not None and not _same(value, float(actual)):
                wrong.append(
                    f"the box this task is graded in has {_fmt(kind, float(actual))} (run/resources.json "
                    f"raised to what the reference solution measured, as the loop provisions it)"
                )
            if kind in toml and not _same(value, toml[kind]):
                wrong.append(
                    f"task.toml [environment] declares {_fmt(kind, toml[kind])}"
                )
        if wrong:
            out.append(
                f"C3: instruction.md line {s['line']} states {s['text']!r} for the machine "
                f"(in: {s['sentence']}) but "
                + " and ".join(wrong)
                + ". State exactly the box the task gets "
                "(and make task.toml [environment] say the same) or do not state a machine size"
            )
    return out[:MAX_HITS]


# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# C5: a test of a running service retries, bounded (EVOLVE_VERIFIER_SERVICE_RETRY)
# --------------------------------------------------------------------------

SERVICE_RETRY_ENV = "EVOLVE_VERIFIER_SERVICE_RETRY"
FIX_C5 = (
    "poll the service in a loop with a short sleep and a total bound (30-60 s), and fail only when it is still "
    "not up at the bound; keep what the test asserts about the service unchanged"
)
# Calls that reach a running service: an HTTP request, a socket connect, a database/cache client connect,
# a process manager's status. Matched on the dotted call name's last part(s).
_PROBE_CALLS = {
    "urlopen",
    "create_connection",
    "connect_ex",
    "HTTPConnection",
    "HTTPSConnection",
    "requests.get",
    "requests.post",
    "requests.put",
    "requests.delete",
    "requests.head",
    "requests.request",
    "httpx.get",
    "httpx.post",
    "httpx.Client",
    "psycopg2.connect",
    "psycopg.connect",
    "pymysql.connect",
    "redis.Redis",
    "redis.StrictRedis",
    "pika.BlockingConnection",
    "socket.connect",
    "sock.connect",
    "s.connect",
}
_PROBE_SHELL = re.compile(
    r"\b(?:curl|wget|nc|ncat|redis-cli|pg_isready|psql|mysql|mysqladmin|supervisorctl|"
    r"systemctl\s+is-active|service\s+\S+\s+status|ss\s+-\w*l|netstat|http)\b"
)
_RETRY_SHELL = re.compile(r"(?:--retry\b|\buntil\b|\bwhile\b|\bsleep\b|\bwait-for\b)")
_RETRY_NAMES = re.compile(
    r"retry|retries|wait_for|wait_until|eventually|poll|backoff|tenacity|_until\b", re.I
)


def service_retry_enabled() -> bool:
    """EVOLVE_VERIFIER_SERVICE_RETRY=1 (default off): the blind verifier is told to retry service probes, bounded,
    and C5 holds its tests to it."""
    value = os.environ.get(SERVICE_RETRY_ENV, "")
    if value not in ("", "0", "1"):
        raise ValueError(f"{SERVICE_RETRY_ENV} must be 1, 0 or unset, not {value!r}")
    return value == "1"


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    if isinstance(node, ast.Name):
        return node.id
    return ""


def _probes(fn: ast.AST, local: frozenset[str] = frozenset()) -> bool:
    """fn's own body reaches a running service: a client call, or a probe command handed to subprocess or to a
    helper defined in the same module (``local``)."""
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            name = _dotted(node.func)
            if name in _PROBE_CALLS or name.rsplit(".", 1)[-1] in _PROBE_CALLS - {
                "get",
                "post",
            }:
                return True
            if (
                name.rsplit(".", 1)[-1] == "connect"
                and node.args
                and isinstance(node.args[0], ast.Tuple)
            ):
                return True  # a socket's connect((host, port))
            if (name.rsplit(".", 1)[-1] in _SUBPROC or name in local) and node.args:
                text = " ".join(
                    n.value
                    for n in ast.walk(node.args[0])
                    if isinstance(n, ast.Constant) and isinstance(n.value, str)
                )
                if _PROBE_SHELL.search(text):
                    return True
    return False


def _retries(fn: ast.AST) -> bool:
    """fn's own body retries: a loop that sleeps, a retry-named decorator or helper, a shell retry flag."""
    for d in getattr(fn, "decorator_list", []):
        if _RETRY_NAMES.search(ast.unparse(d)) and "flaky" not in ast.unparse(d):
            return True
    for node in ast.walk(fn):
        if isinstance(node, (ast.For, ast.While, ast.AsyncFor)):
            if any(
                isinstance(n, ast.Call)
                and _dotted(n.func).rsplit(".", 1)[-1] == "sleep"
                for n in ast.walk(node)
            ):
                return True
        if isinstance(node, ast.Call) and _RETRY_NAMES.search(_dotted(node.func)):
            return True
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and _PROBE_SHELL.search(node.value)
            and _RETRY_SHELL.search(node.value)
        ):
            return True
    return False


def _calls(fn: ast.AST) -> set[str]:
    return {
        _dotted(n.func)
        for n in ast.walk(fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }


def service_tests(pkg: Path) -> list[tuple[str, int, str, str]]:
    """Test functions (and the fixtures/helpers they reach in the same module) that probe a running service with
    no bounded retry anywhere on the way: (file, line, test name, source)."""
    out = []
    for path in _test_files(pkg, ".py"):
        tree = _parse(path)
        if tree is None:
            continue
        rel = str(path.relative_to(pkg))
        fns = {
            n.name: n
            for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        memo: dict[str, tuple[bool, bool]] = {}
        autouse = {
            name
            for name, fn in fns.items()
            if any(
                "fixture" in _deco_name(d)
                and "autouse" in ast.unparse(d)
                and "True" in ast.unparse(d)
                for d in fn.decorator_list
            )
        }

        def reach(name: str, seen: frozenset = frozenset()) -> tuple[bool, bool]:
            """(probes, retries) of fn and everything it calls here; a retry anywhere on the path covers it."""
            if name in memo:
                return memo[name]
            fn = fns[name]
            probe, retry = _probes(fn, frozenset(fns)), _retries(fn)
            args = {a.arg for a in fn.args.args}  # pytest fixtures by parameter name
            if name.startswith("test"):
                args |= autouse
            for callee in (_calls(fn) | args) & fns.keys():
                if callee in seen or callee == name:
                    continue
                p, r = reach(callee, seen | {name})
                if p and not r:
                    probe = True
                retry = retry or (r and p)
            memo[name] = (probe, retry)
            return memo[name]

        for name, fn in fns.items():
            if not name.startswith("test"):
                continue
            probe, retry = reach(name)
            if probe and not retry:
                out.append((rel, fn.lineno, name, ast.unparse(fn)))
    return out


def c5_hits(pkg: Path, parent: Path | None) -> list[str]:
    """Service tests with no bounded retry, among those the parent's tests did not already have verbatim."""
    base = (
        {src for *_, src in service_tests(parent)}
        if parent is not None and parent.is_dir()
        else set()
    )
    found = [
        (f, line, name) for f, line, name, src in service_tests(pkg) if src not in base
    ]
    return [
        f"C5: {f}:{line} {name} checks a running service once, with no bounded retry: a grader that starts "
        f"right after the service was (re)started can fail a correct solution on the race; {FIX_C5}"
        for f, line, name in found[:MAX_HITS]
    ]


def hits(
    pkg: Path,
    parent: Path | None,
    *,
    box: dict | None = None,
    floor: dict | None = None,
    checks: tuple[str, ...] = ("C1", "C2", "C3"),
    errors: list[str] | None = None,
) -> list[str]:
    """Every check in ``checks`` on the package. A check that cannot run adds no hit (it must not cost the
    rewrite) and, when ``errors`` is given, appends why."""
    out = []
    for name, fn in (
        ("C1", lambda: c1_hits(pkg, parent)),
        ("C2", lambda: c2_hits(pkg, parent)),
        ("C3", lambda: c3_hits(pkg, parent, box, floor)),
        ("C5", lambda: c5_hits(pkg, parent)),
    ):
        if name not in checks:
            continue
        try:
            out += fn()
        except Exception as e:  # noqa: BLE001
            if errors is not None:
                errors.append(f"{name}: {type(e).__name__}: {e}"[:300])
    return out
