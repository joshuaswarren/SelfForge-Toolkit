# Ported from facebookresearch/ArtRL evolve/check_tests_leak.py.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# BSD 3-Clause License -- see data/bsd-3-clause-artrl.txt.

"""Does a rewrite put the grader's tests into the student's image?

Easier rewrites copied the grading file into the image
(``COPY files/test_outputs.py /tests/test_outputs.py``, "shipping the promised
/tests/test_outputs.py"), and 0/12 became 11/12 by reading the test. Neither
the blind verifier nor the probes caught it. This is the deterministic rule the
loop's acceptance gate applies (reproduce_loop._guard_rejection), and the same
rule post hoc over rewrite directories.

A rewrite leaks when, compared with the task's original (rev 0) package,

- by path: a Dockerfile under environment/ gains a COPY/ADD whose files land
  under /tests, a RUN that writes into /tests, or a WORKDIR in /tests, or a
  compose file under environment/ gains a volume mounted at /tests;
- by content: a non-empty file that reaches the sandbox has the sha256 of a
  test-code file in tests/ (the rewrite's, the original's, or any other
  tests/ given), and no file reaching the original's sandbox has that sha256.
  Test code is what the grader runs or what defines tests (test_code_files):
  files named test_*, *_test.*, conftest*, test.sh or run_tests*, pytest
  configs, and whatever those run or import from tests/ -- a file test.sh
  hands to python, bash, sh, pytest or source, a sibling module a Python test
  imports. Everything else in tests/ is a reference the grader compares
  against: a CA cert, a conditions .toml, a starter JSON, a target output, a
  copy of the seed code to diff against (knapsack.py kept as
  original_knapsack.py). The statement hands those to the student, so the
  image holding them is no leak (12 rewrites
  flagged that way). Only static references are followed -- import/from
  statements and script invocations in test.sh and the test files; a file
  loaded dynamically (importlib spec_from_file_location, runpy,
  exec(open(...))) is not traced, so a seed copy kept in tests/ and loaded
  that way is not flagged.

A file under environment/ reaches the sandbox only as a local COPY/ADD source
of the Dockerfile (data prep packs exactly those into the build context:
prepare_rts_data._build_context) or under environment/seeds/ (uploaded to
/workspace before the agent runs: grading.seed_workspace). One that merely sits
in environment/ is never shipped, so it is no leak; tests/ itself is uploaded
only at grading.

Only what the rewrite adds counts: a finding the original package already has
is left out. Stdlib only, so it runs anywhere a rewrite tree can be read.

Usage:
    python3 check_tests_leak.py [--original PKG_OR_DIR] [--json] PATH...

PATH is a rewrite directory (holding package/ and rewrite.json), a task package
(holding environment/), or any tree of them. The original is ``--original``
(one task package, or a directory holding one package per task id), else the
``r0/`` of the task directory a rewrite sits in (``tasks/<id>/rewrites/<x>``).
Exit status 1 when any rewrite leaks, 2 when one has no original to compare.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import posixpath
import re
import shlex
import sys
from pathlib import Path

TESTS_MOUNT = "/tests"

_DOCKERFILE = re.compile(
    r"^(Dockerfile|Containerfile)([._-].*)?$|.*\.(Dockerfile|dockerfile)$"
)
_COMPOSE = re.compile(r"^(docker-)?compose[^/]*\.ya?ml$")
_TESTS_TOKEN = re.compile(r"""(?<![\w.$/-])/tests(?=$|[/\s"';&|)])""")
_REDIRECT_TO_TESTS = re.compile(r""">>?\s*["']?/tests(?=$|[/\s"';&|)])""")
# A RUN segment that mentions /tests without writing there: reading, testing,
# removing. Every other command naming /tests (cp, mv, tee, mkdir, curl -o,
# cd, ...) counts as writing into it; a redirect into /tests always does.
_READ_ONLY = {
    "ls",
    "cat",
    "test",
    "[",
    "stat",
    "rm",
    "find",
    "grep",
    "head",
    "tail",
    "echo",
    "printf",
    "true",
}
_COMPOSE_VOLUME = re.compile(
    r"""^\s*-\s*["']?[^\s"':]+:(/tests(?:/[^\s"':]*)?)(?::\w+)?["']?\s*$"""
)


def sha256_file(path: Path) -> str:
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
    """(keyword, arguments) per Dockerfile instruction, continuations joined,
    comments and heredoc bodies kept inside the RUN they belong to."""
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
        # A heredoc (RUN <<EOF / cat > /tests/x <<EOF): its body is the command.
        for tag in re.findall(r"<<-?\s*['\"]?([A-Za-z_]\w*)['\"]?", args):
            end = next(
                (j for j in range(i, len(lines)) if lines[j].strip() == tag), None
            )
            if end is not None:
                args += "\n" + "\n".join(lines[i:end])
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
    """The files and directories of the build context ``src`` names."""
    pattern = posixpath.normpath(src).lstrip("/")
    if re.match(r"^\w+://", src):
        return []
    hits = [env] if pattern in ("", ".") else list(env.glob(pattern))
    return [h for h in hits if h.resolve().is_relative_to(env.resolve())]


def _landing(env: Path, srcs: list[str], dest: str) -> list[tuple[str, str]]:
    """(source, landing path) for each file the sources name in the build
    context, or the destination itself when a source matches nothing there
    (a URL, a --from stage)."""
    out = []
    many = len(srcs) > 1 or dest.endswith("/")
    for src in srcs:
        hits = _context_hits(env, src)
        if not hits:
            out.append(
                (
                    src,
                    dest
                    if not many
                    else posixpath.join(dest, posixpath.basename(src.rstrip("/"))),
                )
            )
            continue
        for hit in hits:
            if hit.is_dir():
                for f in _files(hit):
                    out.append(
                        (
                            str(f.relative_to(env)),
                            posixpath.join(dest, str(f.relative_to(hit))),
                        )
                    )
            else:
                out.append(
                    (
                        str(hit.relative_to(env)),
                        posixpath.join(dest, hit.name) if many else dest,
                    )
                )
    return out


def dockerfile_findings(env: Path, dockerfile: Path) -> list[str]:
    """Each instruction of ``dockerfile`` (built from ``env``) that puts
    something under /tests, as one finding string."""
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
            dest = posixpath.join(workdir, words[-1])
            landed = [
                to for _src, to in _landing(env, words[:-1], dest) if _under_tests(to)
            ]
            if _under_tests(dest) or landed:
                found.append(f"path: {shown}")
        elif kw == "RUN" and _TESTS_TOKEN.search(args):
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
    found = []
    for f in _files(env):
        if _DOCKERFILE.match(f.name):
            found += dockerfile_findings(env, f)
        elif _COMPOSE.match(f.name):
            found += compose_findings(env, f)
    return found


def shipped_files(package: Path) -> list[Path]:
    """The files of ``package``/environment that reach the sandbox: every
    local COPY/ADD source of a Dockerfile there (not one copied --from another
    stage) and everything under environment/seeds/."""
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


_PYTEST_CONFIGS = {
    "pytest.ini",
    "tox.ini",
    "setup.cfg",
    "pyproject.toml",
    "pytest.toml",
}
_PYTEST_SECTION = re.compile(r"^\s*\[(tool[.:])?pytest\b", re.M)
_TEST_NAME = re.compile(r"^(test_.*|.*_test\.[^.]+|conftest.*|test\.sh|run_tests.*)$")
# The commands whose file arguments a test script runs.
_RUNNERS = {"python", "python3", "bash", "sh", "pytest", "py.test", "source", "."}
_SHELL_SUFFIXES = {".sh", ".bash"}


def _named_test_code(path: Path) -> bool:
    if _TEST_NAME.match(path.name) or path.name in _PYTEST_CONFIGS:
        return True
    if path.suffix in (".ini", ".cfg", ".toml"):
        return bool(_PYTEST_SECTION.search(path.read_text(errors="replace")))
    return False


def _script_runs(script: str, tests: Path) -> set[Path]:
    """Files under ``tests`` a shell script hands to a runner (python x.py,
    bash x.sh, pytest x.py, source x, python -m pytest x.py)."""
    out: set[Path] = set()
    for line in re.split(r"\n|&&|\|\||;|\|", script):
        try:
            words = shlex.split(line, comments=True)
        except ValueError:
            words = line.split()
        if not any(posixpath.basename(w) in _RUNNERS for w in words):
            continue
        for w in words:
            rel = re.sub(r"^(\$\{?\w+\}?/|/tests/|\./)+", "", w)
            # Only /tests/... maps into tests/; any other absolute path (an
            # output like --ctrf /logs/verifier/ctrf.json) is never looked up
            # on the machine running this, nor is a path escaping tests/.
            if not rel or w.startswith("-") or rel.startswith("/"):
                continue
            cand = tests / rel
            if cand.is_file() and tests.resolve() in cand.resolve().parents:
                out.add(cand)
    return out


def _python_imports(source: str, tests: Path, here: Path) -> set[Path]:
    """Modules under ``tests`` a Python file imports by name: name.py beside
    it or at the tests/ root, or a package directory's files."""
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
    """The files of ``tests`` the grader runs or that define tests: those
    named like test code, and, to closure, what a shell script among them
    runs and what a Python file among them imports from tests/."""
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
    # The same instruction in the original counts as the original's, whichever
    # Dockerfile path or wrapping it appears with.
    return " ".join(finding.split(": ", 2)[-1].split())


def tests_leak(
    package: Path, original: Path, extra_tests: list[Path] | tuple[Path, ...] = ()
) -> list[str]:
    """Findings for each way ``package`` puts a tests/ file into the student's
    sandbox that ``original`` (the task's rev 0 package) does not; empty when
    clean."""
    old = {_norm(f) for f in path_findings(original)}
    found = [f for f in path_findings(package) if _norm(f) not in old]
    tests: dict[str, str] = {}
    for d in (package / "tests", original / "tests", *extra_tests):
        for f in sorted(test_code_files(d)):
            if f.stat().st_size:
                tests.setdefault(
                    sha256_file(f), f"{d.parent.name}/tests/{f.relative_to(d)}"
                )
    baseline = {sha256_file(f) for f in shipped_files(original)}
    for f in shipped_files(package):
        if not f.stat().st_size:
            continue
        digest = sha256_file(f)
        if digest in tests and digest not in baseline:
            found.append(
                f"content: environment/{f.relative_to(package / 'environment')} "
                f"is a copy of {tests[digest]}"
            )
    return found


def _package(path: Path) -> Path | None:
    for cand in (path / "package", path):
        if (cand / "environment").is_dir() or (cand / "tests").is_dir():
            return cand
    return None


def _targets(paths: list[Path]) -> list[Path]:
    """Each path that is itself a rewrite directory or a package, and every
    rewrite directory (one holding rewrite.json) under the others. A package
    met inside a tree (a revision r<N>, a rewrite's package/) is not one."""
    out: list[Path] = []

    def walk(p: Path) -> None:
        if (p / "rewrite.json").is_file():
            out.append(p)
        elif not (p / "environment").is_dir():
            for child in sorted(c for c in p.iterdir() if c.is_dir()):
                walk(child)

    for p in paths:
        p = p.resolve()
        out.append(p) if (p / "environment").is_dir() else walk(p)
    return out


def _task_id(target: Path) -> str | None:
    meta = target / "rewrite.json"
    if meta.is_file():
        try:
            return str(json.loads(meta.read_text()).get("task") or "") or None
        except ValueError:
            pass
    if target.parent.name == "rewrites":
        return target.parent.parent.name
    return None


def original_for(target: Path, original: Path | None) -> Path | None:
    tid = _task_id(target)
    if original is not None:
        if (original / "environment").is_dir():
            return original
        for cand in (original / str(tid), original / str(tid) / "r0"):
            if tid and (cand / "environment").is_dir():
                return cand
        return None
    if target.parent.name == "rewrites" and (target.parent.parent / "r0").is_dir():
        return target.parent.parent / "r0"
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--original", type=Path, default=None)
    ap.add_argument("--json", action="store_true", help="one JSON object per rewrite")
    a = ap.parse_args(argv)
    leaks = missing = 0
    targets = _targets(a.paths)
    for target in targets:
        pkg, orig = _package(target), original_for(target, a.original)
        meta = target / "rewrite.json"
        status = None
        if meta.is_file():
            try:
                status = json.loads(meta.read_text()).get("status")
            except ValueError:
                pass
        if pkg is None or orig is None:
            missing += 1
            row = {
                "rewrite": str(target),
                "status": status,
                "verdict": "no_original" if pkg else "no_package",
            }
        else:
            found = tests_leak(pkg, orig)
            leaks += bool(found)
            row = {
                "rewrite": str(target),
                "status": status,
                "original": str(orig),
                "verdict": "leak" if found else "clean",
                "findings": found,
            }
        if a.json:
            print(json.dumps(row))
        else:
            print(
                f"{row['verdict'].upper():11s} {target}"
                + (f"  [{status}]" if status else "")
            )
            for f in row.get("findings") or []:
                print(f"    {f}")
    print(
        f"# {len(targets)} checked, {leaks} leak, {missing} not comparable",
        file=sys.stderr,
    )
    return 1 if leaks else 2 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
