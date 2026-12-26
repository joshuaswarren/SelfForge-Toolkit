#!/usr/bin/env python3
"""ABBA bench: grader_static_checks.hits before vs after the C1 fast path.

Serial arm: `hits()` with `_read`, `_parse`, `_py_sites` and
`interpreter_sites` monkeypatched to the verbatim pre-PR versions — the full
old path including unmemoized reads/parses.
Fast arm: `hits()` unpatched — fingerprint memos, single-pass `_call_sites`,
lazy per-function scopes, and the fork-pooled `interpreter_sites`.
Hits parity is asserted every round.
"""
from __future__ import annotations

import ast
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grader_static_checks as g  # noqa: E402

FILES, FNS_PER_FILE, ROUNDS = 90, 14, 4


def _ref_read(path):  # verbatim pre-PR _read
    try:
        return path.read_text(errors="replace")
    except OSError:
        return ""


def _ref_parse(path):  # verbatim pre-PR _parse
    try:
        return ast.parse(_ref_read(path))
    except (SyntaxError, ValueError):
        return None


def _ref_py_sites(path, rel, venv):  # verbatim pre-PR _py_sites
    tree = _ref_parse(path)
    if tree is None or g._PATH_SET.search(_ref_read(path)):
        return []
    out = []
    fns = [
        n
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    owner: dict[int, ast.AST] = {}
    for fn in fns:  # innermost function wins (walk order is outer first)
        for n in ast.walk(fn):
            owner[id(n)] = fn
    base = g._Scope(tree)
    scopes: dict[int, g._Scope] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = owner.get(id(node))
        scope = (
            base if fn is None else scopes.setdefault(id(fn), g._Scope(tree, fn, base))
        )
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
            which = g._which_arg(node, scope)
            progs = [(which, False)] if which else []
        elif name in g._SUBPROC or name in g._EXEC:
            args = list(node.args[:1]) + [
                k.value for k in node.keywords if k.arg in ("args", "cmd", "command")
            ]
            for a in args:
                progs = g._command_programs(a, scope, exec_style=name in g._EXEC)
                if progs:
                    break
            if progs and g._env_sets_path(node, scope):
                progs = []
        for prog, explicit in progs:
            if g._bad(prog, explicit, venv):
                out.append((rel, node.lineno, prog))
                break
    seen: set[int] = set()
    return [x for x in sorted(out) if not (x[1] in seen or seen.add(x[1]))]


def _ref_interpreter_sites(pkg):  # verbatim pre-PR interpreter_sites
    venv = g._verifier_path(pkg)
    out = []
    for p in g._test_files(pkg, ".py"):
        out += _ref_py_sites(p, str(p.relative_to(pkg)), venv)
    for p in g._test_files(pkg, ".sh"):
        out += g._sh_sites(
            p,
            str(p.relative_to(pkg)),
            venv,
            test_sh=p.name == "test.sh" and p.parent.name == "tests",
        )
    return sorted(out)


MODULE = '''
import os
import subprocess
import sys
import shutil
from pathlib import Path

PY = sys.executable
RUNNER = "/opt/tmax-verifier/bin/python3"


def helper_{f}_{i}(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


class TestThing{i}:
    def test_probe_{f}_{i}(self, tmp_path):
        prog = shutil.which("python" + "3")
        subprocess.run([prog, "-c", "print(1)"])
        subprocess.check_call(["python3", str(tmp_path / "s.py")])
        subprocess.Popen("pip install x", shell=True)
        os.system("python -V")
        subprocess.run([PY, "-m", "pytest", "-x"], env={{"PATH": "/img/bin"}})
        subprocess.run([shutil.which("node"), "x.js"])
        helper_{f}_{i}(["python", "-V"])
        def nested():
            subprocess.call("python3 -m cibw", shell=True)
            return subprocess.check_output(["pip", "--version"])
        nested()

    def test_other_{f}_{i}(self):
        p = subprocess.run(args="python - <<EOF", shell=True)
        subprocess.run(cmd=[sys.executable, "-V"])
        subprocess.check_output("python2 --version", shell=True)
        subprocess.run(command="python3 -c pass", shell=True)
'''


def _pkg(root: Path, files: int) -> Path:
    tests = root / "tests"
    tests.mkdir(parents=True)
    for f in range(files):
        body = "".join(MODULE.format(f=f, i=i) for i in range(FNS_PER_FILE))
        (tests / f"test_mod_{f:03d}.py").write_text(body)
    (tests / "test.sh").write_text(
        'export PATH="/img/bin:$PATH"\npython3 run.py\npip install x\n')
    (tests / "helper.sh").write_text('python -V\n')
    (root / "task.toml").write_text('package = "bench"\n')
    return root


def _run_serial(pkg, parent):
    saved = {k: getattr(g, k) for k in ("_read", "_parse", "_py_sites", "interpreter_sites")}
    g._read, g._parse, g._py_sites, g.interpreter_sites = (
        _ref_read, _ref_parse, _ref_py_sites, _ref_interpreter_sites)
    try:
        return g.hits(pkg, parent)
    finally:
        for k, v in saved.items():
            setattr(g, k, v)


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="grader_checks_bench_"))
    pkg, parent = _pkg(root / "pkg", FILES), _pkg(root / "parent", FILES // 3)
    # the payload itself must be identical before timing starts
    assert (g.interpreter_sites(pkg, workers=1) == _ref_interpreter_sites(pkg)
            == g.interpreter_sites(pkg, workers=4))
    times = {"serial": [], "pooled": []}
    ref = None
    for r in range(ROUNDS):
        for arm in ("serial", "pooled") if r % 2 == 0 else ("pooled", "serial"):
            t0 = time.perf_counter()
            got = (_run_serial(pkg, parent) if arm == "serial"
                   else g.hits(pkg, parent))
            times[arm].append(time.perf_counter() - t0)
            if ref is None:
                ref = got
            assert got == ref, f"{arm} hits differ"
    a = sum(times["serial"]) / len(times["serial"]) * 1e3
    b = sum(times["pooled"]) / len(times["pooled"]) * 1e3
    print(f"serial {a:.1f} ms  pooled {b:.1f} ms  speedup {a / b:.2f}x"
          f"  ({ROUNDS} rounds, {len(ref)} hits asserted identical)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
