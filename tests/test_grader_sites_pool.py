"""Parity tests for the grader_static_checks C1 fast path: the single-pass
call/owner walk, lazy per-function scopes, fingerprint-memoized reads/parses,
and the fork-pooled interpreter_sites must produce identical sites."""

import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import grader_static_checks as g  # noqa: E402


# Verbatim pre-PR owner-map + _py_sites for reference.
def _ref_owner(tree):
    fns = [n for n in ast.walk(tree)
           if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    owner = {}
    for fn in fns:  # innermost function wins (walk order is outer first)
        for n in ast.walk(fn):
            owner[id(n)] = fn
    return owner


def _ref_py_sites(path, rel, venv):
    tree = g._parse(path)
    if tree is None or g._PATH_SET.search(g._read(path)):
        return []
    out = []
    owner = _ref_owner(tree)
    base = g._Scope(tree)
    scopes = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = owner.get(id(node))
        scope = (base if fn is None
                 else scopes.setdefault(id(fn), g._Scope(tree, fn, base)))
        f = node.func
        name = (f.attr if isinstance(f, ast.Attribute)
                else f.id if isinstance(f, ast.Name) else "")
        progs = []
        if name == "which":
            which = g._which_arg(node, scope)
            progs = [(which, False)] if which else []
        elif name in g._SUBPROC or name in g._EXEC:
            args = list(node.args[:1]) + [
                k.value for k in node.keywords
                if k.arg in ("args", "cmd", "command")]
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
    seen = set()
    return [x for x in sorted(out) if not (x[1] in seen or seen.add(x[1]))]


SOURCE = '''
import subprocess, shutil, sys, os
PY = sys.executable

def outer(cmd):
    subprocess.run(cmd)
    def inner():
        subprocess.call("python3 x.py", shell=True)
        def deep():
            subprocess.check_output(["pip", "install", "x"])
        deep()
    inner()
    subprocess.run([PY, "-V"], env={"PATH": "/img"})

@dec(a=subprocess.run(["python", "-V"]))
def decorated():
    pass

top = os.system("python -V")
which = shutil.which("python" + "3")
'''


def test_call_sites_owner_matches_walk_order():
    tree = ast.parse(SOURCE)
    owner = _ref_owner(tree)
    for node, fn in g._call_sites(tree):
        assert fn is owner.get(id(node)), (node.lineno, getattr(fn, "name", None))
    # every Call the walk would visit is visited
    assert (sorted(n.lineno for n, _ in g._call_sites(tree))
            == sorted(n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call)))


def test_lazy_scope_per_function_not_per_call():
    calls = [n for n, _ in g._call_sites(ast.parse(SOURCE))]
    owners = {id(fn) for _, fn in g._call_sites(ast.parse(SOURCE)) if fn}
    # the old path built a scope per Call node; the fix builds one per function
    assert len(calls) > 2 * len(owners) > 0


def _pkg(root, n_files=3):
    tests = root / "tests"
    tests.mkdir(parents=True)
    for f in range(n_files):
        (tests / f"test_m{f}.py").write_text(SOURCE)
    (tests / "test.sh").write_text(
        'export PATH="/img/bin:$PATH"\npython3 run.py\n')
    (root / "task.toml").write_text('package = "x"\n')
    return root


def test_py_sites_matches_reference(tmp_path):
    pkg = _pkg(tmp_path)
    venv = g._verifier_path(pkg)
    for p in g._test_files(pkg, ".py"):
        rel = str(p.relative_to(pkg))
        assert g._py_sites(p, rel, venv) == _ref_py_sites(p, rel, venv), rel


def test_interpreter_sites_pool_matches_serial(tmp_path):
    pkg = _pkg(tmp_path, 40)  # past the pool threshold
    serial = g.interpreter_sites(pkg, workers=1)
    assert g.interpreter_sites(pkg, workers=4) == serial
    assert g.interpreter_sites(pkg, workers=0) == serial
    assert serial  # corpus has real sites


def test_parse_memo_revalidates_on_rewrite(tmp_path):
    f = tmp_path / "x.py"
    f.write_text("x = 1\n")
    t1 = g._parse(f)
    f.write_text("y_long_name = 2\n")
    t2 = g._parse(f)
    assert [t.body[0].targets[0].id for t in (t1, t2)] == ["x", "y_long_name"]
    assert g._read(f) == "y_long_name = 2\n"


def test_unparseable_and_path_set_files_still_shortcircuit(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text("def (:\n")
    setter = tmp_path / "set.py"
    setter.write_text("import os\nos.environ['PATH'] = '/x'\nsubprocess.run('python')\n")
    venv = {"dirs": [], "sys_exec": "", "pip": False, "source": "t"}
    assert g._py_sites(bad, "bad.py", venv) == []
    assert g._py_sites(setter, "set.py", venv) == []
