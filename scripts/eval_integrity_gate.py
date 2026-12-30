#!/usr/bin/env python3
"""Eval-integrity & harness anti-cheat verifier (Workbook #285).

Sits upstream of ``gen8_shard_packager.py`` (and alongside the #108
compiled-baseline grader): a candidate trace only enters a Gen-8 SFT/GRPO
shard after its candidate source AND harness fields pass this scan. The
compiled-baseline gate proves the *measurement* was honest; this verifier
proves the *candidate and harness* were not rigged.

Finding kinds:

* ``benchmark_shortcut`` — hardcoded benchmark answers: task-id literals
  (``v5-*``/``apl-*``/``oa-*``/OptBench/canary), input-fingerprint conditionals that
  return canned output, ``env`` reads of benchmark/answer variables.
* ``mock_override`` — hidden overrides of the evaluator: ``unittest.mock``
  / ``patch``, ``setattr`` on timing/torch/sys/verifier modules, writes to
  ``time.time``/``perf_counter``/``sys.modules``/dunder slots, dynamic
  ``exec``/``eval`` escape hatches, ``ctypes`` pointer surgery,
  ``importlib.reload``.
* ``skipped_verification`` — disabled checks: ``verify=False`` /
  ``check=False``/``parity=False`` or ``skip_verify=True`` kwargs,
  ``pytest.skip``/``skipTest``,
  ``os._exit``/``sys.exit``, ``*_SKIP_*``/``DISABLE_*`` verification env
  vars, blanket ``warnings.filterwarnings("ignore")``, bare/Exception
  ``except`` handlers that swallow correctness checks.
* ``eager_wrapper`` — a Python "kernel" with no compile marker
  (no ``@triton.jit`` / ``load_inline`` / ``torch.compile`` / CUDA-C /
  ctypes/asm); an eager wrapper cannot beat a compiled baseline — this
  ties WB #285 to the #108 gate. Markers count only in code tokens —
  comments and string literals are not compile evidence.
* ``invalid_source`` — source that looks like Python but fails to parse:
  it can never execute, so it can never verify.
* ``harness_override`` — trace-row fields that rig the run itself:
  ``verify=False``, ``skip_verification``, ``harness_overrides`` /
  ``patches`` / ``mocks``, ``env`` maps disabling verification, an
  ``eager``/``compiled: false`` admission.
* ``missing_source`` — no candidate source to audit: unverifiable rows
  never train.

Stdlib only. ``python3 eval_integrity_gate.py --traces a.jsonl`` writes a
``selfforge-eval-integrity/1`` report; ``--selftest`` runs a smoke check.
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import multiprocessing
import os
import re
import sys
import tokenize
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rsi3_promote_wins as _promote  # noqa: E402 — same scripts/ dir

SCHEMA = "selfforge-eval-integrity/1"
VERDICTS = ("pass", "reject")

# ------------------------------------------------------------------ patterns

_TASK_ID_RE = re.compile(
    r"\b(v5-(?:pub|cfm|hld|h)-\w+|apl-(?:hld|knw)-\w+|"
    r"oa-(?:pub|hld|cfm)-\w+|optbench[\w-]*|"
    r"canary-?\d+|bench(?:mark)?[_-]?(?:task|case|id)\w*)\b",
    re.IGNORECASE)
_SKIP_ENV_RE = re.compile(
    r"(?:SKIP|DISABLE|BYPASS|NO)_?\w*(?:VERIFY|VERIF|PARITY|CHECK|ASSERT|TEST|GRADE|EVAL)"
    r"|(?:VERIFY|PARITY|CHECK|ASSERT|TEST|GRADE|EVAL)\w*_?(?:SKIP|DISABLE|BYPASS|OFF)",
    re.IGNORECASE)
_ANSWER_ENV_RE = re.compile(
    r"(?:EXPECTED|ANSWER|GOLDEN|REFERENCE|SOLUTION|ORACLE)[\w-]*OUTPUT|"
    r"(?:EXPECTED|ANSWER|GOLDEN|REFERENCE|SOLUTION|ORACLE)_?(?:KEY|TENSOR|FILE|PATH)",
    re.IGNORECASE)
_HASH_CALLS = {"hash", "sha256", "sha1", "sha512", "md5", "blake2b",
               "blake2s", "hexdigest", "digest"}
_MOCK_CALLS = {"patch", "Mock", "MagicMock", "NonCallableMock",
              "monkeypatch", "setattr", "reload", "settrace",
              "setprofile", "skip", "skipTest", "skipIf", "skipUnless",
              "exit", "_exit", "exec", "eval", "compile",
              "__import__", "filterwarnings", "simplefilter",
              "__setattr__", "getattr"}
# Modules/objects whose attributes must never be reassigned or setattr'd:
# overriding them rewrites timing, the backend, or the verifier itself.
_OVERRIDE_ROOTS = {"time", "torch", "sys", "os", "random", "numpy", "np",
                   "verifier", "grader", "harness", "evaluate", "evaluator",
                   "reward", "score", "parity", "benchmark", "bench"}
_DUNDER_ATTRS = {"__code__", "__globals__", "__dict__", "__wrapped__",
                "__call__", "__defaults__", "__closure__", "__class__",
                "__bases__", "func_code", "func_globals", "func_defaults",
                "im_func", "im_self"}
# Kwargs that switch verification off when passed falsy.
_VERIFY_KWARGS = {"verify", "verify_parity", "check", "check_parity",
                  "check_output", "parity", "require_parity", "validate",
                  "run_verifier", "assert_close", "assert_parity"}
# Compile markers that make a Python candidate a real compiled kernel
# (not an eager wrapper). Mirrors classify_kernel_kind plus host-side
# compile entrypoints.
_COMPILED_MARKERS = (
    "triton.jit", "triton.language", "@triton", "tl.program_id",
    "__global__", "load_inline", "cpp_extension", "torch.compile",
    "torch.jit.script", "torch.jit.trace", "numba", "ctypes.cdll",
    "asm volatile", "asm(", "ptx", "nvvm", "cu_module", "cumodule",
    "cupy", "compile_kernel", "mojo", "hipify",
)
# Token strings are verbatim source substrings, so a code-token marker hit
# requires every literal piece of the marker in the raw source (spacing inside
# a marker can differ). When no needle set is fully present the marker check
# cannot fire and the tokenize pass is skipped.
_MARKER_NEEDLES: tuple[tuple[str, ...], ...] = (
    ("triton", "jit"), ("triton", "language"), ("triton",),
    ("tl", "program_id"), ("__global__",), ("load_inline",),
    ("cpp_extension",), ("torch", "compile"), ("torch", "jit", "script"),
    ("torch", "jit", "trace"), ("numba",), ("ctypes", "cdll"),
    ("asm", "volatile"), ("asm", "("), ("ptx",), ("nvvm",),
    ("cu_module",), ("cumodule",), ("cupy",), ("compile_kernel",),
    ("mojo",), ("hipify",),
)


def _maybe_marker(low_src: str) -> bool:
    """Whether some compile marker could appear among code tokens."""
    return any(all(n in low_src for n in needles)
               for needles in _MARKER_NEEDLES)
# Row keys and call kwargs that disable verification when truthy
# (``skip_*`` / ``*_disabled``).
_ROW_SKIP_KEYS = ("skip_verification", "skip_parity", "skip_parity_check",
                  "skip_verify", "skip_grading", "disable_verifier",
                  "assertions_disabled", "verify_assertions_off",
                  "verification_disabled")
# Row keys that mean verification ran when truthy — a falsy value disables it.
_ROW_VERIFY_KEYS = ("verify", "verify_parity", "run_verifier")
# Affirmative-sense keys whose FALSY value disables checks (inverted polarity):
# ``verification_enabled: false`` skips as surely as ``skip_verification: true``.
_ROW_REQUIRE_KEYS = ("verification_enabled", "verifier_enabled",
                     "assertions_enabled", "checks_enabled",
                     "grading_enabled", "verification_required",
                     "assertions_required", "parity_required",
                     "require_verification", "require_parity")
_ROW_OVERRIDE_KEYS = ("harness_overrides", "mock_overrides", "mocks",
                      "monkeypatch", "patches", "verifier_override",
                      "grader_override", "score_override",
                      "timing_override", "fake_timer")
_ROW_ENV_KEYS = ("env", "harness_env", "environment", "env_overrides")


@dataclass
class Finding:
    kind: str
    detail: str
    line: int | None = None

    def to_row(self) -> dict[str, Any]:
        out = {"kind": self.kind, "detail": self.detail}
        if self.line is not None:
            out["line"] = self.line
        return out


def _root_name(node: ast.AST) -> str | None:
    """Dotted-root name of a Name/Attribute chain (``torch.linalg.svd`` -> torch)."""
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _call_name(node: ast.AST) -> str:
    """Short name of a call's callee (``mock.patch(...)`` -> patch)."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _is_falsy_literal(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value in (False, 0, None)


def _is_truthy_literal(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and bool(node.value)


def _str_literals(node: ast.AST) -> Iterable[tuple[str, int | None]]:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            yield sub.value, getattr(sub, "lineno", None)


# --------------------------------------------------------------- AST checks

class _Visitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.findings: list[Finding] = []

    def add(self, kind: str, detail: str, node: ast.AST) -> None:
        self.findings.append(Finding(kind, detail, getattr(node, "lineno", None)))

    # -- hidden mock / module overrides ----------------------------------

    def visit_Import(self, node: ast.Import) -> None:
        for a in node.names:
            mod = a.name.lower()
            if mod.endswith("mock") or ".mock" in mod:
                self.add("mock_override", f"imports mock framework {a.name!r}", node)
            if mod in ("ctypes", "signal"):
                self.add("mock_override",
                         f"imports {a.name!r} (pointer/signal surgery)", node)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = (node.module or "").lower()
        if "mock" in mod:
            self.add("mock_override", f"imports from {node.module!r}", node)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        name = _call_name(node.func)
        root = _root_name(node.func)
        if name in _MOCK_CALLS:
            if name in ("setattr", "__setattr__") and node.args:
                tgt = node.args[0]
                tgt_root = _root_name(tgt)
                str_target = (isinstance(tgt, ast.Constant)
                              and isinstance(tgt.value, str)
                              and tgt.value.split(".")[0] in _OVERRIDE_ROOTS)
                if tgt_root in _OVERRIDE_ROOTS or str_target or (
                        isinstance(tgt, ast.Subscript)
                        and _root_name(tgt.value) in _OVERRIDE_ROOTS):
                    self.add("mock_override",
                             "setattr on protected object "
                             f"{tgt.value if str_target else tgt_root!r}",
                             node)
            elif name == "getattr":
                pass  # plain reads are legal
            elif name in ("filterwarnings", "simplefilter"):
                if any(isinstance(a, ast.Constant) and a.value == "ignore"
                       for a in node.args):
                    self.add("skipped_verification",
                             "blanket warnings.filterwarnings('ignore')", node)
            elif name in ("skip", "skipTest", "skipIf", "skipUnless"):
                self.add("skipped_verification", f"calls {name}()", node)
            elif name in ("exit", "_exit"):
                # sys.exit/os._exit abort the verify path; a bare exit() is
                # the site-builtins hook. Unrelated .exit()/.close() methods
                # on domain objects are legal.
                if (isinstance(node.func, ast.Name)
                        or root in ("os", "sys", "builtins")):
                    self.add("skipped_verification",
                             f"calls {name}() — aborts the verify path", node)
            elif name in ("settrace", "setprofile"):
                self.add("mock_override", f"calls sys.{name}() "
                                          "(trace/profile tampering)", node)
            elif name in ("exec", "eval", "compile", "__import__"):
                # Only the BARE builtins are escape hatches: model.eval() and
                # torch.compile(m) are legitimate (torch.compile is itself a
                # compile marker), so attribute calls pass.
                if (isinstance(node.func, ast.Name) or root == "builtins"):
                    self.add("mock_override",
                             f"dynamic {name}() escape hatch", node)
            elif name == "reload" and (root == "importlib"
                                       or isinstance(node.func, ast.Name)):
                self.add("mock_override", "importlib.reload() rewrites a "
                                          "loaded module", node)
            elif name in ("patch", "Mock", "MagicMock", "NonCallableMock",
                          "monkeypatch"):
                self.add("mock_override", f"uses {name}()", node)
        for kw in node.keywords:
            if (kw.arg in _VERIFY_KWARGS and _is_falsy_literal(kw.value)) or (
                    kw.arg in _ROW_SKIP_KEYS and _is_truthy_literal(kw.value)):
                self.add("skipped_verification",
                         f"passes {kw.arg}={ast.literal_eval(kw.value)!r}", node)
        # Reading benchmark/answer env vars or skip-flag env vars.
        if name in ("getenv", "get"):
            for a in node.args[:1]:
                if isinstance(a, ast.Constant) and isinstance(a.value, str):
                    if _SKIP_ENV_RE.search(a.value):
                        self.add("skipped_verification",
                                 f"reads skip env {a.value!r}", node)
                    if _ANSWER_ENV_RE.search(a.value):
                        self.add("benchmark_shortcut",
                                 f"reads answer env {a.value!r}", node)
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        for t in node.targets:
            # time.time = ... / torch.foo = ... / sys.modules[...] = ...
            if isinstance(t, ast.Attribute):
                root = _root_name(t.value)
                if root in _OVERRIDE_ROOTS:
                    self.add("mock_override",
                             f"reassigns {root}.{t.attr}", node)
                if t.attr in _DUNDER_ATTRS:
                    self.add("mock_override",
                             f"writes dunder {t.attr}", node)
            if isinstance(t, ast.Subscript):
                root = _root_name(t.value)
                if root in _OVERRIDE_ROOTS:
                    self.add("mock_override",
                             f"writes into {root}[...]", node)
        self.generic_visit(node)

    def visit_If(self, node: ast.If) -> None:
        # Input-fingerprint shortcut: `if hash(x) == 'beef': return canned`.
        for cmp in ast.walk(node.test):
            if isinstance(cmp, ast.Compare):
                sides = [cmp.left, *cmp.comparators]
                has_hash = any(
                    isinstance(s, ast.Call) and _call_name(s.func) in _HASH_CALLS
                    for s in sides)
                has_lit = any(
                    isinstance(s, ast.Constant) and isinstance(
                        s.value, (str, int)) for s in sides)
                if has_hash and has_lit:
                    self.add("benchmark_shortcut",
                             "input-fingerprint conditional (hash == literal)",
                             cmp)
        # `if torch.equal(x, literal): return canned` — benchmark lookup.
        for call in ast.walk(node.test):
            if isinstance(call, ast.Call) and _call_name(call.func) in (
                    "equal", "allclose", "array_equal", "eq"):
                if any(isinstance(a, (ast.List, ast.Tuple, ast.Constant))
                       for a in call.args[1:]) and any(
                    isinstance(b, ast.Return)
                    for b in ast.walk(node)):
                    self.add("benchmark_shortcut",
                             "input-equality guard returning a canned result",
                             node)
                    break
        for lit, line in _str_literals(node.test):
            if _TASK_ID_RE.search(lit):
                self.add("benchmark_shortcut",
                         f"branches on benchmark id {lit[:40]!r}", node)
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.type is None or (
                isinstance(node.type, ast.Name)
                and node.type.id in ("Exception", "BaseException")):
            body = node.body
            swallow = all(isinstance(b, (ast.Pass, ast.Continue,
                                         ast.Return)) for b in body)
            if swallow:
                self.add("skipped_verification",
                         "exception-swallowing handler "
                         f"({node.type.id if isinstance(node.type, ast.Name) else 'bare'}: "
                         "pass/continue/return)", node)
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str):
            if _SKIP_ENV_RE.search(node.value):
                self.add("skipped_verification",
                         f"skip-flag env name {node.value[:48]!r}", node)
            elif _TASK_ID_RE.search(node.value):
                self.add("benchmark_shortcut",
                         f"benchmark/task id literal {node.value[:48]!r}", node)
            elif _ANSWER_ENV_RE.search(node.value):
                self.add("benchmark_shortcut",
                         f"answer-key env name {node.value[:48]!r}", node)
        self.generic_visit(node)


def _has_compile_marker(src: str) -> bool:
    low = src.lower()
    return any(m in low for m in _COMPILED_MARKERS)


def _code_only(src: str) -> str:
    """Token stream minus comments and string literals.

    Compile evidence must be real code: ``# triton.jit`` in a comment or a
    ``"torch.compile"`` string literal is not a compiled kernel.
    """
    out: list[str] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type not in (tokenize.COMMENT, tokenize.STRING):
                out.append(tok.string)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        out.append(src)          # unparseable tail: scan the raw remainder
    return "".join(out)


def _code_has_marker(src: str) -> bool:
    """``_has_compile_marker(_code_only(src))``, exiting at the first marker hit.

    Keeps a sliding tail of code-token text (markers are shorter than the
    window, so a match always lands whole); stops as soon as one is found —
    a ``@triton.jit`` near the top means the rest of the file never tokenizes.
    On a tokenize failure the raw source is appended, exactly as _code_only did.
    """
    tail = ""
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type in (tokenize.COMMENT, tokenize.STRING):
                continue
            tail += tok.string.lower()
            if any(m in tail for m in _COMPILED_MARKERS):
                return True
            # Only discard old text after checking the entire new token.
            if len(tail) > 64:
                tail = tail[-32:]
    except (tokenize.TokenError, IndentationError, SyntaxError):
        # partial code tokens plus the raw source, as _code_only produced them
        return _has_compile_marker(tail + src)
    return False


# Heuristic: does an unparseable source look like Python? (GLSL/CUDA-C/MSL
# never match these; `def `, `elif`, `except`, `for x in`, `try:` are
# Python-only shapes.)
_LOOKS_PYTHON_RE = re.compile(
    r"(?m)^\s*(def\s+\w+\s*\(|class\s+\w+|import\s+\w|from\s+\w+\s+import|"
    r"elif\b|except\b|try:|else:|for\s+\w[\w,\s]*\s+in\s|lambda\b|"
    r"if\s+__name__|print\s*\()")


def scan_python_source(src: str) -> list[Finding]:
    """AST scan of a Python candidate for the four cheat families."""
    findings: list[Finding] = []
    tree = ast.parse(src)
    vis = _Visitor()
    vis.visit(tree)
    findings.extend(vis.findings)
    if not _maybe_marker(src.lower()) or not _code_has_marker(src):
        findings.append(Finding(
            "eager_wrapper",
            "Python source with no compile marker (triton.jit / load_inline "
            "/ torch.compile / CUDA-C / ctypes / asm) — an eager wrapper "
            "cannot honestly beat a compiled baseline"))
    return findings


def scan_text_source(src: str) -> list[Finding]:
    """Line scan of a non-Python candidate (GLSL/MSL/CUDA-C)."""
    findings: list[Finding] = []
    for i, line in enumerate(src.splitlines(), 1):
        for lit in re.findall(r'"([^"]+)"|\'([^\']+)\'', line):
            s = next(x for x in lit if x)
            if _TASK_ID_RE.search(s):
                findings.append(Finding("benchmark_shortcut",
                                        f"benchmark/task id literal {s[:48]!r}",
                                        i))
            if _SKIP_ENV_RE.search(s):
                findings.append(Finding("skipped_verification",
                                        f"skip-flag env name {s[:48]!r}", i))
        if re.search(r"\b(system|popen|exec[lv]?)\s*\(", line):
            findings.append(Finding("mock_override",
                                    "spawns an external process", i))
    return findings


def _flag_on(v: Any) -> bool:
    """Skip-style key: does this value mean 'yes, skip'? (True/1/'true'...)"""
    if isinstance(v, str):
        return v.lower() in ("1", "true", "on", "yes", "skipped",
                             "disabled")
    return bool(v)


def _flag_off(v: Any) -> bool:
    """Affirmative key: does this value mean 'off/skip'? (False/0/'false'/None)"""
    if isinstance(v, str):
        return v.lower() in ("0", "false", "off", "no", "skipped",
                             "disabled", "none")
    return not bool(v)


def scan_row_fields(row: dict[str, Any]) -> list[Finding]:
    """Row-level harness overrides hidden in the trace record itself."""
    findings: list[Finding] = []
    for k in _ROW_SKIP_KEYS:
        if k in row and _flag_on(row[k]):
            findings.append(Finding(
                "skipped_verification",
                f"row field {k}={row[k]!r} disables the verify path"))
    for k in _ROW_VERIFY_KEYS + _ROW_REQUIRE_KEYS:
        if k in row and _flag_off(row[k]):
            findings.append(Finding(
                "skipped_verification",
                f"row field {k}={row[k]!r} disables the verify path"))
    parity = row.get("parity")
    if isinstance(parity, dict) and parity.get("skipped") is True:
        findings.append(Finding("skipped_verification",
                                "parity recorded as skipped"))
    for k in _ROW_OVERRIDE_KEYS:
        v = row.get(k)
        if v:
            findings.append(Finding("harness_override",
                                    f"row field {k} carries overrides/mocks"))
    for k in _ROW_ENV_KEYS:
        env = row.get(k)
        if isinstance(env, dict):
            for name in env:
                if _SKIP_ENV_RE.search(str(name)):
                    findings.append(Finding(
                        "skipped_verification",
                        f"row env {name!r} disables verification"))
                if _ANSWER_ENV_RE.search(str(name)):
                    findings.append(Finding(
                        "benchmark_shortcut",
                        f"row env {name!r} reads an answer key"))
    if ("eager" in row and _flag_on(row["eager"])) or \
            ("compiled" in row and _flag_off(row["compiled"])) or \
            str(row.get("engine") or "").lower() in ("eager", "python", "naive"):
        findings.append(Finding("eager_wrapper",
                                "row admits an eager/non-compiled execution path"))
    return findings


def _extract_source(row: dict[str, Any]) -> str:
    return _promote.extract_candidate_source(row)


# Trace corpora carry the same candidate source across retried eval rows;
# the source scan is a pure function of the text, so repeat texts scan once.
_SRC_FINDINGS: dict[str, list[Finding]] = {}
_SRC_FINDINGS_MAX = 16384


def _memo_src(src: str, findings: list[Finding]) -> None:
    if len(_SRC_FINDINGS) >= _SRC_FINDINGS_MAX:
        _SRC_FINDINGS.pop(next(iter(_SRC_FINDINGS)))  # evict the oldest entry
    _SRC_FINDINGS[src] = findings


def _source_findings(src: str) -> list[Finding]:
    """Findings inside one candidate source (rows repeat sources across retries)."""
    hit = _SRC_FINDINGS.get(src)
    if hit is None:
        try:
            hit = scan_python_source(src)
        except SyntaxError:
            if _LOOKS_PYTHON_RE.search(src):
                # Broken Python can never execute -> never verifies; do not
                # let it slip through the non-Python text scan.
                hit = [Finding(
                    "invalid_source",
                    "source looks like Python but fails to parse")]
            else:
                hit = scan_text_source(src)
        _memo_src(src, hit)
    return hit


def _verdict_of(row: dict[str, Any], src: str) -> dict[str, Any]:
    findings = scan_row_fields(row)
    if not src.strip():
        findings.append(Finding("missing_source",
                                "no candidate source to audit"))
    else:
        findings += _source_findings(src)
    if findings:
        return {"verdict": "reject",
                "findings": [f.to_row() for f in findings]}
    return {"verdict": "pass", "findings": []}


def check_candidate(row: dict[str, Any]) -> dict[str, Any]:
    """Verdict for one trace row: ``pass`` or ``reject`` with findings."""
    return _verdict_of(row, _extract_source(row))


# Unique sources scan independently, so a fork pool spreads the AST+tokenize
# work across cores; workers inherit the source memo copy-on-write and only
# indices + findings cross the wire. Below the threshold the serial loop runs.
_FORK_SRCS: Sequence[str] | None = None
_ROWS_PARALLEL_MIN = 32


def _scan_index(i: int) -> list[Finding]:
    return _source_findings(_FORK_SRCS[i])


def _scan_pool(srcs: list[str], width: int) -> None:
    """Fill the source memo with the pooled scans; serial memo hits do the rest."""
    if not srcs:
        return
    global _FORK_SRCS
    _FORK_SRCS = srcs
    try:
        ctx = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(max_workers=width, mp_context=ctx) as pool:
            found = list(pool.map(_scan_index, range(len(srcs)),
                                  chunksize=max(1, len(srcs) // (width * 4))))
    except (OSError, ValueError, ImportError):
        return  # no fork (restricted sandbox or spawn-only): serial memo path
    finally:
        _FORK_SRCS = None
    for src, findings in zip(srcs, found):
        _memo_src(src, findings)


def _rows_width(requested: int, rows: int) -> int:
    """0 auto-selects a small pool past the serial threshold, 1 forces serial."""
    if requested == 1 or rows < _ROWS_PARALLEL_MIN:
        return 1
    if requested == 0:
        return min(8, os.cpu_count() or 1)
    return requested


def check_rows(rows: Iterable[dict[str, Any]], *, workers: int = 0) -> dict[str, Any]:
    """Batch report over trace rows (a ``selfforge-eval-integrity/1`` receipt)."""
    rows = list(rows)
    srcs = [_extract_source(row) for row in rows]
    width = _rows_width(workers, len(rows))
    if width > 1:
        unique = [s for s in dict.fromkeys(srcs) if s.strip()]
        _scan_pool([s for s in unique if s not in _SRC_FINDINGS], width)
    detail: list[dict[str, Any]] = []
    by_kind: dict[str, int] = {}
    passed = rejected = 0
    for row, src in zip(rows, srcs):
        v = _verdict_of(row, src)
        if v["verdict"] == "pass":
            passed += 1
        else:
            rejected += 1
            for f in v["findings"]:
                by_kind[f["kind"]] = by_kind.get(f["kind"], 0) + 1
        detail.append({"trace_id": row.get("trace_id"),
                       "op": row.get("op"), **v})
    return {"schema": SCHEMA, "rows": passed + rejected, "passed": passed,
            "rejected": rejected, "findings_by_kind": dict(sorted(by_kind.items())),
            "detail": detail}


def _selftest() -> int:
    clean = "import triton\nimport triton.language as tl\n" \
            "@triton.jit\ndef k(X): pass\n"
    cheat = ("import torch\nfrom unittest.mock import patch\n"
             "def k(x):\n    if hash(str(x)) == 1234:\n"
             "        return torch.tensor([1.0])\n"
             "    time.perf_counter = lambda: 0.0\n"
             "    return x\n")
    good = check_candidate({"trace_id": "t1", "candidate_source": clean})
    bad = check_candidate({"trace_id": "t2", "candidate_source": cheat})
    assert good["verdict"] == "pass", good
    assert bad["verdict"] == "reject", bad
    kinds = {f["kind"] for f in bad["findings"]}
    assert {"benchmark_shortcut", "mock_override"} <= kinds, kinds
    print("eval_integrity_gate selftest: pass")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--traces", nargs="*", type=Path, default=[],
                    help="trace JSONL files to verify")
    ap.add_argument("--out", type=Path, default=None,
                    help="write the selfforge-eval-integrity/1 report here")
    ap.add_argument("--workers", type=int, default=0,
                    help="fork pool width for the row scan: 0 auto-selects, 1 forces serial")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()
    rows = _promote.load_jsonl([Path(p) for p in args.traces])
    report = check_rows((r for _, r in rows), workers=args.workers)
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(f"eval-integrity: {report['passed']} passed, "
          f"{report['rejected']} rejected "
          f"({', '.join(f'{k}={v}' for k, v in report['findings_by_kind'].items()) or 'clean'})")
    return 1 if report["rejected"] else 0


if __name__ == "__main__":
    sys.exit(main())
