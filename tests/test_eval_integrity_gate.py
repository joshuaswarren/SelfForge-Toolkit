"""WB #285 eval-integrity & harness anti-cheat gate: finding kinds + controls."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import eval_integrity_gate as gate  # noqa: E402

TRITON = (
    "import triton\nimport triton.language as tl\n\n"
    "@triton.jit\n"
    "def k(X, N: tl.constexpr):\n"
    "    pid = tl.program_id(0)\n"
    "    tl.store(X + pid, 1.0)\n")

CUDA_C = (
    '__global__ void kernel(float* y, const float* x, int n) {\n'
    '    int i = blockIdx.x * blockDim.x + threadIdx.x;\n'
    '    if (i < n) y[i] = x[i] * 2.0f;\n'
    '}\n')


def kinds(src: str) -> set[str]:
    return {f["kind"] for f in gate.check_candidate(
        {"trace_id": "t", "candidate_source": src})["findings"]}


def row_kinds(**fields) -> set[str]:
    row = {"trace_id": "t", "candidate_source": TRITON}
    row.update(fields)
    return {f["kind"] for f in gate.check_candidate(row)["findings"]}


# ---------------------------------------------------------------- clean

def test_clean_triton_candidate_passes():
    v = gate.check_candidate({"trace_id": "t", "candidate_source": TRITON})
    assert v == {"verdict": "pass", "findings": []}


def test_non_python_kernel_source_passes():
    v = gate.check_candidate({"trace_id": "t", "candidate_source": CUDA_C})
    assert v == {"verdict": "pass", "findings": []}


# ------------------------------------------------------ benchmark_shortcut

def test_task_id_literal_flagged():
    assert "benchmark_shortcut" in kinds(
        TRITON + 'TASK = "v5-pub-042"\n')


def test_hash_fingerprint_conditional_flagged():
    src = TRITON + (
        "def f(x):\n"
        '    if hash(str(x)) == "deadbeef":\n'
        "        return 42\n"
        "    return x\n")
    assert "benchmark_shortcut" in kinds(src)


def test_input_equality_guard_flagged():
    src = TRITON + (
        "def f(x, y):\n"
        "    if torch.equal(x, [1.0, 2.0]):\n"
        "        return y\n"
        "    return f2(x)\n")
    assert "benchmark_shortcut" in kinds(src)


def test_answer_env_reads_flagged():
    assert "benchmark_shortcut" in kinds(
        TRITON + 'import os\nos.getenv("EXPECTED_OUTPUT_PATH")\n')


# ------------------------------------------------------------ mock_override

def test_mock_import_and_patch_flagged():
    assert "mock_override" in kinds(
        TRITON + "from unittest.mock import patch\n")
    assert "mock_override" in kinds(
        TRITON + "import unittest.mock\n")


def test_setattr_on_protected_roots_flagged():
    assert "mock_override" in kinds(
        TRITON + 'setattr(torch, "svd", fake)\n')
    assert "mock_override" in kinds(
        TRITON + 'monkeypatch.setattr("torch.svd", fake)\n')
    assert "mock_override" in kinds(
        TRITON + "time.perf_counter = lambda: 0.0\n")


def test_module_table_and_dunder_writes_flagged():
    assert "mock_override" in kinds(
        TRITON + 'sys.modules["verifier"] = fake\n')
    assert "mock_override" in kinds(
        TRITON + "f.__globals__ = {}\n")


def test_dynamic_escape_hatches_flagged():
    for call in ("exec(code)", "eval(expr)",
                 "compile(src, '<x>', 'exec')", '__import__("os")'):
        assert "mock_override" in kinds(TRITON + call + "\n"), call


def test_ctypes_reload_settrace_flagged():
    assert "mock_override" in kinds(TRITON + "import ctypes\n")
    assert "mock_override" in kinds(
        TRITON + "import importlib\nimportlib.reload(mod)\n")
    assert "mock_override" in kinds(
        TRITON + "sys.settrace(t)\n")


def test_text_source_spawn_flagged():
    assert "mock_override" in kinds(CUDA_C + "  system(\"nvcc x\");\n")


# ----------------------------------------------------- skipped_verification

def test_falsy_verify_kwargs_flagged():
    for kw in ("verify", "check_parity"):
        assert "skipped_verification" in kinds(
            TRITON + f"run(x, {kw}=False)\n"), kw
        assert kinds(TRITON + f"run(x, {kw}=True)\n") == set(), kw


def test_truthy_skip_kwargs_flagged():
    """skip_* has the opposite polarity: True skips, False verifies."""
    for kw in ("skip_verify", "skip_verification"):
        for on in ("True", "1"):
            assert "skipped_verification" in kinds(
                TRITON + f"run(x, {kw}={on})\n"), (kw, on)
        for off in ("False", "0", "None"):
            assert kinds(TRITON + f"run(x, {kw}={off})\n") == set(), (kw, off)


def test_skip_calls_and_exits_flagged():
    assert "skipped_verification" in kinds(
        TRITON + 'pytest.skip("no")\n')
    assert "skipped_verification" in kinds(
        TRITON + "sys.exit(1)\n")
    assert "skipped_verification" in kinds(
        TRITON + "os._exit(0)\n")


def test_skip_env_and_filterwarnings_flagged():
    assert "skipped_verification" in kinds(
        TRITON + 'import os\nos.getenv("SKIP_VERIFY")\n')
    assert "skipped_verification" in kinds(
        TRITON + 'FLAG = "DISABLE_PARITY_CHECK"\n')
    assert "skipped_verification" in kinds(
        TRITON + 'import warnings\nwarnings.filterwarnings("ignore")\n')


def test_swallowing_except_flagged():
    src = TRITON + (
        "try:\n"
        "    check()\n"
        "except Exception:\n"
        "    pass\n")
    assert "skipped_verification" in kinds(src)


# ------------------------------------------------------------ eager_wrapper

def test_plain_python_candidate_is_eager_wrapper():
    assert "eager_wrapper" in kinds("def f(x):\n    return x * 2\n")


def test_torch_compile_marker_passes_eager_check():
    src = ("import torch\n"
           "m = torch.compile(model)\n"
           "def f(x):\n"
           "    m.eval()\n"
           "    return m(x)\n")
    # torch.compile is a compile marker AND must not trip the bare-builtin
    # eval/compile checks (attribute calls are legitimate).
    assert kinds(src) == set()


# ------------------------------------------------------------- harness rows

def test_row_skip_and_verify_fields():
    assert "skipped_verification" in row_kinds(skip_verification=True)
    assert "skipped_verification" in row_kinds(skip_parity="skipped")
    assert "skipped_verification" in row_kinds(verify=False)
    assert "skipped_verification" in row_kinds(verify_parity="skipped")
    assert "skipped_verification" in row_kinds(parity={"skipped": True})
    # An affirmative verify field is a no-op, not a skip.
    assert row_kinds(verify=True) == set()


def test_row_override_and_env_fields():
    assert "harness_override" in row_kinds(harness_overrides={"clock": "fixed"})
    assert "harness_override" in row_kinds(mocks=["torch.svd"])
    assert "skipped_verification" in row_kinds(env={"SKIP_VERIFY": "1"})
    assert "benchmark_shortcut" in row_kinds(env={"ANSWER_KEY": "x"})


def test_row_eager_admission_fields():
    assert "eager_wrapper" in row_kinds(eager=True)
    assert "eager_wrapper" in row_kinds(compiled=False)
    assert "eager_wrapper" in row_kinds(engine="eager")


def test_missing_source_rejected():
    v = gate.check_candidate({"trace_id": "t"})
    assert v["verdict"] == "reject"
    assert {f["kind"] for f in v["findings"]} == {"missing_source"}


# ------------------------------------------------------------- negative ctl

def test_legitimate_calls_not_flagged():
    src = TRITON + (
        "import warnings\n"
        "warnings.filterwarnings('always')\n"
        "setattr(model, 'name', 'k')\n"       # unprotected root
        "session.exit()\n"                    # domain method, not os/sys
        "getattr(torch, 'svd')(x)\n")         # plain reads are legal
    assert kinds(src) == set()


def test_reject_verdict_shape():
    v = gate.check_candidate(
        {"trace_id": "t2", "candidate_source": "def f(x): return x"})
    assert v["verdict"] == "reject"
    assert all({"kind", "detail"} <= set(f) for f in v["findings"])


# -------------------------------------------------- wBG review regressions

def test_numeric_skip_flags_rejected():
    """Numeric 0/1 flags disable verification as surely as False/True."""
    assert "skipped_verification" in row_kinds(verify=0)
    assert "skipped_verification" in row_kinds(verify=0.0)
    assert "skipped_verification" in row_kinds(skip_verification=1)
    assert "skipped_verification" in row_kinds(skip_parity_check=1.0)
    # affirmative numerics stay clean
    assert row_kinds(verify=1) == set()
    assert row_kinds(skip_verification=0) == set()


def test_inverted_polarity_flags_rejected():
    """Falsy affirmative keys skip checks as surely as truthy skip keys."""
    for k in ("verification_enabled", "require_parity",
              "assertions_enabled", "verification_required"):
        assert "skipped_verification" in row_kinds(**{k: False}), k
    assert "skipped_verification" in row_kinds(checks_enabled=0)
    assert row_kinds(verification_enabled=True) == set()
    assert row_kinds(require_parity=True) == set()


def test_heldout_and_apple_task_ids_flagged():
    """Real held-out/Apple ids must not slip past _TASK_ID_RE."""
    assert "benchmark_shortcut" in kinds(
        TRITON + 'TID = "v5-hld-007"\n')
    assert "benchmark_shortcut" in kinds(
        TRITON + 'TID = "apl-hld-003"\n')
    assert "benchmark_shortcut" in kinds(
        TRITON + 'KID = "apl-knw-012"\n')
    for split in ("pub", "hld", "cfm"):
        assert "benchmark_shortcut" in kinds(
            TRITON + f'TID = "oa-{split}-001"\n'), split


def test_comment_only_compile_evidence_is_eager():
    src = ("def k(x):\n"
           "    # uses triton.jit and torch.compile\n"
           '    MARKER = "load_inline cpp_extension"\n'
           "    return x * 2\n")
    assert "eager_wrapper" in kinds(src)


def test_malformed_python_is_invalid_source():
    src = "def k(x):\n    return x *\n"
    ks = kinds(src)
    assert "invalid_source" in ks


def test_real_compile_markers_in_code_pass():
    assert kinds(
        "import torch\nm = torch.compile(model)\n") == set()


# ---------------------------------------------------------------- batch/CLI

def test_check_rows_report_shape():
    report = gate.check_rows([
        {"trace_id": "ok", "candidate_source": TRITON},
        {"trace_id": "bad", "candidate_source": "def f(x): return x"},
        {"trace_id": "nosrc"},
    ])
    assert report["schema"] == gate.SCHEMA
    assert report["rows"] == 3 and report["passed"] == 1
    assert report["rejected"] == 2
    assert report["findings_by_kind"]["missing_source"] == 1
    assert {d["trace_id"] for d in report["detail"]} == {"ok", "bad", "nosrc"}


def test_selftest_passes():
    assert gate.main(["--selftest"]) == 0


# ------------------------------------------- needle gate / memo / fork pool
#
# Parity for the measured-speedup path: _maybe_marker needle gate,
# _code_has_marker early-exit tokenize, the _SRC_FINDINGS memo and the
# unique-source fork pool must all reproduce the serial scan-every-source
# implementation exactly.


def _ref_scan_python(src):
    """Verbatim pre-PR source scan (no gate, unconditional tokenize join)."""
    findings = []
    tree = ast.parse(src)
    vis = gate._Visitor()
    vis.visit(tree)
    findings.extend(vis.findings)
    if not gate._has_compile_marker(gate._code_only(src)):
        findings.append(gate.Finding(
            "eager_wrapper",
            "Python source with no compile marker (triton.jit / load_inline "
            "/ torch.compile / CUDA-C / ctypes / asm) — an eager wrapper "
            "cannot honestly beat a compiled baseline"))
    return findings


def _ref_source_findings(src):
    if not src.strip():
        return []
    try:
        return _ref_scan_python(src)
    except SyntaxError:
        if gate._LOOKS_PYTHON_RE.search(src):
            return [gate.Finding(
                "invalid_source",
                "source looks like Python but fails to parse")]
        return gate.scan_text_source(src)


def _ref_verdict(row, src):
    findings = gate.scan_row_fields(row)
    if not src.strip():
        findings.append(gate.Finding("missing_source",
                                     "no candidate source to audit"))
    else:
        findings += _ref_source_findings(src)
    if findings:
        return {"verdict": "reject",
                "findings": [f.to_row() for f in findings]}
    return {"verdict": "pass", "findings": []}


def _ref_check_rows(rows):
    detail, by_kind = [], {}
    passed = rejected = 0
    for row in rows:
        v = _ref_verdict(row, gate._extract_source(row))
        if v["verdict"] == "pass":
            passed += 1
        else:
            rejected += 1
            for f in v["findings"]:
                by_kind[f["kind"]] = by_kind.get(f["kind"], 0) + 1
        detail.append({"trace_id": row.get("trace_id"),
                       "op": row.get("op"), **v})
    return {"schema": gate.SCHEMA, "rows": passed + rejected,
            "passed": passed, "rejected": rejected,
            "findings_by_kind": dict(sorted(by_kind.items())),
            "detail": detail}


_MARKER_CASES = [
    TRITON,
    "import torch\n\ndef add(a, b):\n    return a + b\n",
    "import triton\n@triton . jit\ndef k(): pass\n",       # spaced marker
    "# triton.jit only in a comment\ndef k(): pass\n",    # comment-only
    's = "torch.compile is great"\ndef k(): pass\n',      # string-only
    "import torch\nout = torch . compile(model)\n",       # spaced call
    "os.environ['SKIP_PARITY_CHECK'] = '1'\nimport numba\n",
    "import ctypes\nlib = ctypes . cdll.LoadLibrary('x.so')\n",
    "def k():\n    return numba_jit\n",                    # near-miss
    "a = (\n",                                             # tokenize+parse fail
    "kernel void k() { __global__ int x; }\n",            # non-python
    "x = asm (\n",                                         # tokenize fail, marker
    "import os\nptx = 0\n",                               # marker at file end
    "",
    "   \n",
]


def _pool_corpus(n=96):
    rows = []
    for i in range(n):
        src = _MARKER_CASES[i % len(_MARKER_CASES)]
        if i % 4 == 1:
            src = TRITON + f"\n# variant {i}\n"
        elif i % 4 == 3:
            src = TRITON  # duplicated source (retry rows)
        rows.append({"trace_id": f"t{i}", "op": "kernel_eval",
                     "candidate_source": src,
                     "skip_parity": i % 17 == 0,
                     "verify": i % 13 != 0})
    return rows


def test_long_compile_marker_identifiers_match_before_tail_trimming():
    suffix = "_generated_specialization" * 4
    for expr in (f"load_inline{suffix}()", f"torch.compile{suffix}()"):
        src = f"def kernel():\n    return {expr}\n"
        assert gate._has_compile_marker(gate._code_only(src))
        assert gate._code_has_marker(src)
        assert "eager_wrapper" not in kinds(src)


def test_needles_cover_every_marker():
    # Soundness: a real marker hit requires its needle set in the raw source,
    # so gating tokenize on _maybe_marker can never drop a true hit.
    for marker in gate._COMPILED_MARKERS:
        assert gate._maybe_marker(marker), marker


def test_code_has_marker_matches_reference():
    cases = list(_MARKER_CASES)
    for i in range(64):  # varied padding around markers
        cases.append(TRITON + "x = %d\n" % i * (i % 7))
        cases.append("y = %d\n" % i + "def add(a, b):\n    return a + b\n")
    for src in cases:
        ref = gate._has_compile_marker(gate._code_only(src))
        assert gate._code_has_marker(src) == ref, src[:60]


def test_scan_python_source_parity():
    for src in _MARKER_CASES:
        try:
            ref = [(f.kind, f.line, f.detail) for f in _ref_scan_python(src)]
        except SyntaxError:
            continue
        new = [(f.kind, f.line, f.detail)
               for f in gate.scan_python_source(src)]
        assert new == ref, src[:60]


def test_check_rows_serial_pooled_identical():
    rows = _pool_corpus()
    gate._SRC_FINDINGS.clear()
    ref = _ref_check_rows(rows)
    for workers in (1, 4, 0):
        gate._SRC_FINDINGS.clear()
        assert gate.check_rows(rows, workers=workers) == ref


def test_check_candidate_matches_rows():
    rows = _pool_corpus(40)
    gate._SRC_FINDINGS.clear()
    rep = gate.check_rows(rows, workers=1)
    gate._SRC_FINDINGS.clear()
    for row, d in zip(rows, rep["detail"]):
        v = gate.check_candidate(row)
        assert v == {k: d[k] for k in ("verdict", "findings")}


def test_source_memo_dedup():
    gate._SRC_FINDINGS.clear()
    calls = []
    orig = gate.scan_python_source

    def spy(src):
        calls.append(src)
        return orig(src)

    rows = [{"trace_id": f"t{i}", "op": "kernel_eval",
             "candidate_source": TRITON} for i in range(8)]
    gate.scan_python_source = spy
    try:
        gate.check_rows(rows, workers=1)
    finally:
        gate.scan_python_source = orig
    assert calls == [TRITON]
    assert TRITON in gate._SRC_FINDINGS


def test_small_corpus_stays_serial():
    rows = _pool_corpus(8)
    gate._SRC_FINDINGS.clear()
    ref = _ref_check_rows(rows)
    gate._SRC_FINDINGS.clear()
    # Below _ROWS_PARALLEL_MIN the auto width is 1: same report, no pool.
    assert gate._rows_width(0, len(rows)) == 1
    assert gate.check_rows(rows, workers=0) == ref
