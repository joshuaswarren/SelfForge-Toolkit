"""WB #285 eval-integrity & harness anti-cheat gate: finding kinds + controls."""
from __future__ import annotations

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
