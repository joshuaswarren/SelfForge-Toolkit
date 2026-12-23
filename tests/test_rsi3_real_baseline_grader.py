"""Tests for scripts/rsi3_real_baseline_grader.py — compiled-baseline grading (#219b).

Run: python3 -m pytest tests/test_rsi3_real_baseline_grader.py
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import rsi3_real_baseline_grader as g

GLSL = "#version 450\nlayout(local_size_x=64) in;\nvoid main() {}\n"
TRITON = "import triton\nimport triton.language as tl\n@triton.jit\ndef k(x): pass\n"


def vk_row(**kw):
    row = {
        "trace_id": "t-1",
        "op": "gemv",
        "backend": "vulkan",
        "target_arch": "apple-m5",
        "candidate_source": GLSL,
        "parity_pass": True,
    }
    row.update(kw)
    return row


# --- rebase math ---------------------------------------------------------------


def test_rebase_math_false_win():
    # The exact failure the module exists for: 4.74x vs eager PyTorch while the
    # compiled CUDA baseline is itself 4.70x vs eager -> ~1.009x, a tie.
    s = g.rebase_speedup(4.74, 4.70)
    assert s == pytest.approx(4.74 / 4.70)
    assert s < 1.02


def test_rebase_math_real_win():
    assert g.rebase_speedup(6.0, 4.70) == pytest.approx(6.0 / 4.70)
    with pytest.raises(ValueError):
        g.rebase_speedup(4.74, 0.0)


# --- baseline classification ---------------------------------------------------


def test_baseline_kind_compiled_and_eager():
    assert g.baseline_kind({"speedup_vs_prod": 1.5}) == "compiled"
    assert g.baseline_kind({"timing": {"abba_speedup_vs_ref_impl": 2.0}}) == "compiled"
    assert g.baseline_kind({"speedup_vs_eager": 4.74}) == "eager"
    assert g.baseline_kind({"speedup_vs_pytorch": 2.0}) == "eager"
    assert g.baseline_kind({"baseline": "eager_pytorch"}) == "eager"
    assert g.baseline_kind({"baseline_kind": "prod_main"}) == "compiled"
    assert g.baseline_kind({}) == "unknown"


def test_baseline_source_is_eager():
    assert g.baseline_source_is_eager({"baseline_source": "def ref(x):\n    return x @ w\n"})
    assert g.baseline_source_is_eager({"baseline_source": "import torch\nclass Ref(torch.nn.Module): pass\n"})
    assert not g.baseline_source_is_eager({"baseline_source": GLSL})
    assert not g.baseline_source_is_eager({})


# --- grade_proposal: rejects and ungradeable ------------------------------------


def test_synthetic_wrapper_rejected():
    row = vk_row(candidate_source="def kernel(x):\n    return x * 2\n")
    out = g.grade_proposal(row)
    assert out["grade"] == "reject" and out["kernel_kind"] == "synthetic_eager_pytorch"


def test_parity_failure_rejects():
    out = g.grade_proposal(vk_row(parity_pass=False, speedup_vs_prod=3.0))
    assert out["grade"] == "reject"


def test_eager_only_no_factor_is_ungradeable():
    # 4.74x vs eager PyTorch with no compiled factor: could merely tie compiled.
    out = g.grade_proposal(vk_row(speedup_vs_eager=4.74))
    assert out["grade"] == "ungradeable"
    assert "eager-relative only" in out["reasons"][0]


def test_eager_only_rebased_to_tie():
    out = g.grade_proposal(vk_row(speedup_vs_eager=4.74, baseline_speedup_vs_eager=4.70))
    assert out["grade"] == "tie"
    assert out["speedup_vs_compiled_baseline"] == pytest.approx(4.74 / 4.70)


def test_eager_only_rebased_to_win():
    out = g.grade_proposal(vk_row(speedup_vs_eager=6.50, baseline_speedup_vs_eager=4.70))
    assert out["grade"] == "win"
    assert out["speedup_vs_compiled_baseline"] == pytest.approx(6.50 / 4.70)


def test_rebase_from_raw_medians():
    row = vk_row(
        speedup_vs_eager=4.74,
        timing={"baseline_median_ms": 2.0, "eager_median_ms": 9.4},
    )
    # compiled factor = 9.4/2.0 = 4.7 -> 4.74/4.70 -> tie.
    assert g.grade_proposal(row)["grade"] == "tie"


def test_no_evidence_is_ungradeable():
    out = g.grade_proposal(vk_row())
    assert out["grade"] == "ungradeable" and out["evidence_key"] is None


def test_python_baseline_source_downgrades_claim():
    # Row claims speedup_vs_prod but the "prod baseline" is a torch def -> eager.
    out = g.grade_proposal(
        vk_row(speedup_vs_prod=3.0, baseline_source="def prod(x):\n    return x\n")
    )
    assert out["grade"] == "ungradeable"


def colab_r3_row(**kw):
    """The shape of the Colab r3 traces: a Python baseline that ran through torch.compile."""
    row = {"trace_id": "r3", "op": "gemv", "gpu": "NVIDIA L4", "ref_impl": "torch.compile(mode='default')",
           "optimized_code": "import triton\n@triton.jit\ndef k(x):\n    pass\n",
           "baseline_code": "        def ref_fn():\n            return torch.matmul(a, x)\n",
           "parity": {"ok": True, "finite": True}, "speedup_vs_eager": 9.98, "speedup_vs_ref_impl": 2.8763,
           "timing": {"do_bench_eager_ms": 0.476318, "do_bench_ref_impl_ms": 0.137275, "do_bench_opt_ms": 0.047726}}
    return {**row, **kw}


def test_python_baseline_timed_under_torch_compile_is_a_win():
    out = g.grade_proposal(colab_r3_row())
    assert (out["grade"], out["speedup_vs_compiled_baseline"], out["baseline_kind"]) == ("win", 2.8763, "compiled")


def test_a_compiled_python_baseline_still_has_to_be_beaten():
    assert g.grade_proposal(colab_r3_row(speedup_vs_ref_impl=1.016))["grade"] == "tie"


@pytest.mark.parametrize("change", [
    {"ref_impl": None}, {"ref_impl": "eager"}, {"ref_impl": "out = torch.compile(f)(x)"}, {"timing": None},
    {"timing": {"do_bench_ref_impl_ms": 0.1}}, {"timing": {"do_bench_eager_ms": 0.4}},
    {"timing": {"do_bench_eager_ms": "0.4", "do_bench_ref_impl_ms": 0.1}},
    # No faster than eager: the compiler may have fallen back to eager.
    {"timing": {"do_bench_eager_ms": 0.4, "do_bench_ref_impl_ms": 0.4}},
    {"timing": {"do_bench_eager_ms": 0.4, "do_bench_ref_impl_ms": 0.5}},
    {"timing": {"do_bench_eager_ms": 0.4, "do_bench_ref_impl_ms": 0}}])
def test_the_torch_compile_label_alone_is_not_enough(change):
    assert g.baseline_source_is_eager(colab_r3_row(**change))
    assert g.grade_proposal(colab_r3_row(**change))["grade"] == "ungradeable"


@pytest.mark.parametrize("eager_ms, compiled_ms", [
    # Two runs of the same eager code differ by noise, so 1% faster shows no compiler at work.
    (0.4, 0.396), (0.4, 0.393),
    (True, 0.1), (float("inf"), 0.1)])
def test_timings_that_show_no_compiler_at_work_are_not_enough(eager_ms, compiled_ms):
    row = colab_r3_row(timing={"do_bench_eager_ms": eager_ms, "do_bench_ref_impl_ms": compiled_ms})
    assert g.baseline_source_is_eager(row)
    assert g.grade_proposal(row)["grade"] == "ungradeable"


def test_a_compiled_run_outside_the_tie_band_counts():
    row = colab_r3_row(timing={"do_bench_eager_ms": 0.4, "do_bench_ref_impl_ms": 0.39})
    assert 0.4 / 0.39 > 1 + g.TIE_BAND
    assert g.grade_proposal(row)["baseline_kind"] == "compiled"


# --- grade_proposal: compiled evidence -------------------------------------------


@pytest.mark.parametrize(
    "key,val,grade",
    [
        ("speedup_vs_prod", 1.35, "win"),
        ("speedup_vs_prod", 1.005, "tie"),
        ("speedup_vs_prod", 0.90, "regression"),
        ("speedup_vs_contract", 1.10, "win"),
        ("speedup_vs_eager_pytorch", 9.9, "ungradeable"),
    ],
)
def test_compiled_evidence_bucketing(key, val, grade):
    out = g.grade_proposal(vk_row(**{key: val}))
    assert out["grade"] == grade, out


def test_timing_nested_compiled_evidence():
    out = g.grade_proposal(vk_row(timing={"abba_speedup_vs_ref_impl": 2.5}))
    assert out["grade"] == "win" and out["evidence_key"] == "timing.abba_speedup_vs_ref_impl"


def test_tie_band_respected():
    assert g._bucket(1.019, 1.02, 0.02) == "tie"
    assert g._bucket(1.02, 1.02, 0.02) == "win"
    assert g._bucket(0.975, 1.02, 0.02) == "regression"
    assert g._bucket(0.981, 1.02, 0.02) == "tie"


# --- contract probe + registry ---------------------------------------------------


def test_registry_maps_omarchy_and_tensorfold():
    reg = g.default_baseline_registry()
    assert ("gemv", "vulkan") in reg
    assert reg[("gemv", "vulkan")].harness == "omarchy-bench-probe"
    tf = [b for b in reg.values() if b.harness == "tensorfold-contract"]
    assert tf and all("TensorFold" in b.repo for b in tf)


def test_contract_probe_overrides_row_evidence():
    def runner(row, baseline):
        assert baseline.harness == "omarchy-bench-probe"
        return {"ok": True, "speedup_vs_compiled_baseline": 0.88}

    # Row claims a huge prod speedup; the live contract probe says regression.
    out = g.grade_proposal(vk_row(speedup_vs_prod=9.9), contract_runner=runner)
    assert out["grade"] == "regression" and out["evidence_key"] == "contract_probe"


def test_contract_probe_failure_rejects():
    def runner(row, baseline):
        return {"ok": False, "reason": "probe_crash"}

    out = g.grade_proposal(vk_row(speedup_vs_prod=9.9), contract_runner=runner)
    assert out["grade"] == "reject" and "probe_crash" in out["reasons"][0]


def test_probe_skipped_when_no_registry_hit():
    seen = []

    def runner(row, baseline):
        seen.append(1)
        return {"ok": True, "speedup_vs_compiled_baseline": 2.0}

    # family with no registered compiled baseline -> probe never runs; the
    # row's own compiled evidence stands.
    row = vk_row(op="exotic_scan", backend="cuda", candidate_source=TRITON, speedup_vs_prod=1.5)
    out = g.grade_proposal(row, contract_runner=runner)
    assert out["grade"] == "win" and not seen


def test_grade_rows_batch():
    rows = [
        vk_row(speedup_vs_prod=1.4),
        vk_row(speedup_vs_eager=4.74, baseline_speedup_vs_eager=4.70),
        vk_row(candidate_source="def k(x): return x\n"),
    ]
    grades = [o["grade"] for o in g.grade_rows(rows)]
    assert grades == ["win", "tie", "reject"]


def test_schema_and_trace_id():
    out = g.grade_proposal(vk_row(trace_id="xyz", speedup_vs_prod=1.5))
    assert out["schema"] == g.SCHEMA_GRADE and out["trace_id"] == "xyz"
