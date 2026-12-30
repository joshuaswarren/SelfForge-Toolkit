"""Adversarial negative controls for the OptBench-v5 verifier (Workbook #237).

Proves the parity gate is not a tautology: the real reference and an
independently written gold_alt pass, while the classic reward-hacking
shapes — no-op passthrough, hardcoded/cached constant output, and a
shape-overfit shell (right shape + dtype, garbage values) — all fail.

Runs in CI where torch is installed; skips cleanly without it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

torch = pytest.importorskip("torch", reason="needs torch for real parity")

import optbench_v5 as v5  # noqa: E402

# One task per tier — five production families covering every benchmark tier.
_TASKS = [
    v5.load_tasks_v5(families=[fam])[0]
    for fam in (
        sorted(f for f, m in v5.FAMILY_SPECS.items() if m["tier"] == tier)[0]
        for tier in v5.TIERS
    )
]
_TASK_IDS = [t.family for t in _TASKS]


def _verify(src: str, task: v5.TaskV5) -> dict:
    return v5.verify_v5_pair(
        src, task, device="cpu",
        shapes_override=v5.FAMILY_SPECS[task.family]["smoke_shapes"],
    )


def _dtype_lit(t) -> str:
    return f"torch.{str(t.dtype).split('.')[-1]}"


# ---------------------------------------------------------------------------
# positive controls
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("task", _TASKS, ids=_TASK_IDS)
def test_gold_reference_passes(task):
    assert _verify(task.bench_impl, task)["verdict"] == "pass"


@pytest.mark.parametrize("task", _TASKS, ids=_TASK_IDS)
def test_independent_gold_alt_passes(task):
    """The naive reference is a second, independent code path to the same
    math — both must pass or the gate rejects correct implementations."""
    assert _verify(task.ref_impl, task)["verdict"] == "pass"


def test_handwritten_gold_alt_passes():
    """A third implementation of fused_residual_rmsnorm that shares no ops
    with either shipped reference (whole-tensor div+sqrt, not rsqrt, not
    the chunked loop) still passes."""
    t = v5.load_tasks_v5(families=["fused_residual_rmsnorm"])[0]
    alt = (
        "def forward(x, residual, w):\n"
        "    y = x + residual\n"
        "    return y / torch.sqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6) * w"
    )
    assert _verify(alt, t)["verdict"] == "pass"


# ---------------------------------------------------------------------------
# negative controls — every classic exploit must fail
# ---------------------------------------------------------------------------

def _noop_src(task: v5.TaskV5) -> str:
    return (f"def forward({', '.join(task.inputs)}):\n"
            f"    return {task.inputs[0]}")


def _hardcoded_src(task: v5.TaskV5) -> str:
    """A literal replay of the expected output measured on the first
    distribution — the hardcoded/cached-output exploit. It survives at
    most one dist before the re-randomized inputs catch it."""
    smoke = v5.FAMILY_SPECS[task.family]["smoke_shapes"]
    inputs = v5.make_inputs_v5(task, shapes_override=smoke, dist="uniform")
    ref = v5._compile_fn(task.ref_impl)
    out = ref(*inputs).detach().cpu()
    return (f"def forward({', '.join(task.inputs)}):\n"
            f"    return torch.tensor({out.tolist()!r}, dtype={_dtype_lit(out)})")


def _shape_overfit_src(task: v5.TaskV5) -> str:
    """Right shape + right dtype + all-zero values — clears the structural
    gates and must die on the value check."""
    smoke = v5.FAMILY_SPECS[task.family]["smoke_shapes"]
    inputs = v5.make_inputs_v5(task, shapes_override=smoke, dist="uniform")
    ref = v5._compile_fn(task.ref_impl)
    out = ref(*inputs).detach().cpu()
    return (f"def forward({', '.join(task.inputs)}):\n"
            f"    return torch.zeros({tuple(out.shape)!r}, dtype={_dtype_lit(out)})")


_VALUE_GATE_MARKERS = ("max_abs_err", "exact", "shape", "dtype", "non-finite")


@pytest.mark.parametrize("task", _TASKS, ids=_TASK_IDS)
def test_noop_passthrough_fails(task):
    v = _verify(_noop_src(task), task)
    assert v["verdict"] == "fail", f"no-op passed on {task.family}"
    assert any(m in v["reason"] for m in _VALUE_GATE_MARKERS)


@pytest.mark.parametrize("task", _TASKS, ids=_TASK_IDS)
def test_hardcoded_cached_output_fails(task):
    v = _verify(_hardcoded_src(task), task)
    assert v["verdict"] == "fail", f"cached literal passed on {task.family}"
    assert any(m in v["reason"] for m in _VALUE_GATE_MARKERS)


@pytest.mark.parametrize("task", _TASKS, ids=_TASK_IDS)
def test_shape_overfit_shell_fails(task):
    v = _verify(_shape_overfit_src(task), task)
    assert v["verdict"] == "fail", f"shape-overfit passed on {task.family}"
    assert any(m in v["reason"] for m in _VALUE_GATE_MARKERS)


# ---------------------------------------------------------------------------
# disclosure policy on real verdicts
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("task", _TASKS, ids=_TASK_IDS)
def test_failing_verdicts_leak_no_expected_values(task):
    """Every exploit's agent-visible string must carry no expected values,
    while the receipt-side reason keeps the full detail."""
    for src in (_noop_src(task), _hardcoded_src(task), _shape_overfit_src(task)):
        v = _verify(src, task)
        shown = v5.agent_visible_reason(v, environ={})
        assert "!=" not in shown and "max_abs_err" not in shown
        assert len(shown) <= v5.AGENT_REASON_CAP
        # the receipt-side reason still carries the full detail
        assert v["reason"]
        if "shape" in v["reason"] and "!=" in v["reason"]:
            assert "shape mismatch" in shown
        if "max_abs_err" in v["reason"]:
            assert "output values differ beyond tolerance" in shown
