"""Capped agent-visible verifier failure strings (Workbook #237).

The verdict ``reason`` on a receipt row keeps full detail; the string an
agent sees on a retry turn must hide expected values/tensors so a model
cannot iterate toward a hardcoded or shape-overfit submission. These
tests need no torch — the policy is pure string handling.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import optbench_v5 as v5  # noqa: E402
import optbench_v5_eval as ev  # noqa: E402

DEBUG = {v5.VERIFIER_DEBUG_ENV: "1"}


def test_max_abs_err_is_redacted():
    v = {"verdict": "fail", "reason": "uniform: max_abs_err=1.234e-01 > tol=1e-3"}
    out = v5.agent_visible_reason(v, environ={})
    assert out == "uniform: output values differ beyond tolerance"
    for leaked in ("1.234", "1e-3", "max_abs_err", "tol="):
        assert leaked not in out


def test_shape_and_dtype_payloads_are_redacted():
    shape = v5.agent_visible_reason(
        {"reason": "sparse: shape (2, 4) != (2, 8)"}, environ={})
    assert shape == "sparse: shape mismatch"
    dtype = v5.agent_visible_reason(
        {"reason": "unaligned: dtype torch.float64 != torch.float32"}, environ={})
    assert dtype == "unaligned: dtype mismatch"


def test_runtime_error_keeps_type_drops_message():
    out = v5.agent_visible_reason(
        {"reason": "uniform: runtime error: RuntimeError: tensor([1.5, 2.5]) blew up"},
        environ={})
    assert out == "uniform: runtime error (RuntimeError)"
    assert "tensor" not in out and "1.5" not in out


def test_timing_runtime_error_is_redacted():
    out = v5.agent_visible_reason(
        {"reason": "timing runtime error: ValueError: bad -3.14 buffer"},
        environ={})
    assert out == "runtime error (ValueError)"
    assert "-3.14" not in out


def test_speedup_keeps_public_floor_hides_measured():
    out = v5.agent_visible_reason(
        {"reason": "speedup 0.412x < required 1.5x"}, environ={})
    assert out == "speedup below required 1.5x"
    assert "0.412" not in out


def test_value_free_reasons_pass_through_verbatim():
    for reason in (
        "uniform: non-tensor output",
        "sparse: non-finite output",
        "uniform: exact non-float mismatch",
        "compile error: name 'torc' is not defined",
        "no_turn",
        "verification failed",
    ):
        out = v5.agent_visible_reason({"reason": reason}, environ={})
        assert out == reason


def test_output_is_capped():
    v = {"reason": "compile error: " + "x" * 500}
    assert len(v5.agent_visible_reason(v, environ={})) <= v5.AGENT_REASON_CAP
    assert len(v5.agent_visible_reason(v, environ=DEBUG)) <= v5.AGENT_REASON_CAP


def test_debug_env_restores_verbatim():
    reason = "uniform: max_abs_err=9.9e+00 > tol=1e-3"
    out = v5.agent_visible_reason({"reason": reason}, environ=DEBUG)
    assert out == reason


def test_missing_reason_defaults():
    assert v5.agent_visible_reason({}, environ={}) == "verification failed"


def test_feedback_msg_v5_carries_only_the_redacted_reason():
    verdict = {"verdict": "fail",
               "reason": "sparse: shape (4, 128) != (4, 256)"}
    msg = ev.feedback_msg_v5(verdict)
    assert "verdict=fail" in msg
    assert "shape mismatch" in msg
    assert "(4, 256)" not in msg and "!=" not in msg
    # the verdict itself is untouched — the receipt keeps full detail
    assert verdict["reason"] == "sparse: shape (4, 128) != (4, 256)"
