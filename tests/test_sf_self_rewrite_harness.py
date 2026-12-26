"""Preflight harness: synthetic-vs-quantized parity, budgets, gate coverage."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import sf_self_rewrite as sf
import sf_self_rewrite_harness as harness


def run(tmp_path, *extra):
    out = tmp_path / "receipt.json"
    code = harness.main(["--out", str(out), "--iters", "3", *extra])
    return code, json.loads(out.read_text())


def test_preflight_passes_with_full_gate_coverage(tmp_path):
    code, receipt = run(tmp_path)
    assert code == 0 and receipt["verdict"] == "pass" and not receipt["findings"]
    for label in ("fp32", "q4"):
        arm = receipt["arms"][label]
        assert arm["verdict"] == "accepted"
        assert set(arm["gates"]) == set(sf.GATE_NAMES)
        assert all(g["pass"] is True for g in arm["gates"].values())
        assert arm["adapter"]["total_bytes"] < receipt["adapter_budget_bytes"]


def test_synthetic_and_quantized_arms_agree(tmp_path):
    _code, receipt = run(tmp_path)
    assert receipt["parity"]["gate_pass_parity"] is True
    assert receipt["parity"]["verdict_parity"] is True
    assert receipt["parity"]["fused_max_abs_delta"] <= receipt["parity"]["quant_bound"]


def test_protocol_max_adapter_stays_under_budget(tmp_path):
    _code, receipt = run(tmp_path)
    assert receipt["protocol_max_adapter_bytes"] < receipt["adapter_budget_bytes"]


def test_quantized_storage_really_rounds():
    arm = harness.SyntheticTarget(quant=False, width=8)
    q4 = harness.SyntheticTarget(quant=True, width=8)
    base, deq = arm.weight(harness.TARGET_NAME), q4.weight(harness.TARGET_NAME)
    assert base.shape == deq.shape and not base.equal(deq)
    step = base.abs().amax(dim=-1) / 7.0
    assert ((base - deq).abs() <= (step / 2 + 1e-6).unsqueeze(-1)).all()


def test_defect_is_arm_controlled_not_scripted():
    target = harness.SyntheticTarget(quant=False, width=8)
    edit = sf.prepare(target, harness.TARGET_NAME, harness.RESCUE_ROW, 0.5, None)
    with target.arm({}) as runner:
        assert runner._rescued() is False
    with target.arm(edit.after) as runner:
        assert runner._rescued() is True


def test_arg_bounds_refuse(tmp_path):
    with pytest.raises(SystemExit) as exc:
        harness.main(["--width", "1"])
    assert exc.value.code == 2
