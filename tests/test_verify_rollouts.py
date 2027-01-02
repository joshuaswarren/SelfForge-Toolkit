"""Tests for scripts/verify_rollouts.py: the 594B rollout verifier scaffold.

The scaffold must grade honestly: a rollout whose oracle is not installed
records an ``error`` verdict (never a silent pass), and any error or fail
fails the whole run. The CUDA/Metal oracles exist only as hook points;
tests install a fake plugin through the same ``register`` contract the
real GPU verifier will use.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import verify_rollouts as vr


def unit_record(rid="r1", output: object = 2.0, expected: object = 2.0,
                **extra):
    rec = {"rollout_id": rid, "oracle": "unit", "output": output,
           "expected": expected}
    rec.update(extra)
    return rec


def test_unit_oracle_passes_within_tolerance():
    receipt = vr.verify_rollouts([unit_record(output=2.0 + 1e-4, atol=1e-3)])
    assert receipt["verdict"] == "PASS"
    assert receipt["schema"] == vr.SCHEMA
    assert receipt["summary"] == {"pass": 1}


def test_unit_oracle_fails_on_mismatch():
    receipt = vr.verify_rollouts([unit_record(output=3.0)])
    assert receipt["verdict"] == "FAIL"
    assert receipt["summary"] == {"fail": 1}


def test_unit_oracle_exact_compare_for_strings():
    receipt = vr.verify_rollouts([unit_record(output="ok", expected="ok"),
                                  unit_record(rid="r2", output="OK",
                                              expected="ok")])
    assert receipt["summary"] == {"pass": 1, "fail": 1}


def test_uninstalled_oracle_is_an_error_not_a_pass():
    receipt = vr.verify_rollouts([unit_record(rid="g1", oracle="cuda")])
    v = receipt["verdicts"][0]
    assert v["verdict"] == "error"
    assert "cuda" in v["detail"]
    assert receipt["verdict"] == "FAIL"


def test_empty_run_does_not_pass():
    assert vr.verify_rollouts([])["verdict"] == "FAIL"


def test_oracle_exception_is_recorded_as_error():
    def boom(_record):
        raise RuntimeError("device gone")

    receipt = vr.verify_rollouts([unit_record()], oracles={"unit": boom})
    assert receipt["summary"] == {"error": 1}
    assert receipt["verdict"] == "FAIL"


def test_plugin_contract_installs_cuda_hook(tmp_path):
    # The same contract the real CUDA unit verifier will use: a plugin
    # file exposing install(register).
    plugin = tmp_path / "fake_cuda.py"
    plugin.write_text(
        "def install(register):\n"
        "    register('cuda', lambda rec: rec['output'] == 'gpu-ok')\n")
    spec = f"{plugin}:install"
    try:
        vr.load_plugin(spec)
        receipt = vr.verify_rollouts([unit_record(rid="c1", oracle="cuda",
                                                  output="gpu-ok")])
        assert receipt["verdict"] == "PASS"
    finally:
        vr.ORACLES.pop("cuda", None)


def test_plugin_spec_must_name_a_function(tmp_path):
    plugin = tmp_path / "bad.py"
    plugin.write_text("x = 1\n")
    with pytest.raises(ValueError):
        vr.load_plugin(str(plugin))


def test_cli_writes_receipt_and_exit_codes(tmp_path):
    rollouts = tmp_path / "rollouts.jsonl"
    rollouts.write_text(json.dumps(unit_record()) + "\n"
                        + json.dumps(unit_record(rid="r2", output="x",
                                                 expected="x")) + "\n")
    out = tmp_path / "receipt.json"
    assert vr.main(["--rollouts", str(rollouts), "--out", str(out)]) == 0
    receipt = json.loads(out.read_text())
    assert receipt["verdict"] == "PASS"
    assert receipt["n_rollouts"] == 2

    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps(unit_record(rid="r3", output=9)) + "\n")
    assert vr.main(["--rollouts", str(bad), "--out", str(out)]) == 1
    assert json.loads(out.read_text())["verdict"] == "FAIL"
