"""What the five-project receipt says for each way a run can end.

The run itself needs checkouts of the other projects, so it has its own
workflow, airgap-stack-smoke.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import airgap_stack_smoke as stack  # noqa: E402

FOUR = tuple(name for name in stack.COMPONENTS if name != "darkhorse")


def revisions(names=stack.COMPONENTS):
    return {name: {"commit": name[0] * 40, "modified": False} for name in names}


def report(names=stack.COMPONENTS, **changed):
    steps = [{"step": name, "verdict": "PASS", "detail": "", "outbound": []} for name in (*names, "shutdown")]
    for step in steps:
        step.update(changed.get(step["step"], {}))
    return {"steps": steps, "evidence": {}, "isolation": {"interfaces": ["lo"]}}


def test_pass_needs_all_five_and_zero_calls():
    code, receipt = stack.build_receipt(report(), revisions())
    assert (code, receipt["verdict"], receipt["outbound_cloud_calls"]) == (0, "PASS", 0)
    assert receipt["components"]["darkhorse"]["commit"] == "d" * 40
    assert receipt["not_run"] == []


def test_four_projects_are_incomplete_never_pass():
    code, receipt = stack.build_receipt(report(FOUR), revisions(FOUR))
    assert (code, receipt["verdict"], receipt["not_run"]) == (0, "INCOMPLETE", ["darkhorse"])
    assert receipt["components"]["darkhorse"]["outbound_cloud_calls"] is None


@pytest.mark.parametrize("step", [*stack.COMPONENTS, "shutdown"])
def test_one_outbound_call_fails_the_run_wherever_it_happens(step):
    called = {step: {"verdict": "FAIL", "outbound": ["tcp 192.0.2.1:443"]}}
    code, receipt = stack.build_receipt(report(**called), revisions())
    assert (code, receipt["verdict"], receipt["outbound_cloud_calls"]) == (3, "FAIL", 1)


@pytest.mark.parametrize("verdict", ["FAIL", "SKIP"])
def test_a_step_that_did_not_pass_fails_the_run(verdict):
    code, receipt = stack.build_receipt(report(remnic={"verdict": verdict}), revisions())
    assert (code, receipt["verdict"], receipt["outbound_cloud_calls"]) == (1, "FAIL", 0)


def test_a_requested_project_missing_from_the_report_fails_the_run():
    code, receipt = stack.build_receipt(report(FOUR), revisions())
    assert (code, receipt["verdict"], receipt["not_run"]) == (1, "FAIL", ["darkhorse"])


def test_uncounted_is_null_not_zero():
    code, receipt = stack.build_receipt(None, revisions(), "namespaces refused")
    assert (code, receipt["verdict"], receipt["outbound_cloud_calls"]) == (2, "FAIL", None)
    assert receipt["error"] == "namespaces refused"


def test_darkhorse_cannot_be_left_out_by_accident_and_an_old_receipt_is_removed(tmp_path):
    receipt = tmp_path / "receipt.json"
    receipt.write_text('{"verdict": "PASS"}')
    repos = [arg for name in FOUR[1:] for arg in ("--repo", f"{name}={tmp_path}")]
    with pytest.raises(SystemExit) as stopped:
        stack.main(["--receipt", str(receipt), *repos])
    assert stopped.value.code == 2
    assert not receipt.exists()


def test_a_run_that_cannot_start_still_writes_a_failing_receipt(tmp_path):
    receipt = tmp_path / "receipt.json"
    repos = [arg for name in stack.COMPONENTS[1:] for arg in ("--repo", f"{name}={tmp_path}")]
    assert stack.main(["--receipt", str(receipt), *repos]) == 2  # no NeuralSplice gate in there
    assert '"outbound_cloud_calls": null' in receipt.read_text()
