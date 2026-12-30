"""What the five-project receipt says for each way a run can end.

The run itself needs checkouts of the other projects, so it has its own
workflow, airgap-stack-smoke.
"""

import json
import sys
import types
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


def drop(row):
    del row["outbound_cloud_calls"]


def put(value):
    return lambda row: row.update(outbound_cloud_calls=value)


def run_main(tmp_path, monkeypatch, spoil=None, where=None):
    """main() on a clean isolated run, with `spoil` applied to the receipt it is about to write."""
    def isolated(command, **_):
        Path(command[command.index("--report") + 1]).write_text(json.dumps(report()))
        return types.SimpleNamespace(returncode=0)

    def build(*args):
        code, receipt = real_build(*args)
        if spoil:
            spoil(receipt["components"][where] if where else receipt)
        return code, receipt

    real_build = stack.build_receipt
    monkeypatch.setattr(stack, "build_receipt", build)
    monkeypatch.setattr(stack, "load_gate", lambda _: types.SimpleNamespace(check_host=lambda: None, UNSHARE=["unshare"]))
    monkeypatch.setattr(stack, "revision", lambda _: {"commit": "c" * 40, "modified": False})
    monkeypatch.setattr(stack.subprocess, "run", isolated)
    path = tmp_path / "receipt.json"
    repos = [arg for name in stack.COMPONENTS[1:] for arg in ("--repo", f"{name}={tmp_path}")]
    return stack.main(["--receipt", str(path), *repos]), json.loads(path.read_text())


def test_a_clean_five_project_run_passes_on_the_receipt_it_wrote(tmp_path, monkeypatch):
    code, receipt = run_main(tmp_path, monkeypatch)
    assert (code, receipt["verdict"], receipt["outbound_cloud_calls"], receipt["error"]) == (0, "PASS", 0, None)


@pytest.mark.parametrize("where", [None, *stack.COMPONENTS])
@pytest.mark.parametrize("spoil, why", [
    (drop, "is missing"),
    (put(1), "is 1, not 0"),
    (put(None), "is None, not 0"),
    (put("0"), "is '0', not 0"),
    (put(False), "is False, not 0"),
], ids=["missing", "one", "null", "string", "false"])
def test_a_written_receipt_that_does_not_show_zero_calls_fails_the_run(tmp_path, monkeypatch, where, spoil, why):
    code, receipt = run_main(tmp_path, monkeypatch, spoil, where)
    assert (code, receipt["verdict"]) == (2, "FAIL")
    assert receipt["error"] == f"{where or 'receipt'}: outbound_cloud_calls {why}"


def test_a_run_that_cannot_start_still_writes_a_failing_receipt(tmp_path):
    receipt = tmp_path / "receipt.json"
    repos = [arg for name in stack.COMPONENTS[1:] for arg in ("--repo", f"{name}={tmp_path}")]
    assert stack.main(["--receipt", str(receipt), *repos]) == 2  # no NeuralSplice gate in there
    assert '"outbound_cloud_calls": null' in receipt.read_text()
