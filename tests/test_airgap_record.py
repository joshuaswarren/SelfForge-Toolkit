"""The receipt that the scheduled five-component smoke commits is PASS only for a clean run."""

import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import airgap_record as record
import airgap_verdict as gate

RUN = {
    "GITHUB_REPOSITORY": "joshuaswarren/SelfForge-Toolkit",
    "GITHUB_SHA": "a" * 40,
    "GITHUB_EVENT_NAME": "schedule",
    "GITHUB_RUN_ID": "53120374790",
    "GITHUB_RUN_ATTEMPT": "1",
}


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Record one run: its verdict from the real writer, after `spoil` changes the verdict or job results."""
    for name, value in RUN.items():
        monkeypatch.setenv(name, value)

    def record_run(spoil=lambda verdict, needs: None, text=None):
        verdict = gate.verdict({name: {"verdict": "PASS", "outbound_cloud_calls": 0, "problem": None,
                                       "source": {"kind": "this run"}} for name in gate.RECEIPTS})
        needs = {name: {"result": "success", "outputs": {}} for name in record.JOBS}
        spoil(verdict, needs)
        source, out = tmp_path / "verdict.json", tmp_path / "receipt.json"
        if text != "":
            source.write_text(text or json.dumps(verdict))
        monkeypatch.setenv("NEEDS", json.dumps(needs))
        assert record.main([str(source), "--out", str(out)]) == 0
        return json.loads(out.read_text())

    return record_run


def test_a_clean_run_is_recorded_as_a_pass_with_its_source(run, capsys):
    receipt = run()
    assert (receipt["verdict"], receipt["problems"], receipt["outbound_cloud_calls"]) == ("PASS", [], 0)
    assert set(receipt["components"]) == set(gate.RECEIPTS)
    assert receipt["commit"] == RUN["GITHUB_SHA"]
    assert receipt["ci_run_url"].endswith("/SelfForge-Toolkit/actions/runs/53120374790")
    assert capsys.readouterr().out == "PASS: five-component smoke, schedule run 53120374790\n"


@pytest.mark.parametrize("spoil, why", [
    (lambda verdict, needs: needs["five-component-smoke"].update(result="failure"), "job five-component-smoke: failure"),
    (lambda verdict, needs: needs["airgap-verdict"].update(result="cancelled"), "job airgap-verdict: cancelled"),
    (lambda verdict, needs: needs.pop("airgap-verdict"), "job airgap-verdict: missing"),
    (lambda verdict, needs: verdict["components"].pop("darkhorse"), "darkhorse: not in the verdict"),
    (lambda verdict, needs: verdict["components"]["remnic"].update(verdict="FAIL", problem="1 outbound call(s)"),
     "remnic: 1 outbound call(s)"),
    (lambda verdict, needs: verdict["components"]["remnic"].update(problem="1 outbound call(s)"),
     "remnic: 1 outbound call(s)"),
    (lambda verdict, needs: verdict["components"]["remnic"].update(outbound_cloud_calls=7),
     "remnic: outbound_cloud_calls is 7, not 0"),
    (lambda verdict, needs: verdict["components"]["remnic"].pop("outbound_cloud_calls"),
     "remnic: outbound_cloud_calls is None, not 0"),
    (lambda verdict, needs: verdict.update(outbound_cloud_calls=1), "outbound_cloud_calls is 1, not 0"),
    (lambda verdict, needs: verdict.update(outbound_cloud_calls=None), "outbound_cloud_calls is None, not 0"),
    (lambda verdict, needs: verdict.update(verdict="FAIL"), "the combined verdict is 'FAIL'"),
    (lambda verdict, needs: verdict.update(schema="other/1"), "verdict schema is 'other/1'"),
])
def test_control_one_fault_is_recorded_as_a_failure_with_the_reason(run, capsys, spoil, why):
    receipt = run(spoil)
    assert receipt["verdict"] == "FAIL"
    assert any(why in problem for problem in receipt["problems"])
    assert capsys.readouterr().out.startswith("FAIL: ")


@pytest.mark.parametrize("text, why", [("", "no receipt at"), ("{", "cannot read"), ("[]", "is not a JSON object")])
def test_a_run_without_a_readable_verdict_is_recorded_as_a_failure(run, text, why):
    receipt = run(text=text)
    assert (receipt["verdict"], receipt["outbound_cloud_calls"]) == ("FAIL", None)
    assert any(why in problem for problem in receipt["problems"])


def test_scheduled_runs_commit_a_receipt_and_pull_requests_cannot():
    workflow = yaml.safe_load((ROOT / ".github/workflows/airgap-stack-smoke.yml").read_text())
    triggers = workflow.get("on", workflow.get(True))  # PyYAML also reads unquoted "on" as True.
    assert triggers["schedule"]
    assert workflow["permissions"] == {"contents": "read"}
    jobs = workflow["jobs"]
    assert [name for name, job in jobs.items() if "permissions" in job] == ["record-receipt"]
    job = jobs["record-receipt"]
    assert job["needs"] == list(record.JOBS)
    # !cancelled(): a failed smoke is recorded too.
    assert job["if"] == ("${{ !cancelled() && github.event_name != 'pull_request' "
                         "&& github.ref == 'refs/heads/main' }}")
