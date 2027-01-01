"""The combined verdict fails when any one of the five egress receipts does not show a clean pass."""

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import airgap_stack_smoke as stack
import airgap_verdict as gate
import ci_airgap_smoke as egress

NAMES = tuple(gate.RECEIPTS)
CLEAN = {
    "neuralsplice": {"exit": 0, "outbound_attempts": 0, "steps": []},
    "remnic": {"schema": "remnic.airgap-egress-receipt", "schemaVersion": 1, "result": "pass", "outboundCalls": 0},
    "darkhorse": {"schema": "darkhorse-airgap-receipt/1", "verdict": "PASS", "outbound_cloud_calls": 0},
    "coreglass": {"schema": "coreglass/airgap-audit-receipt/v1", "verdict": "pass", "external_calls": 0},
}
DID_NOT_PASS = {"selfforge": "FAIL", "neuralsplice": 1, "remnic": "fail", "darkhorse": "FAIL", "coreglass": "fail"}


@pytest.fixture
def receipts(tmp_path):
    directory = tmp_path / "receipts"
    directory.mkdir()
    egress.write_receipt(directory / "selfforge.json", ["true"], 0, 0, [])  # the real writer
    for name, receipt in CLEAN.items():
        (directory / f"{name}.json").write_text(json.dumps(receipt))
    return directory


def run(receipts, *options):
    out = receipts.parent / "verdict.json"
    code = gate.main([str(receipts), "--out", str(out), *options])
    return code, json.loads(out.read_text())


def edit(receipts, name, **fields):
    path = receipts / f"{name}.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **fields}))


def failed(result):
    return [name for name, row in result["components"].items() if row["verdict"] != "PASS"]


def test_five_clean_receipts_pass(receipts, capsys):
    code, result = run(receipts)
    assert (code, result["verdict"], result["outbound_cloud_calls"]) == (0, "PASS", 0)
    assert set(result["components"]) == set(stack.COMPONENTS)
    assert "Air-gapped verdict: PASS** (5 components, outbound calls: 0)" in capsys.readouterr().out


@pytest.mark.parametrize("name", NAMES)
def test_a_missing_receipt_fails_and_is_not_zero_calls(receipts, name):
    (receipts / f"{name}.json").unlink()
    code, result = run(receipts)
    assert (code, result["verdict"], result["outbound_cloud_calls"]) == (1, "FAIL", None)
    assert failed(result) == [name]


@pytest.mark.parametrize("name", NAMES)
def test_one_call_fails_even_if_the_receipt_says_it_passed(receipts, name):
    edit(receipts, name, **{gate.RECEIPTS[name].count: 1})
    code, result = run(receipts)
    assert (code, result["verdict"], result["outbound_cloud_calls"]) == (1, "FAIL", 1)
    assert failed(result) == [name]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("count", [None, False, "0", 0.0, -1, []])
def test_a_count_that_is_not_a_number_of_calls_fails(receipts, name, count):
    edit(receipts, name, **{gate.RECEIPTS[name].count: count})
    code, result = run(receipts)
    assert (code, result["outbound_cloud_calls"], failed(result)) == (1, None, [name])


@pytest.mark.parametrize("name", NAMES)
def test_zero_calls_from_an_audit_that_did_not_pass_fails(receipts, name):
    for value in (DID_NOT_PASS[name], None, False):
        edit(receipts, name, **{gate.RECEIPTS[name].result: value})
        code, result = run(receipts)
        assert (code, result["outbound_cloud_calls"], failed(result)) == (1, 0, [name])


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("text", ["", "{", "[]", "null", "{}", '{"schema": "other/1"}', "\udcff"])
def test_a_file_that_is_not_that_projects_receipt_fails(receipts, name, text):
    (receipts / f"{name}.json").write_bytes(text.encode(errors="surrogateescape"))
    code, result = run(receipts)
    assert (code, failed(result)) == (1, [name])


@pytest.mark.parametrize("name", NAMES)
def test_a_clean_result_of_another_schema_fails(receipts, name):
    edit(receipts, name, schema="other/1")
    code, result = run(receipts)
    assert (code, result["outbound_cloud_calls"], failed(result)) == (1, None, [name])


def test_every_failure_is_reported(receipts):
    (receipts / "remnic.json").unlink()
    edit(receipts, "coreglass", external_calls=2)
    code, result = run(receipts)
    assert (code, failed(result)) == (1, ["remnic", "coreglass"])


def record(receipts, days_old=1.0, **fields):
    """Move Darkhorse's receipt out of the directory and into a record of a run elsewhere."""
    path = receipts.parent / "record.json"
    source = receipts / "darkhorse.json"
    when = datetime.now(timezone.utc) - timedelta(days=days_old)
    path.write_text(json.dumps({"repository": "joshuaswarren/darkhorse", "run_id": 7, "recorded_at": when.isoformat(),
                                "receipt": json.loads(source.read_text()), **fields}))
    source.unlink()
    return "--recorded", f"darkhorse={path}"


def test_a_recorded_receipt_counts_and_is_labelled(receipts, capsys):
    code, result = run(receipts, *record(receipts))
    assert (code, result["verdict"]) == (0, "PASS")
    assert result["components"]["darkhorse"]["source"]["kind"] == "recorded"
    assert result["components"]["darkhorse"]["source"]["run_id"] == 7
    assert {row["source"]["kind"] for name, row in result["components"].items() if name != "darkhorse"} == {"this run"}
    assert "joshuaswarren/darkhorse run 7" in capsys.readouterr().out


@pytest.mark.parametrize("change", [
    {"days_old": gate.MAX_AGE_DAYS + 1}, {"days_old": -1}, {"recorded_at": "2026-12-30T06:49:38"},
    {"recorded_at": "yesterday"}, {"recorded_at": None}, {"run_id": None}, {"run_id": True}, {"repository": ""},
    {"receipt": None}, {"receipt": {**CLEAN["darkhorse"], "outbound_cloud_calls": 1}},
    {"receipt": {**CLEAN["darkhorse"], "verdict": "FAIL"}},
])
def test_a_recorded_receipt_that_is_old_unsourced_or_not_clean_fails(receipts, change):
    code, result = run(receipts, *record(receipts, **change))
    assert (code, result["verdict"], failed(result)) == (1, "FAIL", ["darkhorse"])


def test_a_missing_record_does_not_fall_back_to_the_directory(receipts):
    code, result = run(receipts, "--recorded", f"darkhorse={receipts.parent / 'none.json'}")
    assert (code, failed(result)) == (1, ["darkhorse"])


def test_bad_arguments_leave_no_earlier_verdict(receipts):
    run(receipts)
    with pytest.raises(SystemExit) as stopped:
        run(receipts, "--recorded", "other=x.json")
    assert stopped.value.code == 2
    assert not (receipts.parent / "verdict.json").exists()


def combined(receipts, **fields):
    """The five receipts as one run of all five, in one file."""
    data = {
        "schema": gate.COMBINED_SCHEMA, "repository": "joshuaswarren/darkhorse", "run_id": 7,
        "ci_run_url": "https://github.com/joshuaswarren/darkhorse/actions/runs/7",
        "recorded_at": (datetime.now(timezone.utc) - timedelta(days=1)).isoformat(),
        "verdict": "PASS", "components_total": 5, "components_passed": 5, "components_skipped": 0,
        "outbound_call_count": 0,
        "components": {name: {"commit": "a" * 40, "shared_run": {"verdict": "PASS", "outbound_cloud_calls": 0},
                              "receipt": json.loads((receipts / f"{name}.json").read_text())} for name in NAMES},
    }
    path = receipts.parent / "combined.json"
    path.write_text(json.dumps({**data, **fields}))
    return path


def change_row(path, name, **fields):
    data = json.loads(path.read_text())
    data["components"][name] |= fields
    path.write_text(json.dumps(data))


def test_a_clean_combined_receipt_passes(receipts, capsys):
    code, result = run(combined(receipts))
    assert (code, result["verdict"], result["outbound_cloud_calls"]) == (0, "PASS", 0)
    assert set(result["components"]) == set(stack.COMPONENTS)
    assert "joshuaswarren/darkhorse run 7" in capsys.readouterr().out


@pytest.mark.parametrize("fields", [
    {"schema": "other/1"}, {"run_id": None}, {"recorded_at": "2020-01-01T00:00:00+00:00"}, {"ci_run_url": None},
    {"ci_run_url": "https://github.com/joshuaswarren/darkhorse/actions/runs/8"}, {"verdict": "INCOMPLETE"},
    {"components_passed": 4}, {"components_skipped": 1}, {"components_skipped": None}, {"components_skipped": False},
    {"outbound_call_count": 1}, {"outbound_call_count": None}, {"components": None}, {"components": []},
])
def test_a_combined_receipt_that_is_not_one_clean_run_fails(receipts, fields):
    code, result = run(combined(receipts, **fields))
    assert (code, result["verdict"], failed(result)) == (1, "FAIL", list(NAMES))


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("fields, calls", [
    ({"commit": None}, 0), ({"commit": "main"}, 0), ({"receipt": None}, None), ({"shared_run": None}, None),
    ({"shared_run": {"verdict": "PASS", "outbound_cloud_calls": None}}, None),
    ({"shared_run": {"verdict": "PASS", "outbound_cloud_calls": 1}}, 1),
    ({"shared_run": {"verdict": "NOT RUN", "outbound_cloud_calls": 0}}, 0),
])
def test_one_bad_project_in_a_combined_receipt_fails_whatever_its_totals_say(receipts, name, fields, calls):
    path = combined(receipts)
    change_row(path, name, **fields)
    code, result = run(path)
    assert (code, result["outbound_cloud_calls"], failed(result)) == (1, calls, [name])


@pytest.mark.parametrize("name", NAMES)
def test_a_project_missing_from_a_combined_receipt_or_with_a_call_fails(receipts, name):
    path = combined(receipts)
    data = json.loads(path.read_text())
    receipt = data["components"][name]["receipt"]
    change_row(path, name, receipt={**receipt, gate.RECEIPTS[name].count: 1})
    code, result = run(path)
    assert (code, result["outbound_cloud_calls"], failed(result)) == (1, 1, [name])
    del data["components"][name]
    path.write_text(json.dumps(data))
    code, result = run(path)
    assert (code, result["outbound_cloud_calls"], failed(result)) == (1, None, [name])


def test_a_combined_receipt_takes_no_recorded_stand_in(receipts):
    with pytest.raises(SystemExit) as stopped:
        run(combined(receipts), *record(receipts))
    assert stopped.value.code == 2


def test_the_committed_combined_receipt_passes():
    path = ROOT / "data/receipts/five_component_airgap.json"
    # Judged at its own date, as the Darkhorse record below.
    when = datetime.fromisoformat(json.loads(path.read_text())["recorded_at"])
    result = gate.verdict(path, {}, when)
    assert (result["verdict"], result["outbound_cloud_calls"], failed(result)) == ("PASS", 0, [])


def test_the_committed_darkhorse_record_is_a_clean_receipt():
    data = json.loads((ROOT / "data/receipts/darkhorse_airgap.json").read_text())
    assert gate.judge(data["receipt"], gate.RECEIPTS["darkhorse"]) == (0, None)
    # Judged at its own date: this suite must not start failing when the record gets old. The CI job does.
    assert gate.recorded_problem(data, datetime.fromisoformat(data["recorded_at"])) is None


def test_every_pull_request_gets_a_five_project_verdict():
    workflow = yaml.safe_load((ROOT / ".github/workflows/airgap-stack-smoke.yml").read_text())
    triggers = workflow.get("on", workflow.get(True))  # PyYAML also reads unquoted "on" as True.
    assert not triggers["pull_request"]  # no path or branch filters
    jobs = workflow["jobs"]
    assert "if" not in jobs["five-component-smoke"]
    audits = "\n".join(step.get("run", "") for step in jobs["five-component-smoke"]["steps"])
    for name in set(NAMES) - {"darkhorse"}:
        assert f"$RUNNER_TEMP/egress-receipts/{name}.json" in audits
    judged = jobs["airgap-verdict"]
    assert judged["name"] == "g16/airgap-verdict"
    assert judged["needs"] == "five-component-smoke"
    assert judged["if"] == "${{ !cancelled() }}"  # a failed audit still gets a verdict
    assert not judged.get("continue-on-error")
    [step] = [step for step in judged["steps"] if "airgap_verdict.py" in step.get("run", "")]
    assert not step.get("continue-on-error")
    assert "--recorded darkhorse=data/receipts/darkhorse_airgap.json" in step["run"]
    assert "pipefail" in step["run"]  # or tee's exit code hides a FAIL
