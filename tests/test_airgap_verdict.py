"""The combined verdict fails when any one of the five egress receipts does not show a clean pass."""

import json
import subprocess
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
COMMITS = {name: f"{number:x}" * 40 for number, name in enumerate(NAMES, 10)}
CLEAN = {
    "neuralsplice": {"exit": 0, "outbound_attempts": 0, "steps": [{"step": "init", "verdict": "PASS"}]},
    "remnic": {"schema": "remnic.airgap-egress-receipt", "schemaVersion": 1, "result": "pass", "outboundCalls": 0},
    "darkhorse": {"schema": "darkhorse-airgap-receipt/1", "verdict": "PASS", "outbound_cloud_calls": 0},
    "coreglass": {"schema": "coreglass/airgap-audit-receipt/v1", "verdict": "pass", "external_calls": 0},
}
DID_NOT_PASS = {"selfforge": "FAIL", "neuralsplice": 1, "remnic": "fail", "darkhorse": "FAIL", "coreglass": "fail"}


@pytest.fixture
def receipts(tmp_path, monkeypatch):
    directory = tmp_path / "receipts"
    directory.mkdir()
    # The real writers, for the two receipts that this repository writes.
    monkeypatch.setenv("GITHUB_SHA", COMMITS["selfforge"])
    egress.write_receipt(directory / "selfforge.json", ["true"], 0, 0, [])
    steps = [{"step": name, "verdict": "PASS", "detail": "", "outbound": []} for name in NAMES]
    _, smoke = stack.build_receipt({"steps": steps}, {name: {"commit": COMMITS[name], "modified": False} for name in NAMES})
    (tmp_path / "smoke.json").write_text(json.dumps(smoke))
    for name, receipt in CLEAN.items():
        (directory / f"{name}.json").write_text(json.dumps({**receipt, "commit": COMMITS[name]}))
    return directory


def arguments(receipts, *options):
    return [str(receipts), "--smoke", str(receipts.parent / "smoke.json"),
            "--out", str(receipts.parent / "verdict.json"), *options]


def run(receipts, *options):
    code = gate.main(arguments(receipts, *options))
    return code, json.loads((receipts.parent / "verdict.json").read_text())


def edit(receipts, name, **fields):
    path = receipts / f"{name}.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **fields}))


def edit_smoke(receipts, name, **fields):
    path = receipts.parent / "smoke.json"
    smoke = json.loads(path.read_text())
    smoke["components"][name].update(fields)
    path.write_text(json.dumps(smoke))


def failed(result):
    return [name for name, row in result["components"].items() if row["verdict"] != "PASS"]


def run_as_ci(receipts):
    """The exit status and printed rows of the script, called as in g16/airgap-verdict: Darkhorse's receipt is recorded."""
    done = subprocess.run([sys.executable, str(ROOT / "tools/airgap_verdict.py"),
                           *arguments(receipts, *record(receipts))], capture_output=True, text=True, check=False)
    assert done.stderr == ""  # a traceback also exits 1
    rows = [[cell.strip() for cell in line.split("|")[1:-1]] for line in done.stdout.splitlines() if line.startswith("| ")]
    return done.returncode, {row[0]: {"verdict": row[1], "problem": row[-1]} for row in rows[1:]}


def one_call(receipts, name):
    edit(receipts, name, **{gate.RECEIPTS[name].count: 1})


def no_receipt(receipts, name):
    (receipts / f"{name}.json").unlink()


def skipped_smoke(receipts, name):
    edit_smoke(receipts, name, verdict="SKIP")


def other_commit(receipts, name):
    edit(receipts, name, commit="0" * 40)


def test_control_the_clean_five_component_fixture_exits_0(receipts):
    code, rows = run_as_ci(receipts)
    assert (code, rows) == (0, {name: {"verdict": "PASS", "problem": ""} for name in NAMES})


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("fault, why", [
    (one_call, "1 outbound call"),
    (no_receipt, "no receipt at"),
    (skipped_smoke, "its smoke was skipped"),
    (other_commit, f"its receipt is for commit '{'0' * 40}', but the smoke tested"),
], ids=["one-call", "no-receipt", "skipped-smoke", "other-commit"])
def test_control_one_fault_exits_1_and_names_the_component(receipts, name, fault, why):
    fault(receipts, name)
    code, rows = run_as_ci(receipts)
    assert code == 1
    assert [row for row in rows if rows[row]["verdict"] == "FAIL"] == [name]
    assert why in rows[name]["problem"]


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


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("fields", [
    {"verdict": "NOT RUN"}, {"verdict": "FAIL"}, {"verdict": None}, {"commit": None}, {"commit": "HEAD"},
    {"commit": "0" * 40},
])
def test_a_smoke_that_did_not_pass_at_the_receipts_commit_fails(receipts, name, fields):
    edit_smoke(receipts, name, **fields)
    code, result = run(receipts)
    assert (code, result["outbound_cloud_calls"], failed(result)) == (1, 0, [name])


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("commit", [None, "", COMMITS["selfforge"][:12], "-dirty"])
def test_a_receipt_that_does_not_name_exactly_the_tested_commit_fails(receipts, name, commit):
    edit(receipts, name, commit=COMMITS[name] + commit if commit == "-dirty" else commit)
    code, result = run(receipts)
    assert (code, failed(result)) == (1, [name])


def test_a_step_that_neuralsplices_own_audit_skipped_fails(receipts):
    edit(receipts, "neuralsplice", steps=[{"step": "init", "verdict": "PASS"}, {"step": "native door", "verdict": "SKIP"}])
    code, result = run(receipts)
    assert (code, failed(result)) == (1, ["neuralsplice"])
    assert result["components"]["neuralsplice"]["problem"] == "its audit step 'native door' did not pass: 'SKIP'"


@pytest.mark.parametrize("text", [None, "", "[]", "{}", '{"schema": "selfforge-stack-airgap-receipt/1"}'])
def test_without_a_smoke_receipt_only_the_recorded_project_passes(receipts, text):
    options = record(receipts)
    (receipts.parent / "smoke.json").unlink()
    if text is not None:
        (receipts.parent / "smoke.json").write_text(text)
    code, result = run(receipts, *options)
    assert (code, failed(result)) == (1, [name for name in NAMES if name != "darkhorse"])


def test_every_failure_is_reported(receipts):
    (receipts / "remnic.json").unlink()
    edit(receipts, "coreglass", external_calls=2)
    code, result = run(receipts)
    assert (code, failed(result)) == (1, ["remnic", "coreglass"])


def record(receipts, days_old=1.0, **fields):
    """Move Darkhorse's receipt and its smoke into a record of a run elsewhere. No receipt: no record."""
    path = receipts.parent / "record.json"
    source = receipts / "darkhorse.json"
    when = datetime.now(timezone.utc) - timedelta(days=days_old)
    smoke = json.loads((receipts.parent / "smoke.json").read_text())["components"]["darkhorse"]
    edit_smoke(receipts, "darkhorse", verdict="NOT RUN", commit=None)
    if source.exists():
        path.write_text(json.dumps({"repository": "joshuaswarren/darkhorse", "run_id": 7, "recorded_at": when.isoformat(),
                                    "smoke": smoke, "receipt": json.loads(source.read_text()), **fields}))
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
    {"receipt": {**CLEAN["darkhorse"], "verdict": "FAIL"}}, {"receipt": CLEAN["darkhorse"]}, {"smoke": None},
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
    """The five receipts and the smoke as one run of all five, in one file."""
    smoke = json.loads((receipts.parent / "smoke.json").read_text())["components"]
    path = receipts.parent / "combined.json"
    path.write_text(json.dumps({
        "schema": gate.COMBINED_SCHEMA, "repository": "joshuaswarren/darkhorse", "run_id": 7,
        "ci_run_url": "https://github.com/joshuaswarren/darkhorse/actions/runs/7",
        "recorded_at": (datetime.now(timezone.utc) - timedelta(days=1)).isoformat(),
        "verdict": "PASS", "components_total": 5, "components_passed": 5, "components_skipped": 0,
        "outbound_call_count": 0, "network": {"interfaces": ["lo"], "counter_self_check": "passed"},
        "components": {name: {"commit": COMMITS[name], "smoke": smoke[name], "receipt": json.loads((receipts / f"{name}.json").read_text())}
                       for name in NAMES}, **fields}))
    return path


def run_combined(path):
    code = gate.main([str(path), "--out", str(path.parent / "verdict.json")])
    return code, json.loads((path.parent / "verdict.json").read_text())


def test_a_clean_combined_receipt_passes(receipts, capsys):
    code, result = run_combined(combined(receipts))
    assert (code, result["verdict"], result["outbound_cloud_calls"]) == (0, "PASS", 0)
    assert set(result["components"]) == set(stack.COMPONENTS)
    assert "joshuaswarren/darkhorse run 7" in capsys.readouterr().out


@pytest.mark.parametrize("fields", [
    {"schema": "other/1"}, {"run_id": None}, {"recorded_at": "2020-01-01T00:00:00+00:00"}, {"ci_run_url": None},
    {"ci_run_url": "https://github.com/joshuaswarren/darkhorse/actions/runs/8"}, {"verdict": "INCOMPLETE"},
    {"components_passed": 4}, {"components_skipped": 1}, {"components_skipped": None}, {"components_skipped": False},
    {"outbound_call_count": 1}, {"outbound_call_count": None}, {"components": None}, {"components": []},
    {"network": None}, {"network": {"interfaces": ["lo"]}},
    {"network": {"interfaces": ["lo", "eth0"], "counter_self_check": "passed"}},
])
def test_a_combined_receipt_that_is_not_one_clean_run_fails(receipts, fields):
    code, result = run_combined(combined(receipts, **fields))
    assert (code, result["verdict"], failed(result)) == (1, "FAIL", list(NAMES))


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("fault", [one_call, skipped_smoke, other_commit])
def test_a_combined_receipt_gets_the_same_controls_whatever_its_totals_say(receipts, name, fault):
    fault(receipts, name)
    code, result = run_combined(combined(receipts))
    assert (code, failed(result)) == (1, [name])


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("calls, total", [(1, 1), (None, None), (False, None)])
def test_a_smoke_in_a_combined_receipt_that_does_not_count_zero_fails(receipts, name, calls, total):
    edit_smoke(receipts, name, outbound_cloud_calls=calls)
    code, result = run_combined(combined(receipts))
    assert (code, result["outbound_cloud_calls"], failed(result)) == (1, total, [name])


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("part", ["commit", "smoke", "receipt", None])
def test_a_combined_receipt_with_a_part_missing_fails(receipts, name, part):
    path = combined(receipts)
    data = json.loads(path.read_text())
    del (data["components"][name] if part else data["components"])[part or name]
    path.write_text(json.dumps(data))
    code, result = run_combined(path)
    assert (code, failed(result)) == (1, [name])


def test_the_options_for_a_directory_and_a_combined_receipt_do_not_mix(receipts):
    for arguments_ in (arguments(combined(receipts)), [str(combined(receipts)), *record(receipts)], [str(receipts)]):
        with pytest.raises(SystemExit) as stopped:
            gate.main(arguments_)
        assert stopped.value.code == 2


def test_the_committed_combined_receipt_passes():
    path = ROOT / "data/receipts/five_component_airgap.json"
    # Judged at its own date, as the Darkhorse record below.
    when = datetime.fromisoformat(json.loads(path.read_text())["recorded_at"])
    result = gate.verdict(gate.combined_components(path, when))
    assert (result["verdict"], result["outbound_cloud_calls"], failed(result)) == ("PASS", 0, [])


def test_the_committed_darkhorse_record_is_a_clean_receipt():
    data = json.loads((ROOT / "data/receipts/darkhorse_airgap.json").read_text())
    assert gate.judge(data["receipt"], gate.RECEIPTS["darkhorse"]) == (0, None)
    assert gate.smoke_problem(data["smoke"], data["receipt"]["commit"]) is None
    # Judged at its own date: this suite must not start failing when the record gets old. The CI job does.
    assert gate.recorded_problem(data, datetime.fromisoformat(data["recorded_at"])) is None


def test_every_pull_request_gets_a_five_project_verdict():
    workflow = yaml.safe_load((ROOT / ".github/workflows/airgap-stack-smoke.yml").read_text())
    triggers = workflow.get("on", workflow.get(True))  # PyYAML also reads unquoted "on" as True.
    assert not triggers["pull_request"]  # no path or branch filters
    jobs = workflow["jobs"]
    smoke = jobs["five-component-smoke"]
    assert "if" not in smoke
    [stack_step] = [step for step in smoke["steps"] if step.get("name") == "airgap_stack_smoke"]
    assert not smoke.get("continue-on-error") and not stack_step.get("continue-on-error")
    assert "--darkhorse-receipt data/receipts/darkhorse_airgap.json" in stack_step["run"]
    for name in ("selfforge", "remnic", "neuralsplice"):
        assert f'--{name}-receipt "$RUNNER_TEMP/egress-receipts/{name}.json"' in stack_step["run"]
    audits = "\n".join(step.get("run", "") for step in smoke["steps"])
    for name in set(NAMES) - {"darkhorse"}:
        assert f"$RUNNER_TEMP/egress-receipts/{name}.json" in audits
    judged = jobs["airgap-verdict"]
    assert judged["name"] == "g16/airgap-verdict"
    assert judged["needs"] == "five-component-smoke"
    assert judged["if"] == "${{ !cancelled() }}"  # a failed audit still gets a verdict
    assert not judged.get("continue-on-error")
    [step] = [step for step in judged["steps"] if "tools/airgap_verdict.py" in step.get("run", "")]
    [controls] = [step for step in judged["steps"] if "pytest -v tests/test_airgap_verdict.py" in step.get("run", "")]
    assert not step.get("continue-on-error") and not controls.get("continue-on-error")
    assert "--recorded darkhorse=data/receipts/darkhorse_airgap.json" in step["run"]
    assert "--smoke " in step["run"]
    assert "pipefail" in step["run"]  # or tee's exit code hides a FAIL
