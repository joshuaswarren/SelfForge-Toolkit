"""What the five-project receipt says for each way a run can end.

The run itself needs checkouts of the other projects, so it has its own
workflow, airgap-stack-smoke.
"""

import json
import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import airgap_stack_smoke as stack  # noqa: E402
import ci_airgap_smoke as egress  # noqa: E402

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


def run_main(tmp_path, monkeypatch, spoil=None, where=None, options=()):
    """main() on a clean isolated run, with `spoil` applied to the receipt it is about to write."""
    names = FOUR if "--without-darkhorse" in options else stack.COMPONENTS

    def isolated(command, **_):
        Path(command[command.index("--report") + 1]).write_text(json.dumps(report(names)))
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
    repos = [arg for name in names[1:] for arg in ("--repo", f"{name}={tmp_path}")]
    return stack.main(["--receipt", str(path), *options, *repos]), json.loads(path.read_text())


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


CALL = 'connect(3, {sa_family=AF_INET, sin_port=htons(443), sin_addr=inet_addr("192.0.2.1")}, 16) = -1 ENETUNREACH'


def with_egress(tmp_path, monkeypatch, *result):
    """main() given the egress receipt that ci_airgap_smoke.py writes for `result`, or a missing one."""
    path = tmp_path / "egress.json"
    if result:
        egress.write_receipt(path, ["true"], *result)
    return run_main(tmp_path, monkeypatch, options=("--selfforge-receipt", str(path)))


def test_a_clean_selfforge_egress_receipt_is_kept_in_the_aggregate(tmp_path, monkeypatch):
    code, receipt = with_egress(tmp_path, monkeypatch, 0, 0, [])
    row = receipt["components"]["selfforge"]
    assert (code, receipt["verdict"], receipt["outbound_cloud_calls"]) == (0, "PASS", 0)
    assert (row["outbound_cloud_calls"], row["egress_receipt"]["verdict"]) == (0, "PASS")


def test_a_missing_selfforge_egress_receipt_fails_the_run(tmp_path, monkeypatch):
    code, receipt = with_egress(tmp_path, monkeypatch)
    row = receipt["components"]["selfforge"]
    assert (code, receipt["verdict"], row["verdict"]) == (2, "FAIL", "FAIL")
    assert receipt["outbound_cloud_calls"] is row["outbound_cloud_calls"] is row["egress_receipt"] is None
    assert receipt["error"].startswith("selfforge: egress receipt: no receipt at")


def test_calls_in_the_selfforge_egress_receipt_fail_the_run_and_are_added_up(tmp_path, monkeypatch):
    code, receipt = with_egress(tmp_path, monkeypatch, 1, 0, [CALL, CALL])
    row = receipt["components"]["selfforge"]
    assert (code, receipt["verdict"], row["verdict"]) == (3, "FAIL", "FAIL")
    assert (receipt["outbound_cloud_calls"], row["outbound_cloud_calls"]) == (2, 2)
    assert receipt["components"]["remnic"]["outbound_cloud_calls"] == 0


@pytest.mark.parametrize("result, code, calls", [
    ((2, None, None, "no strace"), 2, None),  # could not be counted
    ((1, 1, []), 1, 0),  # counted zero, but the audited command failed
], ids=["uncounted", "command-failed"])
def test_a_selfforge_audit_that_did_not_pass_fails_the_run(tmp_path, monkeypatch, result, code, calls):
    got, receipt = with_egress(tmp_path, monkeypatch, *result)
    assert (got, receipt["verdict"], receipt["outbound_cloud_calls"]) == (code, "FAIL", calls)


@pytest.mark.parametrize("text", [
    "", "[]", "{}", '{"schema": "other/1", "outbound_cloud_calls": 0, "verdict": "PASS"}',
    '{"schema": "selfforge-airgap-receipt/1", "verdict": "PASS"}',
    '{"schema": "selfforge-airgap-receipt/1", "outbound_cloud_calls": false, "verdict": "PASS"}',
    '{"schema": "selfforge-airgap-receipt/1", "outbound_cloud_calls": -1, "verdict": "PASS"}',
], ids=["empty", "list", "no-schema", "other-schema", "no-count", "false", "negative"])
def test_a_file_that_is_not_a_counted_egress_receipt_fails_the_run(tmp_path, monkeypatch, text):
    (tmp_path / "egress.json").write_text(text)
    code, receipt = with_egress(tmp_path, monkeypatch)
    assert (code, receipt["verdict"], receipt["outbound_cloud_calls"]) == (2, "FAIL", None)


def test_a_clean_egress_receipt_does_not_hide_a_call_made_in_the_stack(tmp_path):
    path = tmp_path / "egress.json"
    egress.write_receipt(path, ["true"], 0, 0, [])
    called = {"selfforge": {"verdict": "FAIL", "outbound": ["tcp 192.0.2.1:443"]}}
    code, receipt = stack.build_receipt(report(**called), revisions())
    assert stack.add_egress_receipt(code, receipt, path) == 3
    assert (receipt["verdict"], receipt["components"]["selfforge"]["outbound_cloud_calls"]) == ("FAIL", 1)


def with_remnic_egress(tmp_path, monkeypatch, **changed):
    """main() given the receipt Remnic's airgap-smoke.mjs writes for a clean run, with `changed` applied."""
    path = tmp_path / "remnic.json"
    path.write_text(json.dumps({"schema": "remnic.airgap-egress-receipt", "schemaVersion": 1, "result": "pass",
                                "outboundCalls": 0, "commit": "c" * 40, **changed}))
    return run_main(tmp_path, monkeypatch, options=("--remnic-receipt", str(path)))


def test_a_clean_remnic_egress_receipt_is_kept_in_the_aggregate(tmp_path, monkeypatch):
    code, receipt = with_remnic_egress(tmp_path, monkeypatch)
    row = receipt["components"]["remnic"]
    assert (code, receipt["verdict"], receipt["outbound_cloud_calls"]) == (0, "PASS", 0)
    assert (row["verdict"], row["outbound_cloud_calls"], row["egress_receipt"]["result"]) == ("PASS", 0, "pass")


def test_a_missing_remnic_egress_receipt_fails_the_run(tmp_path, monkeypatch):
    code, receipt = run_main(tmp_path, monkeypatch, options=("--remnic-receipt", str(tmp_path / "none.json")))
    row = receipt["components"]["remnic"]
    assert (code, receipt["verdict"], row["verdict"]) == (2, "FAIL", "FAIL")
    assert receipt["outbound_cloud_calls"] is row["outbound_cloud_calls"] is row["egress_receipt"] is None
    assert receipt["components"]["selfforge"]["outbound_cloud_calls"] == 0
    assert receipt["error"].startswith("remnic: egress receipt: no receipt at")


@pytest.mark.parametrize("changed, code, calls, reason", [
    ({"result": "fail", "outboundCalls": 2}, 3, 2, "2 outbound call(s)"),
    ({"result": "fail"}, 1, 0, "its audit did not pass"),
    ({"result": "unproven", "outboundCalls": None}, 2, None, "no count"),
    ({"schema": "selfforge-airgap-receipt/1"}, 2, None, "schema is"),
    ({"commit": "e" * 40}, 2, None, "but the smoke tested"),
    ({"commit": "c" * 40 + "-dirty"}, 2, None, "but the smoke tested"),
    ({"commit": None}, 2, None, "but the smoke tested"),
], ids=["outbound", "failed", "uncounted", "other-schema", "other-commit", "dirty", "no-commit"])
def test_a_bad_remnic_egress_receipt_fails_the_run(tmp_path, monkeypatch, changed, code, calls, reason):
    got, receipt = with_remnic_egress(tmp_path, monkeypatch, **changed)
    row = receipt["components"]["remnic"]
    assert (got, receipt["verdict"], row["verdict"]) == (code, "FAIL", "FAIL")
    assert receipt["outbound_cloud_calls"] == row["outbound_cloud_calls"] == calls
    assert receipt["error"].startswith("remnic: egress receipt: ") and reason in receipt["error"]


def with_neuralsplice_egress(tmp_path, monkeypatch, **changed):
    """main() given the report NeuralSplice's airgap_smoke.py writes for a clean run, stamped with its commit."""
    path = tmp_path / "neuralsplice.json"
    steps = [{"step": name, "verdict": "PASS", "detail": "", "outbound": []} for name in ("init", "router door", "native door")]
    path.write_text(json.dumps({"exit": 0, "outbound_attempts": 0, "steps": steps, "hf_hub_offline": "1",
                                "commit": "c" * 40, **changed}))
    return run_main(tmp_path, monkeypatch, options=("--neuralsplice-receipt", str(path)))


def test_a_clean_neuralsplice_egress_receipt_is_kept_in_the_aggregate(tmp_path, monkeypatch):
    code, receipt = with_neuralsplice_egress(tmp_path, monkeypatch)
    row = receipt["components"]["neuralsplice"]
    assert (code, receipt["verdict"], receipt["outbound_cloud_calls"]) == (0, "PASS", 0)
    assert (row["verdict"], row["outbound_cloud_calls"], row["egress_receipt"]["outbound_attempts"]) == ("PASS", 0, 0)


def test_a_missing_neuralsplice_egress_receipt_fails_the_run(tmp_path, monkeypatch):
    code, receipt = run_main(tmp_path, monkeypatch, options=("--neuralsplice-receipt", str(tmp_path / "none.json")))
    row = receipt["components"]["neuralsplice"]
    assert (code, receipt["verdict"], row["verdict"]) == (2, "FAIL", "FAIL")
    assert receipt["outbound_cloud_calls"] is row["outbound_cloud_calls"] is row["egress_receipt"] is None
    assert receipt["components"]["selfforge"]["outbound_cloud_calls"] == 0
    assert receipt["error"].startswith("neuralsplice: egress receipt: no receipt at")


@pytest.mark.parametrize("changed, code, calls, reason", [
    ({"exit": 3, "outbound_attempts": 2}, 3, 2, "2 outbound call(s)"),
    ({"exit": 1}, 1, 0, "its audit did not pass"),
    ({"steps": [{"step": "native door", "verdict": "SKIP"}]}, 1, 0, "its audit step 'native door' did not pass: 'SKIP'"),
    ({"outbound_attempts": None}, 2, None, "no count"),
    ({"schema": "selfforge-airgap-receipt/1"}, 2, None, "schema is"),
    ({"commit": "e" * 40}, 2, None, "but the smoke tested"),
    ({"commit": None}, 2, None, "but the smoke tested"),
], ids=["outbound", "failed", "skipped-step", "uncounted", "other-schema", "other-commit", "no-commit"])
def test_a_bad_neuralsplice_egress_receipt_fails_the_run(tmp_path, monkeypatch, changed, code, calls, reason):
    got, receipt = with_neuralsplice_egress(tmp_path, monkeypatch, **changed)
    row = receipt["components"]["neuralsplice"]
    assert (got, receipt["verdict"], row["verdict"]) == (code, "FAIL", "FAIL")
    assert receipt["outbound_cloud_calls"] == row["outbound_cloud_calls"] == calls
    assert receipt["error"].startswith("neuralsplice: egress receipt: ") and reason in receipt["error"]


def test_the_public_smoke_requires_a_darkhorse_record(tmp_path, capsys):
    repos = [arg for name in FOUR[1:] for arg in ("--repo", f"{name}={tmp_path}")]
    with pytest.raises(SystemExit) as stopped:
        stack.main(["--receipt", str(tmp_path / "out.json"), "--without-darkhorse", *repos])
    assert stopped.value.code == 2
    assert "--without-darkhorse requires --darkhorse-receipt" in capsys.readouterr().err


@pytest.fixture
def darkhorse_record():
    commit = "d" * 40
    return {
        "repository": "joshuaswarren/darkhorse",
        "run_id": 123,
        "recorded_at": (datetime.now(timezone.utc) - timedelta(days=1)).isoformat(),
        "smoke": {"verdict": "PASS", "commit": commit},
        "receipt": {
            "schema": "darkhorse-airgap-receipt/1", "commit": commit,
            "verdict": "PASS", "outbound_cloud_calls": 0,
        },
    }


def with_darkhorse_record(tmp_path, monkeypatch, record):
    path = tmp_path / "darkhorse.json"
    if record is not None:
        path.write_text(json.dumps(record))
    return run_main(tmp_path, monkeypatch, options=("--without-darkhorse", "--darkhorse-receipt", str(path)))


def test_a_fresh_darkhorse_receipt_passes_without_claiming_a_local_darkhorse_smoke(tmp_path, monkeypatch, darkhorse_record):
    code, receipt = with_darkhorse_record(tmp_path, monkeypatch, darkhorse_record)
    row = receipt["components"]["darkhorse"]
    assert (code, receipt["verdict"], receipt["outbound_cloud_calls"]) == (0, "INCOMPLETE", 0)
    assert receipt["not_run"] == ["darkhorse"]
    assert (row["verdict"], row["outbound_cloud_calls"], row["commit"]) == ("NOT RUN", None, None)
    assert row["recorded_egress"]["verdict"] == "PASS"
    assert row["recorded_egress"]["outbound_cloud_calls"] == 0
    assert row["recorded_egress"]["source"]["run_id"] == darkhorse_record["run_id"]


@pytest.mark.parametrize("fault, code, calls, reason", [
    ("missing", 2, None, "no receipt at"),
    ("stale", 2, None, "record a newer run"),
    ("outbound", 3, 2, "2 outbound call(s)"),
    ("invalid-count", 2, None, "no count"),
    ("other-commit", 2, None, "but the smoke tested"),
])
def test_bad_darkhorse_evidence_fails_the_smoke(tmp_path, monkeypatch, darkhorse_record, fault, code, calls, reason):
    if fault == "missing":
        darkhorse_record = None
    elif fault == "stale":
        darkhorse_record["recorded_at"] = (datetime.now(timezone.utc) - timedelta(days=31)).isoformat()
    elif fault == "outbound":
        darkhorse_record["receipt"]["outbound_cloud_calls"] = 2
    elif fault == "invalid-count":
        darkhorse_record["receipt"]["outbound_cloud_calls"] = False
    elif fault == "other-commit":
        darkhorse_record["smoke"]["commit"] = "e" * 40

    got, receipt = with_darkhorse_record(tmp_path, monkeypatch, darkhorse_record)
    assert (got, receipt["verdict"], receipt["outbound_cloud_calls"]) == (code, "FAIL", calls)
    assert receipt["components"]["darkhorse"]["recorded_egress"]["verdict"] == "FAIL"
    assert receipt["error"].startswith("darkhorse: ") and reason in receipt["error"]


@pytest.fixture
def five_receipts(tmp_path, darkhorse_record):
    """A clean receipt file for each project, as the public smoke job has them."""
    directory = tmp_path / "egress-receipts"
    directory.mkdir()
    egress.write_receipt(directory / "selfforge.json", ["true"], 0, 0, [])
    for name, receipt in {
        "neuralsplice": {"exit": 0, "outbound_attempts": 0, "steps": [{"step": "init", "verdict": "PASS"}], "commit": "c" * 40},
        "remnic": {"schema": "remnic.airgap-egress-receipt", "result": "pass", "outboundCalls": 0, "commit": "c" * 40},
        "darkhorse": darkhorse_record,
        "coreglass": {"schema": "coreglass/airgap-audit-receipt/v1", "verdict": "pass", "external_calls": 0,
                      "commit": "c" * 40},
    }.items():
        (directory / f"{name}.json").write_text(json.dumps(receipt))
    return directory


def with_five_receipts(tmp_path, monkeypatch, directory):
    files = [arg for name in stack.COMPONENTS for arg in (f"--{name}-receipt", str(directory / f"{name}.json"))]
    return run_main(tmp_path, monkeypatch, options=("--without-darkhorse", *files))


def test_control_the_smoke_exits_0_with_all_five_receipts(tmp_path, monkeypatch, five_receipts):
    code, receipt = with_five_receipts(tmp_path, monkeypatch, five_receipts)
    assert (code, receipt["verdict"], receipt["outbound_cloud_calls"], receipt["error"]) == (0, "INCOMPLETE", 0, None)
    assert receipt["components"]["coreglass"]["egress_receipt"]["external_calls"] == 0


@pytest.mark.parametrize("name", stack.COMPONENTS)
def test_control_the_smoke_fails_when_any_one_receipt_is_missing(tmp_path, monkeypatch, five_receipts, name):
    missing = five_receipts / f"{name}.json"
    missing.unlink()
    code, receipt = with_five_receipts(tmp_path, monkeypatch, five_receipts)
    assert (code, receipt["verdict"], receipt["outbound_cloud_calls"]) == (2, "FAIL", None)
    kind = "" if name == "darkhorse" else "egress receipt: "
    assert receipt["error"] == f"{name}: {kind}no receipt at {missing}"  # and no other project


@pytest.mark.parametrize("changed, code, calls, reason", [
    ({"verdict": "fail", "external_calls": 2}, 3, 2, "2 outbound call(s)"),
    ({"verdict": "fail"}, 1, 0, "its audit did not pass"),
    ({"commit": "e" * 40}, 2, None, "but the smoke tested"),
], ids=["outbound", "failed", "other-commit"])
def test_a_bad_coreglass_egress_receipt_fails_the_run(tmp_path, monkeypatch, five_receipts, changed, code, calls, reason):
    path = five_receipts / "coreglass.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **changed}))
    got, receipt = with_five_receipts(tmp_path, monkeypatch, five_receipts)
    assert (got, receipt["verdict"], receipt["outbound_cloud_calls"]) == (code, "FAIL", calls)
    assert receipt["error"].startswith("coreglass: egress receipt: ") and reason in receipt["error"]


def test_the_ci_smoke_is_given_all_five_receipts_and_its_control_removes_each():
    """A flag left out of the workflow would skip that receipt without failing."""
    workflow = yaml.safe_load((stack.ROOT / ".github/workflows/airgap-stack-smoke.yml").read_text())
    steps = {step.get("name"): step.get("run", "") for step in workflow["jobs"]["five-component-smoke"]["steps"]}
    control = steps["the same run must fail when any one of the five egress receipts is missing"]
    for name in stack.COMPONENTS:
        assert f"--{name}-receipt " in steps["airgap_stack_smoke"]
        assert f"--{name}-receipt " in control
    removed = control.split("for missing in ", 1)[1].split(";", 1)[0].split()
    assert sorted(removed) == sorted(stack.COMPONENTS)


def test_a_run_that_cannot_start_still_writes_a_failing_receipt(tmp_path):
    receipt = tmp_path / "receipt.json"
    repos = [arg for name in stack.COMPONENTS[1:] for arg in ("--repo", f"{name}={tmp_path}")]
    assert stack.main(["--receipt", str(receipt), *repos]) == 2  # no NeuralSplice gate in there
    assert '"outbound_cloud_calls": null' in receipt.read_text()
