"""specs/airgap_integration_receipt.schema.json accepts a real run and an honest failure, and no PASS without evidence."""

import copy
import json
import sys
from datetime import datetime
from pathlib import Path

import jsonschema
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import airgap_verdict as gate

SCHEMA = json.loads((ROOT / "specs/airgap_integration_receipt.schema.json").read_text())
RUN = json.loads((ROOT / "data/receipts/five_component_airgap.json").read_text())
NAMES = tuple(gate.RECEIPTS)


def valid(receipt):
    return jsonschema.Draft202012Validator(SCHEMA).is_valid(receipt)


def judged(receipt, tmp_path):
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(receipt))
    # Judged at the run's own date: this suite must not start failing when the run gets old.
    return gate.verdict(gate.combined_components(path, datetime.fromisoformat(RUN["recorded_at"])))["verdict"]


def at(receipt, path):
    for key in path:
        receipt = receipt[key]
    return receipt


def changed(*path, value):
    """The recorded run with one of its values replaced."""
    receipt = copy.deepcopy(RUN)
    target = at(receipt, path[:-1])
    target[path[-1]]  # a misspelt path must not pass as a fault
    target[path[-1]] = value
    return receipt


def test_the_recorded_run_is_valid_and_passes(tmp_path):
    jsonschema.Draft202012Validator.check_schema(SCHEMA)
    jsonschema.validate(RUN, SCHEMA, jsonschema.Draft202012Validator)
    assert judged(RUN, tmp_path) == "PASS"


def test_the_schema_and_the_judge_name_the_same_projects_fields_and_passing_values():
    components = SCHEMA["properties"]["components"]
    clean = SCHEMA["then"]["properties"]["components"]["properties"]
    assert SCHEMA["properties"]["schema"]["const"] == gate.COMBINED_SCHEMA
    assert set(components["required"]) == set(components["properties"]) == set(clean) == set(NAMES)
    for name, shape in gate.RECEIPTS.items():
        fields = SCHEMA["$defs"][f"{name}_receipt"]
        assert components["properties"][name]["properties"]["receipt"] == {"$ref": f"#/$defs/{name}_receipt"}
        assert fields["properties"].get("schema", {}).get("const") == shape.schema
        assert {shape.count, shape.result, "commit"} <= set(fields["required"])
        passing = clean[name]["properties"]["receipt"]["properties"]
        assert (passing[shape.count], passing[shape.result]) == ({"const": 0}, {"const": shape.passed})


@pytest.mark.parametrize("name", NAMES)
def test_a_pass_without_clean_evidence_for_every_project_is_refused(name, tmp_path):
    row, shape = ("components", name), gate.RECEIPTS[name]
    did_not_pass = {"PASS": "FAIL", "pass": "fail", 0: 1}[shape.passed]
    faults = [changed(*row, "receipt", value=None), changed(*row, "commit", value=None),
              changed(*row, "receipt", shape.result, value=did_not_pass)]
    for calls in (1, None, False, "0"):
        faults += [changed(*row, "receipt", shape.count, value=calls),
                   changed(*row, "smoke", "outbound_cloud_calls", value=calls)]
    faults += [changed(*row, "smoke", "verdict", value=verdict) for verdict in ("FAIL", "SKIP", "NOT RUN")]
    faults += [changed(*row, part, "commit", value=commit) for part in ("smoke", "receipt") for commit in (None, "abc123")]
    missing = copy.deepcopy(RUN)
    del missing["components"][name]
    for fault in [*faults, missing]:
        assert not valid(fault), fault["components"].get(name)
        assert judged(fault, tmp_path) == "FAIL", fault["components"].get(name)


@pytest.mark.parametrize("path, value", [
    (("network",), None), (("network", "interfaces"), ["lo", "eth0"]), (("network", "interfaces"), []),
    (("network", "counter_self_check"), "failed"), (("outbound_call_count",), None), (("outbound_call_count",), 1),
    (("components_passed",), 4), (("components_skipped",), 1), (("components_total",), 4), (("verdict",), "INCOMPLETE"),
    (("recorded_at",), "2026-12-31T10:22:07"), (("schema",), "other/1"),
    (("components", "neuralsplice", "receipt", "steps", 0, "verdict"), "SKIP"),
    (("components", "neuralsplice", "receipt", "steps", 0, "verdict"), "FAIL"),
    (("components", "neuralsplice", "receipt", "steps"), []),
    (("components", "neuralsplice", "receipt", "steps"), None),
    (("components", "neuralsplice", "receipt", "steps", 0), None),
    (("components", "neuralsplice", "receipt", "steps", 0, "step"), None),
])
def test_a_pass_without_a_clean_run_is_refused(path, value, tmp_path):
    receipt = changed(*path, value=value)
    assert not valid(receipt)
    assert judged(receipt, tmp_path) == "FAIL"


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("fields, skipped, total", [
    ({"smoke": {"verdict": "FAIL", "outbound_cloud_calls": 2, "commit": "a" * 40}}, 0, 2),
    ({"smoke": {"verdict": "NOT RUN", "outbound_cloud_calls": None, "commit": None}, "receipt": None}, 1, None),
], ids=["two-calls", "not-run"])
def test_an_honest_failure_is_a_valid_receipt_and_not_a_pass(name, fields, skipped, total, tmp_path):
    failure = {**copy.deepcopy(RUN), "verdict": "FAIL", "components_passed": 4,
               "components_skipped": skipped, "outbound_call_count": total}
    failure["components"][name].update(fields)
    assert valid(failure)
    assert judged(failure, tmp_path) == "FAIL"


def test_a_run_that_was_not_isolated_is_a_valid_failure():
    assert valid({**RUN, "verdict": "FAIL", "network": None})


@pytest.mark.parametrize("path", [(), ("network",), ("components",), *(
    ("components", name, *part) for name in NAMES for part in ((), ("smoke",), ("receipt",)))])
def test_a_field_the_schema_does_not_name_is_refused(path):
    receipt = copy.deepcopy(RUN)
    at(receipt, path)["detail"] = "from a private log"
    assert not valid(receipt)


def test_two_projects_cannot_swap_places():
    receipt = copy.deepcopy(RUN)
    rows = receipt["components"]
    rows["selfforge"], rows["darkhorse"] = rows["darkhorse"], rows["selfforge"]
    assert not valid(receipt)
