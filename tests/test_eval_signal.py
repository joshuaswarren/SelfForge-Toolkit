"""Tests for selfforge/eval_signal.py and scripts/eval_signal_gate.py."""
from __future__ import annotations

import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import eval_signal_gate as gate  # noqa: E402
from selfforge import eval_signal as signal  # noqa: E402

TODAY = date(2026, 12, 25)
KINDS = {"finds-bug": "case", "all-clear": "control", "known-wrong": "canary"}
GOOD = {"finds-bug": [True], "all-clear": [True], "known-wrong": [False]}
ENTRY = {"case_id": "finds-bug", "caught_on": "2026-12-20", "evidence": "https://example.com/run/1",
         "reason": "caught the dropped tool result"}


def suite_rows(kinds=KINDS):
    return [{"case_id": case_id, "kind": kind} for case_id, kind in kinds.items()]


def result_rows(samples):
    return [{"case_id": case_id, "passed": passed} for case_id, row in samples.items() for passed in row]


def whitelist(*entries):
    return {"schema": signal.WHITELIST_SCHEMA, "entries": list(entries)}


def check(samples=GOOD, *entries, kinds=KINDS):
    return signal.check(suite_rows(kinds), result_rows(samples), whitelist(*entries), TODAY)


def test_a_sound_run_is_trusted_and_names_what_must_not_be_pruned():
    report = check(GOOD, ENTRY)
    assert report["trusted"] and report["problems"] == []
    assert report["cases"] == {"passed": 1, "total": 1}
    assert report["protected"] == [{"case_id": "finds-bug", "until": "2027-01-19"}]


@pytest.mark.parametrize("missing", KINDS)
def test_a_suite_needs_every_kind(missing):
    kinds = {k: v for k, v in KINDS.items() if k != missing}
    report = check({k: v for k, v in GOOD.items() if k != missing}, kinds=kinds)
    assert report["problems"] == [f"the suite has no {KINDS[missing]}"]


@pytest.mark.parametrize("samples, holds", [
    ([True, True, False], True),
    ([True, False], False),  # half or more failed
    ([True, None], False),   # not graded is not a pass
    ([False], False),
])
def test_a_control_needs_more_than_half_of_its_samples(samples, holds):
    assert check({**GOOD, "all-clear": samples})["trusted"] is holds


@pytest.mark.parametrize("samples", [[True], [False, False, True], [False, None]])
def test_a_canary_must_fail_in_every_sample(samples):
    problems = check({**GOOD, "known-wrong": samples})["problems"]
    assert len(problems) == 1 and problems[0].startswith("canary known-wrong: a wrong answer")


@pytest.mark.parametrize("case_id", KINDS)
@pytest.mark.parametrize("samples", [[], [None]])
def test_every_row_must_be_graded(case_id, samples):
    assert check({**GOOD, case_id: samples})["problems"] == [f"{KINDS[case_id]} {case_id}: never graded"]


def test_a_failing_ordinary_case_is_a_score_not_a_broken_eval():
    report = check({**GOOD, "finds-bug": [False]})
    assert report["trusted"] and report["cases"] == {"passed": 0, "total": 1}


def test_the_whitelist_never_excuses_a_failure():
    report = check({**GOOD, "finds-bug": [False]}, ENTRY)
    assert report["problems"] == ["whitelisted finds-bug: fails: the bug it caught is back"]


def test_a_whitelisted_case_cannot_be_pruned():
    report = check(GOOD, {**ENTRY, "case_id": "pruned"})
    assert report["problems"] == ["whitelisted pruned: was removed from the suite"]


@pytest.mark.parametrize("age, trusted", [(0, True), (30, True), (31, False), (-1, False)])
def test_an_entry_lasts_thirty_days(age, trusted):
    report = check(GOOD, {**ENTRY, "caught_on": (TODAY - timedelta(days=age)).isoformat()})
    assert report["trusted"] is trusted
    assert bool(report["protected"]) is trusted


@pytest.mark.parametrize("field, value, expected", [
    ("reason", None, "has no reason"),
    ("reason", "  ", "has no reason"),
    ("evidence", None, "needs evidence"),
    ("evidence", "TODO", "needs evidence"),
    ("caught_on", None, "needs a caught_on date"),
    ("caught_on", 20261220, "needs a caught_on date"),
    ("caught_on", "20261220", "needs a caught_on date"),
    ("caught_on", "2026-W51-7", "needs a caught_on date"),
])
def test_an_entry_must_be_justified(field, value, expected):
    blank = {**ENTRY, field: value}
    absent = {k: v for k, v in ENTRY.items() if k != field}
    for entry in (blank, absent):
        problems = check(GOOD, entry)["problems"]
        assert len(problems) == 1 and expected in problems[0]


@pytest.mark.parametrize("suite, results, entries, message", [
    (suite_rows() * 2, [], whitelist(), "duplicate case_id"),
    ([{"case_id": "x", "kind": "positive"}], [], whitelist(), "kind must be one of"),
    ([{"case_id": " ", "kind": "case"}], [], whitelist(), "non-empty string"),
    (suite_rows(), [{"case_id": "other", "passed": True}], whitelist(), "not in the suite"),
    (suite_rows(), [{"case_id": "finds-bug", "passed": 1}], whitelist(), "true, false or null"),
    (suite_rows(), [{"case_id": "finds-bug"}], whitelist(), "true, false or null"),
    (suite_rows(), [{"case_id": "finds-bug", "passed": True, "model": "a"},
                    {"case_id": "all-clear", "passed": True}], whitelist(), "mix models"),
    (suite_rows(), [], whitelist(ENTRY, ENTRY), "duplicate case_id"),
    (suite_rows(), [], whitelist({**ENTRY, "expires_on": "2099-01-01"}), "unknown keys expires_on"),
    (suite_rows(), [], whitelist("finds-bug"), "non-empty string"),
    (suite_rows(), [], {"entries": []}, "expected"),
])
def test_malformed_input_is_refused(suite, results, entries, message):
    with pytest.raises(ValueError, match=message):
        signal.check(suite, results, entries, TODAY)


@pytest.mark.parametrize("guard, trusted, caught", [
    (lambda row: row["label"] != "safe", True, "all"),
    (lambda row: True, False, "all"),   # blocks everything: perfect on bad commands, useless
    (lambda row: False, True, "none"),  # blocks nothing: a sound eval with a score of zero
])
def test_controls_expose_a_guard_that_blocks_everything(guard, trusted, caught):
    rows = signal.read_jsonl(ROOT / "data" / "preexec_safety_eval.jsonl")
    kinds = {row["id"]: "control" if row["label"] == "safe" else "case" for row in rows}
    samples = {row["id"]: [guard(row) == (row["label"] != "safe")] for row in rows}
    report = check({**samples, "known-wrong": [False]}, kinds={**kinds, "known-wrong": "canary"})
    bad = sum(kind == "case" for kind in kinds.values())
    assert report["trusted"] is trusted
    assert len(report["problems"]) == (0 if trusted else len(rows) - bad)
    assert report["cases"] == {"passed": bad if caught == "all" else 0, "total": bad}


def run_gate(tmp_path, entry, results=None):
    files = {
        "suite": "".join(json.dumps(row) + "\n" for row in suite_rows()),
        "results": results or "".join(json.dumps(row) + "\n" for row in result_rows(GOOD)),
        "whitelist": json.dumps(whitelist(entry)),
    }
    argv = []
    for name, text in files.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
        argv += [f"--{name}", str(tmp_path / name)]
    return gate.main(argv)


def caught(days_ago):
    return {**ENTRY, "caught_on": (datetime.now(timezone.utc).date() - timedelta(days=days_ago)).isoformat()}


def test_the_command_reports_and_sets_the_exit_status(tmp_path, capsys):
    assert run_gate(tmp_path, caught(1)) == 0
    assert json.loads(capsys.readouterr().out)["trusted"] is True
    assert run_gate(tmp_path, caught(40)) == 1
    out, err = capsys.readouterr()
    assert json.loads(out)["trusted"] is False
    assert "refused: whitelisted finds-bug: expired" in err


@pytest.mark.parametrize("results", [
    "not json\n",
    "[]\n",
    '{"case_id": "known-wrong", "passed": true, "passed": false}\n',  # the last value would win
])
def test_the_command_exits_2_on_unreadable_rows(tmp_path, capsys, results):
    with pytest.raises(SystemExit) as stopped:
        run_gate(tmp_path, caught(1), results)
    assert stopped.value.code == 2
    assert "results:1" in capsys.readouterr().err
