"""A protected regression can't be green by changing its row to a canary."""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from selfforge import eval_signal

ROOT = Path(__file__).resolve().parents[1]
DAY = date(2026, 12, 25)
REGRESSION = "dropped-tool-result"


def _fixture(kind, outcomes, *, day=DAY, protected=True):
    rows = [
        ("unrelated", "case", [True]),
        ("empty-workspace", "control", [True]),
        ("deliberately-wrong", "canary", [False]),
        (REGRESSION, kind, outcomes),
    ]
    suite = [{"case_id": case_id, "kind": role} for case_id, role, _ in rows]
    results = [{"case_id": case_id, "passed": sample}
               for case_id, _, samples in rows for sample in samples]
    entry = {"case_id": REGRESSION, "caught_on": day.isoformat(),
             "reason": "the tool result was dropped", "evidence": "https://example.com/evals/42"}
    whitelist = {"schema": eval_signal.WHITELIST_SCHEMA, "entries": [entry] if protected else []}
    return suite, results, whitelist


@pytest.mark.parametrize("samples", [[False], [False, False, False]])
def test_a_relabelled_failure_is_not_trusted_even_if_all_canaries_pass_their_check(samples):
    report = eval_signal.check(*_fixture("canary", samples), DAY)
    assert report["trusted"] is False
    assert report["cases"] == {"passed": 1, "total": 1}
    assert report["problems"] == [
        f"whitelisted {REGRESSION}: is marked as a canary; protected regressions must pass"
    ]


def test_unprotected_canaries_and_passing_protected_controls_are_valid():
    canary = eval_signal.check(*_fixture("canary", [False], protected=False), DAY)
    assert canary["trusted"] and not canary["problems"]
    control = eval_signal.check(*_fixture("control", [True, True, False]), DAY)
    assert control["trusted"] and not control["problems"]


@pytest.mark.parametrize("kind", ["case", "control"])
def test_whitelist_requires_a_majority_of_all_samples_for_pass_expected_rows(kind):
    passed = eval_signal.check(*_fixture(kind, [True, True, None]), DAY)
    assert passed["trusted"]
    tied = eval_signal.check(*_fixture(kind, [True, None]), DAY)
    assert not tied["trusted"]
    assert f"whitelisted {REGRESSION}: fails: the bug it caught is back" in tied["problems"]


def test_cli_exits_refused_for_canary_relabel(tmp_path):
    suite, results, whitelist = _fixture("canary", [False], day=datetime.now(timezone.utc).date())
    command = [sys.executable, str(ROOT / "scripts" / "eval_signal_gate.py")]
    for name, value in (("suite", suite), ("results", results), ("whitelist", whitelist)):
        path = tmp_path / name
        text = "".join(f"{json.dumps(row)}\n" for row in value) if isinstance(value, list) else json.dumps(value)
        path.write_text(text, encoding="utf-8")
        command.extend((f"--{name}", str(path)))
    completed = subprocess.run(command, capture_output=True, text=True, check=False, timeout=10)
    assert completed.returncode == 1, completed.stdout
    assert json.loads(completed.stdout)["trusted"] is False
    assert f"refused: whitelisted {REGRESSION}: is marked as a canary" in completed.stderr
