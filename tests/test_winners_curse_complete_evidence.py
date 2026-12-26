"""Held-out and campaign promotion require a complete paired cohort."""
from __future__ import annotations

import json
import sys

import pytest

from scripts import campaign_state as cs
from scripts import eval_heldout as eh
from scripts import winners_curse as wc


def _wins():
    ids = [f"eval-{i}" for i in range(8)]  # eight genuine pairs would clear alpha=.05
    return ([{"eval_id": key, "pass": True} for key in ids],
            [{"eval_id": key, "pass": False} for key in ids])


@pytest.mark.parametrize("candidate,baseline,reason", [
    ([{"eval_id": "a", "pass": True}], [{"eval_id": "b", "pass": False}], "same eval IDs"),
    ([], [{"eval_id": "a", "pass": False}], "candidate has no eval results"),
    ([{"eval_id": "a", "pass": True}], [], "baseline has no eval results"),
    ([{"eval_id": "", "pass": True}], [{"eval_id": "", "pass": False}], "nonempty eval_id"),
    ([{"pass": True}], [{"pass": False}], "nonempty eval_id"),
    ([{"eval_id": True, "pass": True}], [{"eval_id": 1, "pass": False}], "nonempty eval_id"),
    ([{"eval_id": "a", "pass": True}], [None], "baseline row 1: expected an object"),
    ([{"eval_id": "a", "pass": True}], [{"eval_id": "a"}], "baseline row 1: pass must be a boolean"),
])
def test_strict_pairing_refuses_unusable_cohorts(candidate, baseline, reason):
    with pytest.raises(ValueError, match=reason):
        wc.paired_pass_fail(candidate, baseline, require_complete=True)


def test_strict_pairing_accepts_reordered_results_and_counts_both_directions():
    candidate = [{"eval_id": "a", "pass": True}, {"eval_id": 2, "pass": False},
                 {"eval_id": "c", "pass": True}]
    baseline = [{"eval_id": "c", "pass": True}, {"eval_id": 2, "pass": True},
                {"eval_id": "a", "pass": False}]
    assert wc.paired_pass_fail(candidate, baseline, require_complete=True) == (1, 1)


@pytest.mark.parametrize("problem,reason", [
    ("candidate-subset", "1 baseline-only"),
    ("baseline-subset", "1 candidate-only"),
    ("candidate-duplicate", "candidate row 2: duplicate eval_id"),
    ("baseline-duplicate", "baseline row 2: duplicate eval_id"),
    ("string-outcome", "candidate row 1: pass must be a boolean"),
])
def test_campaign_refuses_even_a_significant_intersection(problem, reason):
    candidate, baseline = _wins()
    if problem == "candidate-subset":
        baseline.append({"eval_id": "omitted", "pass": True})
    elif problem == "baseline-subset":
        candidate.append({"eval_id": "extra", "pass": False})
    elif problem == "candidate-duplicate":
        candidate.insert(0, {**candidate[0], "pass": False})
    elif problem == "baseline-duplicate":
        baseline.insert(0, {**baseline[0], "pass": True})
    else:
        candidate[0]["pass"] = "false"
    verdict = cs.gate_verdict("candidate", 0.9, 0.9, 1, candidate, baseline, [1.0, 1.0])
    assert verdict["promoted"] is False
    assert verdict["mcnemar_ok"] is False
    assert verdict["floor_ok"] is None
    assert any(reason in message for message in verdict["reasons"])
    check = next(check for check in verdict["checks"] if check["name"] == "mcnemar")
    assert "p" not in check and check["ok"] is False


@pytest.mark.parametrize("mismatched", [False, True], ids=["matched", "partial"])
@pytest.mark.parametrize("confirm", [False, True], ids=["dev", "locked-confirm"])
def test_heldout_cli_promotes_only_a_complete_cohort(tmp_path, monkeypatch, capsys, mismatched, confirm):
    candidate, baseline = _wins()
    dev = tmp_path / "dev.jsonl"
    paired = tmp_path / "locked.jsonl" if confirm else dev
    paired.write_text("\n".join(json.dumps({"eval_id": row["eval_id"], "prompt": "p", "expect": "e"})
                               for row in candidate), encoding="utf-8")
    if confirm:
        dev.write_text('{"eval_id": "dev-only", "prompt": "dev prompt", "expect": "e"}\n', encoding="utf-8")
    if mismatched:
        baseline.append({"eval_id": "omitted", "pass": True})
    frozen = tmp_path / "baseline.jsonl"
    frozen.write_text("\n".join(map(json.dumps, baseline)), encoding="utf-8")
    monkeypatch.setattr(eh, "chat_with_usage", lambda *a, **kw: (
        "answer", eh.ta.TokenSample(1, 1, 0, 2, estimated=False), 0.001,
    ))
    monkeypatch.setattr(eh, "chat", lambda *a, **kw: "answer")
    monkeypatch.setattr(eh, "judge", lambda *a, **kw: True)
    monkeypatch.setattr(eh, "grade_probe", lambda *a, **kw: True)
    argv = ["eval_heldout.py", str(dev), "--gen-endpoint", "http://unused",
            "--model", "candidate", "--judge-model", "judge",
            "--baseline-results", str(frozen)]
    if confirm:
        argv += ["--confirm-heldout", str(paired)]
    monkeypatch.setattr(sys, "argv", argv)
    assert eh.main() == int(mismatched)
    out = capsys.readouterr().out
    if mismatched:
        assert "verdict: REJECTED" in out
        assert "1 baseline-only" in out
        assert "McNemar vs baseline:" not in out
    else:
        assert "verdict: PROMOTED" in out
        assert "b=8 wins / c=0 losses" in out
