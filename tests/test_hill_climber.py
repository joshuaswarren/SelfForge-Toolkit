"""G45 search through the real proof gate with a mock Lean kernel."""
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from scripts import lean_proof_gate
from selfforge.math_research import hill_climb

PROBLEM = "theorem two : 1 + 1 = 2 := by sorry"
PROOF = "```lean\ntheorem two : 1 + 1 = 2 := by decide\n```"
FAILED = PROOF.replace("decide", "assumption")
REJECT = {"ok": False, "verdict": "build-failed", "reasons": ["no matching assumption"]}
ACCEPT = {"ok": True, "verdict": "accepted", "reasons": []}


@pytest.fixture
def kernel(monkeypatch):
    mock = Mock()
    monkeypatch.setattr(lean_proof_gate, "kernel_check", mock)
    return mock


def test_revises_failed_proof_and_stops_on_acceptance(kernel, tmp_path):
    kernel.side_effect = [REJECT, ACCEPT]
    llm = Mock(side_effect=[FAILED, PROOF])
    check = Mock(return_value={"ok": True})

    assert hill_climb(PROBLEM, llm, max_steps=5, workspace=tmp_path,
                      statement_check=check) == (PROOF, 1.0)

    first, second = llm.call_args_list
    assert PROBLEM in first.args[0] and PROBLEM in second.args[0]
    assert FAILED in second.args[0] and "no matching assumption" in second.args[0]
    assert [call.args[:3] for call in kernel.call_args_list] == [
        (PROBLEM, lean_proof_gate.extract_submission(proof), tmp_path)
        for proof in (FAILED, PROOF)
    ]
    check.assert_called_once_with(PROBLEM, lean_proof_gate.extract_submission(PROOF), tmp_path)


def test_budget_counts_refusals_but_they_do_not_displace_a_kernel_attempt(kernel, tmp_path):
    kernel.return_value = REJECT
    other = FAILED.replace("assumption", "contradiction")
    llm = Mock(side_effect=[FAILED, other, "not a proof", f"```lean\n{PROBLEM}\n```", PROOF])

    assert hill_climb(PROBLEM, llm, max_steps=4, workspace=tmp_path,
                      statement_check=Mock()) == (other, 0.0)
    assert llm.call_count == 4 and kernel.call_count == 2
    assert other in llm.call_args.args[0] and "not a proof" not in llm.call_args.args[0]


def test_prose_only_response_is_a_failed_attempt(kernel, tmp_path):
    assert hill_climb(PROBLEM, lambda _: "no proof", max_steps=1, workspace=tmp_path,
                      statement_check=Mock()) == ("no proof", 0.0)
    kernel.assert_not_called()


def test_kernel_acceptance_cannot_override_a_statement_mismatch(kernel, tmp_path):
    kernel.return_value = ACCEPT
    check = Mock(return_value={"ok": False, "reasons": ["wrong statement"]})
    assert hill_climb(PROBLEM, lambda _: PROOF, max_steps=1, workspace=tmp_path,
                      statement_check=check) == (PROOF, 0.0)


def test_inconclusive_kernel_is_not_a_zero(kernel, tmp_path):
    kernel.return_value = {"inconclusive": True, "reasons": ["no lake"]}
    with pytest.raises(lean_proof_gate.LeanUnavailable, match="no lake"):
        hill_climb(PROBLEM, lambda _: PROOF, max_steps=2, workspace=tmp_path,
                   statement_check=Mock())


@pytest.mark.parametrize("steps", [0, -1, True, 1.5])
def test_invalid_budget_never_calls_model(steps, tmp_path):
    llm = Mock()
    with pytest.raises(ValueError, match="max_steps"):
        hill_climb(PROBLEM, llm, max_steps=steps, workspace=tmp_path, statement_check=Mock())
    llm.assert_not_called()


def test_broken_client_is_not_scored_as_a_refusal(tmp_path):
    with pytest.raises(TypeError, match="str"):
        hill_climb(PROBLEM, Mock(return_value=None), max_steps=1, workspace=tmp_path,
                   statement_check=Mock())
