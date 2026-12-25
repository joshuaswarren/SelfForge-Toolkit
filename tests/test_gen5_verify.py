"""Tests for scripts/gen5_verify.py: the Gen-5 held-out verification harness.

The harness must (a) refuse to run when a held-out task id leaks into any
training input, (b) grade only with the task's own verifier or an explicit
grader, and (c) emit a gen5-verify/1 receipt whose verdict is honest about
errors.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import gen5_verify as gv  # noqa: E402


def _task(tid, split="heldout", answer="42", verifier_extra=None):
    v = {"kind": "harbor", "reward_mode": "exact_short", "answer": answer}
    if verifier_extra:
        v.update(verifier_extra)
    return {"schema": "gen5-task/1", "task_id": tid, "family": "f",
            "split": split,
            "prompt": [{"role": "user", "content": "q"}],
            "verifier": v, "validated": None, "difficulty": None,
            "source": {"dataset": "d", "revision": "r", "path": "p"}}


# ---------------- isolation audit ----------------

def test_audit_isolation_clean():
    held = {"h/1", "h/2"}
    v = gv.audit_isolation(["t/1"], ["t/2"], ["t/3"], held)
    assert v == []


def test_audit_isolation_flags_each_input_kind():
    held = {"h/1"}
    v = gv.audit_isolation(["h/1", "t/1"], ["t/2"], ["h/1"], held)
    assert len(v) == 2
    assert any("train_tasks" in s for s in v)
    assert any("trajectories" in s for s in v)


# ---------------- grading ----------------

def test_grade_task_exact_short():
    t = _task("h/1", answer="Paris")
    assert gv.grade_task(t, "the answer is paris.") == 1.0
    assert gv.grade_task(t, "London") == 0.0


def test_grade_task_external_verifier_needs_callable():
    t = _task("h/1", verifier_extra={"reward_kinds": ["lean-comparator"]})
    del t["verifier"]["answer"]
    with pytest.raises(ValueError, match="external grader"):
        gv.grade_task(t, "proof")
    assert gv.grade_task(t, "proof", verify=lambda task, r: 1) == 1.0


# ---------------- run_heldout ----------------

def test_run_heldout_scores_and_verdict():
    tasks = [_task("h/1", answer="yes"), _task("h/2", answer="no"),
             _task("t/1", split="train", answer="x")]
    def gen(t):
        return {"h/1": "yes!", "h/2": "maybe", "t/1": "x"}[t["task_id"]]
    rec = gv.run_heldout(tasks, gen, min_score=0.4)
    assert rec["schema"] == "gen5-verify/1"
    assert rec["n_tasks"] == 2          # held-out only
    assert rec["n_graded"] == 2
    assert rec["passed"] == 1
    assert rec["score"] == pytest.approx(0.5)
    assert rec["verdict"] == "PASS"


def test_run_heldout_fails_below_min_score():
    tasks = [_task("h/1", answer="yes")]
    rec = gv.run_heldout(tasks, lambda t: "no", min_score=0.8)
    assert rec["verdict"] == "FAIL"
    assert rec["score"] == 0.0


def test_run_heldout_errors_block_pass():
    tasks = [_task("h/1", answer="yes"),
             _task("h/2", verifier_extra={"reward_kinds": ["x"]})]
    del tasks[1]["verifier"]["answer"]
    rec = gv.run_heldout(tasks, lambda t: "yes", min_score=0.4)
    assert rec["n_errors"] == 1
    assert rec["verdict"] == "FAIL"     # score would pass; errors veto it


def test_run_heldout_generate_error_is_data_not_crash():
    tasks = [_task("h/1", answer="yes"), _task("h/2", answer="yes")]

    def gen(t):
        if t["task_id"] == "h/1":
            raise RuntimeError("endpoint down")
        return "yes"

    rec = gv.run_heldout(tasks, gen)
    assert rec["n_errors"] == 1 and rec["n_graded"] == 1
    assert rec["verdict"] == "FAIL"


def test_run_heldout_rejects_no_heldout():
    with pytest.raises(ValueError, match="heldout"):
        gv.run_heldout([_task("t/1", split="train")], lambda t: "x")


@pytest.mark.parametrize("bad", [0.0, -0.5, float("-inf"), float("nan"),
                                 float("inf"), 1.5, "0.8", None, True])
def test_run_heldout_refuses_a_vacuous_or_impossible_min_score(bad):
    # min_score <= 0 makes score >= min_score vacuous: every run passed,
    # including one that graded nothing right. nan always fails; > 1 can
    # never pass. The gate must name the bad knob, not certify or hard-fail.
    tasks = [_task("h/1", answer="yes")]
    with pytest.raises(ValueError, match="min_score"):
        gv.run_heldout(tasks, lambda t: "yes", min_score=bad)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 2.0, -0.5])
def test_out_of_range_grader_reward_is_an_error_not_a_score(bad):
    # reward >= 1.0 is the pass bar: a grader returning inf or 2.0 counted
    # as a solved task. Outside [0, 1] is a broken grader - an error row
    # blocks the verdict (n_errors must be 0), never a silent pass.
    task = _task("h/1", verifier_extra={"kind": "lean"})
    with pytest.raises(ValueError, match="reward"):
        gv.grade_task(task, "proof", verify=lambda t, r: bad)
    rec = gv.run_heldout([task], lambda t: "proof",
                         verify=lambda t, r: bad)
    assert rec["n_errors"] == 1
    assert rec["verdict"] == "FAIL"


def test_grade_task_still_accepts_valid_rewards():
    task = _task("h/1", verifier_extra={"kind": "lean"})
    for reward in (0.0, 0.5, 1.0, 1, True):
        assert gv.grade_task(task, "proof", verify=lambda t, r, v=reward: v) \
            == float(reward)


# ---------------- receipt file round-trip ----------------

def test_cli_offline_responses(tmp_path, capsys):
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text("".join(json.dumps(t) + "\n" for t in
                              [_task("h/1", answer="yes"),
                               _task("h/2", answer="no"),
                               _task("t/1", split="train")]))
    resp = tmp_path / "responses.jsonl"
    resp.write_text(json.dumps({"task_id": "h/1", "response": "yes"}) + "\n"
                    + json.dumps({"task_id": "h/2", "response": "yes"}) + "\n")
    out = tmp_path / "receipt.json"
    rc = gv.main(["--tasks", str(tasks), "--responses", str(resp),
                  "--min-score", "0.4", "--out", str(out)])
    assert rc == 0
    receipt = json.loads(out.read_text())
    assert receipt["score"] == 0.5 and receipt["verdict"] == "PASS"


def test_cli_audit_aborts_on_leak(tmp_path, capsys):
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(json.dumps(_task("h/1", answer="yes")) + "\n")
    resp = tmp_path / "responses.jsonl"
    resp.write_text(json.dumps({"task_id": "h/1", "response": "yes"}) + "\n")
    audit = tmp_path / "train.jsonl"
    audit.write_text(json.dumps({"task_id": "h/1"}) + "\n")
    rc = gv.main(["--tasks", str(tasks), "--responses", str(resp),
                  "--audit", str(audit)])
    assert rc == 44
    assert "ISOLATION VIOLATION" in capsys.readouterr().err
