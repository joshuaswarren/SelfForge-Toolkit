"""T1-06 miss-only multi-teacher execution-verified distillation filter."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import miss_only_distill as md  # noqa: E402


def execute(program, inputs):
    """Tiny expression executor for tests: program is a python expr over x."""
    return eval(program, {}, dict(inputs))  # noqa: S307 — test-only executor


def _row(**kw):
    row = {"task_id": "t1", "student": "x - 1",
           "teachers": [{"teacher": "a", "program": "x * 2"},
                        {"teacher": "b", "program": "x + x"},
                        {"teacher": "c", "program": "x * 3"}],
           "inputs": {"x": 5}, "expected": 10}
    row.update(kw)
    return row


def test_student_miss_with_consensus_kept():
    v = md.distill_verdict(_row(), execute)
    assert v["keep"] is True
    assert v["reason"] == "student_miss_teacher_consensus"
    assert v["output"] == 10 and v["teacher"] in ("a", "b")
    assert v["program"] in ("x * 2", "x + x")
    assert v["receipt"]["agreeing"] == 2 and v["receipt"]["verified"] == 3


def test_student_hit_dropped():
    v = md.distill_verdict(_row(student="x * 2"), execute)
    assert v["keep"] is False and v["reason"] == "student_hit"


def test_student_wrong_answer_counts_as_miss():
    v = md.distill_verdict(_row(student="x + 1"), execute)
    assert v["keep"] is True


def test_student_crash_counts_as_miss():
    v = md.distill_verdict(_row(student="1/0"), execute)
    assert v["keep"] is True and v["receipt"]["student_executed"] is False


def test_no_consensus_dropped():
    v = md.distill_verdict(
        _row(teachers=[{"teacher": "a", "program": "x * 2"}]), execute)
    assert v["keep"] is False and v["reason"] == "no_teacher_consensus"


def test_one_teacher_duplicated_does_not_reach_quorum():
    # Regression: quorum is over DISTINCT teachers. A single wrong teacher
    # listed twice used to satisfy quorum=2 and be distilled into the student.
    row = _row(teachers=[{"teacher": "a", "program": "x * 3"},
                         {"teacher": "a", "program": "x * 3"}])
    row.pop("expected")
    v = md.distill_verdict(row, execute)
    assert v["keep"] is False and v["reason"] == "no_teacher_consensus"
    assert v["output"] is None and v["receipt"]["verified"] == 2


def test_two_distinct_teachers_still_reach_quorum():
    # The fix must not break the normal path: two different teachers agree.
    row = _row(teachers=[{"teacher": "a", "program": "x * 2"},
                         {"teacher": "b", "program": "x + x"}])
    v = md.distill_verdict(row, execute)
    assert v["keep"] is True and v["receipt"]["agreeing"] == 2


def test_duplicate_rows_do_not_inflate_agreeing():
    row = _row(teachers=[{"teacher": "a", "program": "x * 2"},
                         {"teacher": "a", "program": "x + x"},
                         {"teacher": "b", "program": "x + x"},
                         {"teacher": "b", "program": "x * 2"}])
    v = md.distill_verdict(row, execute)
    assert v["keep"] is True
    assert v["receipt"]["agreeing"] == 2, "4 rows but only 2 distinct teachers"


@pytest.mark.parametrize("flip", [False, True])
def test_shortest_trace_wins_wherever_it_is_listed(flip):
    own = [("a", "x + x + 0"), ("a", "x+x")]
    row = _unpinned(*(own[::-1] if flip else own), ("b", "x * 2"), student="x")
    v = md.distill_verdict(row, execute)
    assert v["program"] == "x+x" and v["teacher"] == "a"
    assert v["receipt"]["agreeing"] == 2


def test_quorum_of_three_needs_three_distinct_teachers():
    row = _row(teachers=[{"teacher": "a", "program": "x * 2"},
                         {"teacher": "a", "program": "x * 2"},
                         {"teacher": "b", "program": "x + x"}])
    v = md.distill_verdict(row, execute, quorum=3)
    assert v["keep"] is False and v["reason"] == "no_teacher_consensus"


def _unpinned(*teachers, **kw):
    row = _row(teachers=[{"teacher": t, "program": p} for t, p in teachers], **kw)
    row.pop("expected")
    return row


@pytest.mark.parametrize("bad_id", [None, "", "  ", 7])
def test_teachers_without_a_valid_id_have_no_vote(bad_id):
    row = _unpinned((bad_id, "x * 3"), (bad_id, "x * 3"), ("a", "x * 3"))
    v = md.distill_verdict(row, execute)
    assert v["keep"] is False and v["reason"] == "no_teacher_consensus"
    assert v["receipt"]["unidentified"] == 2


@pytest.mark.parametrize("flip", [False, True])
def test_a_teacher_that_contradicts_itself_has_no_vote(flip):
    own = [("a", "x * 2"), ("a", "x * 3")]
    row = _unpinned(*(own[::-1] if flip else own), ("b", "x * 3"))
    v = md.distill_verdict(row, execute)
    assert v["keep"] is False and v["reason"] == "no_teacher_consensus"


@pytest.mark.parametrize("student", [None, "", "  "])
def test_no_student_attempt_is_not_a_miss(student):
    v = md.distill_verdict(_row(student=student), execute)
    assert v["keep"] is False and v["reason"] == "missing_student"
    row = _row()
    row.pop("student")
    assert md.distill_verdict(row, execute)["reason"] == "missing_student"


@pytest.mark.parametrize("one,other", [
    ("[1]", "'[1]'"), ("1", "True"), ("1", "1.0"), ("[1]", "[True]"),
    ("{1: 2}", "{'1': 2}"), ("[1]", "(1,)")])
def test_outputs_of_different_types_never_agree(one, other):
    v = md.distill_verdict(_unpinned(("a", one), ("b", other)), execute)
    assert v["keep"] is False and v["reason"] == "no_teacher_consensus"
    # the same distinction holds against the pinned output and the student
    both = [{"teacher": t, "program": one} for t in "ab"]
    pinned = _row(teachers=both, expected=execute(other, {}))
    assert md.distill_verdict(pinned, execute)["reason"] == "consensus_neq_expected"
    miss = _row(teachers=both, expected=execute(one, {}), student=other)
    assert md.distill_verdict(miss, execute)["keep"] is True


@pytest.mark.parametrize("one,other", [
    ("{'a': 1, 'b': [2]}", "{'b': [2], 'a': 1}"), ("{1, 2}", "{2, 1}")])
def test_unordered_outputs_agree_in_any_order(one, other):
    v = md.distill_verdict(_unpinned(("a", one), ("b", other)), execute)
    assert v["keep"] is True


def test_each_program_gets_its_own_inputs():
    """A program that mutates its input must not change what others see."""
    def run(program, inputs):
        if program == "mutate":
            inputs["xs"].append(9)
        return list(inputs["xs"])
    row = {"student": "read", "inputs": {"xs": [1]},
           "teachers": [{"teacher": "a", "program": "mutate"},
                        {"teacher": "b", "program": "read"}]}
    assert md.distill_verdict(row, run)["reason"] == "no_teacher_consensus"
    assert row["inputs"] == {"xs": [1]}
    row["teachers"][1]["program"] = "mutate"
    v = md.distill_verdict(row, run)
    assert v["keep"] is True and v["output"] == [1, 9]


def test_split_consensus_dropped():
    row = _row(teachers=[{"teacher": "a", "program": "x * 2"},
                         {"teacher": "b", "program": "x * 3"}],
               expected=None)
    row.pop("expected")
    v = md.distill_verdict(row, execute)
    assert v["keep"] is False and v["reason"] == "no_teacher_consensus"


def test_teacher_failures_not_counted():
    row = _row(teachers=[{"teacher": "a", "program": "x * 2"},
                         {"teacher": "b", "program": "x + x"},
                         {"teacher": "c", "program": "1/0"}])  # exec fails
    v = md.distill_verdict(row, execute)
    assert v["keep"] is True
    assert v["receipt"]["verified"] == 2 and v["receipt"]["failed"] == 1


def test_consensus_must_match_expected_when_pinned():
    v = md.distill_verdict(_row(expected=99), execute)
    assert v["keep"] is False and v["reason"] == "consensus_neq_expected"


def test_quorum_three_requires_three():
    v = md.distill_verdict(_row(), execute, quorum=3)
    assert v["keep"] is False          # only 2 agree on output 10
    v2 = md.distill_verdict(
        _row(teachers=[{"teacher": t, "program": "x * 2"}
                       for t in "abc"]), execute, quorum=3)
    assert v2["keep"] is True


def test_list_outputs_compared_canonically():
    row = _row(student="[x]",
               teachers=[{"teacher": "a", "program": "[x, x]"},
                         {"teacher": "b", "program": "[x] + [x]"}],
               expected=[5, 5])
    v = md.distill_verdict(row, execute)
    assert v["keep"] is True and v["output"] == [5, 5]


def test_validation():
    with pytest.raises(ValueError, match="teachers"):
        md.distill_verdict({"task_id": "x"}, execute)
    with pytest.raises(ValueError, match="quorum"):
        md.distill_verdict(_row(), execute, quorum=0)


def test_filter_rows_report():
    rows = [_row(), _row(task_id="hit", student="x * 2"),
            _row(task_id="solo",
                 teachers=[{"teacher": "a", "program": "x * 2"}])]
    rep = md.filter_rows(rows, execute)
    assert rep["schema"] == "miss-only-distill/1"
    assert rep["rows"] == 3 and rep["kept"] == 1
    assert rep["reasons"]["student_hit"] == 1
    assert rep["reasons"]["no_teacher_consensus"] == 1
    assert rep["kept_rows"][0]["task_id"] == "t1"


def test_selftest_passes():
    assert md.main(["--selftest"]) == 0
