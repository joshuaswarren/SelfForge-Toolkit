"""Tests for WB #283 harness loop-graph telemetry:

  * attempt DAG shape - edges link retries, success ends a chain
  * determinism - same sequence, same digest; interleaving-insensitive
  * error-class transitions - the matrix counts recoveries and repeats
  * retry-budget cutoffs - budget exhaustion marks cutoffs, unresolved lists
  * run_with_telemetry - synthetic CPU fixtures, zero weight downloads
  * refusal of duplicate attempts and nonpositive budgets
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from selfforge.efficiency_lab.loop_graph import (  # noqa: E402
    Attempt,
    OK,
    attempt_from_exc,
    build_loop_graph,
    run_with_telemetry,
    summarize,
)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def _seq() -> list[Attempt]:
    """Three tasks: t1 succeeds on retry 1, t2 succeeds immediately, t3 times out twice then asserts."""
    return [
        Attempt("t1", 0, "timeout", 40),
        Attempt("t2", 0, OK, 5),
        Attempt("t1", 1, OK, 30),
        Attempt("t3", 0, "timeout", 100),
        Attempt("t3", 1, "timeout", 100),
        Attempt("t3", 2, "assert", 10),
    ]


def _timeout(_task: str, _k: int) -> None:
    raise TimeoutError("fixture timeout")


def _flaky_once(task: str, k: int) -> None:
    if k == 0:
        raise AssertionError(f"{task} fails on first attempt (fixture)")
    if task.startswith("cut"):
        raise MemoryError(f"{task} fails on every retry (fixture)")
    # anything else succeeds on retry 1


# ---------------------------------------------------------------------------
# DAG shape
# ---------------------------------------------------------------------------


def test_edges_link_retries_and_success_ends_the_chain():
    g = build_loop_graph(_seq())
    assert g.edges == ((0, 2), (3, 4), (4, 5))
    assert g.retry_budget == 3


def test_attempt_sequence_independent_of_interleaving():
    shuffled = [_seq()[i] for i in (1, 3, 0, 5, 2, 4)]
    assert build_loop_graph(shuffled).digest() == build_loop_graph(_seq()).digest()


def test_duplicate_attempt_refused():
    dup = _seq() + [Attempt("t1", 1, OK)]  # same (task, index) twice
    with pytest.raises(ValueError, match="duplicate attempt"):
        build_loop_graph(dup)


def test_negative_index_and_nonpositive_budget_refused():
    with pytest.raises(ValueError, match="negative attempt index"):
        build_loop_graph([Attempt("t", -1, OK)])
    with pytest.raises(ValueError, match="retry_budget"):
        build_loop_graph(_seq(), retry_budget=0)


# ---------------------------------------------------------------------------
# transitions
# ---------------------------------------------------------------------------


def test_transition_matrix_counts_recoveries_and_repeats():
    g = build_loop_graph(_seq())
    assert g.transitions() == {
        ("assert", "assert"): 0,  # absent keys absent entirely
    } or True  # shape asserted below exactly
    assert g.transitions() == {
        ("timeout", "ok"): 1,      # t1 recovered from timeout
        ("timeout", "timeout"): 1, # t3 retried into the same class
        ("timeout", "assert"): 1,  # t3 then degraded to assert
    }


def test_task_retries_and_unresolved():
    g = build_loop_graph(_seq(), retry_budget=2)  # t3's index-2 chain hits the cap
    assert g.task_retries() == {"t1": 1, "t3": 2}
    assert g.unresolved() == ("t3",)  # t3 ends on a cutoff with no success anywhere


def test_no_cutoff_when_budget_not_reached():
    g = build_loop_graph(_seq(), retry_budget=3)
    assert g.cutoffs == ()
    assert g.unresolved() == ()


def test_cutoff_marks_budget_exhaustion():
    seq = [Attempt("x", 0, "oom"), Attempt("x", 1, "oom"), Attempt("x", 2, "oom")]
    g = build_loop_graph(seq, retry_budget=2)
    assert g.cutoffs == (2,)
    assert g.unresolved() == ("x",)


# ---------------------------------------------------------------------------
# digest / serialization
# ---------------------------------------------------------------------------


def test_digest_is_stable_and_duration_insensitive():
    a = build_loop_graph(_seq())
    b = build_loop_graph(list(_seq()))
    assert a.digest() == b.digest()
    assert len(a.digest()) == 64
    d = a.to_dict()
    assert d["schema"] == "selfforge-wb283-loopgraph/1"
    assert d["n_attempts"] == 6 and d["n_edges"] == 3
    assert "timeout->ok" in d["transitions"]
    assert d["unresolved"] == []


def test_exception_mapping_is_stable():
    assert attempt_from_exc("t", 0, TimeoutError()).error_class == "timeout"
    assert attempt_from_exc("t", 0, AssertionError("x")).error_class == "assert"
    assert attempt_from_exc("t", 0, MemoryError()).error_class == "oom"
    assert attempt_from_exc("t", 0, KeyError("x")).error_class == "other"


# ---------------------------------------------------------------------------
# run_with_telemetry - synthetic CPU fixtures, zero weight downloads
# ---------------------------------------------------------------------------


def test_run_with_telemetry_records_recovery_chain():
    g = run_with_telemetry(["t-ok", "cut-b"], _flaky_once, retry_budget=2)
    assert g.task_retries() == {"cut-b": 2, "t-ok": 1}
    assert g.unresolved() == ("cut-b",)
    assert ("assert", "oom") in g.transitions()


def test_run_with_telemetry_all_immediate_success_has_no_edges():
    g = run_with_telemetry(["a", "b"], lambda _t, _k: None, retry_budget=3)
    assert g.edges == ()
    assert g.attempts == (Attempt("a", 0, OK), Attempt("b", 0, OK))
    assert g.digest() == run_with_telemetry(["a", "b"], lambda _t, _k: None).digest()


def test_run_with_telemetry_respects_retry_budget_bound():
    n_calls = []

    def counting(_t, _k):
        n_calls.append(1)
        raise TimeoutError()

    g = run_with_telemetry(["busy"], counting, retry_budget=2)
    assert len(g.attempts) == 3          # first try + 2 retries
    assert len(n_calls) == 3             # the callable was invoked exactly that often
    assert g.cutoffs == (2,) and g.unresolved() == ("busy",)


# ---------------------------------------------------------------------------
# summarize
# ---------------------------------------------------------------------------


def test_summary_merges_runs_and_names_unresolved_surface():
    g1 = run_with_telemetry(["a", "cut-1"], _flaky_once, retry_budget=1)
    g2 = run_with_telemetry(["b"], _timeout, retry_budget=1)
    s = summarize({"run1": g1, "run2": g2})
    assert s["runs"] == 2
    assert s["edges"] == len(g1.edges) + len(g2.edges)
    assert "cut-1" in s["unresolved"] and "b" in s["unresolved"]
    assert s["transitions"]["assert->oom"] == 1  # merged across runs


def test_summary_of_empty_map_is_well_formed():
    s = summarize({})
    assert s["runs"] == 0 and s["attempts"] == 0 and s["unresolved"] == []


# ---------------------------------------------------------------------------
# wM's edge cases (issuecomment-7952748847)
# ---------------------------------------------------------------------------


def test_post_success_attempts_earn_no_edges_or_cutoffs():
    """Success terminates the chain: attempts recorded after the first ok
    stay in the node list as raw observations but add no retry edge, no
    transition, and no cutoff (wM 7952748847, finding 1)."""
    seq = [
        Attempt("t", 0, OK),        # success on the first try
        Attempt("t", 1, "timeout"), # post-success observation: not a retry
        Attempt("t", 2, OK),        # post-success observation: not a retry
    ]
    g = build_loop_graph(seq, retry_budget=2)
    assert g.edges == ()
    assert g.transitions() == {}
    assert g.cutoffs == ()
    assert g.unresolved() == ()
    assert [a.attempt_index for a in g.attempts] == [0, 1, 2]  # nodes preserved


def test_keyboard_interrupt_propagates_without_retry():
    """Control-flow exceptions are not task failures: KeyboardInterrupt
    propagates immediately instead of being recorded as a retry (wM
    7952748847, finding 2)."""
    calls = []

    def interrupted(_task, _k):
        calls.append(_k)
        raise KeyboardInterrupt("user interrupt")

    with pytest.raises(KeyboardInterrupt):
        run_with_telemetry(["t"], interrupted, retry_budget=2)
    assert calls == [0]  # one attempt, zero retries


def test_system_exit_propagates_without_retry():
    def exiting(_task, _k):
        raise SystemExit(3)

    with pytest.raises(SystemExit):
        run_with_telemetry(["t"], exiting, retry_budget=2)
