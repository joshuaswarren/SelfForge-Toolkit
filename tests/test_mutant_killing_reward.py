"""T1-06 zero-FP mutant-killing unit-test reward scorer."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import mutant_killing_reward as mk  # noqa: E402

SRC = (
    "def add_mul(a, b):\n"
    "    t = a + b\n"
    "    if t >= 0:\n"
    "        return t * 2\n"
    "    return -t\n")
INPUTS = [(2, 3), (-5, 1), (0, 0)]


def _fixture():
    ref = mk.load_fn(SRC, "add_mul")
    muts = [(tag, mk.load_fn(tree, "add_mul"))
            for tag, tree in mk.make_python_mutants(SRC)]
    return ref, muts


# ------------------------------------------------------------- mutagenesis

def test_make_python_mutants_deterministic_and_distinct():
    a = mk.make_python_mutants(SRC)
    b = mk.make_python_mutants(SRC)
    assert [t for t, _ in a] == [t for t, _ in b]
    assert len(a) >= 3                      # binop + compare + constant sites
    dumps = {mk.ast.dump(t) for _, t in a}
    assert len(dumps) == len(a)             # no duplicate mutants


def test_mutants_actually_mutate():
    ref = mk.load_fn(SRC, "add_mul")
    muts = [mk.load_fn(t, "add_mul") for _, t in mk.make_python_mutants(SRC)]
    assert any(m(2, 3) != ref(2, 3) for m in muts)


def test_chained_comparison_operators_mutate_one_at_a_time():
    src = "def f(lo, x, hi):\n    return lo < x < hi\n"
    trees = [t for _, t in mk.make_python_mutants(src)]
    assert sorted(mk.ast.unparse(t).split("return ")[1] for t in trees) == [
        "lo < x <= hi", "lo <= x < hi"]
    ref = mk.load_fn(src, "f")
    muts = [(tag, mk.load_fn(t, "f")) for tag, t in mk.make_python_mutants(src)]
    assert len({tag for tag, _ in muts}) == 2
    v = mk.mutant_killing_score(ref, muts, lambda f: f(0, 0, 1) is False,
                                [(0, 0, 1), (0, 1, 1)])
    assert v["reward"] == 0.5          # a lower-bound-only test is half a test


# ----------------------------------------------------------------- scoring

def test_mutating_candidate_cannot_corrupt_the_shared_inputs():
    def sorts_in_place(xs):
        xs.sort()
        return xs
    inputs = [([2, 1],)]
    v = mk.mutant_killing_score(list, [("sort", sorts_in_place)],
                                lambda f: f([2, 1]) == [2, 1], inputs)
    assert v["equivalent"] == [] and v["reward"] == 1.0
    assert inputs == [([2, 1],)]


def test_without_inputs_nothing_is_proven_distinguishing():
    ref, muts = _fixture()
    v = mk.mutant_killing_score(ref, [("ref", ref), *muts],
                                lambda f: f(2, 3) == 10)
    assert v["verdict"] == "no_distinguishing_mutants" and v["reward"] == 0.0


def test_perfect_test_scores_one():
    ref, muts = _fixture()
    test = lambda f: all(f(*a) == ref(*a) for a in INPUTS)  # noqa: E731
    v = mk.mutant_killing_score(ref, muts, test, INPUTS)
    assert v["verdict"] == "scored" and v["reward"] == 1.0
    assert v["survived"] == []


def test_empty_test_scores_zero():
    ref, muts = _fixture()
    v = mk.mutant_killing_score(ref, muts, lambda f: True, INPUTS)
    assert v["verdict"] == "scored" and v["reward"] == 0.0
    assert v["killed"] == [] and v["survived"]


def test_false_positive_scores_zero():
    """A test that fails the reference is broken — zero-FP contract."""
    ref, muts = _fixture()
    v = mk.mutant_killing_score(ref, muts, lambda f: False, INPUTS)
    assert v["verdict"] == "false_positive" and v["reward"] == 0.0
    v2 = mk.mutant_killing_score(ref, muts,
                                 lambda f: 1 / 0, INPUTS)  # raises = failure
    assert v2["verdict"] == "false_positive"


def test_partial_kill_fraction():
    ref, muts = _fixture()
    # test only checks the (0,0) case — mutants that differ only on other
    # inputs survive, so the kill rate is a proper fraction
    test = lambda f: f(0, 0) == ref(0, 0)  # noqa: E731
    v = mk.mutant_killing_score(ref, muts, test, INPUTS)
    assert v["verdict"] == "scored" and 0.0 < v["reward"] < 1.0
    assert len(v["killed"]) + len(v["survived"]) > 0


def test_equivalent_mutants_excluded():
    ref, muts = _fixture()
    # a "mutant" that is just the reference again
    muts = muts + [("equiv0", ref)]
    test = lambda f: all(f(*a) == ref(*a) for a in INPUTS)  # noqa: E731
    v = mk.mutant_killing_score(ref, muts, test, INPUTS)
    assert "equiv0" in v["equivalent"]
    assert v["reward"] == 1.0     # equivalent mutant not in the denominator


def test_mutant_exceptions_count_as_distinguishing_and_killable():
    ref, muts = _fixture()
    boom = lambda *a: 1 / 0  # noqa: E731 — crashes on every input
    v = mk.mutant_killing_score(
        ref, [("boom", boom)],
        lambda f: f(1, 1) == ref(1, 1), INPUTS)
    assert v["verdict"] == "scored" and v["reward"] == 1.0
    assert v["killed"] == ["boom"]


def test_validation():
    ref, _ = _fixture()
    with pytest.raises(ValueError, match="mutant"):
        mk.mutant_killing_score(ref, [], lambda f: True)
    # all-equivalent mutants -> no denominator
    v = mk.mutant_killing_score(ref, [("e", ref)], lambda f: True, INPUTS)
    assert v["verdict"] == "no_distinguishing_mutants" and v["reward"] == 0.0


def test_selftest_passes():
    assert mk.main(["--selftest"]) == 0
