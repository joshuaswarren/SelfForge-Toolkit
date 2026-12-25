"""Deterministic zero-GPU optbench train/validation slice router."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "scripts"))
from optbench_slice import serve_slice


def test_last_holdout_rows_are_validation():
    rows = list(range(10))
    assert serve_slice(rows, 3, "validation") == [7, 8, 9]
    assert serve_slice(rows, 3, "train") == list(range(7))


def test_slices_are_disjoint_and_cover():
    rows = list(range(50))
    train = serve_slice(rows, 10, "train")
    val = serve_slice(rows, 10, "validation")
    assert not set(train) & set(val)
    assert train + val == rows


def test_zero_holdout_returns_all_rows_for_either_split():
    rows = [1, 2, 3]
    assert serve_slice(rows, 0, "validation") == rows
    assert serve_slice(rows, 0, "train") == rows


def test_holdout_larger_than_rows_refused():
    with pytest.raises(ValueError):
        serve_slice([1, 2], 2, "validation")
    with pytest.raises(ValueError):
        serve_slice([1, 2], 5, "train")


def test_negative_holdout_refused():
    # rows[-holdout_n:] with a negative n labels the FIRST |n| rows as
    # validation - the boundary must be refused, not silently moved.
    with pytest.raises(ValueError):
        serve_slice(list(range(10)), -3, "validation")
    with pytest.raises(ValueError):
        serve_slice(list(range(10)), -3, "train")


def test_split_is_stable_under_late_row_drops():
    # The boundary is in file order before filtering: dropping a train row
    # later never moves a validation row into train.
    rows = list(range(20))
    val = serve_slice(rows, 5, "validation")
    train = serve_slice(rows, 5, "train")
    dropped = train[3]
    assert serve_slice([r for r in rows if r != dropped], 5, "validation") == val


def test_works_on_any_sequence_element():
    rows = [{"id": i} for i in range(6)]
    assert serve_slice(rows, 2, "validation") == [{"id": 4}, {"id": 5}]


def test_unknown_split_is_refused_not_routed_to_train():
    # A misspelled, differently-cased, or empty split must not silently fall
    # through to the training slice — that hands the caller training rows
    # dressed as held-out validation.
    for bad in ("val", "TEST", "Validation", "", "test"):
        with pytest.raises(ValueError):
            serve_slice(list(range(10)), 3, bad)
    # The refusal is unconditional: it fires even when holdout_n == 0 would
    # otherwise return early, so the split contract never depends on n.
    with pytest.raises(ValueError):
        serve_slice(list(range(10)), 0, "val")
