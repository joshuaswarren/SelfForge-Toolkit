"""A malformed export row reaches the evaluators' task loader as a named reason.

``load_tasks_from_rows`` validates every row against the export schema and the pinned manifest
and raises ``ValueError`` naming the row. One step before that, ``_normalized_public_row``
turned an ``input_meta`` that is not an object into a TypeError (or a JSONDecodeError with no
row in the message), so a hand-edited or truncated export ended in a traceback instead of the
``row N (...)`` reason the loader is built to give.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import optbench_apple as oa  # noqa: E402
import optbench_apple_eval as apple_eval  # noqa: E402
import optbench_v5 as v5  # noqa: E402
import optbench_v5_eval as v5_eval  # noqa: E402

SUITES = [
    pytest.param(apple_eval, [t.to_public_row() for t in oa.load_tasks_apple()], id="apple"),
    pytest.param(v5_eval, [t.to_public_row() for t in v5.load_tasks_v5()], id="v5"),
]


@pytest.mark.parametrize("ev,rows", SUITES)
def test_canonical_rows_load(ev, rows):
    loaded = ev.load_tasks_from_rows(rows[:3])
    assert [t.task_id for t in loaded] == [r["task_id"] for r in rows[:3]]


@pytest.mark.parametrize("ev,rows", SUITES)
def test_parquet_style_json_string_input_meta_still_loads(ev, rows):
    # pyarrow stores input_meta as a JSON string; that path must keep working.
    row = {**rows[1], "input_meta": json.dumps(rows[1]["input_meta"])}
    loaded = ev.load_tasks_from_rows([rows[0], row])
    assert loaded[1].task_id == rows[1]["task_id"]
    assert loaded[1].input_meta == (rows[1]["input_meta"] or None)


@pytest.mark.parametrize("ev,rows", SUITES)
@pytest.mark.parametrize("meta", [[1], 5, True, "{oops", "[]", "null", "5"])
def test_input_meta_that_is_not_an_object_is_a_named_reason(ev, rows, meta):
    with pytest.raises(ValueError) as excinfo:
        ev.load_tasks_from_rows([rows[0], {**rows[1], "input_meta": meta}])
    message = str(excinfo.value)
    assert message.startswith(f"row 2 ({rows[1]['task_id']!r}): ")
    assert "input_meta must be an object" in message


@pytest.mark.parametrize("ev,rows", SUITES)
@pytest.mark.parametrize("bad", [[1, 2], 7, "text", None])
def test_a_row_that_is_not_an_object_is_a_named_reason(ev, rows, bad):
    with pytest.raises(ValueError, match="row 2: expected an object"):
        ev.load_tasks_from_rows([rows[0], bad])


@pytest.mark.parametrize("ev,rows", SUITES)
def test_loading_does_not_mutate_the_caller_row(ev, rows):
    row = dict(rows[1])
    snapshot = json.dumps(row, sort_keys=True)
    ev.load_tasks_from_rows([rows[0], row])
    assert json.dumps(row, sort_keys=True) == snapshot
