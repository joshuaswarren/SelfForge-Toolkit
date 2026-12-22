"""Tests for scripts/pre_rl_coverage_screen.py — zero-support routing before RL.

Run: python3 -m pytest tests/test_pre_rl_coverage_screen.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import pre_rl_coverage_screen as pre  # noqa: E402


def _rolls(task_id: str, passes: int, fails: int, **extra) -> list[dict]:
    return [{"task_id": task_id, "passed": p, **extra} for p in [True] * passes + [False] * fails]


def _route(passes: int, fails: int, k: int = 8) -> str:
    return pre.screen(["t"], _rolls("t", passes, fails), k)["tasks"]["t"]["route"]


@pytest.mark.parametrize("passes,fails,route", [
    (0, 8, "sft_cold_start"),
    (0, 40, "sft_cold_start"),
    (0, 7, "needs_rollouts"),
    (0, 0, "needs_rollouts"),
    (1, 7, "rl"),
    (1, 0, "rl"),     # one pass proves support, however few attempts there are
    (8, 0, "rl"),
    (1, 999, "rl"),   # rare is not zero
])
def test_routes(passes, fails, route):
    assert _route(passes, fails) == route


def test_k_sets_the_evidence_needed():
    assert _route(0, 8, k=8) == "sft_cold_start"
    assert _route(0, 8, k=9) == "needs_rollouts"


def test_ungraded_attempts_are_never_failures():
    rolls = _rolls("t", 0, 7) + [{"task_id": "t", "passed": None}] * 5
    report = pre.screen(["t"], rolls)
    assert report["tasks"]["t"]["route"] == "needs_rollouts"
    assert report["tasks"]["t"]["attempts"] == 7
    assert report["ungraded_attempts"] == 5


def test_task_without_rollouts_is_reported_not_dropped():
    report = pre.screen(["a", "never-run"], _rolls("a", 3, 5))
    assert report["tasks"]["never-run"]["route"] == "needs_rollouts"
    assert report["counts"] == {"rl": 1, "sft_cold_start": 0, "needs_rollouts": 1}


def test_upper_bound_is_the_exact_zero_pass_bound():
    for n in (1, 8, 32, 300):
        p = pre.zero_pass_upper95(n)
        assert (1 - p) ** n == pytest.approx(0.05)
    assert pre.zero_pass_upper95(8) == pytest.approx(0.3123, abs=1e-4)
    assert pre.zero_pass_upper95(0) == 1.0


def test_pass_at_k_is_withheld_below_k_attempts():
    report = pre.screen(["few", "none", "some"],
                        _rolls("few", 1, 2) + _rolls("none", 0, 8) + _rolls("some", 2, 14))
    tasks = report["tasks"]
    assert tasks["few"]["pass_at_k"] is None
    assert tasks["none"]["pass_at_k"] == 0.0
    assert tasks["some"]["pass_at_k"] == pytest.approx(1 - (8 * 7) / (16 * 15))
    assert tasks["some"]["pass_rate_upper95"] is None


@pytest.mark.parametrize("tasks,rolls,k,match", [
    (["t", "t"], [], 8, "duplicate"),
    ([], [], 8, "no tasks"),
    ([None], [], 8, "non-empty string"),
    (["t"], [{"task_id": "other", "passed": True}], 8, "unknown"),
    (["t"], [{"task_id": "t"}], 8, "true, false or null"),
    (["t"], [{"task_id": "t", "passed": 0}], 8, "true, false or null"),
    (["t"], [{"task_id": "t", "passed": "false"}], 8, "true, false or null"),
    (["t"], [], 0, "k must be"),
    (["t"], _rolls("t", 0, 4, model="base") + _rolls("t", 1, 3, model="tuned"), 8, "mix models"),
    (["t"], _rolls("t", 0, 4, model="base") + _rolls("t", 0, 4), 8, "mix models"),
])
def test_bad_input_is_refused(tasks, rolls, k, match):
    with pytest.raises(ValueError, match=match):
        pre.screen(tasks, rolls, k)


def _write(path: Path, rows: list[dict]) -> str:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def test_cli_partitions_the_task_rows_unchanged(tmp_path):
    tasks = [{"task_id": "easy", "prompt": "a", "extra": [1]}, {"task_id": "cold", "prompt": "é"},
             {"task_id": "thin", "prompt": "c"}]
    rolls = _rolls("easy", 4, 4, model="m") + _rolls("cold", 0, 8, model="m") + _rolls("thin", 0, 2, model="m")
    out = tmp_path / "out"
    rc = pre.main(["--tasks", _write(tmp_path / "t.jsonl", tasks),
                   "--rollouts", _write(tmp_path / "r.jsonl", rolls), "--out-dir", str(out)])
    assert rc == 0
    routed = {r: [json.loads(x) for x in (out / f"{r}.jsonl").read_text(encoding="utf-8").splitlines()]
              for r in pre.ROUTES}
    assert routed == {"rl": [tasks[0]], "sft_cold_start": [tasks[1]], "needs_rollouts": [tasks[2]]}
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["model"] == "m" and report["k"] == 8


def test_cli_warns_when_nothing_passes(tmp_path, capsys):
    rc = pre.main(["--tasks", _write(tmp_path / "t.jsonl", [{"task_id": "a"}, {"task_id": "b"}]),
                   "--rollouts", _write(tmp_path / "r.jsonl", _rolls("a", 0, 8) + _rolls("b", 0, 8)),
                   "--out-dir", str(tmp_path / "out")])
    assert rc == 1
    assert "check the grader" in capsys.readouterr().err


def test_cli_bad_input_exits_2_and_writes_nothing(tmp_path):
    bad = tmp_path / "r.jsonl"
    bad.write_text("{not json\n", encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        pre.main(["--tasks", _write(tmp_path / "t.jsonl", [{"task_id": "a"}]),
                  "--rollouts", str(bad), "--out-dir", str(tmp_path / "out")])
    assert e.value.code == 2
    assert not (tmp_path / "out").exists()
