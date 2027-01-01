"""Offline OptBench-v5h guard tests: honest passes, deliberate losses, invalid evidence.

CPU-only, no GPU, no training or evaluation — receipts are synthetic JSONL.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import optbench_v5h as v5h  # noqa: E402
import optbench_v5h_guard as guard  # noqa: E402

SCRIPT = Path(guard.__file__).resolve()
IDS = [t.task_id for t in v5h.load_tasks_v5h()]
ALL = {tid: True for tid in IDS}
WORSE = dict(ALL, **{IDS[0]: False})  # exactly one deliberate loss


def _rows(outcomes, *, style="solved", order=None, drop=()):
    rows = []
    for tid in (IDS if order is None else order):
        if tid in drop:
            continue
        row = {"task_id": tid, style: outcomes.get(tid, False)}
        if style == "passed":
            row["verdict"] = "pass" if outcomes.get(tid, False) else "fail"
        rows.append(row)
    return rows


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _main(tmp_path, capsys, base_rows, cand_rows, extra=()):
    base = _write(tmp_path / "base.jsonl", base_rows)
    cand = _write(tmp_path / "cand.jsonl", cand_rows)
    rc = guard.main(["--baseline", str(base), "--candidate", str(cand), *extra])
    return rc, json.loads(capsys.readouterr().out)


def test_pass_tie_report_contract(tmp_path, capsys):
    rc, report = _main(tmp_path, capsys, _rows(ALL), _rows(ALL))
    assert rc == 0
    assert report["schema"] == "optbench-v5h-guard/1"
    assert report["ok"] is True and report["reasons"] == []
    assert report["n_paired"] == 42
    assert report["task_ids_lost"] == [] and report["task_ids_gained"] == []
    assert report["delta_passes"] == 0
    assert report["mcnemar_p_two_sided_exact"] == 1.0
    assert report["manifest_sha256"] == v5h.HELDOUT_MANIFEST_SHA256
    assert report["min_pass"] is None


def test_regression_fails_exit_1(tmp_path, capsys):
    cand = dict(ALL, **{tid: False for tid in IDS[:3]})
    rc, report = _main(tmp_path, capsys, _rows(ALL), _rows(cand))
    assert rc == 1
    assert report["ok"] is False and report["delta_passes"] == -3
    assert any("regression" in r for r in report["reasons"])
    assert report["mcnemar_p_two_sided_exact"] == pytest.approx(0.25)
    assert report["candidate_only"] == 0 and report["baseline_only"] == 3
    assert report["task_ids_lost"] == IDS[:3]


def test_improvement_passes(tmp_path, capsys):
    rc, report = _main(tmp_path, capsys, _rows(WORSE), _rows(ALL))
    assert rc == 0 and report["delta_passes"] == 1 and report["candidate_only"] == 1
    assert report["task_ids_gained"] == [IDS[0]]


def test_reordered_tie_reports_both_changed_solves(tmp_path, capsys):
    swapped = {**ALL, IDS[1]: False}
    rc, report = _main(tmp_path, capsys, _rows(WORSE), _rows(swapped, order=reversed(IDS)))
    assert rc == 0 and report["delta_passes"] == 0
    assert report["task_ids_gained"] == [IDS[0]]
    assert report["task_ids_lost"] == [IDS[1]]
    assert report["both_passed"] == 40


def test_gen83_passed_rows_accepted(tmp_path, capsys):
    rc, report = _main(tmp_path, capsys, _rows(ALL, style="passed"), _rows(WORSE, style="passed"))
    assert rc == 1 and report["delta_passes"] == -1


def test_floor_boundary(tmp_path, capsys):
    rc, report = _main(tmp_path, capsys, _rows(WORSE), _rows(WORSE), extra=["--min-pass", "41"])
    assert rc == 0  # floor met exactly and ties are allowed
    rc, report = _main(tmp_path, capsys, _rows(WORSE), _rows(WORSE), extra=["--min-pass", "42"])
    assert rc == 1 and any("min-pass 42" in r for r in report["reasons"])
    rc, report = _main(tmp_path, capsys, _rows(WORSE), _rows(WORSE), extra=["--min-pass", "40"])
    assert rc == 0
    rc, report = _main(tmp_path, capsys, _rows(ALL), _rows(ALL), extra=["--min-pass", "0"])
    assert rc == 0
    rc, report = _main(tmp_path, capsys, _rows(ALL), _rows(WORSE), extra=["--min-pass", "41"])
    assert rc == 1 and any("regression" in r for r in report["reasons"])


BAD_LINES = [
    '{"task_id": "v5-hld-001"\n',                                            # malformed JSON
    '{"task_id": "v5-hld-001", "task_id": "v5-hld-002", "solved": true}\n',  # duplicate JSON key
    '{"task_id": "v5-hld-001", "solved": true, "gen_s": NaN}\n',             # non-finite number
    '{"task_id": "v5-hld-001", "solved": true, "gen_s": Infinity}\n',
    '["v5-hld-001", true]\n',                                                # non-object row
    '{"task_id": "v5-hld-999", "solved": true}\n',                           # unknown task ID
    '{"task_id": "opt-001", "solved": true}\n',                              # foreign split ID
    '{"task_id": "v5-hld-001", "solved": true, "verdict": "error"}\n',       # error verdict
    '{"task_id": "v5-hld-001", "solved": true, "verdict": "skip"}\n',        # skip verdict
    '{"task_id": "v5-hld-001", "solved": true, "verdict": "fail"}\n',        # contradiction
    '{"task_id": "v5-hld-001", "passed": true}\n',                           # gen83 row without verdict
    '{"task_id": "v5-hld-001", "solved": true, "passed": false}\n',          # solved/passed contradiction
    '{"task_id": "v5-hld-001", "solved": "true"}\n',                         # non-boolean outcome
    '{"task_id": "v5-hld-001", "solved": 0, "passed": true, "verdict": "pass"}\n',
    '{"task_id": "v5-hld-001", "solved": true, "passed": 1}\n',
    '{"task_id": "v5-hld-001", "solved": true, "verdict": null}\n',
    '{"task_id": "v5-hld-001", "solved": true, "error": "boom"}\n',          # error marker
    '{"task_id": "v5-hld-001", "solved": true, "skipped": true}\n',          # skip marker
    '{"task_id": "v5-hld-001", "solved": true, "family": "not_a_family"}\n',  # metadata mismatch
]


@pytest.mark.parametrize("bad", BAD_LINES)
def test_invalid_evidence_exit_2(tmp_path, capsys, bad):
    cand = tmp_path / "cand.jsonl"
    cand.write_text(bad + "".join(json.dumps(r) + "\n" for r in _rows(ALL)[1:]), encoding="utf-8")
    base = _write(tmp_path / "base.jsonl", _rows(ALL))
    rc = guard.main(["--baseline", str(base), "--candidate", str(cand)])
    report = json.loads(capsys.readouterr().out)
    assert rc == 2
    assert report["ok"] is False and report["schema"] == "optbench-v5h-guard/1"
    assert report["reasons"]


def test_duplicate_and_missing_ids_exit_2(tmp_path, capsys):
    rows = _rows(ALL)
    dup = _write(tmp_path / "dup.jsonl", rows + [dict(rows[0])])
    base = _write(tmp_path / "base.jsonl", rows)
    rc = guard.main(["--baseline", str(base), "--candidate", str(dup)])
    assert rc == 2 and any("duplicate" in r for r in json.loads(capsys.readouterr().out)["reasons"])
    short = _write(tmp_path / "short.jsonl", _rows(ALL, drop=(IDS[0],)))
    rc = guard.main(["--baseline", str(base), "--candidate", str(short)])
    report = json.loads(capsys.readouterr().out)
    assert rc == 2 and any("missing task IDs" in r for r in report["reasons"])


def test_blank_lines_tolerated(tmp_path, capsys):
    base = _write(tmp_path / "base.jsonl", _rows(ALL))
    cand = tmp_path / "cand.jsonl"
    cand.write_text("\n\n" + "".join(json.dumps(r) + "\n\n" for r in _rows(ALL)), encoding="utf-8")
    assert guard.main(["--baseline", str(base), "--candidate", str(cand)]) == 0
    capsys.readouterr()


def test_bad_arguments_exit_2(tmp_path, capsys):
    base = _write(tmp_path / "base.jsonl", _rows(ALL))
    cand = _write(tmp_path / "cand.jsonl", _rows(ALL))
    assert guard.main(["--baseline", str(base), "--candidate", str(base)]) == 2
    assert guard.main(["--baseline", str(tmp_path / "nope.jsonl"), "--candidate", str(cand)]) == 2
    assert guard.main(["--baseline", str(base), "--candidate", str(cand), "--min-pass", "-1"]) == 2
    assert guard.main(["--baseline", str(base), "--candidate", str(cand), "--min-pass", "43"]) == 2
    assert guard.main(["--baseline", str(base), "--negative-control"]) == 2
    assert guard.main(["--candidate", str(cand)]) == 2
    capsys.readouterr()


def test_out_json_atomic_never_overwrites_input(tmp_path, capsys):
    base = _write(tmp_path / "base.jsonl", _rows(ALL))
    cand = _write(tmp_path / "cand.jsonl", _rows(ALL))
    before = base.read_text(encoding="utf-8")
    out = tmp_path / "guard.json"
    rc = guard.main(["--baseline", str(base), "--candidate", str(cand), "--out-json", str(out)])
    assert rc == 0
    assert json.loads(out.read_text(encoding="utf-8")) == json.loads(capsys.readouterr().out)
    assert base.read_text(encoding="utf-8") == before
    cand.write_text("[]\n")
    assert guard.main(["--baseline", str(base), "--candidate", str(cand), "--out-json", str(out)]) == 2
    assert json.loads(out.read_text())["ok"] is False
    capsys.readouterr()
    rc = guard.main(["--baseline", str(base), "--candidate", str(cand), "--out-json", str(base)])
    assert rc == 2
    capsys.readouterr()
    assert base.read_text(encoding="utf-8") == before


def test_cli_exit_codes(tmp_path):
    base = _write(tmp_path / "base.jsonl", _rows(ALL))
    cand = _write(tmp_path / "cand.jsonl", _rows(WORSE))
    reg = subprocess.run(
        [sys.executable, str(SCRIPT), "--baseline", str(base), "--candidate", str(cand)],
        capture_output=True, text=True, check=False,
    )
    assert reg.returncode == 1 and json.loads(reg.stdout)["ok"] is False
    out = tmp_path / "cli.json"
    written = subprocess.run(
        [sys.executable, str(SCRIPT), "--baseline", str(cand), "--candidate", str(base),
         "--out-json", str(out)],
        capture_output=True, text=True, check=False,
    )
    assert written.returncode == 0
    assert json.loads(out.read_text(encoding="utf-8")) == json.loads(written.stdout)


def test_negative_control_cli(tmp_path):
    done = subprocess.run(
        [sys.executable, str(SCRIPT), "--negative-control"],
        capture_output=True, text=True, check=False,
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == {"gate_caught": True, "honest_pass": True}
