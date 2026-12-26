"""Tests for scripts/gen81_30b_targets.py: quant targets + the eval gate."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import gen81_30b_targets as t  # noqa: E402


def sparse(path: Path, size_gb: float) -> Path:
    """A file whose st_size reports size_gb without writing the bytes: the
    verifier stats logical sizes, and tests must not write terabytes."""
    with open(path, "wb") as fh:
        fh.truncate(int(size_gb * 1e9))
    assert path.stat().st_size == int(size_gb * 1e9)
    return path


def refusal(capsys) -> str:
    return json.loads(capsys.readouterr().out)["refused"]


# ---- targets and verify ---------------------------------------------------------------------

def test_targets_cover_the_dispatched_set():
    assert set(t.TARGETS) == {"Q8_0", "NVFP4", "Q4_K_M", "UD-Q4_K_XL",
                              "QAD-IQ3_XXS", "QAD-IQ2_XXS"}
    assert t.TARGETS["NVFP4"][0] == "mlx"
    assert {name for name in t.TARGETS if name.startswith("QAD")} \
        == {"QAD-IQ3_XXS", "QAD-IQ2_XXS"}


def test_verify_needs_every_target(tmp_path):
    sparse(tmp_path / "model-Q4_K_M.gguf", 16.9)
    assert t.cmd_verify(tmp_path, None) == t.REFUSE


def test_verify_checks_windows_and_provenance(tmp_path, capsys):
    for name, (kind, size, _low, _high, _note) in t.TARGETS.items():
        if kind == "gguf":
            sparse(tmp_path / f"SelfForge-30B-Dense-Gen81-{name}.gguf", size)
    assert t.cmd_verify(tmp_path, None) == t.REFUSE
    problems = refusal(capsys)
    assert "QAD-IQ3_XXS: missing provenance sidecar" in problems
    assert "NVFP4" in problems  # the mlx pack is missing entirely
    # name an imatrix in each QAD sidecar, and build the mlx pack of the right size
    for name in ("QAD-IQ3_XXS", "QAD-IQ2_XXS"):
        gguf = tmp_path / f"SelfForge-30B-Dense-Gen81-{name}.gguf"
        gguf.with_suffix(".quant.json").write_text(
            json.dumps({"imatrix": "calibration/imatrix-30b.gguf"}))
    nvfp4 = tmp_path / "nvfp4"
    nvfp4.mkdir()
    sparse(nvfp4 / "model.safetensors", 15.7)
    assert t.cmd_verify(tmp_path, None) == 0
    assert "verified 6 targets" in capsys.readouterr().out


def test_verify_refuses_oversized_artifact_and_provenance_without_imatrix(tmp_path, capsys):
    sparse(tmp_path / "m-Q4_K_M.gguf", 25.0)  # window is ~16.3-18.6
    sparse(tmp_path / "m-QAD-IQ2_XXS.gguf", 8.9)
    (tmp_path / "m-QAD-IQ2_XXS.quant.json").write_text(json.dumps({"note": "no imatrix"}))
    assert t.cmd_verify(tmp_path, None) == t.REFUSE
    problems = refusal(capsys)
    assert "outside" in problems and "names no imatrix" in problems


def test_verify_overrides_rescue_documented_sizes(tmp_path, capsys):
    sparse(tmp_path / "m-Q8_0.gguf", 31.9)  # above the default Q8_0 window
    overrides = tmp_path / "overrides.json"
    overrides.write_text(json.dumps({"Q8_0": 32.0}))
    assert t.cmd_verify(tmp_path, overrides) == t.REFUSE
    problems = refusal(capsys)
    assert "Q8_0: no artifact" not in problems and "outside" not in problems.split(";")[0]
    assert "Q4_K_M: no artifact" in problems  # the rest are still missing


def test_verify_needs_the_artifacts_dir(tmp_path):
    assert t.cmd_verify(tmp_path / "nope", None) == t.REFUSE


# ---- the gate -------------------------------------------------------------------------------

def row(suite, task, reward, **kw):
    return {"suite": suite, "task_id": task, "reward": reward, **kw}


def write_rows(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_gate_passes_with_clean_floor_and_no_regressions(tmp_path, capsys):
    candidate = [row("deep-swe", f"t{i}", 1) for i in range(600)] \
        + [row("ple", f"p{i}", 0.5) for i in range(700)]
    baseline = [row("deep-swe", f"t{i}", 1) for i in range(600)]
    write_rows(tmp_path / "c.jsonl", candidate)
    write_rows(tmp_path / "b.jsonl", baseline)
    assert t.cmd_gate(tmp_path / "c.jsonl", tmp_path / "b.jsonl", 1200) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["gate"] == "pass" and report["clean_rows"] == 1300
    assert report["deepswe_rows"] == 600 and report["deepswe_regressions"] == 0


def test_gate_refuses_below_clean_floor(tmp_path):
    candidate = [row("deep-swe", f"t{i}", 1) for i in range(1199)]
    write_rows(tmp_path / "c.jsonl", candidate)
    write_rows(tmp_path / "b.jsonl", [])
    assert t.cmd_gate(tmp_path / "c.jsonl", tmp_path / "b.jsonl", 1200) == t.REFUSE


def test_gate_excludes_unclean_rows_from_floor(tmp_path):
    candidate = [row("deep-swe", f"t{i}", 1) for i in range(1000)] \
        + [row("deep-swe", f"x{i}", 1, contaminated=True) for i in range(300)]
    write_rows(tmp_path / "c.jsonl", candidate)
    write_rows(tmp_path / "b.jsonl", [])
    assert t.cmd_gate(tmp_path / "c.jsonl", tmp_path / "b.jsonl", 1200) == t.REFUSE


def test_gate_refuses_any_deepswe_regression(tmp_path):
    candidate = [row("deep-swe", f"t{i}", 1) for i in range(1300)]
    candidate[42]["reward"] = 0  # one task drops below the baseline
    baseline = [row("deep-swe", "t42", 1)]
    write_rows(tmp_path / "c.jsonl", candidate)
    write_rows(tmp_path / "b.jsonl", baseline)
    assert t.cmd_gate(tmp_path / "c.jsonl", tmp_path / "b.jsonl", 1200) == t.REFUSE


def test_gate_ties_and_new_tasks_are_not_regressions(tmp_path):
    candidate = [row("deep-swe", f"t{i}", 1) for i in range(1300)] \
        + [row("deep-swe", "only-candidate", 1)]
    baseline = [row("deep-swe", "t42", 1), row("deep-swe", "only-baseline", 1)]
    write_rows(tmp_path / "c.jsonl", candidate)
    write_rows(tmp_path / "b.jsonl", baseline)
    assert t.cmd_gate(tmp_path / "c.jsonl", tmp_path / "b.jsonl", 1200) == 0


FILL = [row("ple", f"p{i}", 1) for i in range(1200)]
BASE = [row("deep-swe", f"t{i}", 1) for i in range(3)]


def run_gate(tmp_path, capsys, candidate, baseline):
    write_rows(tmp_path / "c.jsonl", candidate)
    write_rows(tmp_path / "b.jsonl", baseline)
    code = t.cmd_gate(tmp_path / "c.jsonl", tmp_path / "b.jsonl", 1200)
    return code, json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("bad", [
    row("deep-swe", "t1", 0, error="crash"), row("deep-swe", "t1", float("nan")),
    row("deep-swe", "t1", None), {"suite": "deep-swe", "task_id": "t1"},
])
def test_gate_refuses_a_deepswe_task_that_ran_without_a_score(tmp_path, capsys, bad):
    code, report = run_gate(tmp_path, capsys, FILL + [BASE[0], bad, BASE[2]], BASE)
    assert code == t.REFUSE
    assert "1 DeepSWE regression(s)" in report["refused"] and "t1: ran without a usable score" in report["refused"]


def test_gate_accepts_a_rerun_after_an_errored_attempt(tmp_path, capsys):
    code, report = run_gate(tmp_path, capsys, FILL + [row("deep-swe", "t1", 0, error="crash"), *BASE], BASE)
    assert code == 0 and report["deepswe_compared"] == 3


@pytest.mark.parametrize(("candidate", "baseline"), [
    (FILL, BASE), (FILL + BASE, []), (FILL + BASE, [row("ple", "t0", 1)]),
    (FILL + [{**r, "contaminated": True} for r in BASE], BASE),
])
def test_gate_refuses_when_no_deepswe_task_was_compared(tmp_path, capsys, candidate, baseline):
    code, report = run_gate(tmp_path, capsys, candidate, baseline)
    assert code == t.REFUSE and "no DeepSWE task" in report["refused"]


def test_gate_reports_baseline_tasks_the_candidate_never_ran(tmp_path, capsys):
    contaminated = {**BASE[1], "contaminated": True}
    code, report = run_gate(tmp_path, capsys, FILL + [BASE[0], contaminated], BASE)
    assert code == 0
    assert (report["deepswe_rows"], report["deepswe_compared"], report["deepswe_not_run"]) == (1, 1, 2)


def test_an_errored_row_in_another_suite_is_not_a_deepswe_attempt():
    assert t.deepswe_regressions([row("ple", "a", 0, error="crash")], [row("deep-swe", "a", 1)]) == []


def test_gate_reads_the_score_field_and_any_id_field():
    candidate = [{"suite": "deep-swe", "pair_id": "a", "score": 0}, {"suite": "deep-swe", "id": "b", "score": 1}]
    baseline = [row("deep-swe", "a", 1), row("deep-swe", "b", 1)]
    assert t.deepswe_regressions(candidate, baseline) == ["a: 0 < baseline 1"]


def test_the_verdict_does_not_depend_on_row_order():
    scores = [row("deep-swe", "a", 1), row("deep-swe", "a", 0)]
    for rows in (scores, scores[::-1]):
        assert t.deepswe_regressions(rows, [row("deep-swe", "a", 1)]) == ["a: 0 < baseline 1"]
        assert t.deepswe_regressions([row("deep-swe", "a", 0)], rows) == ["a: 0 < baseline 1"]


def test_clean_rows_needs_suite_task_and_numeric_reward():
    rows = [row("deep-swe", "a", 1), row("deep-swe", "b", "high"),
            row("", "c", 1), row("deep-swe", "", 1), row("deep-swe", "d", 1, error="boom")]
    assert [r["task_id"] for r in t.clean_rows(rows)] == ["a"]


def test_deepswe_regressions_pair_by_task_id():
    baseline = [row("deep-swe", "a", 0.5), row("deep-swe", "b", 1)]
    candidate = [row("deep-swe", "a", 0.5), row("deep-swe", "b", 0.9),
                 row("ple", "x", 0.0)]
    regressions = t.deepswe_regressions(candidate, baseline)
    assert len(regressions) == 1 and "b:" in regressions[0]


def test_a_bool_reward_is_not_a_clean_score():
    """isinstance(True, int) holds, so a ledger that wrote booleans would read
    every True as a clean 1.0; a bool is not a score."""
    rows = [row("deep-swe", "a", True), row("deep-swe", "b", False), row("deep-swe", "c", 1)]
    assert [r["task_id"] for r in t.clean_rows(rows)] == ["c"]


def test_read_rows_names_the_offending_line(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"suite": "deep-swe", "task_id": "a", "reward": 1}\n{not json}\n')
    try:
        t.read_rows(path)
    except ValueError as error:
        assert "line 2" in str(error) and "not JSON" in str(error)
    else:
        raise AssertionError("a malformed ledger line must refuse with the line named")


def test_overrides_refuse_non_numbers_and_the_sidecar_refuses_bad_json(tmp_path, capsys):
    bad = tmp_path / "overrides.json"
    bad.write_text(json.dumps({"Q8_0": "thirty"}))
    try:
        t._load_overrides(bad)
    except ValueError as error:
        assert "Q8_0" in str(error) and "positive GB number" in str(error)
    else:
        raise AssertionError("a string override must refuse with the target named")
    truthy = tmp_path / "truthy.json"
    truthy.write_text(json.dumps({"Q8_0": True}))
    try:
        t._load_overrides(truthy)
    except ValueError as error:
        assert "Q8_0" in str(error)
    else:
        raise AssertionError("a bool override must refuse like a non-number")

    # a corrupt provenance sidecar is a named problem, not a traceback
    artifacts = tmp_path / "artifacts"
    (artifacts / "pack").mkdir(parents=True)
    target = next(name for name, (kind, *_rest) in t.TARGETS.items() if kind == "gguf")
    (artifacts / f"m-{target}.gguf").write_bytes(b"x" * 10)
    qad = next(name for name in t.TARGETS if name.startswith("QAD-"))
    qad_path = artifacts / f"m-{qad}.gguf"
    qad_path.write_bytes(b"y" * 10)
    qad_path.with_suffix(".quant.json").write_text("{not json")
    done = t.cmd_verify(artifacts, None)
    assert done == t.REFUSE and "is not JSON" in capsys.readouterr().out
