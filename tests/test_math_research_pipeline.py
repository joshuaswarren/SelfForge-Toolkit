"""G45: one command runs the whole math-research pipeline from a clean checkout.

``scripts/math_research_pipeline.py`` composes the four stages that already
exist -- frozen split, Lean 4 kernel verification, refusal audit, benchmark
report -- into a single entry point whose exit code is the worst stage's, so a
red stage cannot be averaged away by a green neighbour.

The tests that need a real kernel are marked ``needs_lean`` and skipped without
``lake``; the rest drive the stages with injected receipts so the composition
itself is pinned on every machine.
"""
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import heldout_math as hm  # noqa: E402
import math_eval  # noqa: E402
import math_research_pipeline as pipe  # noqa: E402

REPLAY = ROOT / "tests" / "fixtures" / "heldout_math" / "responses.jsonl"
needs_lean = pytest.mark.skipif(
    shutil.which("lake") is None, reason="no Lean toolchain")


def run(tmp_path, *extra: str, responses: Path | None = REPLAY) -> int:
    argv = ["--out-dir", str(tmp_path / "out"), *extra]
    if responses is not None:
        argv += ["--responses", str(responses)]
    return pipe.main(argv)


def pipeline_report(tmp_path) -> dict:
    return json.loads((tmp_path / "out" / "math_pipeline_report.json").read_text())


# ------------------------------------------------------------- the roll-up --

@pytest.mark.parametrize("codes,want", [
    ([0, 0, 0, 0], 0),
    ([0], 0),
    ([0, 3, 0, 0], math_eval.INCONCLUSIVE),
    ([0, 44, 0, 3], math_eval.REFUSE),
    ([3, 44], math_eval.REFUSE),
    ([44, 3], math_eval.REFUSE),
])
def test_roll_up_is_the_worst_stage(codes, want):
    assert pipe.roll_up(codes) == want


def test_roll_up_refuses_a_code_it_does_not_know():
    with pytest.raises(ValueError, match="unknown stage exit code"):
        pipe.roll_up([0, 1])


def test_a_run_with_no_stages_is_not_a_pass():
    """Nothing ran, so nothing was established: an empty roll-up refuses."""
    assert pipe.roll_up([]) == math_eval.REFUSE
    assert pipe._VERDICT[pipe.roll_up([])] == "refuse"


def test_an_empty_stage_set_assembles_a_refusal(tmp_path):
    """The fail-open this change closes: no stages used to read as ``pass``."""
    class Args:
        responses, endpoint, model, out = object(), None, None, None
        max_tokens, kernel_receipts = 256, None

    report = pipe.assemble(Args(), {})
    assert report["verdict"] == "refuse" and report["exit"] == math_eval.REFUSE
    assert report["order"] == []


def test_a_partial_kernel_run_reports_the_ratio_not_a_bare_count(tmp_path):
    """One accepted proof of two must not read as a clean kernel sweep."""
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    (receipts / "mixed.heldout.json").write_text(json.dumps({
        "split": "heldout",
        "tasks": [{"task_id": "lean/a", "n_verified": 1, "n_unknown": 0},
                  {"task_id": "lean/b", "n_verified": 0, "n_unknown": 0}],
    }))
    detail = pipe.kernel_checked(receipts)
    assert detail["n_kernel_checked"] == 1
    assert detail["n_formal_tasks"] == 2
    assert detail["n_refused"] == 1
    assert detail["suites"][0]["n_verified"] == 1
    assert detail["suites"][0]["n_refused"] == 1


def test_a_contradictory_receipt_row_cannot_report_a_negative_refusal(tmp_path):
    """Counted from the row, never by subtraction.

    ``math_eval`` never writes a row with both ``n_verified`` and ``n_unknown``
    set, but a hand-edited or future receipt could. Deriving ``n_refused`` as
    ``required - checked - unknown`` would then print ``-1`` -- a negative
    count that reads as a smaller problem than the one that exists.
    """
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    (receipts / "odd.heldout.json").write_text(json.dumps({
        "split": "heldout",
        "tasks": [{"task_id": "lean/a", "n_verified": 1, "n_unknown": 1}],
    }))
    assert pipe.kernel_checked(receipts)["n_refused"] == 0


def test_stage_order_is_the_documented_one():
    assert pipe.STAGES == ("frozen", "lean", "refusal", "report")


# --------------------------------------------------------------- the stages --

def test_frozen_stage_carries_both_pins():
    stage = pipe.stage_frozen()
    assert stage["exit"] == 0 and stage["verdict"] == "pass"
    assert stage["receipt"]["fixture_sha256"] == hm.HELDOUT_MATH_SHA256
    assert stage["receipt"]["manifest_sha256"] == hm.HELDOUT_MANIFEST_SHA256
    assert stage["receipt"]["manifest_file"] == hm.MANIFEST_PATH.name
    assert stage["receipt"]["manifest_file_sha256"] == hm.HELDOUT_MANIFEST_FILE_SHA256
    assert stage["receipt"]["tasks"] == 56
    assert len(stage["task_ids"]) == 56


def test_tampered_manifest_stops_pipeline_at_frozen_stage(tmp_path):
    tampered = json.loads(hm.MANIFEST_PATH.read_text(encoding="utf-8"))
    tampered["tasks"][0]["sha256"] = "0" * 64
    bad_manifest = tmp_path / "heldout_math_manifest.json"
    bad_manifest.write_text(json.dumps(tampered, indent=2) + "\n", encoding="utf-8")
    assert run(tmp_path, "--manifest", str(bad_manifest)) == math_eval.REFUSE
    report = pipeline_report(tmp_path)
    assert report["order"] == ["frozen"]
    assert report["verdict"] == "refuse"
    assert "drift" in report["stages"]["frozen"]["error"]
    assert not (tmp_path / "out" / "benchmark_report.json").exists()


def test_drifted_fixture_stops_the_run_before_any_rollout(tmp_path, monkeypatch):
    """A moved pin is not a benchmark: nothing downstream may run."""
    real = hm.load_heldout_math
    calls = []

    def drift(**kwargs):
        raise hm.FixtureDrift("HeldoutMath-1.0 fixture drift in f.json: dead != pinned")

    monkeypatch.setattr(pipe.hm, "load_heldout_math", drift)
    monkeypatch.setattr(pipe, "stage_lean", lambda *a, **k: calls.append("lean"))
    monkeypatch.setattr(pipe, "stage_refusal", lambda *a, **k: calls.append("refusal"))
    monkeypatch.setattr(pipe, "stage_report", lambda *a, **k: calls.append("report"))

    assert run(tmp_path) == math_eval.REFUSE
    assert calls == [], "a drifted split must not spend a single rollout"
    report = pipeline_report(tmp_path)
    assert report["order"] == ["frozen"]
    assert "fixture drift" in report["stages"]["frozen"]["error"]
    assert report["verdict"] == "refuse"
    # The stage that refused is still reported, never a silently missing key.
    assert set(report["stages"]) == {"frozen"}
    assert not (tmp_path / "out" / "benchmark_report.json").exists()
    monkeypatch.setattr(pipe.hm, "load_heldout_math", real)


def test_refusal_stage_measures_full_and_partial_refusals():
    stage = pipe.stage_refusal(REPLAY, None, None)
    assert stage["exit"] == 0 and stage["verdict"] == "pass"
    audit = stage["report"]
    assert audit["schema"] == "selfforge-math-refusal-audit/1"
    assert audit["total"] == 56 and audit["source"] == "replay"
    assert audit["counts"]["refused"] == 0
    assert audit["refusal_rate"] == 0.0
    assert audit["partial_refusal_on_solvable"] == []


def test_report_stage_scores_the_frozen_split_once(tmp_path):
    out = tmp_path / "out" / "benchmark_report.json"
    stage = pipe.stage_report(REPLAY, None, None, out, 256)
    assert stage["path"] == "benchmark_report.json"
    assert (stage["n_tasks"], stage["n_unknown"]) == (56, 0)
    report = json.loads(out.read_text())
    assert report["source"] == "responses" and report["split"] == "heldout"
    assert report["dataset_sha256"] == hm.HELDOUT_MATH_SHA256


# ----------------------------------------------------------- the whole run --

def test_one_command_writes_both_reports():
    """The acceptance criterion: one invocation produces the benchmark report."""
    tmp = Path(pipe.tempfile.mkdtemp(prefix="g45-e2e-"))
    try:
        code = run(tmp)
        # No `assert code in (0, 3)` here: a `lake` that exists but cannot
        # build refuses with 44, and that refusal is correct. The roll-up
        # relation below is what this test is for; predicting the code from
        # the machine would call a correct pipeline wrong.
        out = tmp / "out"
        assert (out / "benchmark_report.json").is_file()
        assert (out / "math_pipeline_report.json").is_file()
        report = pipeline_report(tmp)
        assert report["schema"] == "selfforge-math-pipeline/1"
        assert report["order"] == list(pipe.STAGES)
        assert report["split"] == "heldout" and report["source"] == "replay"
        assert report["fixture_sha256"] == hm.HELDOUT_MATH_SHA256
        assert report["manifest_sha256"] == hm.HELDOUT_MANIFEST_SHA256
        assert report["exit"] == code
        assert report["verdict"] == pipe._VERDICT[code]
        # The scored body is cited unchanged, not re-derived by the pipeline.
        assert report["benchmark_report"]["n_tasks"] == 56
        assert report["benchmark_report"]["dataset_sha256"] == hm.HELDOUT_MATH_SHA256
        assert report["refusal_audit"]["total"] == 56
        assert report["not_established"] == list(math_eval.NOT_ESTABLISHED)
        # Every stage reported, and the run's code is their worst -- not some
        # valid code picked from the set. The stage exits are read from the
        # report, not predicted from the machine: a `lake` that exists but
        # cannot build would make "lake on PATH implies green" a false claim.
        assert set(report["stages"]) == set(pipe.STAGES)
        stage_exits = [report["stages"][n]["exit"] for n in pipe.STAGES]
        assert code == pipe.roll_up(stage_exits)
        # The three non-kernel stages must be green on a replay whatever the
        # toolchain is; only the kernel stage may be inconclusive or refuse.
        assert stage_exits[0] == stage_exits[2] == stage_exits[3] == 0, stage_exits
        if code == 0:
            assert stage_exits[1] == 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_a_failing_stage_reddens_the_run_without_hiding_the_others(tmp_path, monkeypatch):
    """A refusal in one stage is the run's exit code, and the rest still report."""
    monkeypatch.setattr(pipe, "stage_lean",
                        lambda *a, **k: pipe._stage("lean", math_eval.REFUSE,
                                                    error="no proof"))
    code = run(tmp_path)
    assert code == math_eval.REFUSE
    report = pipeline_report(tmp_path)
    assert report["stages"]["lean"]["exit"] == math_eval.REFUSE
    assert report["stages"]["lean"]["error"] == "no proof"
    assert report["stages"]["report"]["exit"] == 0
    assert report["verdict"] == "refuse"


def test_unreadable_kernel_receipt_is_a_refusal_not_a_pass(tmp_path):
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    (receipts / "broken.json").write_text("{not json")
    stage = pipe.stage_lean(receipts)
    assert stage["exit"] == math_eval.REFUSE
    assert "broken.json" in stage["error"]


def test_a_stage_that_crashes_is_recorded_as_a_refusal(tmp_path, monkeypatch):
    """An unanticipated exception must not escape before the report is written.

    A traceback leaves an empty out-dir, which reads like "nothing to report"
    instead of "a stage broke".
    """

    def boom(*a, **k):
        raise RuntimeError("the kernel stage died")

    monkeypatch.setattr(pipe, "stage_lean", boom)
    assert run(tmp_path) == math_eval.REFUSE
    report = pipeline_report(tmp_path)
    assert report["stages"]["lean"]["exit"] == math_eval.REFUSE
    assert report["stages"]["lean"]["error"] == "RuntimeError: the kernel stage died"
    assert report["verdict"] == "refuse"


def test_both_reports_land_in_the_out_dir_not_the_cwd(tmp_path, monkeypatch):
    """``run_math_benchmark`` also renders markdown, defaulting it to a *relative*
    path. The pipeline must send it to ``--out-dir`` too, or a run scatters a
    third artifact into whatever directory the caller happened to be in.
    """
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    out = tmp_path / "out" / "benchmark_report.json"
    pipe.stage_report(REPLAY, None, None, out, 256)
    assert (tmp_path / "out" / "benchmark_report.json").is_file()
    assert (tmp_path / "out" / "benchmark_report.md").is_file()
    assert not (work / "benchmark_report.md").exists(), \
        "the markdown report leaked into the working directory"
    assert not (work / "benchmark_report.json").exists()


def test_missing_benchmark_report_is_a_refusal_not_a_zero(tmp_path, monkeypatch):
    monkeypatch.setattr(pipe.bench, "main", lambda argv: math_eval.REFUSE)
    out = tmp_path / "benchmark_report.json"
    stage = pipe.stage_report(REPLAY, None, None, out, 256)
    assert stage["exit"] == math_eval.REFUSE
    assert "no benchmark_report.json" in stage["error"]
    assert "report" not in stage


def test_a_runner_that_writes_nothing_cannot_pass(tmp_path, monkeypatch):
    """Even a 0 from the runner is refused if it left no evidence behind."""
    monkeypatch.setattr(pipe.bench, "main", lambda argv: 0)
    stage = pipe.stage_report(REPLAY, None, None, tmp_path / "nope.json", 256)
    assert stage["exit"] == math_eval.REFUSE


@pytest.mark.parametrize("argv", [[], ["--endpoint", "http://local/v1"],
                                  ["--responses", str(REPLAY), "--max-tokens", "0"]])
def test_requires_source_model_and_positive_budget(argv):
    with pytest.raises(SystemExit) as exc:
        pipe.main(argv)
    assert exc.value.code == 2


def test_replay_and_endpoint_are_mutually_exclusive():
    with pytest.raises(SystemExit) as exc:
        pipe.main(["--responses", str(REPLAY), "--endpoint", "http://local/v1",
                   "--model", "m"])
    assert exc.value.code == 2


# ------------------------------------------------------------ against Lean --

@needs_lean
def test_kernel_stage_proves_the_formal_fixture(tmp_path):
    """With a real toolchain every formal task is kernel-checked and passes.

    The count is exact, not a lower bound: a partial kernel run that accepted
    one proof of two must not read as a clean sweep.
    """
    stage = pipe.stage_lean(tmp_path / "receipts")
    assert stage["exit"] == 0, stage
    assert stage["n_receipts"] >= 1
    assert stage["n_formal_tasks"] == stage["n_kernel_checked"] >= 1
    assert stage["n_refused"] == 0
    assert stage["n_unknown"] == 0


@needs_lean
def test_full_pipeline_is_green_from_a_clean_checkout(tmp_path):
    """All four stages green in one command: the done-criterion, end to end."""
    assert run(tmp_path) == 0
    report = pipeline_report(tmp_path)
    assert report["verdict"] == "pass"
    assert [report["stages"][n]["exit"] for n in pipe.STAGES] == [0, 0, 0, 0]
    assert report["lean_kernel_verification"]["n_kernel_checked"] >= 1
    assert report["benchmark_report"]["n_tasks"] == 56
