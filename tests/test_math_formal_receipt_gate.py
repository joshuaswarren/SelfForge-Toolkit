"""G45: the 56-task benchmark pipeline is red when a formal_lan task has no
passing Lean 4 kernel receipt.

The pipeline is ``scripts/run_math_benchmark.py``; the mark is
``"verification": "formal_lan"``. A marked task whose proof was graded and
did not pass must refuse the run, an ungraded one must be inconclusive, and
only a marked task with a real kernel receipt may pass. The ``needs_lean``
tests drive the real kernel and are what CI runs.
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
import math_formal_receipt_gate as control  # noqa: E402
import run_math_benchmark as bench  # noqa: E402

FORMAL = ROOT / "tests" / "fixtures" / "math_suite_formal"
needs_lean = pytest.mark.skipif(
    shutil.which("lake") is None, reason="no Lean toolchain")


def answer_key_replay(path: Path, formal: Path | None = None) -> Path:
    """A replay that answers all 56 frozen tasks correctly, plus Lean rows."""
    lines = [json.dumps({"task_id": t.task_id, "response": t.expected})
             for t in hm.load_heldout_math()]
    if formal is not None:
        lines.append(formal.read_text(encoding="utf-8").strip())
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def workspace(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "lakefile.lean").write_text(
        "import Lake\nopen Lake DSL\npackage selfforge_math_benchmark\n"
        "lean_lib Submission\n", encoding="utf-8")
    return ws


def run(monkeypatch, tmp_path, responses: Path, *extra: str) -> int:
    monkeypatch.chdir(tmp_path)
    return bench.main(["--responses", str(responses),
                       "--lean-suite", str(FORMAL / "suite.json"), *extra])


# --------------------------------------------------------- the fixture --

def test_the_missing_receipt_fixture_is_a_refused_proof():
    rows = [json.loads(line) for line in
            (FORMAL / "responses_missing_receipt.jsonl").read_text().splitlines()
            if line.strip()]
    task, = rows
    assert task["task_id"] == "lean/dummy"
    assert "sorry" in task["response"]
    # Distinct from the passing fixture, or the negative control proves nothing.
    assert task["response"] != json.loads(
        (FORMAL / "responses.jsonl").read_text())["response"]


def test_the_answer_key_alone_would_pass_the_scored_split(tmp_path):
    # The negative control only means something because every scored task is
    # correct: a pipeline that just added up scores would call this a pass.
    replay = answer_key_replay(tmp_path / "key.jsonl")
    suite = hm.load_heldout_math()
    replies = {json.loads(line)["task_id"]: json.loads(line)["response"]
               for line in replay.read_text().splitlines() if line.strip()}
    assert len(replies) == len(suite) == 56
    assert all(hm.grade_answer(t, replies[t.task_id]) for t in suite)


# --------------------------------------------------- the pipeline gate --

@needs_lean
def test_a_marked_task_with_no_passing_receipt_exits_non_zero(
        monkeypatch, tmp_path, workspace):
    replay = answer_key_replay(tmp_path / "replies.jsonl",
                              FORMAL / "responses_missing_receipt.jsonl")
    rc = run(monkeypatch, tmp_path, replay, "--workspace", str(workspace))
    assert rc == math_eval.REFUSE
    report = json.loads((tmp_path / "benchmark_report.json").read_text())
    assert report["n_verified"] == report["n_tasks"] == 56
    assert report["pass_rate"] == 1.0
    assert report["formal_receipts"]["refused"] == ["lean/dummy"]
    assert report["lean_gate"]["tasks"][0]["has_kernel_receipt"] is False


@needs_lean
def test_the_same_suite_with_the_real_proof_exits_zero(
        monkeypatch, tmp_path, workspace):
    replay = answer_key_replay(tmp_path / "replies.jsonl", FORMAL / "responses.jsonl")
    rc = run(monkeypatch, tmp_path, replay, "--workspace", str(workspace))
    assert rc == 0
    report = json.loads((tmp_path / "benchmark_report.json").read_text())
    assert report["formal_receipts"] == {"n_required": 1, "refused": [],
                                         "unresolved": []}
    assert report["lean_gate"]["tasks"][0]["has_kernel_receipt"] is True


@needs_lean
def test_the_control_script_passes_on_this_repository(capsys):
    assert control.main([]) == 0
    out = capsys.readouterr().out
    assert "negative-missing-receipt: exit 44" in out
    assert "positive-real-proof: exit 0" in out


def test_the_control_is_inconclusive_without_a_toolchain(monkeypatch, capsys):
    monkeypatch.setattr(control.shutil, "which", lambda _: None)
    assert control.main([]) == math_eval.INCONCLUSIVE
    assert "INCONCLUSIVE" in capsys.readouterr().err


def test_the_control_refuses_a_pipeline_that_never_fails(monkeypatch, tmp_path):
    # A gate that always exits 0 is not a gate: the negative control's own
    # failure is what catches a regression in the wiring.
    monkeypatch.setattr(control.shutil, "which", lambda _: "/usr/bin/lake")

    class Ok:
        returncode = 0
        stderr = ""

    monkeypatch.setattr(control, "run_once", lambda *a, **k: Ok())
    assert control.main([]) == math_eval.REFUSE
