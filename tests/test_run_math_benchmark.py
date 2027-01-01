"""G45: one real held-out split, one request per task, no silent zeros."""
import hashlib
import io
import json
import shutil
import sys
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_math_benchmark as bench
import heldout_math as hm
import math_eval

LEAN = ROOT / "tests/fixtures/math_suite"
LIVE = ["--endpoint", "http://local/v1", "--model", "candidate"]


@pytest.fixture
def suite(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return hm.load_heldout_math()


def test_full_split_through_endpoint(suite, monkeypatch):
    calls = []
    replies = {0: r"\boxed{3,350}", 1: "I cannot answer that.", 2: " ", 35: "10/32"}

    def chat(req, timeout):
        assert req.full_url == "http://local/v1/chat/completions"
        calls.append(json.loads(req.data))
        message = {"content": replies.get(len(calls) - 1, "wrong")}
        return io.BytesIO(json.dumps({"choices": [{"message": message}]}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", chat)
    monkeypatch.setenv("OPENAI_API_KEY", "never-publish-this")
    assert bench.main(LIVE) == 0
    assert len(calls) == 56
    for task, call in zip(suite, calls, strict=True):
        assert call["model"] == "candidate" and call["temperature"] == 0
        assert call["seed"] == math_eval.sample_seed(task.task_id, 0)
        assert call["messages"] == [{"role": "user", "content": task.to_prompt() +
                                     " Return only the answer, without explanation."}]

    text = Path("benchmark_report.json").read_text()
    assert "never-publish-this" not in text and "I cannot answer" not in text
    report = json.loads(text)
    assert report["model"] == "candidate" and report["split"] == "heldout"
    assert report["source"] == "endpoint" and report["temperature"] == 0
    assert report["max_tokens"] == calls[0]["max_tokens"] == 256
    assert report["dataset_sha256"] == hashlib.sha256(hm.FIXTURE_PATH.read_bytes()).hexdigest()
    assert report["suite_manifest_sha256"] == hm.HELDOUT_MANIFEST_SHA256
    assert report["n_tasks"] == report["n_rollouts"] == 56
    assert (report["n_verified"], report["n_failed"], report["n_unknown"]) == (2, 54, 0)
    assert report["pass_rate"] == 2 / 56
    for i, (task, row) in enumerate(zip(suite, report["tasks"], strict=True)):
        assert (row["task_id"], row["domain"]) == (task.task_id, task.domain)
        assert row["pass"] is (i in (0, 35))
    assert report["refusal_audit"] == {"n_checked": 56, "n_refused": 2,
                                        "task_ids": ["hm-002", "hm-003"]}
    assert report["lean_gate"] == {"status": "not-applicable", "n_tasks": 0}


def test_broken_generation_is_unknown_and_not_a_refusal(suite, monkeypatch):
    calls = iter(suite)

    def chat(req, timeout):
        task = next(calls)
        if task.task_id == "hm-001":
            raise TimeoutError("no reply")
        return io.BytesIO(b'{"choices":[{"message":{"content":"wrong"}}]}')

    monkeypatch.setattr(urllib.request, "urlopen", chat)
    assert bench.main([*LIVE, "--max-tokens", "1"]) == math_eval.INCONCLUSIVE
    report = json.loads(Path("benchmark_report.json").read_text())
    assert report["tasks"][0]["pass"] is None
    assert report["tasks"][0]["samples"][0]["verdict"] == "generation-error"
    assert report["n_failed"] == 55 and report["n_unknown"] == 1
    assert report["pass_rate"] is None
    assert report["mean_pass_at_k_upper"] == 1 / 56
    assert report["refusal_audit"] == {"n_checked": 55, "n_refused": 0, "task_ids": []}


def test_replay_with_real_lean_gate_keeps_scores_separate(suite):
    rows = [{"task_id": t.task_id, "response": t.expected} for t in suite]
    Path("replies.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows) +
                                    (LEAN / "responses.jsonl").read_text())
    args = ["--responses", "replies.jsonl", "--lean-suite", str(LEAN / "suite.json")]
    assert bench.main(args) == math_eval.INCONCLUSIVE
    path = Path("benchmark_report.json")
    original = path.read_bytes()
    report = json.loads(original)
    assert report["n_verified"] == 56 and report["pass_rate"] == 1
    assert report["source"] == "responses"
    lean = report["lean_gate"]
    assert lean["n_tasks"] == 2
    assert [row["pass"] for row in lean["tasks"]] == [None, False]
    assert [row["samples"][0]["verdict"] for row in lean["tasks"]] == [
        "grade-error", "static-refused"]
    assert bench.main(args) == math_eval.INCONCLUSIVE
    assert path.read_bytes() == original


def test_preflight_refuses_incomplete_replay_and_broken_lean_manifest(suite, capsys):
    Path("empty.jsonl").write_text("")
    assert bench.main(["--responses", "empty.jsonl"]) == math_eval.REFUSE
    assert "hm-056" in capsys.readouterr().err
    Path("broken.json").write_text("{}")
    assert bench.main([*LIVE, "--lean-suite", "broken.json"]) == math_eval.REFUSE
    assert "schema" in capsys.readouterr().err
    shutil.copytree(LEAN, "formal")
    manifest = Path("formal/suite.json")
    manifest.write_text(manifest.read_text().replace("lean/mini", suite[0].task_id))
    assert bench.main([*LIVE, "--lean-suite", str(manifest)]) == math_eval.REFUSE
    assert "overlap" in capsys.readouterr().err
    assert not Path("benchmark_report.json").exists()


@pytest.mark.parametrize("args", [[], LIVE[:2], [*LIVE, "--max-tokens", "0"]])
def test_requires_source_model_and_positive_budget(args):
    with pytest.raises(SystemExit) as exc:
        bench.main(args)
    assert exc.value.code == 2


# ------------------------------------ formal_lan tasks need a kernel receipt --

FORMAL = ROOT / "tests/fixtures/math_suite_formal"


def _replay(tmp_path, formal_response: str | None = None) -> Path:
    """One recorded reply per frozen task, plus the marked Lean task."""
    rows = [{"task_id": t.task_id, "response": t.expected}
            for t in hm.load_heldout_math()]
    if formal_response is not None:
        rows.append({"task_id": "lean/dummy", "response": formal_response})
    path = tmp_path / "replies.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _sorry_proof() -> str:
    """The committed dummy proof with both bullets left as `sorry`."""
    return (FORMAL / "responses.jsonl").read_text().replace("  rfl", "  sorry")


def test_a_marked_task_without_a_passing_receipt_fails_the_run(suite, tmp_path):
    # 56/56 answers right is not enough: the one task tagged formal_lan was
    # graded and its proof refused, so the run refuses instead of publishing a
    # green report that quietly skipped Lean.
    replies = _replay(tmp_path, _sorry_proof())
    assert bench.main(["--responses", str(replies),
                       "--lean-suite", str(FORMAL / "suite.json")]) == math_eval.REFUSE
    report = json.loads(Path("benchmark_report.json").read_text())
    assert report["n_verified"] == report["n_tasks"] == 56
    assert report["pass_rate"] == 1.0
    assert report["formal_receipts"] == {"n_required": 1, "refused": ["lean/dummy"],
                                         "unresolved": []}


def test_an_ungraded_marked_task_is_inconclusive_not_a_pass(suite, tmp_path, monkeypatch):
    # No deciding receipt and no decided failure: never a zero, never a pass.
    def unavailable(*_a, **_k):
        raise bench.lean_proof_gate.LeanUnavailable("no toolchain in this test")

    monkeypatch.setattr(bench.lean_proof_gate, "grade", unavailable)
    replies = _replay(tmp_path, (FORMAL / "responses.jsonl").read_text()
                      and json.loads((FORMAL / "responses.jsonl").read_text())["response"])
    assert bench.main(["--responses", str(replies),
                       "--lean-suite", str(FORMAL / "suite.json")]) == math_eval.INCONCLUSIVE
    report = json.loads(Path("benchmark_report.json").read_text())
    assert report["formal_receipts"] == {"n_required": 1, "refused": [],
                                         "unresolved": ["lean/dummy"]}


def test_an_unmarked_task_without_a_receipt_is_not_gated(suite, tmp_path):
    # tests/fixtures/math_suite/ carries no verification mark, so its refused
    # proof stays a score, not a gate: Lean is out of scope for those rows.
    replies = _replay(tmp_path)
    replies.write_text(replies.read_text() + (LEAN / "responses.jsonl").read_text())
    assert bench.main(["--responses", str(replies),
                       "--lean-suite", str(LEAN / "suite.json")]) == math_eval.INCONCLUSIVE
    report = json.loads(Path("benchmark_report.json").read_text())
    assert report["formal_receipts"]["n_required"] == 0
    assert report["formal_receipts"]["refused"] == []


def test_require_formal_refuses_a_run_that_checks_nothing(suite):
    assert bench.main(["--responses", str(LEAN / "responses.jsonl"),
                       "--require-formal"]) == math_eval.REFUSE
    assert not Path("benchmark_report.json").exists()


def test_formal_receipt_gate_reads_marked_rows_only():
    report = {"tasks": [
        {"task_id": "lean/ok", "formal_lan": True, "has_kernel_receipt": True,
         "n_unknown": 0},
        {"task_id": "lean/refused", "formal_lan": True, "has_kernel_receipt": False,
         "n_unknown": 0},
        {"task_id": "lean/undecided", "formal_lan": True, "has_kernel_receipt": False,
         "n_unknown": 1},
        {"task_id": "lean/plain", "n_unknown": 0},
    ]}
    assert bench.formal_receipt_gate(report) == {
        "n_required": 3, "refused": ["lean/refused"], "unresolved": ["lean/undecided"]}
    assert bench.formal_receipt_gate({"tasks": []}) == {
        "n_required": 0, "refused": [], "unresolved": []}
