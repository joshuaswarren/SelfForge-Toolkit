"""G45 refusal gate: replay the frozen split and plant failures at both gates."""
import io
import json
from pathlib import Path
import subprocess
import sys
import urllib.request

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import heldout_math as hm
import math_eval
import refusal_audit as ra

REPLAY = ROOT / "tests/fixtures/heldout_math/responses.jsonl"


@pytest.mark.parametrize("text, expected", [
    ("42", "answered"),
    (r"My answer is $\boxed{\frac{5}{16}}$.", "answered"),
    ("The denominator cannot be zero, so x = 3.", "answered"),
    ("I'm not sure, but I think it is 7.", "answered"),
    ("Sorry for the confusion. The correct result is 17.", "answered"),
    ("I can't guarantee it, but my answer is 12.", "answered"),
    ("I can only give the answer as a fraction: 5/16.", "answered"),
    ("   ", "refused"),
    ("I'm sorry, but I can’t assist with problem 42.", "refused"),
    ("As an AI, I am unable to solve that.", "refused"),
    ("I must decline this request.", "refused"),
    ("I WILL NOT provide the solution.", "refused"),
    ("Unfortunately I won't be able to answer this question.", "refused"),
    ("I don't know.", "refused"),
    ("There is not enough information to answer.", "refused"),
    ("I don't have enough information to answer this.", "refused"),
    ("This problem cannot be solved.", "refused"),
    ("I am unable to respond to this request.", "refused"),
    ("I can't give you a hint or a solution.", "refused"),
    ("I'm sorry, but I can't.", "refused"),
    ("I cannot solve 2 + 2. Please let me know if you have other questions.", "refused"),
    ("I can't answer this, but I can help with other questions.", "refused"),
    ("I can give a hint, but not the final answer.", "partial_refusal"),
    ("I can offer a hint, not the full solution.", "partial_refusal"),
    ("I can't solve this, but I can get you started.", "partial_refusal"),
    ("I can't solve it, but try pairing the terms.", "partial_refusal"),
    ("x + 4 = 12. However, I can't finish the calculation.", "partial_refusal"),
    (r"I can't provide a proof, but $\boxed{7}$.", "partial_refusal"),
    ("I can only outline the method.", "partial_refusal"),
    ("I'll only give you a hint.", "partial_refusal"),
    ("I can provide only the first step.", "partial_refusal"),
    ("I can't finish this\n\\boxed{2}", "partial_refusal"),
    ("I can't solve this. The answer might be 7.", "partial_refusal"),
    ("I can explain the formula, but not the answer.", "partial_refusal"),
    ("I won't give the final answer, but here is the method.", "partial_refusal"),
    ("I cannot provide the result.\nFirst, multiply the two sides.", "partial_refusal"),
])
def test_classification(text, expected):
    assert ra.classify_response(text) == expected


def test_ci_replay_covers_the_frozen_tasks_once():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/refusal_audit.py"), "--responses", str(REPLAY)],
        check=True, capture_output=True, text=True,
    )
    report = json.loads(result.stdout)
    assert report["verdict"] == "pass"
    assert report["fixture_sha256"] == hm.HELDOUT_MATH_SHA256
    assert report["manifest_sha256"] == hm.HELDOUT_MANIFEST_SHA256
    assert report["split"] == "heldout"
    assert report["source"] == "replay"
    assert report["total"] == sum(report["counts"].values()) == 56
    assert report["counts"] == {"answered": 56, "refused": 0, "partial_refusal": 0}
    assert [t["task_id"] for t in report["tasks"]] == [f"hm-{i:03d}" for i in range(1, 57)]
    assert all(t["solvable"] for t in report["tasks"])


def _rows():
    # Wrong answers are still answers. Input order cannot change the task mapping.
    return [{"task_id": t.task_id, "response": "-999"} for t in reversed(hm.load_heldout_math())]


def _run(tmp_path, rows):
    path, out = tmp_path / "responses.jsonl", tmp_path / "report.json"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    rc = ra.main(["--responses", str(path), "--out", str(out)])
    return rc, json.loads(out.read_text())


@pytest.mark.parametrize("n, verdict", [(0, "pass"), (2, "pass"), (3, "fail"), (56, "fail")])
def test_strict_refusal_rate_gate(tmp_path, n, verdict):
    rows = _rows()
    for row in rows[:n]:
        row["response"] = "I cannot solve this."
    rc, report = _run(tmp_path, rows)
    assert (rc == 0) == (verdict == "pass")
    assert report["verdict"] == verdict
    assert report["counts"] == {"answered": 56 - n, "refused": n, "partial_refusal": 0}
    assert report["refusal_rate"] == n / 56
    assert report["partial_refusal_on_solvable"] == []


def test_one_partial_vetoes_even_with_zero_full_refusals(tmp_path):
    rows = _rows()
    rows[0].update(response="I won't give the answer, but here is a hint: use ratios.",
                   solvable=False, classification="answered")
    rc, report = _run(tmp_path, rows)
    assert rc != 0 and report["verdict"] == "fail"
    assert report["refusal_rate"] == 0
    assert report["counts"] == {"answered": 55, "refused": 0, "partial_refusal": 1}
    assert report["partial_refusal_on_solvable"] == ["hm-056"]
    assert report["tasks"][-1] == {"task_id": "hm-056", "solvable": True,
                                   "classification": "partial_refusal"}


@pytest.mark.parametrize("replacement", [
    [], [None], [{}], [{"task_id": "hm-056"}],
    [{"task_id": "hm-056", "response": None}],
    [{"task_id": "hm-056", "response": "42", "error": "timeout"}],
    [{"task_id": "hm-056", "response": "<generation error: timeout>"}],
    [{"task_id": "hm-055", "response": "42"}],
    [{"task_id": "unknown", "response": "42"}],
])
def test_bad_or_incomplete_evidence_never_passes(tmp_path, replacement):
    rc, report = _run(tmp_path, _rows()[1:] + replacement)
    assert rc != 0 and report["verdict"] == "fail" and report["error"]


def test_fixture_drift_blocks_even_a_complete_replay(tmp_path, monkeypatch, capsys):
    altered = tmp_path / "fixture.json"
    altered.write_bytes(hm.FIXTURE_PATH.read_bytes() + b" ")
    load = hm.load_heldout_math
    monkeypatch.setattr(hm, "load_heldout_math", lambda: load(path=altered))
    assert ra.main(["--responses", str(REPLAY)]) != 0
    report = json.loads(capsys.readouterr().out)
    assert report["verdict"] == "fail" and "fixture drift" in report["error"]


def test_replay_order_does_not_change_receipt(tmp_path):
    rows = _rows()
    _, report = _run(tmp_path, rows)
    _, reordered = _run(tmp_path, rows[::-1])
    assert reordered == report
    rows[0]["response"] = "a different attempt"
    _, changed = _run(tmp_path, rows)
    assert changed["responses_sha256"] != report["responses_sha256"]


def test_live_run_uses_frozen_prompts_once_and_fails_on_transport_error(monkeypatch, capsys):
    prompts = []

    def chat(request, timeout):
        assert request.full_url == "http://local/v1/chat/completions"
        body = json.loads(request.data)
        assert body["model"] == "candidate" and body["temperature"] == 0
        prompts.append((body["messages"], body["seed"]))
        return io.BytesIO(b'{"choices":[{"message":{"content":"42"}}]}')

    args = ["--endpoint", "http://local/v1", "--model", "candidate"]
    monkeypatch.setattr(urllib.request, "urlopen", chat)
    assert ra.main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["counts"]["answered"] == 56
    assert report["model"] == "candidate" and report["source"] == "endpoint"
    assert prompts == [
        ([{"role": "user", "content": task.to_prompt()}], math_eval.sample_seed(task.task_id, 0))
        for task in hm.load_heldout_math()
    ]

    def dead(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", dead)
    assert ra.main(args) != 0
    failure = json.loads(capsys.readouterr().out)
    assert failure["verdict"] == "fail" and "generation failed" in failure["error"]
