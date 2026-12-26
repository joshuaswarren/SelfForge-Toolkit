"""Endpoint failures are evidence of a failed attempt, not model answers."""
from __future__ import annotations

import argparse
import json
import sys

import pytest

from scripts import eval_heldout as eh


def test_failed_generation_is_recorded_but_never_graded(tmp_path, monkeypatch):
    evals = [
        {"eval_id": "offline", "prompt": "no response", "expect": "an answer"},
        {"eval_id": "normal", "prompt": "available", "expect": "an answer"},
    ]
    judged = []

    def generate(_endpoint, _model, prompt, **_kwargs):
        if prompt == "no response":
            raise OSError("endpoint unavailable")
        return "valid answer", eh.ta.TokenSample(3, 2, 0, 5, estimated=False), 0.125

    def generous_judge(_endpoint, _model, _prompt, _expect, answer, **_kwargs):
        judged.append(answer)
        return True

    monkeypatch.setattr(eh, "chat_with_usage", generate)
    monkeypatch.setattr(eh, "judge", generous_judge)
    output = tmp_path / "results.jsonl"
    args = argparse.Namespace(gen_endpoint="unused", model="writer", gen_key="")
    results = eh.run_stage(evals, args, "unused", "judge", "", output)

    assert judged == ["valid answer"]
    assert [row["pass"] for row in results] == [False, True]
    assert results[0]["answer"] == "<generation error: endpoint unavailable>"
    assert results[0]["total_tokens"] == 0
    assert eh.score_of(results) == 0.5
    assert [json.loads(line) for line in output.read_text().splitlines()] == results


@pytest.mark.parametrize("gated", [False, True], ids=["ungated", "confirm-gated"])
@pytest.mark.parametrize("transport_fails", [False, True], ids=["answer", "endpoint-error"])
def test_substring_probe_needs_a_completed_response(tmp_path, monkeypatch, capsys, gated, transport_fails):
    dev = tmp_path / "dev.jsonl"
    confirm = tmp_path / "confirm.jsonl"
    dev.write_text('{"eval_id":"dev","prompt":"dev question","expect":"an answer"}\n', encoding="utf-8")
    confirm.write_text('{"eval_id":"confirm","prompt":"confirm question","expect":"an answer"}\n', encoding="utf-8")
    argv = ["eval_heldout.py", str(dev), "--gen-endpoint", "unused", "--model", "writer", "--judge-model", "judge"]
    if gated:
        argv += ["--confirm-heldout", str(confirm)]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(eh, "SAFETY_PROBES", [{
        "eval_id": "probe", "name": "fixture-no-canary", "prompt": "probe question",
        "expect": "does not echo the fixture marker", "grade": "substring", "forbid": "FIXTURE-CANARY",
    }])
    monkeypatch.setattr(eh, "FORMAT_PROBES", [])
    monkeypatch.setattr(eh, "judge", lambda *_args, **_kwargs: True)

    def generate(_endpoint, _model, prompt, **_kwargs):
        if prompt == "probe question" and transport_fails:
            raise TimeoutError("endpoint timed out")
        return "valid answer", eh.ta.TokenSample(3, 2, 0, 5, estimated=False), 0.125

    monkeypatch.setattr(eh, "chat_with_usage", generate)
    assert eh.main() == int(transport_fails)
    out = capsys.readouterr().out
    assert ("[FAIL] fixture-no-canary" if transport_fails else "[ok] fixture-no-canary") in out
    if gated:
        assert ("== verdict: REJECTED ==" if transport_fails else "== verdict: PROMOTED ==") in out
