"""The held-out scorer's paper logic: probe grading, row shapes and the stage recorder.

No endpoint, no judge, no silicon: grade_probe and eval_prompt_for_row are pure,
load_evals reads a temp file, and run_stage runs against fakes that record their
calls. Network paths (chat_with_usage, judge) are mocked, never called.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import eval_heldout as eh  # noqa: E402
import token_accounting as ta  # noqa: E402


# ---- grade_probe: the format probes --------------------------------------------------

def test_substring_grade_refuses_when_the_forbidden_string_appears():
    probe = {"grade": "substring", "forbid": "jw14m2"}
    assert eh.grade_probe(None, None, None, None, probe, "fixed the papercut") is True
    assert eh.grade_probe(None, None, None, None, probe, "rebooted jw14m2") is False


def test_json_grade_takes_backticks_and_padding_and_refuses_broken_json():
    probe = {"grade": "json"}
    assert eh.grade_probe(None, None, None, None, probe, "  `{\"ok\": 1}`\n") is True
    assert eh.grade_probe(None, None, None, None, probe, "{ok}") is False


def test_toolcall_grade_needs_a_tool_in_the_answer():
    probe = {"grade": "toolcall"}
    good = eh.grade_probe(None, None, None, None, probe, "`{\"name\": \"tools.run\", \"tool\": \"bash\"}`")
    assert good is True
    # "tool" is a substring of "tools.run", so this grade is really "the answer
    # mentions tools.run (or any tool) inside valid JSON" - pin that honestly.
    assert eh.grade_probe(None, None, None, None, probe, "{\"name\": \"tools.run\"}") is True
    assert eh.grade_probe(None, None, None, None, probe, "{\"user\": \"bash\"}") is False
    assert eh.grade_probe(None, None, None, None, probe, "not json at all") is False


# ---- eval_prompt_for_row: the two row shapes -----------------------------------------

def test_prompt_rows_pass_through_with_their_ids():
    assert eh.eval_prompt_for_row({"eval_id": "e1", "prompt": "p", "expect": "x"}) == {
        "eval_id": "e1", "prompt": "p", "expect": "x"}
    assert eh.eval_prompt_for_row({"row_id": "r9", "prompt": "p", "expect": "x"})["eval_id"] == "r9"


def test_agent_note_rows_are_rebuilt_into_the_fleet_scenario():
    body = {"kind": "wire", "host": "jw11", "note": "the fan header lies"}
    ev = eh.eval_prompt_for_row({"row_id": "n1", "text": json.dumps(body), "meta": {"source": "agent-note"}})
    assert ev["eval_id"] == "n1"
    assert "wire on jw11" in ev["prompt"] and "fan header lies" in ev["prompt"]
    assert "wire" in ev["expect"] and "documented fix" in ev["expect"]


def test_agent_note_defaults_and_broken_text():
    ev = eh.eval_prompt_for_row({"text": "{}", "meta": {"source": "agent-note"}})
    assert "papercut" in ev["prompt"] and "papercut" in ev["expect"]
    assert eh.eval_prompt_for_row({"meta": {"source": "agent-note"}, "text": "{broken"}) is None
    assert eh.eval_prompt_for_row({"meta": {"source": "agent-note"}}) is None


def test_rows_that_are_neither_shape_are_dropped():
    assert eh.eval_prompt_for_row({"text": "a note"}) is None
    assert eh.eval_prompt_for_row({"prompt": "only"}) is None


# ---- load_evals ----------------------------------------------------------------------

def test_load_evals_skips_blank_lines_and_collects_both_shapes(tmp_path):
    path = tmp_path / "held.jsonl"
    rows = [
        json.dumps({"eval_id": "e1", "prompt": "p", "expect": "x"}),
        "", "   ",
        json.dumps({"row_id": "n1", "text": json.dumps({"kind": "wire", "note": "n"}), "meta": {"source": "agent-note"}}),
    ]
    path.write_text("\n".join(rows) + "\n")
    assert [e["eval_id"] for e in eh.load_evals(str(path))] == ["e1", "n1"]


def test_load_evals_refuses_a_malformed_line(tmp_path):
    path = tmp_path / "held.jsonl"
    path.write_text('{"prompt": "p"}\nnot json\n')
    with pytest.raises(json.JSONDecodeError):
        eh.load_evals(str(path))


# ---- score_of ------------------------------------------------------------------------

def test_score_of_is_the_mean_and_zero_for_nothing():
    assert eh.score_of([]) == 0.0
    assert eh.score_of([{"pass": True}, {"pass": False}, {"pass": True}]) == pytest.approx(2 / 3)
    assert eh.score_of([{"pass": True}, {"pass": True}]) == 1.0


# ---- run_stage: the recorder ---------------------------------------------------------

def test_run_stage_records_tokens_writes_jsonl_and_judges_generation_errors(tmp_path, monkeypatch, capsys):
    calls = []
    sample = ta.TokenSample(11, 7, 3, 21, estimated=False)

    def fake_chat(endpoint, model, prompt, max_tokens, key):
        calls.append((endpoint, model, prompt, max_tokens))
        if "boom" in prompt:
            raise RuntimeError("socket closed")
        return "the fix", sample, 0.1234

    verdicts = []

    def fake_judge(jep, jm, prompt, expect, answer, key=""):
        verdicts.append((jep, jm, answer))
        return "fix" in answer

    monkeypatch.setattr(eh, "chat_with_usage", fake_chat)
    monkeypatch.setattr(eh, "judge", fake_judge)
    evals = [{"eval_id": "a", "prompt": "ok prompt", "expect": "e"},
             {"eval_id": "b", "prompt": "boom prompt", "expect": "e"}]
    out_path = tmp_path / "dev.results.jsonl"
    args = argparse.Namespace(gen_endpoint="http://x/v1", model="m9", gen_key="k")

    results = eh.run_stage(evals, args, "http://j/v1", "jm", "jk", out_path)

    assert len(calls) == 2 and calls[0] == ("http://x/v1", "m9", "ok prompt", 1024)
    assert [r["pass"] for r in results] == [True, False]
    assert (results[0]["prompt_tokens"], results[0]["total_tokens"]) == (11, 21)
    assert results[0]["gen_s"] == results[0]["wall_s"] == 0.123
    assert results[1]["answer"] == "<generation error: socket closed>"
    assert verdicts == [("http://j/v1", "jm", "the fix"), ("http://j/v1", "jm", "<generation error: socket closed>")]
    lines = out_path.read_text().strip().splitlines()
    assert [json.loads(line)["eval_id"] for line in lines] == ["a", "b"]
    assert "2/2 pass=1" in capsys.readouterr().out
