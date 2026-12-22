"""Unit tests for scripts/tool_call_stall_probe.py (Workbook #261).

No endpoint needed: every test drives the pure builders, the request
shape, and the stall classifier. The HTTP seam (``chat``) is exercised
only through ``probe_row``'s error path with an unreachable URL skipped —
classify/probe_row logic is covered on synthetic rows instead.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import tool_call_stall_probe as probe  # noqa: E402


# ---------------------------------------------------------------------------
# context + messages
# ---------------------------------------------------------------------------

def test_build_context_is_deterministic():
    a = probe.build_context(2_000, seed=7)
    b = probe.build_context(2_000, seed=7)
    assert a == b


def test_build_context_scales_with_target():
    small = probe.build_context(1_000, seed=0)
    large = probe.build_context(8_000, seed=0)
    assert probe.estimate_tokens(large) > probe.estimate_tokens(small)
    assert probe.estimate_tokens(small) >= 1_000


def test_build_context_rejects_nonpositive():
    with pytest.raises(ValueError):
        probe.build_context(0)
    with pytest.raises(ValueError):
        probe.build_context(-5)


def test_build_messages_tool_arm_requires_tool_call():
    msgs = probe.build_messages("ctx", arm="tool")
    assert msgs[-1]["role"] == "user"
    assert "get_status" in msgs[-1]["content"]
    assert msgs[1]["content"] == "ctx"


def test_build_messages_control_arm_has_no_tool_ask():
    msgs = probe.build_messages("ctx", arm="control")
    assert "get_status" not in msgs[-1]["content"]
    assert "topics" in msgs[-1]["content"]


def test_build_messages_rejects_unknown_arm():
    with pytest.raises(ValueError):
        probe.build_messages("ctx", arm="sideways")


# ---------------------------------------------------------------------------
# request body
# ---------------------------------------------------------------------------

def test_tool_arm_body_carries_tools_and_auto_choice():
    body = probe.build_request_body("m", probe.build_messages("c", arm="tool"),
                                    arm="tool", max_tokens=64)
    assert body["tool_choice"] == "auto"
    names = {t["function"]["name"] for t in body["tools"]}
    assert names == {"lookup_metric", "get_status"}
    assert body["max_tokens"] == 64
    assert body["temperature"] == 0


def test_control_arm_body_omits_tools():
    body = probe.build_request_body("m", probe.build_messages("c", arm="control"),
                                    arm="control", max_tokens=64)
    assert "tools" not in body
    assert "tool_choice" not in body


# ---------------------------------------------------------------------------
# stall classification (the 0.1 tok/s collapse signature)
# ---------------------------------------------------------------------------

def _row(**kw):
    base = {"schema": probe.SCHEMA, "arm": "tool", "model": "m",
            "endpoint": "http://x", "prompt_tokens": 240_000,
            "completion_tokens": 32, "gen_s": 1.0, "tok_s": 32.0,
            "tool_calls": 1}
    base.update(kw)
    return base


def test_classify_healthy_row_passes():
    row = probe.classify(_row(), min_tok_s=1.0)
    assert row["stall"] is False
    assert row["stall_reason"] is None


def test_classify_catches_point_one_tok_s_collapse():
    # The reported failure: ~0.1 tok/s at 240K on a tool-call turn.
    row = probe.classify(_row(tok_s=0.1, gen_s=320.0), min_tok_s=1.0)
    assert row["stall"] is True
    assert "tok_s" in row["stall_reason"]


def test_classify_zero_completion_is_stall():
    row = probe.classify(_row(completion_tokens=0, tok_s=0.0), min_tok_s=1.0)
    assert row["stall"] is True
    assert row["stall_reason"] == "zero_completion"


def test_classify_endpoint_error_is_stall():
    row = probe.classify({"arm": "tool", "error": "TimeoutError: x"},
                         min_tok_s=1.0)
    assert row["stall"] is True
    assert row["stall_reason"] == "endpoint_error"


def test_classify_threshold_is_configurable():
    row = probe.classify(_row(tok_s=0.5), min_tok_s=0.4)
    assert row["stall"] is False
    row = probe.classify(_row(tok_s=0.5), min_tok_s=1.0)
    assert row["stall"] is True


# ---------------------------------------------------------------------------
# summarize + receipt shape
# ---------------------------------------------------------------------------

def test_summarize_rolls_up_arms():
    rows = [
        _row(arm="tool", tok_s=20.0, prompt_tokens=240_000),
        _row(arm="tool", tok_s=0.1, prompt_tokens=240_000,
             completion_tokens=32, gen_s=320.0),
        _row(arm="control", tok_s=30.0, prompt_tokens=240_000),
    ]
    rows = [probe.classify(dict(r), min_tok_s=1.0) for r in rows]
    summary = probe.summarize(rows, min_tok_s=1.0)
    assert summary["stalled"] is True
    assert summary["arms"]["tool"]["stalls"] == 1
    assert summary["arms"]["tool"]["rows"] == 2
    assert summary["arms"]["control"]["stalls"] == 0
    assert summary["arms"]["control"]["mean_tok_s"] == 30.0
    assert summary["arms"]["tool"]["prompt_tokens_max"] == 240_000


def test_probe_row_error_path_records_receipt_row(monkeypatch):
    def boom(endpoint, body, *, timeout):
        raise TimeoutError("timed out")

    monkeypatch.setattr(probe, "chat", boom)
    row = probe.probe_row("http://127.0.0.1:9/v1", "m", "ctx", arm="tool",
                          max_tokens=8, timeout=1.0)
    assert row["schema"] == probe.SCHEMA
    assert row["arm"] == "tool"
    assert "TimeoutError" in row["error"]


def test_emit_context_cli_writes_file(tmp_path):
    out = tmp_path / "ctx.txt"
    rc = probe.main(["--emit-context", str(out), "--context-tokens", "2000"])
    assert rc == 0
    text = out.read_text()
    assert "log segment" in text
    assert probe.estimate_tokens(text) >= 2_000


def test_main_requires_endpoint_without_emit_context():
    with pytest.raises(SystemExit):
        probe.main(["--context-tokens", "100"])
