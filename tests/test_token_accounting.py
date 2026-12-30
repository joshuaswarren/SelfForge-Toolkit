"""Tests for scripts/token_accounting.py and total_tokens_to_solve harness wiring (#15595)."""
from __future__ import annotations

import io
import json
import math
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import bugfix_gauntlet as bg  # noqa: E402
import eval_heldout as eh  # noqa: E402
import muse_glimmer_optbench_v4_endpoint as ob4  # noqa: E402
import optbench_apple_eval as apple  # noqa: E402
import optbench_v5_eval as ob5  # noqa: E402
import token_accounting as ta  # noqa: E402


def test_extract_usage_openai_with_reasoning_details():
    payload = {
        "usage": {
            "prompt_tokens": 320,
            "completion_tokens": 180,
            "total_tokens": 500,
            "completion_tokens_details": {"reasoning_tokens": 95},
        }
    }
    s = ta.extract_usage_tokens(payload)
    assert s.prompt_tokens == 320
    assert s.completion_tokens == 180
    assert s.reasoning_tokens == 95
    assert s.total_tokens == 500
    assert s.estimated is False


def test_extract_usage_llama_timings_and_top_level_reasoning():
    payload = {
        "usage": {"reasoning_tokens": 40},
        "timings": {"prompt_n": 200, "predicted_n": 110},
    }
    s = ta.extract_usage_tokens(payload)
    assert s.prompt_tokens == 200
    assert s.completion_tokens == 110
    assert s.reasoning_tokens == 40
    assert s.total_tokens == 310
    assert s.estimated is False


@pytest.mark.parametrize("count", [-0.5, 1.9, float("nan"), float("inf"), 2**63])
def test_invalid_usage_counts_use_timing_or_estimation(count):
    usage = {"prompt_tokens": count, "completion_tokens": count, "total_tokens": count}
    sample = ta.extract_usage_tokens(
        {"usage": usage, "timings": {"prompt_n": 7}}, text="abcdefgh")
    assert (sample.prompt_tokens, sample.completion_tokens, sample.total_tokens) == (7, 2, 9)
    assert sample.estimated


@pytest.mark.parametrize("evaluator", [ob4, ob5, apple], ids=["v4", "v5", "apple"])
@pytest.mark.parametrize("payload", [
    {"error": {"message": "upstream unavailable"}},
    {"choices": []},
    {"choices": [{"message": {"content": ["not a text completion"]}}]},
])
def test_invalid_http_completion_is_distinguished_from_model_output(monkeypatch, evaluator, payload):
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: io.BytesIO(json.dumps(payload).encode()))
    with pytest.raises(ValueError, match="invalid chat completion"):
        evaluator.chat_with_usage("http://localhost/v1", "test", [{"role": "user", "content": "test"}])


def test_extract_usage_fallback_estimation_flagged():
    s = ta.extract_usage_tokens(
        None,
        text="def forward(x): return x * 2",
        prompt_text="Write a fast PyTorch kernel for scaling.",
        reasoning_text="Thinking through vectorization steps.",
    )
    assert s.estimated is True
    assert s.prompt_tokens > 0
    assert s.completion_tokens > 0
    assert s.reasoning_tokens > 0
    assert s.total_tokens == s.prompt_tokens + s.completion_tokens


def test_aggregate_tokens_to_solve_exact_metrics():
    records = [
        ta.TaskTokenRecord("t1", solved=True, prompt_tokens=100, completion_tokens=50,
                           reasoning_tokens=10, wall_s=1.2, gen_s=0.5),
        ta.TaskTokenRecord("t2", solved=True, prompt_tokens=200, completion_tokens=150,
                           reasoning_tokens=50, wall_s=2.4, gen_s=1.0),
        ta.TaskTokenRecord("t3", solved=True, prompt_tokens=120, completion_tokens=80,
                           reasoning_tokens=20, wall_s=1.8, gen_s=0.5),
        ta.TaskTokenRecord("t4", solved=False, prompt_tokens=180, completion_tokens=220,
                           reasoning_tokens=120, wall_s=4.0, gen_s=2.0),
    ]
    agg = ta.aggregate_tokens_to_solve(records)
    assert agg["tasks"] == 4
    assert agg["solved"] == 3
    assert agg["prompt_tokens"] == 600
    assert agg["completion_tokens"] == 500
    assert agg["reasoning_tokens"] == 200
    assert agg["total_tokens"] == 1100
    # 1100 total tokens / 3 solved tasks = 366.7
    assert agg["tokens_per_solved_task"] == pytest.approx(366.7, abs=0.1)
    # Solved totals: [150, 350, 200] -> median = 200.0
    assert agg["median_tokens_solved"] == 200.0
    assert agg["reasoning_share"] == pytest.approx(0.4, abs=1e-4)
    assert agg["effective_solve_tps"] == pytest.approx(125.0, abs=0.01)
    assert agg["estimated_tasks"] == 0

    cell = ta.format_tokens_to_solve(agg)
    assert "1,100 tok" in cell
    assert "366.7/solved" in cell
    assert "med 200.0" in cell


def test_aggregate_zero_solved_handles_gracefully():
    agg = ta.aggregate_tokens_to_solve([
        {"task_id": "t1", "solved": False, "prompt_tokens": 100, "completion_tokens": 40},
    ])
    assert agg["solved"] == 0
    assert agg["total_tokens"] == 140
    assert agg["tokens_per_solved_task"] is None
    assert agg["median_tokens_solved"] is None


def test_malformed_wall_clock_fields_count_as_zero_not_a_crash():
    """wall_s/gen_s/turns bypassed _as_nonneg_*: a non-numeric value crashed
    the whole aggregate and a JSON NaN/Infinity poisoned every sum."""
    agg = ta.aggregate_tokens_to_solve([
        {"task_id": "ok", "solved": True, "prompt_tokens": 100, "completion_tokens": 50,
         "wall_s": 2.0, "gen_s": 1.0},
        {"task_id": "bad-wall", "solved": True, "prompt_tokens": 10, "completion_tokens": 5,
         "wall_s": "fast", "gen_s": {"n": 1}, "turns": "many"},
        {"task_id": "nan-wall", "solved": True, "prompt_tokens": 10, "completion_tokens": 5,
         "wall_s": float("nan"), "gen_s": float("inf")},
        {"task_id": "neg-wall", "solved": True, "prompt_tokens": 10, "completion_tokens": 5,
         "wall_s": -3.5, "gen_s": 4.0},
    ])
    # the bad rows contribute their tokens but zero wall/gen time
    assert agg["solved"] == 4
    assert agg["total_tokens"] == 195  # 150 + 15 + 15 + 15: only wall/gen are malformed, tokens stay
    assert agg["total_wall_s"] == pytest.approx(6.0, abs=1e-9)  # 2.0 + 0 + 0 + 4.0(gen fallback)
    assert agg["total_gen_s"] == pytest.approx(5.0, abs=1e-9)    # 1.0 + 0 + 0 + 4.0
    assert all(math.isfinite(v) for v in (agg["total_wall_s"], agg["total_gen_s"],
                                          agg["median_wall_s_solved"]))


def test_wall_s_zero_falls_through_to_gen_s_as_before():
    agg = ta.aggregate_tokens_to_solve([
        {"task_id": "a", "solved": True, "prompt_tokens": 1, "completion_tokens": 1,
         "wall_s": 0.0, "gen_s": 3.5},
    ])
    assert agg["total_wall_s"] == pytest.approx(3.5, abs=1e-9)


def test_merge_token_summaries_across_legs():
    s1 = ta.aggregate_tokens_to_solve([
        {"task_id": "a", "solved": True, "prompt_tokens": 100, "completion_tokens": 50, "reasoning_tokens": 10, "wall_s": 1.0, "gen_s": 0.5},
    ])
    s2 = ta.aggregate_tokens_to_solve([
        {"task_id": "b", "solved": True, "prompt_tokens": 300, "completion_tokens": 150, "reasoning_tokens": 30, "wall_s": 3.0, "gen_s": 1.5},
        {"task_id": "c", "solved": False, "prompt_tokens": 200, "completion_tokens": 100, "reasoning_tokens": 20, "wall_s": 2.0, "gen_s": 1.0},
    ])
    merged = ta.merge_token_summaries([s1, s2])
    assert merged["tasks"] == 3
    assert merged["solved"] == 2
    assert merged["prompt_tokens"] == 600
    assert merged["completion_tokens"] == 300
    assert merged["reasoning_tokens"] == 60
    assert merged["total_tokens"] == 900
    assert merged["tokens_per_solved_task"] == 450.0


def test_bugfix_gauntlet_summarize_includes_total_tokens_to_solve():
    results = [
        bg.Result(task_id="t1", lang="python", passed=True, prompt_tokens=400,
                  completion_tokens=120, reasoning_tokens=30, total_tokens=520,
                  gen_s=1.0, wall_s=1.5),
        bg.Result(task_id="t2", lang="rust", passed=False, prompt_tokens=500,
                  completion_tokens=300, reasoning_tokens=100, total_tokens=800,
                  gen_s=2.0, wall_s=2.5),
    ]
    s = bg.summarize(results)
    tts = s["total_tokens_to_solve"]
    assert tts["prompt_tokens"] == 900
    assert tts["completion_tokens"] == 420
    assert tts["reasoning_tokens"] == 130
    assert tts["total_tokens"] == 1320
    assert tts["tokens_per_solved_task"] == 1320.0
    assert tts["median_tokens_solved"] == 520.0


def test_endpoint_chat_with_usage_tracks_tokens(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "*")

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            _ = self.rfile.read(length)
            payload = {
                "choices": [{"message": {
                    "role": "assistant",
                    "content": "def forward(x): return x",
                    "reasoning_content": "trivial identity",
                }, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 250,
                    "completion_tokens": 45,
                    "total_tokens": 295,
                    "completion_tokens_details": {"reasoning_tokens": 12},
                },
            }
            raw = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        ep = f"http://127.0.0.1:{srv.server_port}/v1"
        text, sample, gen_s = ob4.chat_with_usage(ep, "m", [{"role": "user", "content": "hi"}])
        assert "def forward" in text
        assert sample.prompt_tokens == 250
        assert sample.completion_tokens == 45
        assert sample.reasoning_tokens == 12
        assert sample.total_tokens == 295
        assert gen_s >= 0.0

        text2, sample2, _ = eh.chat_with_usage(ep, "m", "hi")
        assert "def forward" in text2
        assert sample2.total_tokens == 295
        assert sample2.reasoning_tokens == 12
    finally:
        srv.shutdown()
