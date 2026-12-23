"""Tests for scripts/quant_release_smoke.py (warpgrid smoke-gate port).

Runs the gate against an in-process fake OpenAI endpoint; no network.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from quant_release_smoke import (
    CRUX_PROBES,
    IFE_PROBES,
    TEB_PROBES,
    compare,
    run_gate,
)


def _handler_for(responder):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 - http.server API
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            prompt = body["messages"][0]["content"]
            reply = responder(prompt)
            payload = json.dumps({
                "choices": [{"message": {"content": reply}}]
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):  # noqa: N803, A002 - silence
            pass

    return Handler


@pytest.fixture
def perfect_endpoint():
    """An endpoint that answers every probe correctly."""
    table = {}
    for prompt, grader in IFE_PROBES:
        table[prompt] = next(a for a in ["banana", "red, blue, yellow",
                                         "1 2 3 4 5", "43", "***sky***"]
                             if grader(a))
    for src, out in CRUX_PROBES:
        table[src] = out
    for prompt, answer in TEB_PROBES:
        table[prompt] = answer
    server = HTTPServer(("127.0.0.1", 0), _handler_for(lambda p: table.get(p, "")))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", table
    server.shutdown()


def test_gate_passes_on_perfect_endpoint(perfect_endpoint):
    url, _ = perfect_endpoint
    receipt = run_gate(url, "test-model", timeout=5.0)
    assert receipt["schema"] == "quant-release-smoke/1"
    assert receipt["pass"] is True
    assert {f["family"] for f in receipt["families"]} == {"ife", "crux", "teb"}
    for family in receipt["families"]:
        assert family["passed"] == family["total"]


def test_gate_fails_on_quantization_damage(perfect_endpoint):
    """A model that lost instruction-following and half its code reasoning
    must fail the gate - the whole point of the post-quant smoke."""
    url, table = perfect_endpoint
    damaged = dict(table)
    damaged[IFE_PROBES[0][0]] = "I'm sorry, I cannot comply."
    damaged[IFE_PROBES[1][0]] = "Red Blue Yellow."     # wrong format
    damaged[CRUX_PROBES[0][0]] = "20"                  # off-by-one
    server = HTTPServer(("127.0.0.1", 0), _handler_for(lambda p: damaged.get(p, "")))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        receipt = run_gate(f"http://127.0.0.1:{server.server_port}",
                           "test-model", timeout=5.0, min_rate=1.0)
    finally:
        server.shutdown()
    assert receipt["pass"] is False


def test_compare_reports_regressions_only():
    baseline = {"families": [{"family": "ife", "rate": 1.0},
                             {"family": "crux", "rate": 0.9},
                             {"family": "teb", "rate": 0.8}]}
    candidate = {"pass": True,
                 "families": [{"family": "ife", "rate": 0.9},   # regressed
                              {"family": "crux", "rate": 0.95},  # improved
                              {"family": "teb", "rate": 0.8}]}
    regressions = compare(baseline, candidate)
    assert regressions == ["ife: 1.0 -> 0.9"]


def test_compare_flags_truncated_candidate():
    """wA regression: a candidate receipt missing a baseline family must
    count as a regression, not silently compare clean."""
    baseline = {"families": [{"family": "ife", "rate": 1.0},
                             {"family": "teb", "rate": 0.8}]}
    truncated = {"pass": True,
                 "families": [{"family": "ife", "rate": 1.0}]}  # teb missing
    regressions = compare(baseline, truncated)
    assert regressions == ["teb: 0.8 -> absent from candidate receipt"]


def test_transport_error_counts_as_failure(monkeypatch):
    import quant_release_smoke as q

    def boom(*a, **k):
        raise OSError("connection refused")

    monkeypatch.setattr(q, "chat_once", boom)
    receipt = q.run_gate("http://127.0.0.1:9", "m", timeout=1.0)
    assert receipt["pass"] is False
    assert all("connection refused" in f["results"][0]["error"]
               for f in receipt["families"])
