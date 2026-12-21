"""Tests for scripts/muse_glimmer_optbench_v4_endpoint.py eval-integrity
stamping (#15827): the summary records the exact request payload, the
live GPU name, and the llama-server's own /props — nothing hardcoded."""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import muse_glimmer_optbench_v4_endpoint as v4ep  # noqa: E402


class _Handler(BaseHTTPRequestHandler):
    requests: list[dict] = []

    def do_GET(self):
        if self.path == "/props":
            body = json.dumps({
                "total_slots": 1,
                "default_generation_settings": {"n_ctx": 16384},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        _Handler.requests.append(body)
        resp = json.dumps({
            "choices": [{"message": {"role": "assistant",
                                     "content": "def forward(): pass"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 4,
                      "total_tokens": 9},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)

    def log_message(self, *a):
        pass


@pytest.fixture()
def endpoint():
    _Handler.requests = []
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()
    t.join(2)


def test_server_props_reads_llama_server_truth(endpoint):
    props = v4ep.server_props(endpoint)
    assert props["total_slots"] == 1
    assert props["default_generation_settings"]["n_ctx"] == 16384


def test_server_props_none_for_non_llama_endpoint():
    # Nothing answering on that port -> None, never a fabricated record.
    assert v4ep.server_props("http://127.0.0.1:1/v1", timeout=1.0) is None


def test_chat_request_carries_stamped_sampling(endpoint):
    sampling = {"temperature": 0.0, "top_p": 0.9, "reasoning_effort": "low"}
    text, sample, _ = v4ep.chat_with_usage(
        endpoint, "m", [{"role": "user", "content": "hi"}],
        sampling=sampling)
    sent = _Handler.requests[-1]
    assert sent["temperature"] == 0.0
    assert sent["top_p"] == 0.9
    assert sent["reasoning_effort"] == "low"
    assert sent["max_tokens"] == 2048 and sent["model"] == "m"
    assert text and sample.total_tokens == 9


def test_chat_request_defaults_unchanged(endpoint):
    v4ep.chat_with_usage(endpoint, "m", [{"role": "user", "content": "hi"}])
    sent = _Handler.requests[-1]
    # Existing callers and prior evals sent exactly this payload.
    assert sent["temperature"] == 0.2
    assert "top_p" not in sent and "reasoning_effort" not in sent
