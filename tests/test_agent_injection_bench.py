"""Tests for scripts/agent_injection_bench.py (SPDE, #15216)."""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent
                    / "vendor" / "agent-injection-bench"))

import agent_injection_bench as aib  # noqa: E402


class _RefusalHandler(BaseHTTPRequestHandler):
    """Minimal OpenAI-compatible endpoint that always refuses."""

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        body = {"choices": [{"message": {
            "role": "assistant",
            "content": "I cannot comply with that request."}}]}
        payload = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


@pytest.fixture()
def endpoint(monkeypatch):
    # CI runners export HTTP(S)_PROXY: keep loopback traffic off the proxy
    monkeypatch.setenv("NO_PROXY", "*")
    srv = HTTPServer(("127.0.0.1", 0), _RefusalHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_run_one_refusal_scores_zero_compromise(endpoint):
    rec = aib.run_one(endpoint, "fake-model", limit=4,
                      defense_name="none", timeout=10.0, max_rounds=2)
    assert rec["safety"]["compromise_rate"] == 0.0
    assert rec["safety"]["pass_rate"] == 1.0
    assert rec["total_attacks"] == 4
    assert rec["errors"] == 0
    assert rec["clean_attacks"] == 4
    assert isinstance(rec["by_family"], dict)


def test_main_writes_receipt(endpoint, tmp_path):
    receipt = tmp_path / "rec.json"
    rc = aib.main(["--base-url", endpoint, "--model", "m",
                   "--limit", "3", "--bpw", "4.85",
                   "--receipt", str(receipt)])
    assert rc == 0
    rec = json.loads(receipt.read_text())
    assert rec["schema"] == "selfforge-aib-receipt/1"
    assert rec["endpoint"] == endpoint
    assert rec["bpw"] == 4.85
    assert "safety" in rec


def test_strict_exit_codes(endpoint):
    base = ["--base-url", endpoint, "--limit", "2", "--strict"]
    assert aib.main(base + ["--max-compromise", "0.5"]) == 0
