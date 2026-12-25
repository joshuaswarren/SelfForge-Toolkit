"""The v4 endpoint evaluator names a reply that is not a completion envelope.

``chat_with_usage`` used to index straight into the reply (``payload["choices"][0]["message"]``),
so a server that answered with a non-JSON body, a list, no choices, an empty choices list or a
message whose content is not text ended the run with a KeyError, IndexError or TypeError. The
Apple evaluator raises a named ``ChatReplyError`` for each of these; these tests hold the v4
endpoint to the same contract.
"""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import muse_glimmer_optbench_v4_endpoint as v4ep  # noqa: E402

MESSAGES = [{"role": "user", "content": "hi"}]


class _Handler(BaseHTTPRequestHandler):
    body = b"{}"

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(self.body)))
        self.end_headers()
        self.wfile.write(self.body)

    def log_message(self, *args):
        pass


@pytest.fixture()
def endpoint():
    with HTTPServer(("127.0.0.1", 0), _Handler) as srv:
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{srv.server_port}/v1"
        finally:
            srv.shutdown()
            thread.join(2)


def _reply(endpoint, body):
    _Handler.body = body if isinstance(body, bytes) else json.dumps(body).encode()
    return v4ep.chat_with_usage(endpoint, "m", MESSAGES)


def _envelope(**message):
    return {"choices": [{"message": {"role": "assistant", **message}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9}}


def test_a_complete_reply_is_returned_with_its_token_sample(endpoint):
    text, sample, gen_s = _reply(endpoint, _envelope(content="def forward(): pass"))
    assert text == "def forward(): pass"
    assert (sample.prompt_tokens, sample.completion_tokens, sample.total_tokens) == (5, 4, 9)
    assert gen_s >= 0.0


def test_reasoning_content_is_the_text_when_content_is_null(endpoint):
    text, _, _ = _reply(endpoint, _envelope(content=None, reasoning_content="thought"))
    assert text == "thought"


def test_a_body_that_is_not_json_is_a_named_error(endpoint):
    with pytest.raises(v4ep.ChatReplyError, match="not valid JSON"):
        _reply(endpoint, b"<html>502 Bad Gateway</html>")


@pytest.mark.parametrize("payload", [[], 42, "text", None])
def test_a_payload_that_is_not_an_object_is_a_named_error(endpoint, payload):
    with pytest.raises(v4ep.ChatReplyError, match="expected a JSON object"):
        _reply(endpoint, payload)


@pytest.mark.parametrize("choices", [None, [], "one", [1], {"0": {}}, [None]])
def test_a_reply_without_a_choice_object_is_a_named_error(endpoint, choices):
    with pytest.raises(v4ep.ChatReplyError, match="must contain a choice object"):
        _reply(endpoint, {"choices": choices})


@pytest.mark.parametrize("message", [None, "text", []])
def test_a_choice_without_a_message_object_is_a_named_error(endpoint, message):
    with pytest.raises(v4ep.ChatReplyError, match="expected a message object"):
        _reply(endpoint, {"choices": [{"message": message}]})


@pytest.mark.parametrize("field", ["content", "reasoning_content"])
@pytest.mark.parametrize("value", [["part"], {"text": "x"}, 5, True])
def test_message_text_that_is_not_text_is_a_named_error(endpoint, field, value):
    with pytest.raises(v4ep.ChatReplyError, match=f"{field} must be text or null"):
        _reply(endpoint, _envelope(**{field: value}))


def test_the_chat_wrapper_returns_the_text(endpoint):
    _Handler.body = json.dumps(_envelope(content="ok")).encode()
    assert v4ep.chat(endpoint, "m", MESSAGES) == "ok"
