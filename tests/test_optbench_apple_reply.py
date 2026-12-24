"""OptBench-Apple provider reply parsing with an in-memory HTTP response."""
import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import optbench_apple_eval as ev


def chat_reply(monkeypatch, body):
    monkeypatch.setattr(ev.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(body))
    return ev.chat_with_usage("http://unused.invalid/v1", "model", [])


@pytest.mark.parametrize(("body", "reason"), [
    (b"not JSON", "not valid JSON"),
    (b"null", "expected a JSON object"),
    (b'{"error":{"message":"raw provider details"}}', "must contain a choice"),
    (b'{"choices":[]}', "must contain a choice"),
    (b'{"choices":[{"message":null}]}', "expected a message object"),
    (b'{"choices":[{"message":{"content":false}}]}', "content must be text or null"),
    (b'{"choices":[{"message":{"content":"code","reasoning_content":{}}}]}',
     "reasoning_content must be text or null"),
])
def test_malformed_chat_reply_is_a_protocol_error(monkeypatch, body, reason):
    with pytest.raises(ValueError, match=reason) as exc:
        chat_reply(monkeypatch, body)
    assert "raw provider details" not in str(exc.value)


@pytest.mark.parametrize(("content", "text"), [("code", "code"), (None, "reasoning")])
def test_chat_reply_keeps_text_fallback_and_reported_usage(monkeypatch, content, text):
    body = {"choices": [{"message": {"content": content, "reasoning_content": "reasoning"}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}}
    actual, sample, _ = chat_reply(monkeypatch, json.dumps(body).encode())
    assert actual == text
    assert (sample.prompt_tokens, sample.completion_tokens, sample.total_tokens) == (12, 3, 15)


def test_eval_does_not_score_a_malformed_reply(monkeypatch, tmp_path, capsys):
    task = ev.v5.load_tasks_apple()[0]
    monkeypatch.setattr(ev, "load_public_tasks", lambda _: [task])
    monkeypatch.setattr(ev.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(b'{"choices":[]}'))

    def unexpected_verify(*a, **kw):
        pytest.fail("a malformed provider reply reached the verifier")

    monkeypatch.setattr(ev.v5, "verify_apple_pair", unexpected_verify)
    out = tmp_path / "rows.jsonl"
    with pytest.raises(SystemExit) as exc:
        ev.main(["--endpoint", "http://unused.invalid/v1", "--model", "m", "--out", str(out)])
    assert exc.value.code == 2
    assert "chat reply must contain a choice object" in capsys.readouterr().err
    assert not out.with_suffix(".summary.json").exists()
