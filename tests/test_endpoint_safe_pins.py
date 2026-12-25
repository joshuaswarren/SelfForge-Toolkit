"""Endpoint-safe regression pins: uppercase query keys, space-padded keys, bool content.

Found during the 2026-12-25 bug-hunt wave. The sensitive-key filter compared raw
keys case-insensitively at the detector but the sanitizer compared them the same
way — except neither stripped whitespace, so a receipts-redacting CLI passed
"API_KEY=…" through detection yet a log line could still carry a space-padded
variant (" api_key=") that matched neither list. Both are now normalized
(strip + lower) at the single parse site and the sanitizer, and bool message
content can no longer leak as the string "True" — wait, it never did: the
original isinstance(str) guard already dropped bools to "". These tests pin
that guard too, so a future "helpful" str() conversion fails here first.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
import endpoint_safe as es


def test_uppercase_api_key_is_detected_and_stripped():
    raw = "http://127.0.0.1:8221/v1?API_KEY=sk-abc"
    assert es.endpoint_has_embedded_credentials(raw)
    safe = es.sanitize_endpoint_url(raw)
    assert "API_KEY" not in safe
    assert "sk-abc" not in safe


def test_space_padded_key_is_detected_and_stripped():
    raw = "http://127.0.0.1:8221/v1?%20api_key=sk-abc"
    assert es.endpoint_has_embedded_credentials(raw)
    safe = es.sanitize_endpoint_url(raw)
    assert "sk-abc" not in safe


def test_mixed_case_token_key_is_stripped():
    raw = "http://127.0.0.1:8221/v1?Token=abc&trace=1"
    assert es.endpoint_has_embedded_credentials(raw)
    safe = es.sanitize_endpoint_url(raw)
    assert "Token" not in safe
    assert "trace=1" in safe


def test_bool_message_content_is_never_stringified():
    # protocol abuse: content: true — must not become the string "True"
    text, reason = es.visible_chat_answer(
        {"message": {"content": True}, "finish_reason": "stop"}
    )
    assert text == ""
    assert reason == "stop"


def test_normal_params_and_casing_survive():
    raw = "http://HOST.local:8221/v1?trace=abc&Run=1"
    assert not es.endpoint_has_embedded_credentials(raw)
    safe = es.sanitize_endpoint_url(raw)
    assert "trace=abc" in safe
    assert "Run=1" in safe
