"""CPU tests for Nemotron Cascade stock eval (#14362 / offload-wA #60)."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
import endpoint_safe as es


def test_visible_answer_ignores_reasoning_content():
    choice = {
        "message": {"content": "", "reasoning_content": "I will not help with that secret plan."},
        "finish_reason": "stop",
    }
    text, reason = es.visible_chat_answer(choice)
    assert text == ""
    assert reason == "stop"


def test_visible_answer_uses_content_only():
    choice = {
        "message": {"content": "42", "reasoning_content": "think hard"},
        "finish_reason": "stop",
    }
    assert es.visible_chat_answer(choice)[0] == "42"


def test_sanitize_endpoint_strips_userinfo_and_api_key():
    raw = "http://user:sekret@127.0.0.1:8221/v1?api_key=abc&trace=1"
    assert es.endpoint_has_embedded_credentials(raw)
    safe = es.sanitize_endpoint_url(raw)
    assert "sekret" not in safe
    assert "user" not in safe.split("//")[1].split("/")[0]
    assert "api_key" not in safe
    assert "trace=1" in safe


def test_sanitize_endpoint_strips_credential_fragment():
    raw = "http://127.0.0.1:8221/v1#access_token=supersecret"
    assert es.endpoint_has_embedded_credentials(raw)
    safe = es.sanitize_endpoint_url(raw)
    assert "#" not in safe
    assert "access_token" not in safe
    assert "supersecret" not in safe


def test_eval_main_rejects_credential_bearing_endpoint():
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "nemotron_cascade_base_candidate_eval.py"),
            "--endpoint",
            "http://u:pass@127.0.0.1:1/v1?api_key=leak",
            "--model",
            "m",
            "--out",
            "/tmp/nemotron-receipt-test.json",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 2
    combined = proc.stdout + proc.stderr
    assert "api_key=leak" not in combined
    assert "pass@" not in combined
