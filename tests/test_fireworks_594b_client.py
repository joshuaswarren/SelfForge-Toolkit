"""Tests for scripts/fireworks_594b_client.py (G21: Fireworks 594B sampling).

No network: the HTTP transport is a fake callable, so request shape, the
$0 free-tier enforcement, and the 300+ rollout receipt are all exercised
against canned Fireworks chat-completions responses.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import fireworks_594b_client as fw  # noqa: E402
from fireworks_594b_client import (  # noqa: E402
    ClientError,
    FireworksSamplingSession,
    FreeTierQuota,
    QuotaExceededError,
    RECEIPT_SCHEMA,
)

API_KEY = "fw_secret_test_key"

MESSAGES = [
    {"role": "system", "content": "You are the SelfForge teacher."},
    {"role": "user", "content": "Write a Python function rmsnorm(x, w, eps)."},
]


def make_transport(response, record=None):
    """Fake transport returning `response` (dict or per-call list)."""
    calls = record if record is not None else []
    count = {"n": 0}

    def transport(url, headers, payload):
        calls.append({"url": url, "headers": headers, "payload": payload})
        if isinstance(response, list):
            resp = response[count["n"]]
        else:
            resp = response
        count["n"] += 1
        return resp

    return transport


def chat_response(n=1, prompt_tokens=100, completion_tokens=200):
    return {
        "choices": [
            {"message": {"role": "assistant", "content": f"rollout {i}"},
             "finish_reason": "stop"}
            for i in range(n)
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


# ---------------------------------------------------------------------------
# 1. A valid Fireworks API request for 594B inference
# ---------------------------------------------------------------------------


def test_request_shape_is_valid_fireworks_chat_completions():
    url, headers, payload = fw.build_fireworks_request(
        fw.FIREWORKS_BASE_URL, fw.DEFAULT_MODEL, MESSAGES,
        api_key=API_KEY, n=4, temperature=0.7, top_p=0.95, max_tokens=1024)

    assert url == "https://api.fireworks.ai/inference/v1/chat/completions"
    assert headers["Authorization"] == f"Bearer {API_KEY}"
    assert headers["Content-Type"] == "application/json"

    # Fireworks model id: accounts/<org>/models/<name>, the 594B deployment.
    assert payload["model"] == "accounts/fireworks/models/muse-glimmer-594b"
    assert payload["model"].startswith("accounts/") and "/models/" in payload["model"]
    assert fw.MODEL_PARAM_COUNT_B == 594
    assert fw.is_594b_model(payload["model"])

    assert payload["messages"] == MESSAGES
    assert payload["n"] == 4
    assert payload["temperature"] == 0.7
    assert payload["top_p"] == 0.95
    assert payload["max_tokens"] == 1024
    assert payload["stream"] is False

    # Serializable, and the key lives only in the Authorization header.
    blob = json.dumps(payload)
    assert "fw_secret_test_key" not in blob
    assert "fw_secret_test_key" not in url


def test_default_model_is_the_594b_target():
    assert fw.DEFAULT_MODEL.startswith("accounts/fireworks/models/")
    assert fw.is_594b_model(fw.DEFAULT_MODEL)


def test_request_rejects_credential_embedding_and_bad_inputs():
    with pytest.raises(ClientError, match="embeds credentials"):
        fw.build_fireworks_request(
            "https://api.fireworks.ai/inference/v1?api_key=leak", fw.DEFAULT_MODEL,
            MESSAGES, api_key=API_KEY)
    with pytest.raises(ClientError, match="Fireworks model id"):
        fw.build_fireworks_request(fw.FIREWORKS_BASE_URL, "muse-glimmer-594b",
                                   MESSAGES, api_key=API_KEY)
    with pytest.raises(ClientError, match="api_key"):
        fw.build_fireworks_request(fw.FIREWORKS_BASE_URL, fw.DEFAULT_MODEL,
                                   MESSAGES, api_key="")
    for n, temp in ((0, 0.7), (33, 0.7)):
        with pytest.raises(ClientError, match="n "):
            fw.build_fireworks_request(fw.FIREWORKS_BASE_URL, fw.DEFAULT_MODEL,
                                       MESSAGES, api_key=API_KEY, n=n)
    with pytest.raises(ClientError, match="temperature"):
        fw.build_fireworks_request(fw.FIREWORKS_BASE_URL, fw.DEFAULT_MODEL,
                                   MESSAGES, api_key=API_KEY, temperature=2.5)
    with pytest.raises(ClientError, match="messages"):
        fw.build_fireworks_request(fw.FIREWORKS_BASE_URL, fw.DEFAULT_MODEL,
                                   [], api_key=API_KEY)


def test_parse_response_scores_visible_content_only():
    resp = {
        "choices": [
            {"message": {"role": "assistant", "content": "def rmsnorm(): ..."},
             "finish_reason": "stop"},
            {"message": {"role": "assistant", "content": True,
                         "reasoning_content": "thinking"}, "finish_reason": "length"},
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20},
    }
    texts, usage = fw.parse_chat_response(resp)
    assert texts[0] == "def rmsnorm(): ..."
    assert texts[1] == ""  # bool content is protocol abuse, never stringified
    assert usage["prompt_tokens"] == 10


def test_parse_response_requires_usage_for_free_tier_accounting():
    with pytest.raises(ClientError, match="usage"):
        fw.parse_chat_response({"choices": [{"message": {"content": "x"},
                                             "finish_reason": "stop"}]})


# ---------------------------------------------------------------------------
# 2. $0 free-tier enforcement
# ---------------------------------------------------------------------------


def test_quota_limit_is_zero_by_construction():
    quota = FreeTierQuota()
    assert quota.spend_limit_usd == 0.0
    assert quota.free_token_grant == fw.FREE_TIER_TOKEN_GRANT
    with pytest.raises(ValueError, match="free-tier only"):
        FreeTierQuota(spend_limit_usd=5.0)


def test_quota_authorizes_within_grant_at_zero_cost():
    quota = FreeTierQuota(free_token_grant=10_000)
    assert quota.authorize(500, 500) == 0.0  # free: inside the grant
    assert quota.spent_usd == 0.0
    quota.settle({"prompt_tokens": 500, "completion_tokens": 500})
    assert quota.tokens_used == 1000
    assert quota.tokens_remaining == 9000
    assert quota.spent_usd == 0.0


def test_quota_refuses_usage_past_the_grant_fail_closed():
    quota = FreeTierQuota(free_token_grant=1000)
    with pytest.raises(QuotaExceededError, match=r"\$0\.00 limit"):
        quota.authorize(600, 600)  # 1200 tokens > 1000 grant => paid spill
    assert quota.refusals == 1
    assert quota.spent_usd == 0.0  # nothing was ever spent
    # Still fits right at the boundary.
    assert quota.authorize(1000, 0) == 0.0


def test_session_never_sends_a_request_that_would_cost_money():
    calls: list = []
    transport = make_transport(chat_response(n=10, prompt_tokens=50,
                                             completion_tokens=500), record=calls)
    # Grant of 300 tokens cannot cover k=10 * max_tokens=2000 + prompt.
    session = FireworksSamplingSession(
        transport, api_key=API_KEY, k=10, max_tokens=2000,
        quota=FreeTierQuota(free_token_grant=300), receipt_threshold=300)
    with pytest.raises(QuotaExceededError):
        session.sample(["prompt one"])
    assert calls == []  # fail-closed: refused before the wire
    assert session.requests_sent == 0
    assert session.rollouts_sampled == 0


def test_session_blocks_the_request_after_the_grant_runs_out(tmp_path):
    calls: list = []
    # Worst-case projection per request: ~1 prompt token + 1000 max_tokens.
    # The 2400-token grant authorizes two such requests; the 800-token
    # actuals eat the headroom, so the third request is refused on the
    # client side and never reaches the wire.
    transport = make_transport(chat_response(n=1, prompt_tokens=300,
                                             completion_tokens=500), record=calls)
    session = FireworksSamplingSession(
        transport, api_key=API_KEY, k=1, max_tokens=1000,
        quota=FreeTierQuota(free_token_grant=2400), receipt_threshold=300,
        receipt_path=tmp_path / "receipt.json", session_id="grant-run-out")
    session.sample(["a", "b"])
    with pytest.raises(QuotaExceededError):
        session.sample(["c"])
    assert len(calls) == 2  # the third request never left the process
    assert session.quota.spent_usd == 0.0
    assert session.quota.tokens_remaining == 800
    # The refusal after partial progress leaves evidence of the free run.
    receipt = json.loads((tmp_path / "receipt.json").read_text())
    assert receipt["rollouts_sampled"] == 2
    assert receipt["quota"]["refusals"] == 1


def test_settle_refuses_unaccountable_usage():
    quota = FreeTierQuota(free_token_grant=1000)
    with pytest.raises(ClientError, match="negative usage"):
        quota.settle({"prompt_tokens": -5, "completion_tokens": 5})


# ---------------------------------------------------------------------------
# 3. Receipt at 300+ rollouts in a live session
# ---------------------------------------------------------------------------


def _session(tmp_path, *, per_prompt=10, grant=5_000_000, **kw):
    calls: list = []
    transport = make_transport(chat_response(n=per_prompt, prompt_tokens=120,
                                             completion_tokens=280), record=calls)
    session = FireworksSamplingSession(
        transport, api_key=API_KEY, k=per_prompt, max_tokens=512,
        quota=FreeTierQuota(free_token_grant=grant),
        session_id="g21-live", receipt_path=tmp_path / "receipt.json", **kw)
    return session, transport


def test_live_session_samples_300_plus_and_records_receipt(tmp_path):
    session, _transport = _session(tmp_path, per_prompt=10)
    rolled = session.sample([f"task {i}" for i in range(30)])
    assert session.rollouts_sampled == 300  # 30 prompts x k=10
    assert sum(len(batch) for batch in rolled) == 300

    receipt_path = tmp_path / "receipt.json"
    assert receipt_path.exists()  # recorded as soon as the 300th rollout landed
    receipt = json.loads(receipt_path.read_text())
    assert receipt["schema"] == RECEIPT_SCHEMA == "fireworks-594b-rollout-session/1"
    assert receipt["session_id"] == "g21-live"
    assert receipt["model"] == fw.DEFAULT_MODEL
    assert receipt["rollouts_sampled"] == 300
    assert receipt["requests_sent"] == 30
    assert receipt["receipt_threshold_rollouts"] == 300
    assert receipt["usage"]["total_tokens"] == 30 * (120 + 280)
    assert receipt["endpoint"] == fw.FIREWORKS_BASE_URL  # sanitized, no key
    assert receipt["api_key_recorded"] is False
    assert receipt["quota"]["spend_limit_usd"] == 0.0
    assert receipt["quota"]["spend_usd"] == 0.0  # the whole run was free
    assert receipt["quota"]["within_free_tier"] is True
    assert API_KEY not in receipt_path.read_text()


def test_receipt_not_written_below_threshold_written_once_at_and_after(tmp_path):
    session, _transport = _session(tmp_path, per_prompt=10, receipt_threshold=300)
    session.sample([f"task {i}" for i in range(29)])  # 290 rollouts
    assert not (tmp_path / "receipt.json").exists()
    assert session.receipt_written is None

    session.sample(["task 29"])  # crosses 300 -> exactly one receipt
    receipt_path = tmp_path / "receipt.json"
    assert receipt_path.exists()
    first = receipt_path.read_text()

    session.sample(["task 30"])  # 310 rollouts: no rewrite
    assert receipt_path.read_text() == first
    assert session.rollouts_sampled == 310
    assert session.close() is None  # already written


def test_close_writes_receipt_when_threshold_was_met(tmp_path):
    session, _transport = _session(tmp_path, receipt_threshold=300)
    # Simulate progress accounted elsewhere; close() must still honor the
    # threshold even when sample() never got a chance to write.
    session.rollouts_sampled = 320
    out = session.close()
    assert out == tmp_path / "receipt.json"
    assert json.loads(out.read_text())["rollouts_sampled"] == 320


def test_close_is_a_noop_below_threshold(tmp_path):
    session, _transport = _session(tmp_path, per_prompt=1, receipt_threshold=300)
    session.sample(["only one"])
    assert session.close() is None
    assert not (tmp_path / "receipt.json").exists()


def test_quota_refusal_after_progress_writes_partial_receipt(tmp_path):
    session, _transport = _session(tmp_path, per_prompt=10,
                                   grant=5500, receipt_threshold=300)
    session.sample(["task 0"])  # worst case 5122 tokens, actual 400
    assert not (tmp_path / "receipt.json").exists()
    with pytest.raises(QuotaExceededError):
        session.sample(["task 1", "task 2", "task 3", "task 4"])  # grant blown
    receipt = json.loads((tmp_path / "receipt.json").read_text())
    assert receipt["rollouts_sampled"] == 10  # evidence of the partial free run
    assert receipt["quota"]["spend_usd"] == 0.0
    assert receipt["quota"]["refusals"] == 1


def test_session_rejects_bad_k_and_threshold():
    with pytest.raises(ClientError, match="k must"):
        FireworksSamplingSession(make_transport({}), api_key=API_KEY, k=0)
    with pytest.raises(ClientError, match="receipt_threshold"):
        FireworksSamplingSession(make_transport({}), api_key=API_KEY,
                                 receipt_threshold=0)


# ---------------------------------------------------------------------------
# CLI surface (dry run needs no network)
# ---------------------------------------------------------------------------


def test_cli_dry_run_prints_request_without_the_key(monkeypatch, capsys):
    monkeypatch.setenv("FIREWORKS_API_KEY", API_KEY)
    rc = fw.main(["--dry-run", "--prompt", "hello teacher", "--k", "8"])
    assert rc == 0
    out = capsys.readouterr().out
    assert API_KEY not in out
    printed = json.loads(out)
    assert printed["url"] == fw.FIREWORKS_BASE_URL + "/chat/completions"
    assert printed["payload"]["model"] == fw.DEFAULT_MODEL
    assert printed["payload"]["n"] == 8
    assert printed["payload"]["messages"][0] == {"role": "user", "content": "hello teacher"}


def test_cli_requires_api_key_env(monkeypatch):
    monkeypatch.delenv("FIREWORKS_API_KEY", raising=False)
    assert fw.main(["--dry-run", "--prompt", "x"]) == 2


def test_cli_reads_jsonl_prompts_and_samples_free(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FIREWORKS_API_KEY", API_KEY)
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text("\n".join(
        json.dumps({"prompt": f"task {i}"}) for i in range(32)) + "\n")
    out_receipt = tmp_path / "g21.json"
    calls: list = []

    def recording_transport(url, headers, payload):
        calls.append(payload)
        return chat_response(n=10, prompt_tokens=120, completion_tokens=280)

    monkeypatch.setattr(fw, "urllib_transport", recording_transport)
    rc = fw.main(["--prompts", str(prompts), "--k", "10", "--max-tokens", "512",
                  "--out", str(out_receipt), "--receipt-threshold", "300"])
    assert rc == 0
    assert len(calls) == 32
    assert all(c["n"] == 10 for c in calls)
    receipt = json.loads(out_receipt.read_text())
    # The receipt snapshots the threshold-crossing moment (300+), while the
    # printed session line carries the final count.
    assert receipt["rollouts_sampled"] == 300
    assert receipt["quota"]["spend_usd"] == 0.0
    assert receipt["requests_sent"] == 30
    assert f"receipt: {out_receipt}" in capsys.readouterr().out


def test_estimate_prompt_tokens_is_conservative():
    assert fw.estimate_prompt_tokens([{"role": "user", "content": "abcd"}]) == 2
    chars = sum(len(m["content"]) for m in MESSAGES)
    assert fw.estimate_prompt_tokens(MESSAGES) == -(-chars // 3)  # ceil(chars/3)
