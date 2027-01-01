#!/usr/bin/env python3
"""Fireworks 594B rollout sampling client with free-tier quota tracking (G21).

Samples teacher rollouts from the Fireworks-hosted 594B deployment
(default model ``accounts/fireworks/models/muse-glimmer-594b``) over the
OpenAI-compatible ``/inference/v1/chat/completions`` API.

The account this client runs against is free-tier only: the contracted
ceiling is $0.00 of paid usage. The client therefore

1. accounts every response's ``usage`` against a free token grant priced at
   $0, refuses any request whose projected worst-case usage would spill past
   the grant (spill would be paid usage, and paid usage exceeds the $0
   limit), and refuses responses whose usage cannot be accounted at all —
   fail-closed, before and after every request;
2. records a session receipt the moment 300+ rollouts have been sampled in
   one live session (receipts/ convention used across the repo). The
   receipt records the sanitized endpoint (never the API key), the quota
   snapshot, and the proof that enforced spend stayed at $0.

Pure standard library. The HTTP transport is injectable, so tests drive the
whole client without a network.

Usage:
    export FIREWORKS_API_KEY=...
    python3 scripts/fireworks_594b_client.py \
        --prompts data/run/teacher_prompts.jsonl --k 10 \
        --out receipts/fireworks-594b-g21.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent


def _load_script_module(name: str, filename: str):
    path = SCRIPTS / filename
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_endpoint_safe = _load_script_module("endpoint_safe", "endpoint_safe.py")
endpoint_has_embedded_credentials = _endpoint_safe.endpoint_has_embedded_credentials
sanitize_endpoint_url = _endpoint_safe.sanitize_endpoint_url
visible_chat_answer = _endpoint_safe.visible_chat_answer

FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"
# The G21 sampling target: 594B teacher hosted on Fireworks.
DEFAULT_MODEL = "accounts/fireworks/models/muse-glimmer-594b"
MODEL_PARAM_COUNT_B = 594

# Free-tier contract (G21): $0.00 of paid spend. Usage is covered by a free
# token grant priced at $0; usage past the grant would be billed, so it is
# refused before the request leaves the process.
FREE_TIER_SPEND_LIMIT_USD = 0.0
FREE_TIER_TOKEN_GRANT = 1_000_000

# Fireworks list price for the 594B deployment (per 1M tokens). Only used to
# price the projected spill past the free grant, which is always refused.
PRICE_PER_MTOK_INPUT_USD = 0.58
PRICE_PER_MTOK_OUTPUT_USD = 2.19

# A live receipt is recorded once a session samples this many rollouts.
RECEIPT_ROLLOUT_THRESHOLD = 300
RECEIPT_SCHEMA = "fireworks-594b-rollout-session/1"

MAX_N_PER_REQUEST = 32
# Conservative token estimator for prompts: ~3 chars/token covers ASCII and
# most code; underestimating would authorize usage the grant cannot cover.
_CHARS_PER_TOKEN = 3

_VALID_ROLES = frozenset({"system", "user", "assistant", "tool"})


class ClientError(RuntimeError):
    """Bad configuration, bad request, or unusable response."""


class QuotaExceededError(ClientError):
    """A request would cost money; the free-tier limit is $0 (fail-closed)."""


def is_594b_model(model: str) -> bool:
    return "594b" in model.lower()


def estimate_prompt_tokens(messages: list[dict]) -> int:
    """Conservative prompt-token estimate: chars/_CHARS_PER_TOKEN, min 1."""
    chars = sum(len(m.get("content") or "") for m in messages)
    return max(1, math.ceil(chars / _CHARS_PER_TOKEN))


def validate_messages(messages) -> list[dict]:
    if not isinstance(messages, list) or not messages:
        raise ClientError("messages must be a non-empty list")
    out = []
    for m in messages:
        if not isinstance(m, dict):
            raise ClientError("each message must be an object with role/content")
        role = m.get("role")
        if role not in _VALID_ROLES:
            raise ClientError(f"message role {role!r} is not one of {sorted(_VALID_ROLES)}")
        if not isinstance(m.get("content"), str) or not m["content"]:
            raise ClientError("message content must be a non-empty string")
        out.append({"role": role, "content": m["content"]})
    return out


def build_fireworks_request(
    endpoint: str,
    model: str,
    messages,
    *,
    api_key: str,
    n: int = 1,
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_tokens: int = 1024,
    top_k: int | None = None,
) -> tuple[str, dict, dict]:
    """Build a valid Fireworks chat-completions request.

    Returns (url, headers, payload). The API key goes only in the
    Authorization header — never the URL, payload, or any receipt.
    """
    if endpoint_has_embedded_credentials(endpoint):
        raise ClientError("endpoint embeds credentials; refuse to send (#14362)")
    if not endpoint.startswith(("http://", "https://")):
        raise ClientError(f"endpoint must be an http(s) URL, got {endpoint!r}")
    if not isinstance(api_key, str) or not api_key:
        raise ClientError("api_key must be a non-empty string")
    if not (isinstance(model, str) and model.startswith("accounts/")
            and "/models/" in model):
        raise ClientError(
            f"model must be a Fireworks model id like "
            f"'accounts/fireworks/models/<name>', got {model!r}")
    if not isinstance(n, int) or not 1 <= n <= MAX_N_PER_REQUEST:
        raise ClientError(f"n (rollouts per request) must be 1..{MAX_N_PER_REQUEST}, got {n!r}")
    if not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2:
        raise ClientError(f"temperature must be within [0, 2], got {temperature!r}")
    if not isinstance(top_p, (int, float)) or not 0 < top_p <= 1:
        raise ClientError(f"top_p must be within (0, 1], got {top_p!r}")
    if not isinstance(max_tokens, int) or max_tokens < 1:
        raise ClientError(f"max_tokens must be >= 1, got {max_tokens!r}")
    if top_k is not None and (not isinstance(top_k, int) or top_k < 1):
        raise ClientError(f"top_k must be >= 1 when set, got {top_k!r}")

    url = endpoint.rstrip("/") + "/chat/completions"
    payload: dict = {
        "model": model,
        "messages": validate_messages(messages),
        "n": n,
        "temperature": float(temperature),
        "top_p": float(top_p),
        "max_tokens": max_tokens,
        "stream": False,
    }
    if top_k is not None:
        payload["top_k"] = top_k
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    return url, headers, payload


def parse_chat_response(resp: dict) -> tuple[list[str], dict]:
    """Extract visible rollout texts and the usage block from a response.

    Scores only the user-visible assistant content (never reasoning traces,
    #14362). The usage block is required: free-tier accounting cannot skip
    a response it cannot bill-check.
    """
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ClientError("response has no choices; cannot account usage")
    texts = [visible_chat_answer(c)[0] for c in choices if isinstance(c, dict)]
    usage = resp.get("usage")
    if not isinstance(usage, dict) or not isinstance(usage.get("prompt_tokens"), int) \
            or not isinstance(usage.get("completion_tokens"), int):
        raise ClientError("response is missing integer usage tokens; "
                          "free-tier accounting requires them (fail-closed)")
    return texts, usage


class FreeTierQuota:
    """Ledger enforcing the $0 free-tier limit against a free token grant."""

    def __init__(
        self,
        *,
        spend_limit_usd: float = FREE_TIER_SPEND_LIMIT_USD,
        free_token_grant: int = FREE_TIER_TOKEN_GRANT,
        price_in_per_mtok: float = PRICE_PER_MTOK_INPUT_USD,
        price_out_per_mtok: float = PRICE_PER_MTOK_OUTPUT_USD,
    ) -> None:
        if spend_limit_usd != FREE_TIER_SPEND_LIMIT_USD:
            raise ValueError(
                f"this client is free-tier only: spend_limit_usd must be "
                f"{FREE_TIER_SPEND_LIMIT_USD:.2f}, got {spend_limit_usd!r}")
        if free_token_grant < 1:
            raise ValueError(f"free_token_grant must be >= 1, got {free_token_grant!r}")
        self.spend_limit_usd = float(spend_limit_usd)
        self.free_token_grant = int(free_token_grant)
        self.price_in = float(price_in_per_mtok)
        self.price_out = float(price_out_per_mtok)
        self.tokens_used = 0
        self.spent_usd = 0.0
        self.refusals = 0

    @property
    def tokens_remaining(self) -> int:
        return self.free_token_grant - self.tokens_used

    def projected_spill_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Dollars the usage would cost beyond what the free grant still covers."""
        total = prompt_tokens + completion_tokens
        remaining = self.tokens_remaining
        if total <= remaining:
            return 0.0
        spill = total - remaining
        in_frac = prompt_tokens / total if total else 0.0
        per_mtok = in_frac * self.price_in + (1.0 - in_frac) * self.price_out
        return spill / 1_000_000 * per_mtok

    def authorize(self, prompt_tokens: int, completion_tokens: int,
                  what: str = "request") -> float:
        """Refuse (raise) unless the projected paid spend stays at $0."""
        cost = self.projected_spill_cost(prompt_tokens, completion_tokens)
        if cost > self.spend_limit_usd + 1e-9:
            self.refusals += 1
            raise QuotaExceededError(
                f"free tier exhausted before {what}: projected paid cost "
                f"${cost:.6f} exceeds the ${self.spend_limit_usd:.2f} limit "
                f"(G21); {self.tokens_remaining} free tokens remain")
        return cost

    def settle(self, usage: dict) -> float:
        """Account actual usage from a response; returns the realized cost."""
        prompt_tokens = int(usage["prompt_tokens"])
        completion_tokens = int(usage["completion_tokens"])
        if prompt_tokens < 0 or completion_tokens < 0:
            raise ClientError("negative usage tokens; refusing to account them")
        cost = self.projected_spill_cost(prompt_tokens, completion_tokens)
        self.tokens_used += prompt_tokens + completion_tokens
        self.spent_usd += cost
        if self.spent_usd > self.spend_limit_usd + 1e-9:
            raise QuotaExceededError(
                f"free-tier violation: realized spend ${self.spent_usd:.6f} "
                f"exceeds the ${self.spend_limit_usd:.2f} limit (G21)")
        return cost

    def snapshot(self) -> dict:
        return {
            "spend_limit_usd": self.spend_limit_usd,
            "spend_usd": self.spent_usd,
            "free_token_grant": self.free_token_grant,
            "tokens_used": self.tokens_used,
            "tokens_remaining": self.tokens_remaining,
            "refusals": self.refusals,
            "within_free_tier": self.spent_usd <= self.spend_limit_usd + 1e-9,
        }


def urllib_transport(url: str, headers: dict, payload: dict,
                     timeout: int = 600) -> dict:
    """POST the request to Fireworks and return the parsed JSON body."""
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise ClientError(f"fireworks HTTP {e.code} on {sanitize_endpoint_url(url)}") from e
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
        raise ClientError(f"fireworks transport failure: {e}") from e


class FireworksSamplingSession:
    """A live rollout-sampling session against the Fireworks 594B deployment."""

    def __init__(
        self,
        transport,
        *,
        model: str = DEFAULT_MODEL,
        api_key: str,
        endpoint: str = FIREWORKS_BASE_URL,
        quota: FreeTierQuota | None = None,
        k: int = 1,
        temperature: float = 0.7,
        top_p: float = 0.95,
        top_k: int | None = None,
        max_tokens: int = 1024,
        receipt_threshold: int = RECEIPT_ROLLOUT_THRESHOLD,
        receipt_path: str | Path | None = None,
        session_id: str | None = None,
    ) -> None:
        if not 1 <= k <= MAX_N_PER_REQUEST:
            raise ClientError(f"k must be 1..{MAX_N_PER_REQUEST}, got {k!r}")
        if receipt_threshold < 1:
            raise ClientError(f"receipt_threshold must be >= 1, got {receipt_threshold!r}")
        self.transport = transport
        self.model = model
        self.endpoint = endpoint
        self.api_key = api_key
        self.quota = quota if quota is not None else FreeTierQuota()
        self.k = k
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.max_tokens = max_tokens
        self.receipt_threshold = receipt_threshold
        self.session_id = session_id or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        self.receipt_path = receipt_path
        self.requests_sent = 0
        self.rollouts_sampled = 0
        self.rollout_texts: list[str] = []
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.receipt_written: dict | None = None
        self.receipt_file: Path | None = None

    def _request(self, messages: list[dict]) -> tuple[list[str], dict]:
        """Authorize worst-case usage, send, then settle against actual usage."""
        est_prompt = estimate_prompt_tokens(messages)
        # Worst case: every rollout runs to the max_tokens cut.
        est_completion = self.k * self.max_tokens
        self.quota.authorize(est_prompt, est_completion, what="rollout request")
        url, headers, payload = build_fireworks_request(
            self.endpoint, self.model, messages,
            api_key=self.api_key, n=self.k, temperature=self.temperature,
            top_p=self.top_p, max_tokens=self.max_tokens, top_k=self.top_k)
        resp = self.transport(url, headers, payload)
        self.requests_sent += 1
        texts, usage = parse_chat_response(resp)
        self.quota.settle(usage)
        self.prompt_tokens += int(usage["prompt_tokens"])
        self.completion_tokens += int(usage["completion_tokens"])
        return texts, usage

    def sample(self, prompts) -> list[list[str]]:
        """Sample ``k`` rollouts per prompt; records the receipt at 300+.

        Each prompt is a user string or a full message list. Raises
        QuotaExceededError (without sending) once the free tier is spent.
        """
        out = []
        for i, prompt in enumerate(prompts):
            messages = (prompt if isinstance(prompt, list)
                        else [{"role": "user", "content": str(prompt)}])
            try:
                texts, _usage = self._request(messages)
            except QuotaExceededError:
                if self.receipt_written is None and self.rollouts_sampled > 0:
                    self.write_receipt()  # evidence of the partial free run
                raise
            self.rollouts_sampled += len(texts)
            self.rollout_texts.extend(texts)
            out.append(texts)
            if (self.rollouts_sampled >= self.receipt_threshold
                    and self.receipt_written is None):
                self.write_receipt()
        return out

    def receipt_payload(self) -> dict:
        return {
            "schema": RECEIPT_SCHEMA,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "session_id": self.session_id,
            "model": self.model,
            "model_param_count_b": MODEL_PARAM_COUNT_B if is_594b_model(self.model) else None,
            "endpoint": sanitize_endpoint_url(self.endpoint),
            "params": {
                "k": self.k,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "top_k": self.top_k,
                "max_tokens": self.max_tokens,
            },
            "requests_sent": self.requests_sent,
            "rollouts_sampled": self.rollouts_sampled,
            "usage": {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.prompt_tokens + self.completion_tokens,
            },
            "quota": self.quota.snapshot(),
            "receipt_threshold_rollouts": self.receipt_threshold,
            "api_key_recorded": False,
        }

    def write_receipt(self, path: str | Path | None = None) -> Path:
        out = Path(path) if path is not None else (
            Path(self.receipt_path) if self.receipt_path is not None
            else ROOT / "receipts" / f"fireworks-594b-{self.session_id}.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = self.receipt_payload()
        out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        self.receipt_written = payload
        self.receipt_file = out
        return out

    def close(self) -> Path | None:
        """Write the receipt on session end if the threshold was met."""
        if (self.receipt_written is None
                and self.rollouts_sampled >= self.receipt_threshold):
            return self.write_receipt()
        return None


def _read_prompts(path: Path) -> list:
    prompts = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if isinstance(row, str):
            prompts.append(row)
        elif isinstance(row, dict) and isinstance(row.get("messages"), list):
            prompts.append(row["messages"])
        elif isinstance(row, dict) and isinstance(row.get("prompt"), str):
            prompts.append(row["prompt"])
        else:
            raise ClientError(f"prompt line must be a string or {{prompt|messages}}: {line[:80]}")
    return prompts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--endpoint", default=FIREWORKS_BASE_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--api-key-env", default="FIREWORKS_API_KEY",
                    help="env var holding the Fireworks API key (never logged)")
    ap.add_argument("--prompts", type=Path, help="JSONL: string | {prompt} | {messages}")
    ap.add_argument("--prompt", help="single inline prompt (quick check)")
    ap.add_argument("--k", type=int, default=1, help="rollouts per request")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--free-token-grant", type=int, default=FREE_TIER_TOKEN_GRANT)
    ap.add_argument("--receipt-threshold", type=int, default=RECEIPT_ROLLOUT_THRESHOLD)
    ap.add_argument("--out", help="receipt path (default receipts/fireworks-594b-<session>.json)")
    ap.add_argument("--dry-run", action="store_true",
                    help="build and print the first request without sending it")
    args = ap.parse_args(argv)

    api_key = os.environ.get(args.api_key_env, "")
    if not api_key:
        # Static message: the env-var *name* flows out of os.environ.get and
        # CodeQL rightly refuses any credential-adjacent string in a sink.
        print("error: the Fireworks API key env var is not set; export it "
              "or point --api-key-env at the right name", file=sys.stderr)
        return 2
    prompts = ([args.prompt] if args.prompt
               else _read_prompts(args.prompts) if args.prompts else [])
    if not prompts:
        print("error: pass --prompts or --prompt", file=sys.stderr)
        return 2

    try:
        if args.dry_run:
            _url, headers, payload = build_fireworks_request(
                args.endpoint, args.model, validate_messages(
                    [prompts[0] if isinstance(prompts[0], list)
                     else {"role": "user", "content": str(prompts[0])}]),
                api_key=api_key, n=args.k, temperature=args.temperature,
                top_p=args.top_p, max_tokens=args.max_tokens, top_k=args.top_k)
            print(json.dumps({"url": sanitize_endpoint_url(_url),
                              "payload": payload}, indent=2))
            return 0
        session = FireworksSamplingSession(
            urllib_transport, model=args.model, api_key=api_key,
            endpoint=args.endpoint, k=args.k, temperature=args.temperature,
            top_p=args.top_p, top_k=args.top_k, max_tokens=args.max_tokens,
            receipt_threshold=args.receipt_threshold, receipt_path=args.out)
        session.sample(prompts)
    except ClientError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    session.close()
    snap = session.quota.snapshot()
    print(f"session {session.session_id}: {session.rollouts_sampled} rollouts, "
          f"{session.requests_sent} requests, spend ${snap['spend_usd']:.2f}")
    if session.receipt_file is not None:
        print(f"receipt: {session.receipt_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
