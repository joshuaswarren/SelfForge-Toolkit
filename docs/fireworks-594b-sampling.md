# Fireworks 594B rollout sampling (G21)

`scripts/fireworks_594b_client.py` samples teacher rollouts from the
Fireworks-hosted 594B deployment
(`accounts/fireworks/models/muse-glimmer-594b`) over the OpenAI-compatible
`/inference/v1/chat/completions` API — with hard free-tier quota tracking:
the contracted ceiling for this account is **$0.00 of paid usage**, and the
client is built so paid usage is impossible, not merely discouraged.

## Why a client and not a raw curl

Rollout sampling for the efficiency lab and the RLVR recipes runs
thousands of completions against a hosted teacher. On a free-tier account
there is no billing guardrail to catch a runaway loop — the credit is $0
and the next request silently 402s (or worse, flips the account to paid).
This client puts the guardrail client-side:

- every response's `usage` is **required** and accounted (a response
  without integer `prompt_tokens`/`completion_tokens` is rejected —
  free-tier accounting cannot skip an unbillable response);
- before each request the client projects **worst-case** usage
  (prompt estimate at a conservative 3 chars/token, completions at
  `k * max_tokens`) and refuses to send anything that would spill past the
  free token grant, because spill is paid usage and paid usage exceeds the
  $0 limit (`QuotaExceededError`, fail-closed);
- the spend ledger only ever accepts `spend_limit_usd = 0.0`; a paid
  budget cannot be configured by accident.

## Session receipt at 300+ rollouts

A live session that samples **300 or more rollouts** records a receipt the
moment the threshold is crossed (once per session, default
`receipts/fireworks-594b-<session>.json`, `--out` to override):

```json
{
  "schema": "fireworks-594b-rollout-session/1",
  "model": "accounts/fireworks/models/muse-glimmer-594b",
  "rollouts_sampled": 300,
  "requests_sent": 30,
  "usage": {"prompt_tokens": 3600, "completion_tokens": 8400, "total_tokens": 12000},
  "quota": {"spend_limit_usd": 0.0, "spend_usd": 0.0, "free_token_grant": 1000000,
            "tokens_used": 12000, "tokens_remaining": 988000, "refusals": 0,
            "within_free_tier": true},
  "receipt_threshold_rollouts": 300,
  "api_key_recorded": false
}
```

The endpoint is stored sanitized (no userinfo/query credentials, #14362)
and the API key never appears anywhere in the receipt. A session refused
mid-run after partial progress writes the same receipt as evidence of the
partial free run (`refusals > 0`).

## Usage

```bash
export FIREWORKS_API_KEY=...

# one prompt, build and print the request without sending it
python3 scripts/fireworks_594b_client.py --prompt "Write a rmsnorm kernel" \
    --k 8 --dry-run

# live session: 30 prompts x k=10 rollouts, receipt at 300+
python3 scripts/fireworks_594b_client.py \
    --prompts data/run/teacher_prompts.jsonl --k 10 --max-tokens 512 \
    --out receipts/fireworks-594b-g21.json
```

Prompts JSONL accepts a bare string, `{"prompt": "..."}`, or
`{"messages": [...]}` per line. Every rollout scores only the
user-visible assistant content, never reasoning traces.

`tests/test_fireworks_594b_client.py` pins the request shape, the $0
enforcement (refusals happen before the request is sent), and the
300+ rollout receipt with a fake transport — no network.
