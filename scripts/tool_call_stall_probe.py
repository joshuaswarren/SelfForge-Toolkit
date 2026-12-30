#!/usr/bin/env python3
"""240K long-context tool-call stall regression probe (Workbook #261).

Reproduces the failure mode where a tool-calling turn at ~240K context
collapses to ~0.1 tok/s decode while ordinary long-context prompts stay
healthy. The probe builds a deterministic filler context of roughly
``--context-tokens`` tokens, ends it with a user turn that *requires* a
tool call (``tool_choice="auto"`` plus two offered functions), and
measures decode throughput from the usage block:

    tok/s = completion_tokens / gen_seconds

A row is a STALL when decode falls below ``--min-tok-s`` (default 1.0 —
the collapse signature is ~0.1, healthy serving is tens of tok/s) or when
the endpoint returns zero completion tokens. ``--control`` adds a second
arm with identical context but no tools, isolating tool-call-specific
stalls from general long-context slowdown.

Runs against any OpenAI-compatible ``/chat/completions`` endpoint with
stdlib only — no vendored deps:

    python3 scripts/tool_call_stall_probe.py \
        --endpoint http://127.0.0.1:8220/v1 --model selfforge-30b-dense \
        --context-tokens 240000 --out receipts/stall-240k.jsonl \
        --report receipts/stall-240k.json

    # offline: write the context text for inspection, no endpoint needed
    python3 scripts/tool_call_stall_probe.py --emit-context ctx.txt \
        --context-tokens 240000

Exit code is 1 when any arm stalls, so the probe drops into CI or a
nightly sweep unchanged.
"""
from __future__ import annotations

import argparse
import json
import random
import time
import urllib.request
from pathlib import Path
from typing import Any

SCHEMA = "tool-call-stall-probe/1"
CHARS_PER_TOKEN = 4  # planning estimate; the receipt records real usage

# Two small tools — enough to force a real tool_call decision without
# bloating the prompt (the context, not the schema, is under test).
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_metric",
            "description": "Look up a named serving metric.",
            "parameters": {
                "type": "object",
                "properties": {
                    "metric": {"type": "string"},
                },
                "required": ["metric"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_status",
            "description": "Get engine status for a named worker.",
            "parameters": {
                "type": "object",
                "properties": {
                    "worker": {"type": "string"},
                },
                "required": ["worker"],
            },
        },
    },
]

FINAL_USER_TURN = (
    "The log archive summary is above. Check the decode throughput metric "
    "for worker 'gpu-0' by calling get_status, then tell me in one sentence "
    "whether the engine looks healthy."
)

CONTROL_USER_TURN = (
    "The log archive summary is above. In one sentence, what topics does "
    "the archive mostly cover?"
)


def estimate_tokens(text: str) -> int:
    """Rough token estimate for sizing the filler (~4 chars/token)."""
    return max(1, len(text) // CHARS_PER_TOKEN)


def _filler_sentence(rng: random.Random, i: int) -> str:
    """Deterministic filler line; variety keeps the context from being a
    single repeated string some caches/prefix-matchers collapse."""
    words = (
        "archive", "metric", "worker", "batch", "kernel", "receipt",
        "latency", "throughput", "queue", "shard", "token", "window",
    )
    w = " ".join(rng.choice(words) for _ in range(12))
    return f"[{i:07d}] log segment {i}: {w} sample={rng.randrange(10**6):06d}."


def build_context(context_tokens: int, *, seed: int = 0) -> str:
    """Deterministic filler context of ~``context_tokens`` estimated tokens."""
    if context_tokens <= 0:
        raise ValueError("context_tokens must be positive")
    rng = random.Random(f"stall-probe:{seed}")
    header = "# Serving log archive (synthetic filler for stall probe)"
    chars = len(header) + 1
    lines = [header]
    i = 0
    target_chars = context_tokens * CHARS_PER_TOKEN
    while chars < target_chars:
        line = _filler_sentence(rng, i)
        lines.append(line)
        chars += len(line) + 1
        i += 1
    return "\n".join(lines)


def build_messages(context: str, *, arm: str) -> list[dict[str, str]]:
    """System + filler-as-user + final turn. ``arm`` is 'tool' or 'control'."""
    if arm == "tool":
        final = FINAL_USER_TURN
    elif arm == "control":
        final = CONTROL_USER_TURN
    else:
        raise ValueError(f"arm must be 'tool' or 'control', got {arm!r}")
    return [
        {"role": "system", "content": "You are a concise serving assistant."},
        {"role": "user", "content": context},
        {"role": "assistant", "content": "Archive received."},
        {"role": "user", "content": final},
    ]


def build_request_body(model: str, messages: list[dict[str, str]], *,
                       arm: str, max_tokens: int) -> dict[str, Any]:
    """The /chat/completions payload. The tool arm forces tool_choice=auto
    with the two probe tools; control omits tools entirely."""
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    if arm == "tool":
        body["tools"] = TOOLS
        body["tool_choice"] = "auto"
    return body


def chat(endpoint: str, body: dict[str, Any], *, timeout: float) -> dict[str, Any]:
    """POST one chat completion; returns {payload, gen_s}."""
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        payload = json.loads(r.read())
    return {"payload": payload, "gen_s": time.monotonic() - t0}


def probe_row(endpoint: str, model: str, context: str, *, arm: str,
              max_tokens: int, timeout: float) -> dict[str, Any]:
    """One arm: build messages, call the endpoint, score the row."""
    messages = build_messages(context, arm=arm)
    body = build_request_body(model, messages, arm=arm,
                              max_tokens=max_tokens)
    try:
        res = chat(endpoint, body, timeout=timeout)
    except Exception as exc:  # noqa: BLE001 - receipt records the failure
        return {"schema": SCHEMA, "arm": arm, "model": model,
                "endpoint": endpoint, "error": f"{type(exc).__name__}: {exc}",
                "stall": True, "stall_reason": "endpoint_error"}
    payload = res["payload"]
    gen_s = res["gen_s"]
    usage = payload.get("usage") or {}
    completion_tokens = usage.get("completion_tokens") or 0
    msg = (payload.get("choices") or [{}])[0].get("message") or {}
    tool_calls = msg.get("tool_calls") or []
    content = msg.get("content") or ""
    tok_s = (completion_tokens / gen_s) if gen_s > 0 else 0.0
    return {
        "schema": SCHEMA,
        "arm": arm,
        "model": model,
        "endpoint": endpoint,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": completion_tokens,
        "total_tokens": usage.get("total_tokens"),
        "gen_s": round(gen_s, 3),
        "tok_s": round(tok_s, 3),
        "tool_calls": len(tool_calls),
        "content_chars": len(content),
        "finish_reason": (payload.get("choices") or [{}])[0].get("finish_reason"),
    }


def classify(row: dict[str, Any], *, min_tok_s: float) -> dict[str, Any]:
    """Attach stall verdict to a probe row (pure; unit-tested)."""
    if row.get("error"):
        row["stall"] = True
        row["stall_reason"] = "endpoint_error"
        return row
    if not row.get("completion_tokens"):
        row["stall"] = True
        row["stall_reason"] = "zero_completion"
        return row
    if row.get("tok_s", 0.0) < min_tok_s:
        row["stall"] = True
        row["stall_reason"] = f"tok_s {row['tok_s']} < {min_tok_s}"
        return row
    row["stall"] = False
    row["stall_reason"] = None
    return row


def summarize(rows: list[dict[str, Any]], *, min_tok_s: float) -> dict[str, Any]:
    """Per-arm rollup for the report."""
    arms: dict[str, dict[str, Any]] = {}
    for row in rows:
        arm = arms.setdefault(row["arm"], {"rows": 0, "stalls": 0,
                                           "tok_s": [], "prompt_tokens": []})
        arm["rows"] += 1
        arm["stalls"] += int(bool(row.get("stall")))
        if row.get("tok_s") is not None:
            arm["tok_s"].append(row["tok_s"])
        if row.get("prompt_tokens") is not None:
            arm["prompt_tokens"].append(row["prompt_tokens"])
    for arm in arms.values():
        ts = arm.pop("tok_s")
        pt = arm.pop("prompt_tokens")
        arm["min_tok_s"] = round(min(ts), 3) if ts else None
        arm["mean_tok_s"] = round(sum(ts) / len(ts), 3) if ts else None
        arm["prompt_tokens_max"] = max(pt) if pt else None
    return {"schema": SCHEMA, "min_tok_s_threshold": min_tok_s,
            "stalled": any(r.get("stall") for r in rows), "arms": arms}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--endpoint", help="OpenAI-compatible base URL")
    ap.add_argument("--model")
    ap.add_argument("--context-tokens", type=int, default=240_000,
                    help="target filler size in estimated tokens")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=128,
                    help="completion cap; the probe measures decode speed, "
                         "not answer length")
    ap.add_argument("--min-tok-s", type=float, default=1.0,
                    help="decode floor; the 240K collapse signature is ~0.1")
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--control", action="store_true",
                    help="also run a no-tools control arm on the same context")
    ap.add_argument("--emit-context", type=Path,
                    help="write the filler context and exit (no endpoint)")
    ap.add_argument("--out", type=Path, help="append probe rows JSONL here")
    ap.add_argument("--report", type=Path, help="write summary JSON here")
    a = ap.parse_args(argv)

    context = build_context(a.context_tokens, seed=a.seed)
    if a.emit_context:
        a.emit_context.write_text(context + "\n")
        print(f"context ~{estimate_tokens(context)} est tokens -> "
              f"{a.emit_context}")
        if not (a.endpoint and a.model):
            return 0

    if not (a.endpoint and a.model):
        ap.error("--endpoint and --model are required unless --emit-context")

    arms = ["tool"] + (["control"] if a.control else [])
    rows = []
    for arm in arms:
        row = classify(
            probe_row(a.endpoint, a.model, context, arm=arm,
                      max_tokens=a.max_tokens, timeout=a.timeout),
            min_tok_s=a.min_tok_s)
        rows.append(row)
        status = "STALL" if row["stall"] else "ok"
        detail = row.get("stall_reason") or f"{row.get('tok_s')} tok/s"
        print(f"[{arm}] {status}: {detail} "
              f"(prompt={row.get('prompt_tokens')} "
              f"completion={row.get('completion_tokens')} "
              f"gen={row.get('gen_s')}s)")

    summary = summarize(rows, min_tok_s=a.min_tok_s)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("a") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(summary, indent=2) + "\n")
    return 1 if summary["stalled"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
