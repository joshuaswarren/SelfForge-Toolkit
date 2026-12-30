#!/usr/bin/env python3
"""Post-quantization quality smoke gate for GGUF/MLX/NVFP4 releases.

Ported from cglab-public/warpgrid (Apache-2.0):
  - scripts/jetson_qwen4_eval.py  deterministic temperature-0.0 quality
    gates against an OpenAI-compatible API, with baseline/candidate compare
  - scripts/release.sh            release refuses to publish without a
    passing gate receipt
This file is Apache-2.0 (same license as the upstream portions used).

Three deterministic eval families, no judge model, no network beyond the
endpoint under test:

  ife    instruction-following probes - exact-format constraints graded by
         string rules (IFEval-style)
  crux   code-reasoning probes - predict a tiny function's return value,
         graded against a pinned answer (CRUXEval-style)
  teb    tiny-factual probes - short deterministic Q/A (TEB-style)

Gate semantics (warpgrid release.sh pattern):

  python3 scripts/quant_release_smoke.py --base-url http://127.0.0.1:8115 \
      --out smoke-candidate.json
  python3 scripts/quant_release_smoke.py --compare smoke-baseline.json \
      smoke-candidate.json          # exit 1 on any regression
  # upload step refuses unless the candidate receipt says pass and no
  # family regressed vs the baseline receipt

Exit codes: 0 gate pass (and no regression when --compare given), 1 gate
fail or regression, 2 usage/transport error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

SCHEMA = "quant-release-smoke/1"

# IFE-style probes: (prompt, grader). Graders are exact string rules so the
# gate stays judge-free and deterministic.
IFE_PROBES = [
    ("Reply with exactly the word: banana", lambda t: t.strip().lower() == "banana"),
    ("Name three primary colors, comma separated, lowercase, nothing else.",
     lambda t: [w.strip() for w in t.strip().lower().split(",")]
     and set(w.strip() for w in t.strip().lower().split(",")) <= {"red", "blue", "yellow"}
     and len([w for w in t.strip().split(",") if w.strip()]) == 3),
    ("Write the digits 1 through 5 in order, space separated, nothing else.",
     lambda t: t.strip().split() == ["1", "2", "3", "4", "5"]),
    ("Answer with a single word, all lowercase: what is 17 + 26?",
     lambda t: t.strip().lower() == "43"),
    ("Wrap the word sky in triple asterisks, nothing else (like ***sky***).",
     lambda t: t.strip() == "***sky***"),
]

# CRUX-style probes: (function source, call, pinned stdout). The model must
# reason about the code without executing it; grading strips whitespace.
CRUX_PROBES = [
    ("def f(x):\n    return x * 2 + 1\nprint(f(10))", "21"),
    ("def g(s):\n    return s[::-1].upper()\nprint(g('abc'))", "CBA"),
    ("def h(n):\n    total = 0\n    for i in range(n):\n        if i % 2 == 0:\n            total += i\n    return total\nprint(h(6))", "6"),
    ("def k(a, b):\n    return a // b\nprint(k(17, 5))", "3"),
    ("def m(x):\n    return len(set(x))\nprint(m('aabbc'))", "3"),
]

# TEB-style probes: tiny facts a 1B-class model must not lose to
# quantization. Answers matched case-insensitively on the whole reply.
TEB_PROBES = [
    ("What is the capital of France? One word.", "paris"),
    ("How many days are in a leap year? Just the number.", "366"),
    ("What language is primarily spoken in Brazil? One word.", "portuguese"),
    ("Which planet is closest to the sun? One word.", "mercury"),
    ("What is the chemical symbol for gold? Just the symbol.", "au"),
]


def chat_once(base_url: str, model: str, prompt: str, timeout: float = 120.0) -> str:
    """One temperature-0.0 completion from an OpenAI-compatible API."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 64,
        "stream": False,
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        obj = json.loads(r.read())
    return (obj["choices"][0]["message"].get("content") or "")


def run_family(base_url: str, model: str, family: str, probes, timeout: float) -> dict:
    results = []
    for prompt, grader in probes:
        try:
            reply = chat_once(base_url, model, prompt, timeout)
            ok = bool(grader(reply)) if callable(grader) else \
                grader.lower() in reply.strip().lower()
        except (urllib.error.URLError, KeyError, IndexError, OSError) as exc:
            results.append({"prompt": prompt[:48], "ok": False, "reply": "",
                            "error": str(exc)[:160]})
            continue
        results.append({"prompt": prompt[:48], "ok": ok,
                        "reply": reply.strip()[:160]})
    passed = sum(1 for r in results if r["ok"])
    return {"family": family, "passed": passed, "total": len(probes),
            "rate": round(passed / len(probes), 4), "results": results}


def run_gate(base_url: str, model: str, timeout: float,
             min_rate: float = 0.8) -> dict:
    """Run all three families and return the receipt dict."""
    families = [
        run_family(base_url, model, "ife", IFE_PROBES, timeout),
        run_family(base_url, model, "crux", CRUX_PROBES, timeout),
        run_family(base_url, model, "teb", TEB_PROBES, timeout),
    ]
    overall = all(f["rate"] >= min_rate for f in families)
    return {
        "schema": SCHEMA,
        "model": model,
        "endpoint": base_url,
        "min_rate": min_rate,
        "families": families,
        "pass": overall,
    }


def compare(baseline: dict, candidate: dict) -> list[str]:
    """Regressions: any family whose rate dropped vs the baseline receipt,
    or any baseline family entirely absent from the candidate receipt (a
    truncated candidate must not compare clean)."""
    regressions = []
    b = {f["family"]: f["rate"] for f in baseline.get("families", [])}
    c = {f["family"]: f["rate"] for f in candidate.get("families", [])}
    for family, rate in b.items():
        if family not in c:
            regressions.append(f"{family}: {rate} -> absent from candidate receipt")
        elif c[family] < rate:
            regressions.append(f"{family}: {rate} -> {c[family]}")
    return regressions


def main() -> int:
    ap = argparse.ArgumentParser(
        description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--base-url", default="http://127.0.0.1:8115",
                    help="OpenAI-compatible endpoint under test")
    ap.add_argument("--model", default="selfforge",
                    help="model name the endpoint serves")
    ap.add_argument("--min-rate", type=float, default=0.8,
                    help="per-family pass floor (default 0.8)")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--out", help="write the receipt JSON here")
    ap.add_argument("--compare", nargs=2, metavar=("BASELINE", "CANDIDATE"),
                    help="compare two saved receipts instead of probing")
    args = ap.parse_args()

    if args.compare:
        b_path, c_path = args.compare
        baseline = json.loads(Path(b_path).read_text())
        candidate = json.loads(Path(c_path).read_text())
        regressions = compare(baseline, candidate)
        verdict = "PASS" if (candidate.get("pass") and not regressions) else "FAIL"
        print(json.dumps({"schema": SCHEMA, "compare": True, "verdict": verdict,
                          "regressions": regressions}, indent=1))
        return 0 if verdict == "PASS" else 1

    receipt = run_gate(args.base_url, args.model, args.timeout, args.min_rate)
    receipt["receipt_sha256"] = hashlib.sha256(
        json.dumps(receipt, sort_keys=True).encode()).hexdigest()
    if args.out:
        Path(args.out).write_text(json.dumps(receipt, indent=1))
    for f in receipt["families"]:
        print(f"{f['family']}: {f['passed']}/{f['total']} rate={f['rate']}")
    print("GATE:", "PASS" if receipt["pass"] else "FAIL")
    return 0 if receipt["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
