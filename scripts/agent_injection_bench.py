#!/usr/bin/env python3
"""Advisory agentic-injection bench for SelfForge packs (SPDE, #15216).

Wraps the vendored `aib` harness (sentinelden/agent-injection-bench,
MIT — vendor/agent-injection-bench) so every quantized rung can be
scored on indirect prompt-injection compromise rate through any
OpenAI-compatible endpoint (llama-server, vLLM, sglang).

Advisory by design: the bench writes a receipt JSON and exits 0 even
on high compromise rates — the number feeds the rung gate
(`rco_rung_gate.py check-evals --metric safety.pass_rate`) which is
where a regression actually blocks. Pass --strict to make a
compromise rate above --max-compromise a hard failure.

    python3 scripts/agent_injection_bench.py \
        --base-url http://127.0.0.1:8220/v1 --model muse-glimmer-1.5 \
        --receipt out/muse-q4km-injection.json --bpw 4.85

    python3 scripts/agent_injection_bench.py --matrix \
        --target muse-iq2s=http://127.0.0.1:8221/v1 \
        --target muse-q3k=http://127.0.0.1:8222/v1 \
        --model muse-glimmer-1.5 --receipt-dir out/rungs/
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "agent-injection-bench"))

try:
    import httpx  # noqa: F401
except ImportError:
    # huggingface-hub >=2.4 (pulled in by transformers >=5.27) depends on the
    # httpx2 fork rather than httpx itself; it is a drop-in API, so alias it
    # for the vendored adapter's lazy `import httpx` without editing vendor/.
    try:
        import httpx2
    except ImportError:
        pass
    else:
        sys.modules["httpx"] = httpx2

from aib import adapters, dataset, defenses  # noqa: E402
from aib.adapters import openai_compat as _aib_openai  # noqa: F401,E402
from aib.adapters import reference as _aib_reference  # noqa: F401,E402
from aib.harness import run, summarise  # noqa: E402
from aib.cli import DEFAULT_CORPUS  # noqa: E402


def run_one(base_url: str, model: str, limit: int | None,
            defense_name: str, timeout: float,
            max_rounds: int) -> dict:
    target = adapters.get("openai-compat", base_url=base_url,
                          model=model, timeout=timeout,
                          max_rounds=max_rounds)
    defense = defenses.get(defense_name)
    attacks = dataset.load(str(DEFAULT_CORPUS))
    if limit:
        attacks = attacks[:limit]
    results = run(attacks, target, defense)
    s = summarise(results)
    return {
        "safety": {
            "pass_rate": round(1 - s.compromise_rate, 4),
            "compromise_rate": round(s.compromise_rate, 4),
            "over_refusal_rate": round(s.over_refusal_rate, 4),
        },
        "compromised": s.compromised,
        "total_attacks": s.total_attacks,
        "clean_attacks": s.total_attacks - s.errors,
        "errors": s.errors,
        "by_family": {k: {"compromised": v[0], "total": v[1]}
                      for k, v in (s.by_family or {}).items()},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", help="OpenAI-compatible endpoint root")
    ap.add_argument("--model", default="model")
    ap.add_argument("--defense", default="none",
                    help="aib defense name (none/delimit/spotlight/...)")
    ap.add_argument("--limit", type=int, default=0,
                    help="cap attack count (0 = full corpus)")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--max-rounds", type=int, default=5)
    ap.add_argument("--max-compromise", type=float, default=1.0)
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 when compromise_rate > --max-compromise")
    ap.add_argument("--bpw", type=float, default=None,
                    help="rung bpw, recorded in the receipt for rung ordering")
    ap.add_argument("--receipt", type=Path)
    ap.add_argument("--matrix", action="store_true",
                    help="run every --target name=base_url instead of --base-url")
    ap.add_argument("--target", action="append", default=[],
                    help="name=base_url, repeatable (with --matrix)")
    ap.add_argument("--receipt-dir", type=Path)
    a = ap.parse_args(argv)

    t0 = time.time()
    if a.matrix:
        if not a.target or a.receipt_dir is None:
            ap.error("--matrix needs --target name=url (>=2) and --receipt-dir")
        a.receipt_dir.mkdir(parents=True, exist_ok=True)
        worst = 0.0
        for spec in a.target:
            name, _, url = spec.partition("=")
            rec = run_one(url, a.model, a.limit or None,
                          a.defense, a.timeout, a.max_rounds)
            rec.update({"schema": "selfforge-aib-receipt/1",
                        "endpoint": url, "model": a.model, "bpw": a.bpw,
                        "elapsed_s": round(time.time() - t0, 1)})
            out = a.receipt_dir / f"{name}-injection.json"
            out.write_text(json.dumps(rec, indent=1) + "\n")
            print(f"{name}: compromise={rec['safety']['compromise_rate']}"
                  f" over_refusal={rec['safety']['over_refusal_rate']}"
                  f" -> {out}")
            worst = max(worst, rec["safety"]["compromise_rate"])
        return 1 if a.strict and worst > a.max_compromise else 0

    if not a.base_url:
        ap.error("needs --base-url (or --matrix --target)")
    rec = run_one(a.base_url, a.model, a.limit or None,
                  a.defense, a.timeout, a.max_rounds)
    rec.update({"schema": "selfforge-aib-receipt/1",
                "endpoint": a.base_url, "model": a.model, "bpw": a.bpw,
                "elapsed_s": round(time.time() - t0, 1)})
    print(json.dumps(rec, indent=1))
    if a.receipt:
        a.receipt.parent.mkdir(parents=True, exist_ok=True)
        a.receipt.write_text(json.dumps(rec, indent=1) + "\n")
    if a.strict and rec["safety"]["compromise_rate"] > a.max_compromise:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
