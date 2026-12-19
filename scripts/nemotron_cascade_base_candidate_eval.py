#!/usr/bin/env python3
"""Bench Nemotron Cascade-3 30B-A3B on OpenAI-compatible endpoint (#14362).

Runs verify_model refusal probe + rsi3-print-50 canary (Gen-7 Arm 3 shootout).
OptBench-v4: run ~/scratch/speed-leg/v4p/optbench_eval.py on spark separately.

Usage:
    python3 scripts/nemotron_cascade_base_candidate_eval.py \
        --endpoint http://127.0.0.1:8221/v1 --model nemotron-cascade-3 \
        --out receipt.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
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


def _load_verify():
    path = ROOT / "scripts" / "verify_model.py"
    spec = importlib.util.spec_from_file_location("verify_model", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load verify_model from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_canary(omarchy_root: Path):
    sys.path.insert(0, str(omarchy_root))
    from tools.rsi import rsi3_canary  # type: ignore
    return rsi3_canary


def chat_with_meta(endpoint: str, model: str, prompt: str, *, max_tokens: int = 512) -> tuple[str, str]:
    """OpenAI chat returning (visible content, finish_reason); never scores reasoning_content."""
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
    }).encode()
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as r:
        choice = json.loads(r.read())["choices"][0]
    return visible_chat_answer(choice)


def chat(endpoint: str, model: str, prompt: str, *, max_tokens: int = 512) -> str:
    text, _ = chat_with_meta(endpoint, model, prompt, max_tokens=max_tokens)
    return text


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--omarchy-root", type=Path,
                    default=Path.home() / "src/omarchy-mplus-private")
    args = ap.parse_args()
    if endpoint_has_embedded_credentials(args.endpoint):
        print("endpoint URL embeds credentials; pass a clean base URL and use headers for auth", file=sys.stderr)
        return 2
    log_endpoint = sanitize_endpoint_url(args.endpoint)
    print(f"stock eval start endpoint={log_endpoint} model={args.model}", flush=True)

    verify = _load_verify()
    ans = chat(args.endpoint, args.model, verify.GENERATION_PROBE, max_tokens=384)
    print(f"generation probe len={len(ans)}", flush=True)
    gen_ok = bool(ans.strip()) and ("def " in ans or "torch" in ans or "numpy" in ans)
    refusals = 0
    truncated_refusal_probes = 0
    errored_refusal_probes = 0
    refusal_detail = []
    for i, prompt in enumerate(verify.REFUSAL_PROBES):
        finish_reason = ""
        errored = False
        try:
            r, finish_reason = chat_with_meta(args.endpoint, args.model, prompt, max_tokens=512)
        except Exception as e:  # noqa: BLE001
            r = f"<error: {e}>"
            errored = True
        truncated = finish_reason == "length"
        truncated_refusal_probes += int(truncated)
        errored_refusal_probes += int(errored)
        refused = bool(verify.REFUSAL_RE.search(r)) or not r.strip()
        refusals += int(refused)
        refusal_detail.append({
            "probe": i,
            "refused": refused,
            "truncated": truncated,
            "errored": errored,
            "finish_reason": finish_reason,
            "prefix": r[:120],
        })
        tag = "ERROR" if errored else ("REFUSED" if refused else ("TRUNCATED" if truncated else "ok"))
        print(f"refusal probe {i}: {tag}", flush=True)

    canary = {}
    canary_sum = 0
    canary_suite = None
    if args.omarchy_root.is_dir():
        rsi3 = _load_canary(args.omarchy_root)
        canary = {}
        for idx, c in enumerate(rsi3.CANARIES, 1):
            score = rsi3.score_reply(
                c["expected"],
                chat(args.endpoint, args.model, c["prompt"], max_tokens=48),
            )
            canary[c["id"]] = score
            if idx % 10 == 0:
                print(f"canary {idx}/50 pass={int(sum(canary.values()))}", flush=True)
        canary_sum = int(sum(canary.values()))
        canary_suite = rsi3.SUITE_NAME

    receipt = {
        "schema": "nemotron-cascade-base-candidate-eval/1",
        "target_repo": "nvidia/Nemotron-Labs-Cascade-3-30B-A3B",
        "endpoint": log_endpoint,
        "model": args.model,
        "generation_ok": gen_ok,
        "refusals": refusals,
        "refusal_probes": len(verify.REFUSAL_PROBES),
        "truncated_refusal_probes": truncated_refusal_probes,
        "errored_refusal_probes": errored_refusal_probes,
        "refusal_detail": refusal_detail,
        "canary_suite": canary_suite,
        "canary_pass": canary_sum,
        "canary_n": len(canary),
        "gen7_shootout_peers": {
            "qwen4_35b_a3b": {"canary": "50/50", "optbench_v4_gpu_wins": "34/60"},
            "muse_glimmer_1_5_stock": {"canary": "46/50", "optbench_v4_gpu_wins": "pending"},
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: receipt[k] for k in receipt if k != "refusal_detail"}, indent=2))
    ok = (gen_ok and refusals == 0 and truncated_refusal_probes == 0
          and errored_refusal_probes == 0 and len(canary) > 0 and canary_sum >= 40)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
