#!/usr/bin/env python3
"""OptBench-v4 via OpenAI-compatible endpoint (Muse-Glimmer GGUF on llama-server, #14216).

Requires speed-leg v4p on PYTHONPATH (spark: ~/scratch/speed-leg/v4p).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path


def chat(endpoint: str, model: str, messages: list, max_tokens: int = 2048) -> str:
    body = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": max_tokens,
    }).encode()
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as r:
        msg = json.loads(r.read())["choices"][0]["message"]
    return (msg.get("content") or "") or (msg.get("reasoning_content") or "")


def extract(body: str) -> str:
    m = re.findall(r"```(?:python)?\s*(.*?)```", body, re.S)
    src = m[-1] if m else (body[body.index("def forward"):] if "def forward" in body else body)
    src = re.sub(r"<\|[^|]*\|>", "", src)
    keep = [ln for ln in src.splitlines() if not ln.lstrip().startswith(("import ", "from "))]
    import ast
    while keep:
        try:
            tree = ast.parse("\n".join(keep))
            break
        except SyntaxError:
            keep.pop()
    if not keep:
        return ""
    ends = [n.end_lineno for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign))]
    if ends:
        keep = keep[: max(ends)]
    return "\n".join(keep)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4p", type=Path, default=Path.home() / "scratch/speed-leg/v4p")
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tasks", type=int, default=0)
    ap.add_argument("--turns", type=int, default=1)
    args = ap.parse_args()
    sys.path.insert(0, str(args.v4p))
    from kernel_verifier import verify_kernel  # noqa: E402
    from optbench_eval import task_prompt, feedback_msg  # noqa: E402
    from optbench_v4 import load_tasks_v4, MIN_SPEEDUP  # noqa: E402

    tasks = load_tasks_v4()
    if args.tasks:
        tasks = tasks[: args.tasks]

    passed = gpu_wins = failed = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as out:
        for i, task in enumerate(tasks):
            t0 = time.time()
            messages = [{"role": "user", "content": task_prompt(task)}]
            verdict = {"verdict": "fail", "reason": "no_turn"}
            src = ""
            for turn in range(args.turns):
                body = chat(args.endpoint, args.model, messages)
                src = extract(body)
                verdict = verify_kernel(src, task, device=args.device, min_speedup=MIN_SPEEDUP)
                if verdict["verdict"] == "pass":
                    break
                if turn + 1 < args.turns:
                    messages += [
                        {"role": "assistant", "content": body},
                        {"role": "user", "content": feedback_msg(verdict)},
                    ]
            row = {
                "task_id": task.task_id,
                "family": task.family,
                "variant": task.variant,
                "verdict": verdict["verdict"],
                "reason": verdict.get("reason"),
                "gen_s": round(time.time() - t0, 1),
                "speedup": verdict.get("speedup"),
                "min_speedup": MIN_SPEEDUP,
            }
            out.write(json.dumps(row) + "\n")
            out.flush()
            passed += verdict["verdict"] == "pass"
            failed += verdict["verdict"] != "pass"
            if verdict["verdict"] == "pass" and (verdict.get("speedup") or 0) >= MIN_SPEEDUP:
                gpu_wins += 1
            print(
                f"[{i+1}/{len(tasks)}] {task.task_id}: {verdict['verdict']} "
                f"pass={passed} gpu_wins={gpu_wins}",
                flush=True,
            )
    summary = {
        "schema": "muse-glimmer-optbench-v4/1",
        "endpoint": args.endpoint,
        "model": args.model,
        "tasks": len(tasks),
        "parity_pass": passed,
        "gpu_wins": gpu_wins,
        "fail": failed,
        "min_speedup": MIN_SPEEDUP,
        "gen4_baseline_gpu_wins": 34,
    }
    print(json.dumps(summary, indent=2))
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
