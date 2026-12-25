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
from urllib.parse import urlencode

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quiet_host_gate as qhg  # noqa: E402
import token_accounting as ta  # noqa: E402


def server_props(endpoint: str, timeout: float = 5.0, *, model: str | None = None) -> dict | None:
    """llama-server's own /props (default_generation_settings, build_info,
    total_slots) — the serving host's reported truth. None when the
    endpoint does not answer, so remote or non-llama servers never
    fabricate a flags record."""
    base = endpoint.rstrip("/")
    if base.endswith("/v1"):
        base = base[: -len("/v1")]
    url = base + "/props"
    if model is not None:
        url += "?" + urlencode({"model": model})  # router mode: inspect the model we will actually call
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            props = json.loads(r.read())
        return props if isinstance(props, dict) else None
    except (OSError, ValueError):
        return None


def reasoning_effort_levels(props: dict | None) -> list[str] | None:
    """None means unverified; [] means the template advertises no distinct levels."""
    caps = (props or {}).get("chat_template_caps")
    levels = caps.get("reasoning_effort_levels") if isinstance(caps, dict) else None
    if isinstance(levels, list) and all(isinstance(level, str) and level.strip() for level in levels):
        return levels
    return None


class ChatReplyError(ValueError):
    """The endpoint did not return a usable completion envelope."""


def chat_with_usage(
    endpoint: str, model: str, messages: list, max_tokens: int = 2048,
    sampling: dict | None = None,
) -> tuple[str, ta.TokenSample, float]:
    """OpenAI chat returning (text, TokenSample, gen_s).

    A reply that is not a completion envelope — not JSON, not an object, no
    choice object, no message object, content that is not text — is a
    ChatReplyError that says which, as in ``optbench_apple_eval``.
    """
    request = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": max_tokens,
    }
    request.update(sampling or {})
    body = json.dumps(request).encode()
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=900) as r:
        try:
            payload = json.loads(r.read())
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise ChatReplyError("chat reply is not valid JSON") from None
    gen_s = time.monotonic() - t0
    if not isinstance(payload, dict):
        raise ChatReplyError("chat reply: expected a JSON object")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ChatReplyError("chat reply must contain a choice object")
    msg = choices[0].get("message")
    if not isinstance(msg, dict):
        raise ChatReplyError("chat reply: expected a message object")
    for field in ("content", "reasoning_content"):
        if msg.get(field) is not None and not isinstance(msg[field], str):
            raise ChatReplyError(f"chat reply: {field} must be text or null")
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    text = content or reasoning
    prompt_text = "\n".join(str(m.get("content") or "") for m in messages)
    sample = ta.extract_usage_tokens(
        payload, text=text, prompt_text=prompt_text, reasoning_text=reasoning
    )
    return text, sample, gen_s


def chat(endpoint: str, model: str, messages: list, max_tokens: int = 2048) -> str:
    text, _, _ = chat_with_usage(endpoint, model, messages, max_tokens=max_tokens)
    return text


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
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--reasoning-effort", metavar="LEVEL",
                    help="pin an advertised effort on every turn (e.g. low for a floor ablation); "
                         "omit to measure the unpinned server/template default")
    ap.add_argument("--gpu-name", default="",
                    help="serving GPU name; live nvidia-smi probe when unset")
    ap.add_argument("--llama-server-flags", default="",
                    help="exact llama-server launch flags, stamped into the summary")
    args = ap.parse_args()
    if args.turns < 1:
        ap.error("--turns must be at least 1")
    if args.tasks < 0:
        ap.error("--tasks must be nonnegative")

    props = server_props(args.endpoint, model=args.model)
    effort_levels = reasoning_effort_levels(props)
    effort = args.reasoning_effort
    if effort is not None:
        if effort_levels is None:
            ap.error("cannot verify --reasoning-effort: the selected model's /props did not advertise valid "
                     "chat_template_caps.reasoning_effort_levels")
        if effort not in effort_levels:
            ap.error(f"--reasoning-effort {effort!r} is not advertised by the selected model; "
                     f"available levels: {', '.join(effort_levels) or 'none'}")
    else:
        available = "unverified" if effort_levels is None else (", ".join(effort_levels) or "none advertised")
        print("reasoning effort unpinned: using the server/template default (which may be high); "
              f"levels: {available}", file=sys.stderr)

    sys.path.insert(0, str(args.v4p))
    from kernel_verifier import verify_kernel  # noqa: E402
    from optbench_eval import task_prompt, feedback_msg  # noqa: E402
    from optbench_v4 import load_tasks_v4, MIN_SPEEDUP  # noqa: E402

    tasks = load_tasks_v4()
    if args.tasks:
        tasks = tasks[: args.tasks]

    sampling = {"temperature": args.temperature}
    if args.top_p is not None:
        sampling["top_p"] = args.top_p
    if effort is not None:
        sampling["reasoning_effort"] = effort

    passed = gpu_wins = failed = 0
    token_records: list[ta.TaskTokenRecord] = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as out:
        for i, task in enumerate(tasks):
            t0 = time.monotonic()
            messages = [{"role": "user", "content": task_prompt(task)}]
            verdict = {"verdict": "fail", "reason": "no_turn"}
            src = ""
            p_toks = c_toks = r_toks = tot_toks = 0
            gen_s_total = 0.0
            any_est = False
            turns_used = 0
            for turn in range(args.turns):
                turns_used = turn + 1
                body, sample, turn_gen_s = chat_with_usage(
                    args.endpoint, args.model, messages, sampling=sampling)
                p_toks += sample.prompt_tokens
                c_toks += sample.completion_tokens
                r_toks += sample.reasoning_tokens
                tot_toks += sample.total_tokens
                gen_s_total += turn_gen_s
                any_est = any_est or sample.estimated
                src = extract(body)
                verdict = verify_kernel(src, task, device=args.device, min_speedup=MIN_SPEEDUP)
                if verdict["verdict"] == "pass":
                    break
                if turn + 1 < args.turns:
                    messages += [
                        {"role": "assistant", "content": body},
                        {"role": "user", "content": feedback_msg(verdict)},
                    ]
            wall_s = time.monotonic() - t0
            solved = verdict["verdict"] == "pass" and (verdict.get("speedup") or 0) >= MIN_SPEEDUP
            token_records.append(ta.TaskTokenRecord(
                task_id=task.task_id,
                solved=solved,
                prompt_tokens=p_toks,
                completion_tokens=c_toks,
                reasoning_tokens=r_toks,
                total_tokens=tot_toks,
                wall_s=round(wall_s, 3),
                gen_s=round(gen_s_total, 3),
                turns=turns_used,
                estimated=any_est,
            ))
            row = {
                "task_id": task.task_id,
                "family": task.family,
                "variant": task.variant,
                "verdict": verdict["verdict"],
                "solved": solved,
                "reason": verdict.get("reason"),
                "gen_s": round(gen_s_total, 3),
                "wall_s": round(wall_s, 3),
                "turns_used": turns_used,
                "prompt_tokens": p_toks,
                "completion_tokens": c_toks,
                "reasoning_tokens": r_toks,
                "total_tokens": tot_toks,
                "tokens_estimated": any_est,
                "speedup": verdict.get("speedup"),
                "min_speedup": MIN_SPEEDUP,
            }
            out.write(json.dumps(row) + "\n")
            out.flush()
            passed += verdict["verdict"] == "pass"
            failed += verdict["verdict"] != "pass"
            if solved:
                gpu_wins += 1
            print(
                f"[{i+1}/{len(tasks)}] {task.task_id}: {verdict['verdict']} "
                f"pass={passed} gpu_wins={gpu_wins} tok={tot_toks}",
                flush=True,
            )
    tokens_summary = ta.aggregate_tokens_to_solve(token_records)
    gpu_names = [args.gpu_name] if args.gpu_name else qhg.gpu_names()
    summary = {
        "schema": "muse-glimmer-optbench-v4/1",
        "endpoint": args.endpoint,
        "model": args.model,
        "environment": {
            "gpu_names": gpu_names,
            "llama_server_flags": args.llama_server_flags or None,
            "server_props": props,
            "reasoning_effort_levels": effort_levels,
            "reasoning_effort_mode": "pinned" if effort is not None else "server-default",
            "request_payload": {
                **sampling,
                "max_tokens": 2048,
                "top_p": sampling.get("top_p"),
                "reasoning_effort": sampling.get("reasoning_effort"),
            },
        },
        "tasks": len(tasks),
        "parity_pass": passed,
        "gpu_wins": gpu_wins,
        "fail": failed,
        "min_speedup": MIN_SPEEDUP,
        "gen4_baseline_gpu_wins": 34,
        "total_tokens_to_solve": tokens_summary,
    }
    print(json.dumps(summary, indent=2))
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
