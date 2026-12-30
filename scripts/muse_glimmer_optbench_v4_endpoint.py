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
from eval_artifacts import atomic_texts, require_distinct_paths  # noqa: E402
import quiet_host_gate as qhg  # noqa: E402
import token_accounting as ta  # noqa: E402


def _bar_met(verdict: dict, min_speedup: float) -> bool:
    """Only a pass that clears the speedup bar ends the retry loop; a pass
    below the bar is feedback-worthy like any other miss."""
    return verdict.get("verdict") == "pass" and (verdict.get("speedup") or 0) >= min_speedup


def _slow_pass_feedback(verdict: dict, min_speedup: float) -> str:
    """A pass under the bar is a miss on speed, not a failure: feedback_msg
    is written for failing verdicts (the in-repo v5 forms tell the model the
    kernel "did not pass verification", and read a "reason" a pass lacks), so
    this case builds its own message with the two numbers that matter."""
    return (f"The submitted kernel passed verification, but its measured "
            f"speedup {verdict.get('speedup') or 0:.3g}x is below the "
            f"{min_speedup:g}x bar. Keep it correct and make it faster.")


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


def chat_with_usage(
    endpoint: str, model: str, messages: list, max_tokens: int = 2048,
    sampling: dict | None = None,
) -> tuple[str, ta.TokenSample, float]:
    """OpenAI chat returning (text, TokenSample, gen_s)."""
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
        payload = json.loads(r.read())
    gen_s = time.monotonic() - t0
    text, reasoning = ta.completion_text(payload)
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

    summary_path = args.out.with_suffix(".summary.json")
    try:
        require_distinct_paths({"--out": args.out, "summary": summary_path})
    except ValueError as exc:
        ap.error(str(exc))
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
    if not tasks:
        ap.error("no OptBench-v4 tasks selected")

    sampling = {"temperature": args.temperature}
    if args.top_p is not None:
        sampling["top_p"] = args.top_p
    if effort is not None:
        sampling["reasoning_effort"] = effort

    passed = gpu_wins = failed = 0
    token_records: list[ta.TaskTokenRecord] = []
    with atomic_texts(args.out, summary_path) as (out, summary_out):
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
                try:
                    verdict = verify_kernel(src, task, device=args.device,
                                            min_speedup=MIN_SPEEDUP)
                except Exception as exc:  # noqa: BLE001
                    # A candidate kernel can fault the verifier's device
                    # backend (corrupt CUDA/MPS tensor state, OOM) — that is
                    # a failed task, not a dead run: the OptBench-Apple
                    # evaluator makes the same call for the same reason.
                    verdict = {"verdict": "fail",
                               "reason": f"verify error: {type(exc).__name__}: {exc}"}
                if _bar_met(verdict, MIN_SPEEDUP):
                    break
                if turn + 1 < args.turns:
                    feedback = (feedback_msg(verdict) if verdict["verdict"] != "pass"
                                else _slow_pass_feedback(verdict, MIN_SPEEDUP))
                    messages += [
                        {"role": "assistant", "content": body},
                        {"role": "user", "content": feedback},
                    ]
            wall_s = time.monotonic() - t0
            solved = _bar_met(verdict, MIN_SPEEDUP)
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
        summary_out.write(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
