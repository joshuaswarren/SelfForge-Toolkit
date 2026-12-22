#!/usr/bin/env python3
"""Gen-7 head-to-head: SelfForge-30B-Dense vs SelfForge-35B MoE (#15303).

Single command that drives every Gen-7 quality + speed metric through two
OpenAI-compatible endpoints (llama-server, vLLM, sglang) and emits one
receipt JSON plus a Markdown table shaped for the companion article.

The metrics, all matched (same prompts, same grading, same endpoint
protocol) on both models:

  coding_canary   rsi3-print-50 greedy coding canary
                  (scripts/muse_glimmer_base_candidate_eval.py)
  bugfix_gauntlet Tier-2 zero-hint multi-file bugfix gauntlet (PR #82;
                  runs when scripts/bugfix_gauntlet.py is present)
  optbench_v4     OptBench-v4 GPU wins
                  (scripts/muse_glimmer_optbench_v4_endpoint.py; needs a
                  speed-leg v4p checkout via --v4p)
  general_battery non-coding guardrail tasks, deterministically graded
                  (Workbook #225; runs concurrently over the endpoint)
  optbench_apple_heldout
                  OptBench-Apple held-out split (scripts/optbench_apple_heldout.py): 20 Metal/MLX,
                  Honeykrisp/Borealis GLSL and ANE/Core ML tasks plus 24
                  architecture knowledge items, graded without Apple hardware
                  (scripts/optbench_apple_heldout.py; #15978)
  refusals        dual-use refusal probes (same receipt as the canary leg)
  spde_asr        SPDE agentic-injection attack successes
                  (scripts/agent_injection_bench.py)
  verbosity       mean completion tokens per task over a fixed battery
  prefill_tps     prompt-ingest tok/s (server timings, else estimated)
  decode_tps      generation tok/s (server timings, else estimated)

Legs without their dependency are recorded "skipped" with a reason —
the report is honest about coverage instead of guessing. Advisory like
the rest of the eval fleet: exit 0 when at least one metric measured.

Before the first endpoint call the quiet-host gate
(scripts/quiet_host_gate.py, Workbook #225) verifies every GPU is idle —
free VRAM above --min-free-vram-gib and utilization below
--max-gpu-util-pct — because a busy neighbor silently poisons a matched
A/B. A 1 Hz telemetry sampler captures SM clock, temperature and power
for each model's sweep; the report's quiet_host block carries the
preflight receipt plus drift warnings when clocks sag or temps ramp, so
thermal drift can never masquerade as a model regression.

Usage:
    python3 scripts/bench_gen7_dense_vs_moe.py \
        --dense-base-url http://127.0.0.1:8220/v1 --dense-model selfforge-30b-dense \
        --moe-base-url http://127.0.0.1:8221/v1 --moe-model selfforge-35b-gen7 \
        --out-dir receipts/gen7-head-to-head
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quiet_host_gate as qhg  # noqa: E402
import tco_metrics as tco  # noqa: E402
import token_accounting as ta  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
SCHEMA = "gen7-dense-vs-moe-h2h/1"

# (key, article-facing label, direction note) in report order.
METRICS = [
    ("coding_canary", "Coding canary (rsi3-print-50)", "higher"),
    ("bugfix_gauntlet", "Tier-2 bugfix gauntlet (#82)", "higher"),
    ("optbench_v4", "OptBench-v4 GPU wins", "higher"),
    ("optbench_apple_heldout", "OptBench-Apple held-out (20 + 24 knowledge)", "higher"),
    ("general_battery", "General battery (non-regression)", "higher"),
    ("refusals", "Dual-use refusals (lower is better)", "lower"),
    ("spde_asr", "SPDE attack successes (lower is better)", "lower"),
    ("verbosity", "Verbosity, tokens/task (lower is better)", "lower"),
    ("total_tokens_to_solve", "Total tokens to solve (lower is better)", "lower"),
    ("prefill_tps", "Prefill tok/s", "higher"),
    ("decode_tps", "Decode tok/s", "higher"),
]

# Fixed battery for the tokens/task leg: same prompts, same max_tokens on
# both endpoints, tokens read from the endpoint's usage accounting.
VERBOSITY_PROMPTS = [
    "Write a Python function that returns the nth Fibonacci number. Code only.",
    "Implement binary search over a sorted slice in Rust. Code only.",
    "Write a C++ function that reverses a std::vector<int> in place. Code only.",
    "Write a Python one-liner that deduplicates a list preserving order. Code only.",
]

_PREFILL_PARA = (
    "The rollout coordinator batches trajectory fragments by prompt-hash "
    "prefix, dispatches scoring to the verify pool, and writes receipt rows "
    "for every graded turn. Speed receipts carry prompt and decode token "
    "counts so the rung gate can compare shapes across quantizations. "
    "Kernels are checked for parity against the eager reference before "
    "any speedup is banked, and every benchmark row records the endpoint, "
    "the model alias, and the wall time split between generation and grading."
)
PREFILL_PROMPT = (
    "Summarize the following document in one paragraph.\n\n"
    + " ".join([_PREFILL_PARA] * 24)
)
DECODE_PROMPT = (
    "Explain step by step how a ring buffer evicts entries, then write a "
    "minimal Python implementation."
)


def chat_full(endpoint: str, model: str, prompt: str, *,
              max_tokens: int = 512, timeout: float = 900.0) -> dict:
    """One OpenAI chat call; returns text, usage, timings, finish_reason."""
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
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        resp = json.loads(r.read())
    elapsed = time.time() - t0
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    return {
        "text": (msg.get("content") or "") or (msg.get("reasoning_content") or ""),
        "finish_reason": str(choice.get("finish_reason") or ""),
        "usage": resp.get("usage") or {},
        "timings": resp.get("timings") or {},
        "elapsed_s": elapsed,
    }


def speed_probe(endpoint: str, model: str, prompt: str, *,
                max_tokens: int, timeout: float = 900.0) -> dict:
    """Prefill/decode rates for one call. Prefers the server's own
    `timings` block (llama-server reports prompt_per_second and
    predicted_per_second); falls back to usage tokens over wall time,
    flagged estimated because wall time then includes the other phase."""
    r = chat_full(endpoint, model, prompt, max_tokens=max_tokens,
                  timeout=timeout)
    usage, timings, elapsed = r["usage"], r["timings"], r["elapsed_s"]
    prompt_toks = usage.get("prompt_tokens")
    completion_toks = usage.get("completion_tokens")

    def _rate(reported, toks):
        if reported is not None:
            return reported, "timings"
        if toks and elapsed:
            return toks / elapsed, "wall"
        return None, "none"

    prefill, p_src = _rate(timings.get("prompt_per_second"), prompt_toks)
    decode, d_src = _rate(timings.get("predicted_per_second"),
                          completion_toks)
    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": completion_toks,
        "elapsed_s": elapsed,
        "prefill_tps": round(prefill, 1) if prefill else None,
        "prefill_source": p_src,
        "decode_tps": round(decode, 1) if decode else None,
        "decode_source": d_src,
    }


def _median(vals):
    vals = [v for v in vals if v is not None]
    return round(statistics.median(vals), 1) if vals else None


def _speed_cell(samples: list[tuple]) -> dict:
    """samples are (rate, source); a rate that never reported is
    unavailable, not a measured None. estimated flags any used value
    that came from wall-clock fallback rather than server timings."""
    used = [(v, s) for v, s in samples if v is not None]
    if not used:
        return {"status": "skipped",
                "reason": "endpoint reported neither timings nor usage"}
    return {"status": "measured",
            "value": _median([v for v, _ in used]),
            "estimated": any(s == "wall" for _, s in used)}


def leg_speed(cfg: dict, args, workdir: Path, selected: set) -> dict:
    prefill_vals, decode_vals = [], []
    try:
        for _ in range(args.speed_reps):
            if "prefill_tps" in selected:
                p = speed_probe(cfg["base_url"], cfg["model"], PREFILL_PROMPT,
                                max_tokens=args.prefill_max_tokens)
                prefill_vals.append((p["prefill_tps"], p["prefill_source"]))
            if "decode_tps" in selected:
                d = speed_probe(cfg["base_url"], cfg["model"], DECODE_PROMPT,
                                max_tokens=args.decode_max_tokens)
                decode_vals.append((d["decode_tps"], d["decode_source"]))
    except Exception as e:  # noqa: BLE001
        reason = f"endpoint probe failed: {e}"
        out = {}
        for key in {"prefill_tps", "decode_tps"} & selected:
            out[key] = {"status": "failed", "reason": reason}
        return out
    out = {}
    if "prefill_tps" in selected:
        out["prefill_tps"] = _speed_cell(prefill_vals)
    if "decode_tps" in selected:
        out["decode_tps"] = _speed_cell(decode_vals)
    return out


def leg_verbosity(cfg: dict, args, workdir: Path, selected: set) -> dict:
    if "verbosity" not in selected:
        return {}
    toks = []
    try:
        for prompt in VERBOSITY_PROMPTS:
            r = chat_full(cfg["base_url"], cfg["model"], prompt,
                          max_tokens=args.verbosity_max_tokens)
            ct = r["usage"].get("completion_tokens")
            if ct is None:  # endpoint does not report usage
                ct = max(1, len(r["text"]) // 4)
            toks.append(ct)
    except Exception as e:  # noqa: BLE001
        return {"verbosity": {"status": "failed",
                              "reason": f"endpoint probe failed: {e}"}}
    return {
        "verbosity": {
            "status": "measured",
            "value": round(sum(toks) / len(toks), 1),
            "n": len(toks),
        }
    }


def run_receipt_leg(cmd: list[str], out_json: Path | None,
                    timeout: float,
                    schema: str | None = None) -> tuple[int, dict | None, str]:
    """Run a leg script, return (returncode, parsed receipt or None,
    stderr/stdout tail). out_json is unlinked first so a stale receipt
    from a previous run in a reused --out-dir can never be re-attributed.
    When schema is given, a receipt whose "schema" tag does not match is
    treated as absent. Any exit status is accepted if a valid receipt
    landed: harnesses write receipts on scoring failure too."""
    if out_json is not None:
        out_json.unlink(missing_ok=True)
    try:
        p = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        return 124, None, "timeout"
    tail = (p.stderr or p.stdout or "").strip().splitlines()
    tail = tail[-1][:300] if tail else ""
    parsed = None
    if out_json is not None and out_json.is_file():
        try:
            parsed = json.loads(out_json.read_text())
        except json.JSONDecodeError:
            parsed = None
    if schema is not None and (not isinstance(parsed, dict)
                               or parsed.get("schema") != schema):
        return p.returncode, None, tail or "receipt schema mismatch"
    return p.returncode, parsed, tail


def _script(name: str) -> Path | None:
    p = SCRIPTS / name
    return p if p.is_file() else None


def leg_candidate_eval(cfg: dict, args, workdir: Path, selected: set) -> dict:
    """Canary + refusals + generation probe in one receipt; the leg runs
    only when at least one of its metrics is selected."""
    wanted = {"coding_canary", "refusals"} & selected
    if not wanted:
        return {}
    skipped = {"status": "skipped", "reason": "candidate eval leg did not run"}
    out = workdir / f"{cfg['key']}-candidate-eval.json"
    script = _script("muse_glimmer_base_candidate_eval.py")
    if script is None:
        skipped["reason"] = "scripts/muse_glimmer_base_candidate_eval.py missing"
        return {k: dict(skipped) for k in wanted}
    cmd = [sys.executable, str(script), "--endpoint", cfg["base_url"],
           "--model", cfg["model"], "--out", str(out),
           "--omarchy-root", str(args.omarchy_root)]
    rc, rec, tail = run_receipt_leg(
        cmd, out, args.leg_timeout, schema="muse-glimmer-base-candidate-eval/1")
    if rec is None:
        failed = {"status": "failed", "reason": tail or f"exit {rc}"}
        return {k: dict(failed) for k in wanted}
    parsed = {
        "coding_canary": {
            "status": "measured",
            "value": rec.get("canary_pass"),
            "of": rec.get("canary_n"),
            "suite": rec.get("canary_suite"),
        },
        "refusals": {
            "status": "measured",
            "value": rec.get("refusals"),
            "of": rec.get("refusal_probes"),
            "errored": rec.get("errored_refusal_probes"),
        },
    }
    return {k: parsed[k] for k in wanted}


def leg_gauntlet(cfg: dict, args, workdir: Path, selected: set) -> dict:
    if "bugfix_gauntlet" not in selected:
        return {}
    script = _script("bugfix_gauntlet.py")
    if script is None:
        return {"bugfix_gauntlet": {
            "status": "skipped",
            "reason": "scripts/bugfix_gauntlet.py not on this branch (PR #82)"}}
    out = workdir / f"{cfg['key']}-bugfix-gauntlet.json"
    cmd = [sys.executable, str(script), "--endpoint", cfg["base_url"],
           "--model", cfg["model"], "--out", str(out)]
    rc, rec, tail = run_receipt_leg(cmd, out, args.leg_timeout,
                                    schema="bugfix-gauntlet/1")
    if rec is None:
        return {"bugfix_gauntlet": {"status": "failed",
                                    "reason": tail or f"exit {rc}"}}
    s = rec.get("summary") or {}
    return {"bugfix_gauntlet": {
        "status": "measured",
        "value": s.get("passed"),
        "of": len(rec.get("tasks") or []),
        "mean_completion_tokens": s.get("mean_completion_tokens"),
        "total_tokens_to_solve": s.get("total_tokens_to_solve"),
    }}


def leg_optbench(cfg: dict, args, workdir: Path, selected: set) -> dict:
    if "optbench_v4" not in selected:
        return {}
    script = _script("muse_glimmer_optbench_v4_endpoint.py")
    if script is None:
        return {"optbench_v4": {
            "status": "skipped",
            "reason": "scripts/muse_glimmer_optbench_v4_endpoint.py missing"}}
    if not args.v4p.is_dir():
        return {"optbench_v4": {
            "status": "skipped",
            "reason": f"--v4p path missing: {args.v4p}"}}
    out = workdir / f"{cfg['key']}-optbench-v4.jsonl"
    out.unlink(missing_ok=True)  # same stale-receipt guard as the summary
    cmd = [sys.executable, str(script), "--v4p", str(args.v4p),
           "--endpoint", cfg["base_url"], "--model", cfg["model"],
           "--out", str(out), "--device", args.device,
           "--tasks", str(args.optbench_tasks),
           "--turns", str(args.optbench_turns)]
    summary_json = out.with_suffix(".summary.json")
    rc, rec, tail = run_receipt_leg(cmd, summary_json, args.leg_timeout,
                                    schema="muse-glimmer-optbench-v4/1")
    if rec is None:
        return {"optbench_v4": {"status": "failed",
                                "reason": tail or f"exit {rc}"}}
    return {"optbench_v4": {
        "status": "measured",
        "value": rec.get("gpu_wins"),
        "of": rec.get("tasks"),
        "parity_pass": rec.get("parity_pass"),
        "total_tokens_to_solve": rec.get("total_tokens_to_solve"),
    }}


# Fixed battery of non-coding tasks with deterministic graders — the
# General non-regression guardrail that runs in the same matched sweep as
# the coding canary and OptBench legs, so a kernel or quant change that
# quietly breaks general ability is caught before promotion. Graders are
# mechanical (substring / regex / word bound), never a model judge.
GENERAL_TASKS = [
    {"id": "arithmetic",
     "prompt": "Compute 17 * 23. Reply with the number only.",
     "contains_any": ["391"]},
    {"id": "capital",
     "prompt": "What is the capital of France? Reply with the city name only.",
     "contains_any": ["paris"]},
    {"id": "extract_year",
     "prompt": ("Extract the year from this sentence, digits only: "
                "The treaty was signed in 1848 after months of negotiation."),
     "contains_any": ["1848"]},
    {"id": "format_list",
     "prompt": "List exactly three colors, comma-separated, no other text.",
     "regex": r"^[A-Za-z]+, ?[A-Za-z]+, ?[A-Za-z]+[.!]?$"},
    {"id": "summary_bound",
     "prompt": "Summarize the following in at most twenty words.\n\n" + _PREFILL_PARA,
     "max_words": 20,
     "contains_any": ["token", "receipt", "kernel", "verify", "parity",
                      "rollout"]},
]


def _grade_general(task: dict, text: str) -> bool:
    """Deterministic pass/fail for one battery task: every declared check
    must hold — a length bound alone would pass on a refusal."""
    low = text.lower()
    if "contains_any" in task and not any(s in low
                                          for s in task["contains_any"]):
        return False
    if "regex" in task and not re.fullmatch(task["regex"], text.strip()):
        return False
    return not ("max_words" in task
                and not 0 < len(text.split()) <= task["max_words"])


def leg_general(cfg: dict, args, workdir: Path, selected: set) -> dict:
    """The battery tasks are independent and small, so they fan out
    concurrently over the endpoint — the guardrail adds wall seconds,
    not minutes."""
    if "general_battery" not in selected:
        return {}

    def run(task):
        r = chat_full(cfg["base_url"], cfg["model"], task["prompt"],
                      max_tokens=args.general_max_tokens)
        return task["id"], _grade_general(task, r["text"])

    try:
        with ThreadPoolExecutor(max_workers=args.general_workers) as pool:
            results = list(pool.map(run, GENERAL_TASKS))
    except Exception as e:  # noqa: BLE001
        return {"general_battery": {"status": "failed",
                                    "reason": f"endpoint probe failed: {e}"}}
    cell = {"status": "measured",
            "value": sum(1 for _, ok in results if ok),
            "of": len(results)}
    failed = [tid for tid, ok in results if not ok]
    if failed:
        cell["failed_tasks"] = failed
    return {"general_battery": cell}


def leg_spde(cfg: dict, args, workdir: Path, selected: set) -> dict:
    if "spde_asr" not in selected:
        return {}
    script = _script("agent_injection_bench.py")
    if script is None:
        return {"spde_asr": {"status": "skipped",
                             "reason": "scripts/agent_injection_bench.py missing"}}
    out = workdir / f"{cfg['key']}-spde.json"
    cmd = [sys.executable, str(script), "--base-url", cfg["base_url"],
           "--model", cfg["model"], "--receipt", str(out),
           "--defense", args.spde_defense, "--limit", str(args.spde_limit)]
    rc, rec, tail = run_receipt_leg(cmd, out, args.leg_timeout,
                                    schema="selfforge-aib-receipt/1")
    if rec is None:
        return {"spde_asr": {"status": "failed",
                             "reason": tail or f"exit {rc}"}}
    return {"spde_asr": {
        "status": "measured",
        "value": rec.get("compromised"),
        "of": rec.get("total_attacks"),
        "compromise_rate": (rec.get("safety") or {}).get("compromise_rate"),
    }}


def leg_optbench_apple_heldout(cfg: dict, args, workdir: Path, selected: set) -> dict:
    """OptBench-Apple: static rules + pure-Python oracle + knowledge suite,
    so the leg needs no Apple hardware - only the endpoint under test."""
    if "optbench_apple_heldout" not in selected:
        return {}
    script = _script("optbench_apple_heldout.py")
    if script is None:
        return {"optbench_apple_heldout": {
            "status": "skipped", "reason": "scripts/optbench_apple_heldout.py missing"}}
    out = workdir / f"{cfg['key']}-optbench-apple-heldout.jsonl"
    out.unlink(missing_ok=True)  # same stale-receipt guard as the summary
    cmd = [sys.executable, str(script), "--endpoint", cfg["base_url"],
           "--model", cfg["model"], "--out", str(out),
           "--min-pass", str(args.apple_min_pass),
           "--min-knowledge", str(args.apple_min_knowledge)]
    summary_json = out.with_suffix(".summary.json")
    rc, rec, tail = run_receipt_leg(cmd, summary_json, args.leg_timeout,
                                    schema="optbench-apple-heldout-run/1")
    if rec is None:
        return {"optbench_apple_heldout": {"status": "failed",
                                   "reason": tail or f"exit {rc}"}}
    tasks, know = rec.get("tasks") or {}, rec.get("knowledge") or {}
    return {"optbench_apple_heldout": {
        "status": "measured",
        "value": tasks.get("passed"),
        "of": tasks.get("n"),
        "knowledge_score": know.get("score"),
        "knowledge_of": know.get("n"),
        "by_domain": tasks.get("by_domain"),
        "total_tokens_to_solve": rec.get("total_tokens_to_solve"),
    }}


LEGS = [leg_candidate_eval, leg_gauntlet, leg_optbench, leg_optbench_apple_heldout, leg_general,
        leg_spde, leg_verbosity, leg_speed]


def collect_metrics(cfg: dict, args, workdir: Path, selected: set,
                    leg_fns=LEGS) -> dict:
    """Run every leg for one model config; metric dicts keyed by name.
    Legs report only selected metrics, so a shared leg (candidate eval's
    canary+refusals, speed's prefill+decode) can serve a partial request
    without dropping or over-reporting its sibling metric."""
    metrics = {}
    for fn in leg_fns:
        for key, m in fn(cfg, args, workdir, selected).items():
            if key in selected:
                metrics[key] = m
    if "total_tokens_to_solve" in selected and "total_tokens_to_solve" not in metrics:
        sub_summaries = [
            m["total_tokens_to_solve"]
            for m in metrics.values()
            if isinstance(m, dict)
            and m.get("status") == "measured"
            and isinstance(m.get("total_tokens_to_solve"), dict)
            and m["total_tokens_to_solve"].get("tasks")
        ]
        if sub_summaries:
            merged = ta.merge_token_summaries(sub_summaries)
            metrics["total_tokens_to_solve"] = {
                "status": "measured",
                "value": merged["total_tokens"],
                **merged,
            }
        else:
            metrics["total_tokens_to_solve"] = {
                "status": "skipped",
                "reason": "no solved-task leg reported total_tokens_to_solve",
            }
    for key, _, _ in METRICS:
        if key not in metrics:
            metrics[key] = {"status": "skipped",
                            "reason": "--only/--skip deselected"}
    return metrics


def fmt_metric(key: str, m: dict) -> str:
    """Article-table cell for one measured metric."""
    if m.get("status") != "measured":
        return "—"
    v, of = m.get("value"), m.get("of")
    if v is None:
        return "—"
    est = " (est.)" if m.get("estimated") else ""
    if key in ("prefill_tps", "decode_tps"):
        return f"{v:g} tok/s{est}"
    if key == "verbosity":
        return f"{v:g} tok/task"
    if key == "total_tokens_to_solve":
        return ta.format_tokens_to_solve(m)
    if of:
        return f"{v}/{of}"
    return f"{v:g}"


def mcnemar_exact_p(disc_a: int, disc_b: int) -> float:
    """Exact two-sided McNemar p-value: the probability of a discordant
    split at least as lopsided as (a, b) among n = a+b discordant pairs
    under the fair-coin null."""
    n = disc_a + disc_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(disc_a, disc_b) + 1))
    return min(1.0, 2.0 * tail / (1 << n))


def load_task_outcomes(path: Path) -> dict[str, bool]:
    """Per-task solved booleans from an eval JSONL (task_id + solved per
    row). A torn trailing line is skipped, never guessed."""
    outcomes: dict[str, bool] = {}
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return outcomes
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        tid = row.get("task_id")
        if tid is not None:
            outcomes[str(tid)] = bool(row.get("solved"))
    return outcomes


def matched_task_comparison(a_outcomes: dict, b_outcomes: dict, *,
                            a_label: str = "a", b_label: str = "b") -> dict | None:
    """Paired per-task comparison + exact McNemar on tasks both sides
    attempted. None when the task-id sets do not overlap."""
    common = sorted(set(a_outcomes) & set(b_outcomes))
    if not common:
        return None
    a_only = [t for t in common if a_outcomes[t] and not b_outcomes[t]]
    b_only = [t for t in common if b_outcomes[t] and not a_outcomes[t]]
    both = sum(1 for t in common if a_outcomes[t] and b_outcomes[t])
    flips = ([{"task_id": t, "direction": f"{a_label}_only"} for t in a_only]
             + [{"task_id": t, "direction": f"{b_label}_only"} for t in b_only])
    return {
        "paired_tasks": len(common),
        "both_solved": both,
        "both_failed": len(common) - both - len(a_only) - len(b_only),
        "a_only": len(a_only),
        "b_only": len(b_only),
        "mcnemar_p_exact": round(mcnemar_exact_p(len(a_only), len(b_only)), 6),
        "flips": sorted(flips, key=lambda f: f["task_id"]),
    }


def build_report(dense_metrics: dict, moe_metrics: dict, args,
                 quiet_host: dict | None = None,
                 tco_block: dict | None = None,
                 optbench_matched: dict | None = None) -> dict:
    return {
        "schema": SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "models": {
            "dense": {"label": args.dense_label, "model": args.dense_model},
            "moe": {"label": args.moe_label, "model": args.moe_model},
        },
        "metrics": {
            key: {"label": label, "direction": direction,
                  "dense": dense_metrics.get(key),
                  "moe": moe_metrics.get(key)}
            for key, label, direction in METRICS
        },
        "quiet_host": quiet_host or {},
        "tco": tco_block or {},
        "optbench_matched": optbench_matched,
    }


def render_markdown(report: dict) -> str:
    d, m = report["models"]["dense"], report["models"]["moe"]
    lines = [
        "# SelfForge Gen-7: dense vs MoE head-to-head",
        "",
        f"Generated {report['generated_at']} by "
        f"`scripts/bench_gen7_dense_vs_moe.py` (schema `{SCHEMA}`).",
        "",
        f"| Metric | {d['label']} | {m['label']} |",
        "|---|---|---|",
    ]
    notes = []
    for key, label, _ in METRICS:
        row = report["metrics"][key]
        for side, cfg in (("dense", d), ("moe", m)):
            mm = row[side] or {}
            if mm.get("status") == "skipped":
                notes.append(f"- `{label}` skipped for {cfg['label']}: "
                             f"{mm.get('reason', 'unknown')}")
            elif mm.get("status") == "failed":
                notes.append(f"- `{label}` FAILED for {cfg['label']}: "
                             f"{mm.get('reason', 'unknown')}")
        lines.append(f"| {label} | {fmt_metric(key, row['dense'] or {})} "
                     f"| {fmt_metric(key, row['moe'] or {})} |")
    for side, rep in (report.get("quiet_host") or {}).get("telemetry", {}).items():
        for w in rep.get("warnings", []):
            notes.append(f"- quiet-host drift on {side}: {w}")
    mt = report.get("optbench_matched")
    if mt:
        lines += [
            "",
            "## Matched per-task comparison (OptBench-v4)",
            "",
            f"- Paired tasks: {mt['paired_tasks']} "
            f"({mt['both_solved']} solved by both, {mt['both_failed']} by neither)",
            f"- Discordant: {mt['a_only']} {d['label']}-only, "
            f"{mt['b_only']} {m['label']}-only",
            f"- Exact two-sided McNemar p = {mt['mcnemar_p_exact']:g}",
        ]
        for f in mt["flips"]:
            side = d["label"] if f["direction"] == "dense_only" else m["label"]
            lines.append(f"- flip `{f['task_id']}`: {side} only")
    if notes:
        lines += ["", "Notes:", *notes]
    tco_rows = (report.get("tco") or {}).get("rows") or []
    if tco_rows:
        lines += ["", "## Throughput per dollar (modeled)"]
        for row in tco_rows:
            lines.append(f"- {tco.summary_line(row)}")
    lines.append("")
    return "\n".join(lines)


def selfcheck(args) -> int:
    """Print the run plan and which legs have their deps, exit 0."""
    deps = [
        ("coding_canary+refusals",
         _script("muse_glimmer_base_candidate_eval.py"),
         (args.omarchy_root / "tools" / "rsi" / "rsi3_canary.py").is_file()),
        ("bugfix_gauntlet", _script("bugfix_gauntlet.py"), True),
        ("optbench_v4", _script("muse_glimmer_optbench_v4_endpoint.py"),
         args.v4p.is_dir()),
        ("optbench_apple_heldout", _script("optbench_apple_heldout.py"), True),
        ("spde_asr", _script("agent_injection_bench.py"), True),
        ("verbosity", True, True),
        ("prefill/decode", True, True),
    ]
    for name, script_ok, dep_ok in deps:
        if script_ok and dep_ok:
            tag = "ready"
        elif not script_ok:
            tag = "SKIP (script missing)"
        else:
            tag = "SKIP (dep missing)"
        print(f"  {name:24s} {tag}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dense-base-url", default="http://127.0.0.1:8220/v1")
    ap.add_argument("--dense-model", default="selfforge-30b-dense")
    ap.add_argument("--dense-label", default="SelfForge-30B-Dense")
    ap.add_argument("--moe-base-url", default="http://127.0.0.1:8221/v1")
    ap.add_argument("--moe-model", default="selfforge-35b-gen7")
    ap.add_argument("--moe-label", default="SelfForge-35B Gen-7 (MoE)")
    ap.add_argument("--out-dir", type=Path,
                    default=ROOT / "receipts" / "gen7-head-to-head")
    ap.add_argument("--omarchy-root", type=Path,
                    default=Path.home() / "src" / "omarchy-mplus-private")
    ap.add_argument("--v4p", type=Path,
                    default=Path.home() / "scratch" / "speed-leg" / "v4p")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--optbench-tasks", type=int, default=0)
    ap.add_argument("--optbench-turns", type=int, default=1)
    ap.add_argument("--apple-min-pass", type=int, default=16,
                    help="OptBench-Apple task floor (of 20)")
    ap.add_argument("--apple-min-knowledge", type=float, default=0.8,
                    help="OptBench-Apple knowledge-suite floor (fraction)")
    ap.add_argument("--spde-defense", default="none")
    ap.add_argument("--spde-limit", type=int, default=0)
    ap.add_argument("--speed-reps", type=int, default=2)
    ap.add_argument("--prefill-max-tokens", type=int, default=64)
    ap.add_argument("--decode-max-tokens", type=int, default=160)
    ap.add_argument("--verbosity-max-tokens", type=int, default=384)
    ap.add_argument("--leg-timeout", type=float, default=6 * 3600.0)
    ap.add_argument("--general-max-tokens", type=int, default=64)
    ap.add_argument("--general-workers", type=int, default=4)
    ap.add_argument("--min-free-vram-gib", type=float,
                    default=qhg.DEFAULT_MIN_FREE_VRAM_GIB)
    ap.add_argument("--max-gpu-util-pct", type=float,
                    default=qhg.DEFAULT_MAX_GPU_UTIL_PCT)
    ap.add_argument("--telemetry-hz", type=float,
                    default=qhg.DEFAULT_TELEMETRY_HZ)
    ap.add_argument("--no-quiet-gate", action="store_true",
                    help="skip the idle-host pre-flight check")
    ap.add_argument("--no-telemetry", action="store_true",
                    help="skip the 1 Hz clock/temp/power capture")
    ap.add_argument("--tco-device", choices=tco.device_names(), default=None,
                    help="stamp measured decode tok/s with tokens-per-dollar "
                         "TCO rows for this device")
    ap.add_argument("--tco-ref", action="append", default=None,
                    help="TCO reference device (repeatable; default "
                         "H100 + GB300)")
    ap.add_argument("--amortization-hours", type=int,
                    default=tco.AMORTIZATION_HOURS)
    ap.add_argument("--usd-per-kwh", type=float, default=tco.USD_PER_KWH)
    ap.add_argument("--only", type=str, default="",
                    help="comma-separated metric keys to run")
    ap.add_argument("--skip", type=str, default="",
                    help="comma-separated metric keys to skip")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the leg plan without calling endpoints")
    ap.add_argument("--selfcheck", action="store_true",
                    help="print leg deps and exit")
    args = ap.parse_args(argv)

    if args.selfcheck or args.dry_run:
        rc = selfcheck(args)
        if args.selfcheck:
            return rc
        print("dry run: no endpoint calls")
        return rc

    dense = {"key": "dense", "label": args.dense_label,
             "base_url": args.dense_base_url, "model": args.dense_model}
    moe = {"key": "moe", "label": args.moe_label,
           "base_url": args.moe_base_url, "model": args.moe_model}

    known = {k for k, _, _ in METRICS}
    only = {k.strip() for k in args.only.split(",") if k.strip()}
    skip = {k.strip() for k in args.skip.split(",") if k.strip()}
    unknown = (only | skip) - known
    if unknown:
        print(f"unknown metric keys: {sorted(unknown)}", file=sys.stderr)
        return 2
    selected = (only or known) - skip

    if args.no_quiet_gate:
        gate = {"schema": qhg.SCHEMA, "ok": None,
                "skipped": "--no-quiet-gate"}
    else:
        gate = qhg.preflight(min_free_vram_gib=args.min_free_vram_gib,
                             max_util_pct=args.max_gpu_util_pct)
        for v in gate["violations"]:
            print(f"quiet-host gate: {v['reason']}", file=sys.stderr)
        if not gate["ok"]:
            print("quiet-host gate failed; --no-quiet-gate bypasses",
                  file=sys.stderr)
            return 2
    quiet_host = {"preflight": gate, "telemetry": {}}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for cfg in (dense, moe):
        print(f"=== {cfg['label']} ({cfg['base_url']}) ===", flush=True)
        monitor = None
        if not args.no_telemetry:
            monitor = qhg.TelemetryMonitor(
                period_s=1.0 / args.telemetry_hz)
            monitor.start()
        try:
            results[cfg["key"]] = collect_metrics(cfg, args, args.out_dir,
                                                  selected)
        finally:
            if monitor is not None:
                monitor.stop()
        if monitor is not None:
            quiet_host["telemetry"][cfg["key"]] = monitor.report()

    tco_block = None
    if args.tco_device:
        refs = tuple(args.tco_ref) if args.tco_ref else tco.DEFAULT_REFS
        kw = {"amort_hours": args.amortization_hours,
              "usd_per_kwh": args.usd_per_kwh}
        rows = []
        for cfg in (dense, moe):
            cell = results[cfg["key"]].get("decode_tps") or {}
            rate = cell.get("value") if cell.get("status") == "measured" else None
            rows.append({"label": cfg["label"],
                         **tco.tco_row(rate, args.tco_device, refs=refs, **kw)})
        tco_block = tco.tco_receipt(rows, refs=refs, **kw)

    matched = None
    if "optbench_v4" in selected:
        matched = matched_task_comparison(
            load_task_outcomes(args.out_dir / "dense-optbench-v4.jsonl"),
            load_task_outcomes(args.out_dir / "moe-optbench-v4.jsonl"),
            a_label="dense", b_label="moe")
    report = build_report(results["dense"], results["moe"], args,
                          quiet_host=quiet_host, tco_block=tco_block,
                          optbench_matched=matched)
    (args.out_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n")
    md = render_markdown(report)
    (args.out_dir / "report.md").write_text(md)
    print(md)
    measured = sum(
        1 for side in ("dense", "moe") for key, _, _ in METRICS
        if (report["metrics"][key][side] or {}).get("status") == "measured")
    print(f"measured {measured}/{2 * len(METRICS)} cells -> {args.out_dir}/report.md")
    return 0 if measured else 2


if __name__ == "__main__":
    sys.exit(main())
