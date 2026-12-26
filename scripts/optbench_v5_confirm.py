#!/usr/bin/env python3
"""OptBench-v5 + general-battery holdout confirmation runner (Joshua #15615, #15805).

Single-shot promotion decision for a candidate (e.g. ``ties_80_20_d35``)
against the Gen-6 flagship on tasks neither model has seen:

* **optbench_v5 leg** — the held-out task list. Production use loads the
  off-repo private confirmation manifest
  (``--private-manifest FILE --expected-sha256 HEX``;
  ``optbench_v5.load_private_confirm_manifest`` enforces the v5-cfm-* /
  no-public-overlap firewall). ``--source public --holdout-n N`` instead
  takes the deterministic LAST-N tail of the public split via
  ``optbench_slice.serve_slice`` — for a wiring dry-run only, since the
  public tail is not held out.
  Each task is graded by ``optbench_v5.verify_v5_pair`` (torch, deferred
  import): ``--timing-iters 0`` is parity-only, a positive count adds the
  ABBA timing leg and enforces ``task.min_speedup``.
* **general leg** — a heldout-style JSONL of ``{"eval_id","prompt","expect"}``
  rows graded by a judge endpoint at temperature 0, identical prompts and
  judge on both sides (the ``eval_heldout.py`` battery contract).
* **optbench_apple_heldout leg** (``--apple-leg``) — the OptBench-Apple held-out
  Apple Silicon held-out split (``optbench_apple_heldout``): 20 Metal/MLX, Honeykrisp/Borealis
  GLSL and ANE/Core ML tasks plus 24 architecture knowledge items, graded by
  static rules and a pure-Python oracle on any host (#15978). Paired per task
  and knowledge item like the other legs; the leg's own floors (tasks >=
  ``--apple-min-pass`` of 20, knowledge >= ``--apple-min-knowledge``) are
  folded into the decision.

Every leg pairs rows by task/eval id and decides promotion on:

  1. **coverage** — candidate and baseline answered the same N tasks;
     ``--expect-n N`` (e.g. 110) pins the expected battery size;
  2. **floor** — candidate passes at least ``--min-pass`` tasks (e.g. 99);
  3. **significance** — exact two-sided McNemar over discordant pairs
     (``winners_curse.mcnemar_exact_two_sided``) beats ``--alpha``.

Promotion requires all three per leg — a candidate that merely ties the
flagship on the held-out set does not promote. Every gate is reported
per-leg and overall; nothing silently substitutes a pass.

Receipts: ``<out-dir>/<model>-optbench.jsonl`` and ``-general.jsonl`` per
model plus ``confirm-report.json`` (schema ``optbench-v5-confirm/1``) and
``confirm-report.md``.

Usage:
    python3 scripts/optbench_v5_confirm.py \
        --candidate-endpoint http://127.0.0.1:8220/v1 --candidate-model ties_80_20_d35 \
        --baseline-endpoint http://127.0.0.1:8221/v1 --baseline-model selfforge-gen6-flagship \
        --private-manifest /secure/optbench-v5-confirm.json \
        --expected-sha256 <manifest sha> \
        --general-battery heldout.jsonl \
        --judge-endpoint http://127.0.0.1:8091/v1 --judge-model qwen3.8-27b \
        --expect-n 110 --min-pass 99 \
        --out-dir receipts/v5-confirm-ties
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_artifacts import atomic_text, atomic_texts  # noqa: E402
import eval_heldout  # noqa: E402
import optbench_slice  # noqa: E402
import optbench_v5 as v5  # noqa: E402
import optbench_v5_eval as v5eval  # noqa: E402
import winners_curse as wc  # noqa: E402

SCHEMA = "optbench-v5-confirm/1"
DEFAULT_ALPHA = 0.05


# ---------------------------------------------------------------------------
# Task / battery selection
# ---------------------------------------------------------------------------

def load_confirm_tasks(args) -> tuple[list[v5.TaskV5], dict[str, Any]]:
    """The held-out task list for the optbench leg plus provenance meta."""
    if args.private_manifest:
        m = v5.load_private_confirm_manifest(
            args.private_manifest,
            expected_sha256=args.expected_sha256 or None,
            min_private_tasks=args.min_private_tasks,
        )
        return list(m.tasks), {
            "source": "private_confirm",
            "manifest": str(m.manifest_path),
            "manifest_sha256": m.manifest_sha256,
            "version": m.version,
            "tiers": list(m.tiers_covered),
        }
    public = v5.load_tasks_v5()
    tasks = optbench_slice.serve_slice(public, args.holdout_n, "validation")
    return tasks, {
        "source": "public_tail_dry_run",
        "holdout_n": args.holdout_n,
        "warning": "public tail slice is not held out — wiring dry-run only",
        "tasks_total": len(public),
    }


def load_general_battery(path: str | Path) -> list[dict[str, Any]]:
    """heldout.jsonl battery rows: {eval_id, prompt, expect}."""
    evals = []
    for ln in Path(path).read_text().splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        for key in ("eval_id", "prompt", "expect"):
            if key not in row:
                raise ValueError(f"battery row missing {key!r}: {row!r}")
        evals.append({"eval_id": row["eval_id"], "prompt": row["prompt"],
                      "expect": row["expect"]})
    if not evals:
        raise ValueError(f"general battery {path} has no rows")
    return evals


# ---------------------------------------------------------------------------
# Pairing + decision (pure)
# ---------------------------------------------------------------------------

def _pass_map(rows: Sequence[Mapping[str, Any]], key_field: str) -> dict[Any, bool]:
    out = {}
    for r in rows:
        k = r.get(key_field)
        if k is None:
            continue
        passed = r.get("solved") if "solved" in r else r.get("pass")
        out[k] = bool(passed)
    return out


def paired_rows(
    cand_rows: Sequence[Mapping[str, Any]],
    base_rows: Sequence[Mapping[str, Any]],
    key_field: str,
) -> tuple[int, int, int, int]:
    """(n_shared, b, c, unpaired) over rows pairable by `key_field`.

    b = candidate-only passes, c = baseline-only passes (the McNemar
    discordant counts). Rows missing the key or present on one side only
    are counted in `unpaired`, never silently dropped.
    """
    cand, base = _pass_map(cand_rows, key_field), _pass_map(base_rows, key_field)
    shared = cand.keys() & base.keys()
    b = sum(1 for k in shared if cand[k] and not base[k])
    c = sum(1 for k in shared if base[k] and not cand[k])
    unpaired = len(cand.keys() ^ base.keys())
    return len(shared), b, c, unpaired


def confirm_decision(
    cand_rows: Sequence[Mapping[str, Any]],
    base_rows: Sequence[Mapping[str, Any]],
    key_field: str,
    *,
    expect_n: int = 0,
    min_pass: int = 0,
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, Any]:
    """The three-gate promotion decision for one leg.

    Returns the full receipt: counts, discordants, exact McNemar p, each
    gate's verdict, and the reasons that failed.
    """
    n, b, c, unpaired = paired_rows(cand_rows, base_rows, key_field)
    cand_pass = sum(1 for v in _pass_map(cand_rows, key_field).values() if v)
    base_pass = sum(1 for v in _pass_map(base_rows, key_field).values() if v)
    p = wc.mcnemar_exact_two_sided(b, c)

    reasons = []
    coverage_ok = unpaired == 0 and n > 0
    if unpaired:
        reasons.append(f"{unpaired} task ids answered by only one model")
    if not n:
        reasons.append("no shared task ids between the two result sets")
    if expect_n:
        coverage_ok = coverage_ok and n == expect_n
        if n != expect_n:
            reasons.append(f"paired n={n} != expected {expect_n}")
    floor_ok = cand_pass >= min_pass if min_pass else True
    if min_pass and not floor_ok:
        reasons.append(f"candidate passed {cand_pass}/{n} < floor {min_pass}")
    significant = p <= alpha
    direction_ok = b > c
    if not significant:
        reasons.append(f"McNemar p={p:.4g} > alpha {alpha} "
                       f"(b={b} cand-only, c={c} base-only discordants)")
    elif not direction_ok:
        reasons.append(f"McNemar direction wrong: b={b} cand-only <= c={c} "
                       "base-only discordants — a significant loss never promotes")
    return {
        "ok": coverage_ok and floor_ok and significant and direction_ok,
        "coverage_ok": coverage_ok,
        "floor_ok": floor_ok,
        "significant": significant,
        "direction_ok": direction_ok,
        "n_paired": n,
        "unpaired": unpaired,
        "expect_n": expect_n or None,
        "cand_pass": cand_pass,
        "base_pass": base_pass,
        "b_cand_only": b,
        "c_base_only": c,
        "mcnemar_p": p,
        "alpha": alpha,
        "min_pass": min_pass,
        "reasons": reasons,
    }


# ---------------------------------------------------------------------------
# Drivers (one pass over the battery per model)
# ---------------------------------------------------------------------------

def run_optbench_leg(
    tasks: Sequence[v5.TaskV5],
    endpoint: str,
    model: str,
    out_path: Path,
    *,
    device: str,
    timing_iters: int,
    turns: int,
    max_tokens: int,
    verify_timeout_s: float = v5.DEFAULT_VERIFY_TIMEOUT_S,
    chat_fn=None,
    verify_fn=None,
) -> list[dict[str, Any]]:
    """Every confirm task through one endpoint; publish rows after the leg completes.

    ``chat_fn``/``verify_fn`` default to the HTTP chat + ``verify_v5_pair``
    pair; tests inject fakes instead of endpoints.
    """
    if chat_fn is None:
        def chat_fn(messages, toks):
            return v5eval.chat_with_usage(endpoint, model, messages, toks)
    if verify_fn is None:
        def verify_fn(src, task):
            return v5.verify_v5_pair(
                src, task, device=device, timing_iters=timing_iters, timeout_s=verify_timeout_s,
                min_speedup=task.min_speedup if timing_iters else 0.0)

    rows = []
    with atomic_text(out_path) as out:
        for i, task in enumerate(tasks):
            row = v5eval.run_task_eval(task, chat_fn, verify_fn,
                                       turns=turns, max_tokens=max_tokens)
            rows.append(row)
            out.write(json.dumps(row) + "\n")
            out.flush()
            solved = sum(1 for r in rows if r["solved"])
            print(f"  [{model} optbench {i + 1}/{len(tasks)}] {task.task_id} "
                  f"{row['verdict']} solved={solved}", flush=True)
    return rows


def run_general_leg(
    evals: Sequence[Mapping[str, Any]],
    endpoint: str,
    model: str,
    judge_endpoint: str,
    judge_model: str,
    out_path: Path,
    *,
    gen_key: str = "",
    judge_key: str = "",
    gen_fn=None,
    judge_fn=None,
) -> list[dict[str, Any]]:
    """heldout-style battery through one endpoint, judge-graded.

    ``gen_fn(prompt) -> (answer, TokenSample, gen_s)`` and
    ``judge_fn(prompt, expect, answer) -> bool`` default to the HTTP pair;
    tests inject fakes instead of endpoints.
    """
    if gen_fn is None:
        def gen_fn(prompt):
            return eval_heldout.chat_with_usage(
                endpoint, model, prompt, max_tokens=1024, key=gen_key)
    if judge_fn is None:
        def judge_fn(prompt, expect, answer):
            return eval_heldout.judge(
                judge_endpoint, judge_model, prompt, expect, answer,
                key=judge_key)
    rows = []
    with atomic_text(out_path) as out:
        for i, ev in enumerate(evals):
            t0 = time.monotonic()
            try:
                ans, sample, _ = gen_fn(ev["prompt"])
            except Exception as e:  # noqa: BLE001
                ans = f"<generation error: {e}>"
                sample = None
            ok = judge_fn(ev["prompt"], ev["expect"], ans)
            rows.append({
                "eval_id": ev["eval_id"], "pass": ok, "answer": ans,
                "total_tokens": sample.total_tokens if sample else 0,
                "tokens_estimated": sample.estimated if sample else True,
                "wall_s": round(time.monotonic() - t0, 3),
            })
            out.write(json.dumps(rows[-1]) + "\n")
            out.flush()
            passed = sum(1 for r in rows if r["pass"])
            print(f"  [{model} general {i + 1}/{len(evals)}] {ev['eval_id']} "
                  f"pass={passed}", flush=True)
    return rows


def run_apple_confirm_leg(
    candidate_endpoint: str, candidate_model: str,
    baseline_endpoint: str, baseline_model: str,
    out_dir: Path, *, alpha: float = DEFAULT_ALPHA,
    min_pass: int | None = None, min_knowledge: float | None = None,
    live_runner=None, cand_chat_fn=None, base_chat_fn=None,
) -> dict[str, Any]:
    """Drive both endpoints through OptBench-Apple and decide promotion.

    Rows pair on ``task_id`` (20 tasks + 24 knowledge items = 44 pairs). The
    McNemar decision carries no floor of its own; the leg's own floors
    (tasks >= min_pass of 20, knowledge >= min_knowledge) are folded in so a
    candidate cannot promote on a paired tie with a sub-floor score."""
    import optbench_apple_heldout as apple

    kw = {"min_pass": min_pass, "min_knowledge": min_knowledge}
    kw = {k: v for k, v in kw.items() if v is not None}
    cand = apple.run_apple_leg(candidate_endpoint, candidate_model,
                               out_dir / "cand-optbench-apple-heldout.jsonl",
                               live_runner=live_runner, chat_fn=cand_chat_fn, **kw)
    base = apple.run_apple_leg(baseline_endpoint, baseline_model,
                               out_dir / "base-optbench-apple-heldout.jsonl",
                               live_runner=live_runner, chat_fn=base_chat_fn, **kw)
    decision = confirm_decision(cand["rows"], base["rows"], "task_id",
                                expect_n=apple.N_TASKS + apple.N_KNOWLEDGE,
                                min_pass=0, alpha=alpha)
    floor = cand["summary"]["floor"]
    decision["apple_floor"] = floor
    decision["knowledge"] = cand["summary"]["knowledge"]
    if not floor["ok"]:
        reasons = list(decision["reasons"])
        if not floor["tasks_ok"]:
            reasons.append(f"optbench_apple_heldout tasks {cand['summary']['tasks']['passed']}/"
                           f"{cand['summary']['tasks']['n']} below floor {floor['min_pass']}")
        if not floor["knowledge_ok"]:
            reasons.append(f"optbench_apple_heldout knowledge {cand['summary']['knowledge'].get('score')}"
                           f" below floor {floor['min_knowledge']}")
        decision["reasons"] = reasons
        decision["ok"] = False
    return {"decision": decision,
            "meta": {"tasks": cand["summary"]["tasks"],
                     "knowledge": cand["summary"]["knowledge"]}}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def build_report(
    legs: Mapping[str, Mapping[str, Any]],
    *,
    candidate_model: str,
    baseline_model: str,
    meta: Mapping[str, Any],
) -> dict[str, Any]:
    verdicts = {name: leg["decision"] for name, leg in legs.items()}
    promoted = all(d["ok"] for d in verdicts.values())
    return {
        "schema": SCHEMA,
        "candidate_model": candidate_model,
        "baseline_model": baseline_model,
        "promoted": promoted,
        "legs": verdicts,
        "meta": dict(meta),
    }


def report_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        f"# OptBench-v5 holdout confirmation — {report['candidate_model']} "
        f"vs {report['baseline_model']}",
        "",
        f"**Promoted: {'YES' if report['promoted'] else 'NO'}**",
        "",
        "| leg | n | cand pass | base pass | b (cand-only) | c (base-only) "
        "| McNemar p | verdict |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, d in report["legs"].items():
        lines.append(
            f"| {name} | {d['n_paired']} | {d['cand_pass']} | {d['base_pass']} "
            f"| {d['b_cand_only']} | {d['c_base_only']} | {d['mcnemar_p']:.4g} "
            f"| {'PASS' if d['ok'] else 'FAIL'} |")
    for name, d in report["legs"].items():
        for reason in d["reasons"]:
            lines.append(f"- {name}: {reason}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="OptBench-v5 + general-battery holdout confirmation (#15615, #15805)")
    ap.add_argument("--candidate-endpoint", required=True)
    ap.add_argument("--candidate-model", required=True)
    ap.add_argument("--baseline-endpoint", required=True)
    ap.add_argument("--baseline-model", required=True)
    ap.add_argument("--private-manifest",
                    help="off-repo optbench-v5-private-confirm manifest (production path)")
    ap.add_argument("--expected-sha256", default="",
                    help="pinned sha256 of the private manifest")
    ap.add_argument("--min-private-tasks", type=int, default=15)
    ap.add_argument("--source", choices=["public"], default=None,
                    help="dry-run task source: the public split's last --holdout-n rows")
    ap.add_argument("--holdout-n", type=int, default=110)
    ap.add_argument("--general-battery",
                    help="heldout.jsonl of {eval_id,prompt,expect} rows")
    ap.add_argument("--judge-endpoint")
    ap.add_argument("--judge-model")
    ap.add_argument("--gen-key", default="")
    ap.add_argument("--judge-key", default="")
    ap.add_argument("--expect-n", type=int, default=110,
                    help="expected paired task count (0 = unpinned)")
    ap.add_argument("--min-pass", type=int, default=99,
                    help="candidate pass floor on paired tasks")
    ap.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--timing-iters", type=int, default=0,
                    help="ABBA timing iterations (0 = parity only)")
    ap.add_argument("--verify-timeout", type=v5.parse_verify_timeout, default=v5.DEFAULT_VERIFY_TIMEOUT_S,
                    help="max seconds for each verification subprocess (default: %(default)s)")
    ap.add_argument("--turns", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--apple-leg", action="store_true",
                    help="also run the OptBench-Apple held-out leg (#15978)")
    ap.add_argument("--apple-min-pass", type=int, default=None,
                    help="OptBench-Apple held-out task floor (default: optbench_apple_heldout.DEFAULT_MIN_PASS)")
    ap.add_argument("--apple-min-knowledge", type=float, default=None,
                    help="OptBench-Apple held-out knowledge floor (default: optbench_apple_heldout.DEFAULT_MIN_KNOWLEDGE)")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    if not args.private_manifest and not args.source and not args.apple_leg:
        ap.error("name --private-manifest FILE, --source public for a "
                 "public-tail dry-run, or --apple-leg")

    # Confirmation receipts identify a side, not a possibly shared served model name.
    for name in ("confirm-report.json", "confirm-report.md", *(
        f"{role}-{leg}{suffix}"
        for role in ("cand", "base")
        for leg, suffix in (("optbench", ".jsonl"), ("general", ".jsonl"),
                            ("optbench-apple-heldout", ".jsonl"), ("optbench-apple-heldout", ".summary.json"))
    )):
        path = args.out_dir / name
        if path.exists() or path.is_symlink():
            ap.error(f"{path} already exists; choose a fresh --out-dir for confirmation")

    legs: dict[str, dict[str, Any]] = {}
    if args.private_manifest or args.source:
        tasks, task_meta = load_confirm_tasks(args)
        cand_rows = run_optbench_leg(
            tasks, args.candidate_endpoint, args.candidate_model,
            args.out_dir / "cand-optbench.jsonl",
            device=args.device, timing_iters=args.timing_iters, verify_timeout_s=args.verify_timeout,
            turns=args.turns, max_tokens=args.max_tokens)
        base_rows = run_optbench_leg(
            tasks, args.baseline_endpoint, args.baseline_model,
            args.out_dir / "base-optbench.jsonl",
            device=args.device, timing_iters=args.timing_iters, verify_timeout_s=args.verify_timeout,
            turns=args.turns, max_tokens=args.max_tokens)
        legs["optbench_v5"] = {
            "decision": confirm_decision(
                cand_rows, base_rows, "task_id",
                expect_n=args.expect_n,
                min_pass=args.min_pass, alpha=args.alpha),
            "meta": task_meta,
        }

    if args.apple_leg:
        legs["optbench_apple_heldout"] = run_apple_confirm_leg(
            args.candidate_endpoint, args.candidate_model,
            args.baseline_endpoint, args.baseline_model, args.out_dir,
            alpha=args.alpha, min_pass=args.apple_min_pass,
            min_knowledge=args.apple_min_knowledge)

    if args.general_battery:
        if not (args.judge_endpoint and args.judge_model):
            ap.error("--general-battery needs --judge-endpoint and --judge-model")
        evals = load_general_battery(args.general_battery)
        cand_g = run_general_leg(
            evals, args.candidate_endpoint, args.candidate_model,
            args.judge_endpoint, args.judge_model,
            args.out_dir / "cand-general.jsonl",
            gen_key=args.gen_key, judge_key=args.judge_key)
        base_g = run_general_leg(
            evals, args.baseline_endpoint, args.baseline_model,
            args.judge_endpoint, args.judge_model,
            args.out_dir / "base-general.jsonl",
            gen_key=args.gen_key, judge_key=args.judge_key)
        legs["general"] = {
            "decision": confirm_decision(
                cand_g, base_g, "eval_id",
                expect_n=args.expect_n, min_pass=args.min_pass,
                alpha=args.alpha),
            "meta": {"battery": str(args.general_battery), "rows": len(evals)},
        }

    report = build_report(legs, candidate_model=args.candidate_model,
                          baseline_model=args.baseline_model,
                          meta={"device": args.device,
                                "timing_iters": args.timing_iters,
                                "verify_timeout_s": args.verify_timeout,
                                "turns": args.turns})
    with atomic_texts(args.out_dir / "confirm-report.md", args.out_dir / "confirm-report.json") as (out_md, out_json):
        out_json.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
        out_md.write(report_markdown(report))
    print(json.dumps({"promoted": report["promoted"],
                      "legs": {k: v["ok"] for k, v in report["legs"].items()}},
                     indent=2))
    return 0 if report["promoted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
