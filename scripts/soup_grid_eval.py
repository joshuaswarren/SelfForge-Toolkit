#!/usr/bin/env python3
"""End-to-end Gen-7 MoE soup-grid evaluator: every adapter vs OptBench-v4 +
Coding Canary-50 + held-out Python BPB, with the strict zero-regression gate.

``adapter_soup_lab.py --build-grid-only`` materializes a candidate grid on CPU
(TIES, DARE-TIES, Breadcrumbs, SLERP, Curvature-DWM, Uniform, Layer-Typed) as
``<grid-dir>/<name>/`` adapter dirs plus ``sweep_manifest.json``. This runner
closes the loop: it drives a real eval harness per adapter per leg, merges the
legs into one metrics row, applies the same zero-regression promotion gate the
in-process sweep uses, and writes a JSON receipt + Markdown comparison table.

Leg contract (mirrors ``run_receipt_leg`` in bench_gen7_dense_vs_moe.py):
each ``--<leg>-cmd`` is a shell template expanded with ``{adapter_dir}``,
``{name}``, ``{method}``, ``{workdir}``, and ``{out}``. When ``{out}`` appears
in the template the leg must write its metrics JSON there (receipt style —
stale receipts are unlinked first); otherwise the last non-empty stdout line
must be the metrics JSON. A leg's metrics map carries the canonical metric
(aliases accepted), plus optional ``total_tokens_to_solve`` (an
``aggregate_tokens_to_solve`` dict or a flat number) and flat token counts:

  optbench leg -> ``optbench_v4``  (alias ``gpu_wins``; higher is better)
  canary leg   -> ``coding_canary`` (alias ``canary_pass``; higher is better)
  bpb leg      -> ``python_bpb``   (alias ``bpb``; lower is better)

Per-adapter ``wall_clock_s`` is the runner-measured sum of leg wall times;
``tok_per_s`` is completion tokens over generation time
(``effective_solve_tps``), falling back to completion-over-wall. The gate is
fail-closed: a missing/failed leg or a non-finite metric makes the adapter
INCOMPLETE — never ELIGIBLE.

Gate semantics match ``adapter_soup_lab.evaluate_promotion_gate``: a candidate
is ELIGIBLE only when it strictly beats the incumbent on the primary metric
AND regresses on zero guard metrics against incumbent (and SFT when given).

Every report row carries two unified accounting columns (#15595/#15800):
``tok/solved`` is ``total_tokens`` over solved tasks from the merged
``total_tokens_to_solve`` block, and ``TCO x`` is the SemiAnalysis-style
throughput-per-dollar multiplier versus the incumbent (``tco_multiplier``) —
tok/s per machine-hour cost, normalized so baseline is 1.0. A metrics row may
carry ``cost_per_h`` (USD/machine-hour); absent it, the incumbent's cost is
assumed, making the multiplier a pure throughput ratio on equal hardware.

Usage:
    python3 scripts/soup_grid_eval.py \
        --grid-dir /tmp/gen7-soup-grid \
        --incumbent-metrics incumbent.json \
        --optbench-cmd 'python3 eval_optbench.py --adapter {adapter_dir} --out {out}' \
        --canary-cmd  'python3 eval_canary.py  --adapter {adapter_dir} --out {out}' \
        --bpb-cmd     'python3 eval_bpb.py     --adapter {adapter_dir} --out {out}' \
        --out-md leaderboard.md --out-json grid_eval.json
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import token_accounting as ta  # noqa: E402

SCHEMA = "soup-grid-eval/1"

# (flag name, canonical metric, direction, accepted receipt aliases)
LEG_SPECS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("optbench", "optbench_v4", "higher", ("optbench_v4", "gpu_wins")),
    ("canary", "coding_canary", "higher", ("coding_canary", "canary_pass")),
    ("bpb", "python_bpb", "lower", ("python_bpb", "bpb")),
)

DEFAULT_PRIMARY_METRIC = ("optbench_v4", "higher")
DEFAULT_GUARD_METRICS: dict[str, str] = {
    "python_bpb": "lower",
    "coding_canary": "higher",
}

_TOKEN_FLAT_KEYS = ("prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens")


# ---------------------------------------------------------------------------
# Grid discovery
# ---------------------------------------------------------------------------

def discover_adapters(grid_dir: Path, adapter_glob: str = "*") -> list[dict[str, Any]]:
    """Return [{name, method, adapter_dir}] for every candidate in the grid.

    ``sweep_manifest.json`` (written by ``adapter_soup_lab --build-grid-only``)
    supplies canonical names/methods; otherwise every immediate subdirectory
    matching ``adapter_glob`` is a candidate named after the dir.
    """
    if not grid_dir.is_dir():
        raise FileNotFoundError(f"--grid-dir not found: {grid_dir}")
    manifest_path = grid_dir / "sweep_manifest.json"
    adapters: list[dict[str, Any]] = []
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{manifest_path}: invalid JSON ({exc.msg})") from exc
        if not isinstance(manifest, list):
            raise ValueError(f"{manifest_path}: expected a list of adapter entries, "
                             f"got {type(manifest).__name__}")
        for n, entry in enumerate(manifest, 1):
            if not isinstance(entry, dict) or not isinstance(entry.get("adapter_dir"), str) \
                    or not entry["adapter_dir"]:
                raise ValueError(f"{manifest_path}: entry {n} needs a non-empty string "
                                 "'adapter_dir'")
            d = Path(entry["adapter_dir"])
            if not d.is_absolute():
                d = grid_dir / d
            adapters.append({
                "name": entry.get("name") or d.name,
                "method": entry.get("method") or "unknown",
                "adapter_dir": d,
            })
    else:
        for d in sorted(grid_dir.glob(adapter_glob)):
            if d.is_dir():
                adapters.append({"name": d.name, "method": "adapter", "adapter_dir": d})
    if not adapters:
        raise ValueError(f"no adapter dirs found under {grid_dir}")
    for a in adapters:
        if not a["adapter_dir"].is_dir():
            raise FileNotFoundError(f"adapter dir missing: {a['adapter_dir']} ({a['name']})")
    return adapters


# ---------------------------------------------------------------------------
# Leg execution & metric extraction
# ---------------------------------------------------------------------------

def run_eval_leg(cmd_template: str, ctx: Mapping[str, str], timeout: float) -> dict[str, Any]:
    """Run one eval leg; return {"status", "metrics"|"reason", "wall_s"}.

    Any exit status is accepted when a valid JSON metrics map lands — harnesses
    write receipts on scoring failure too. With ``{out}`` in the template the
    receipt is read from that file (unlinked first so a stale receipt from a
    reused workdir can never be re-attributed); otherwise the last non-empty
    stdout line is parsed.
    """
    wants_out = "{out}" in cmd_template
    if wants_out:
        Path(ctx["out"]).unlink(missing_ok=True)
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd_template.format(**ctx), shell=True,
            capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"status": "failed", "reason": "timeout", "wall_s": time.monotonic() - t0}
    wall_s = time.monotonic() - t0
    parsed: dict[str, Any] | None = None
    if wants_out:
        out_path = Path(ctx["out"])
        if out_path.is_file():
            try:
                parsed = json.loads(out_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                parsed = None
    else:
        lines = (proc.stdout or "").strip().splitlines()
        if lines:
            try:
                parsed = json.loads(lines[-1])
            except json.JSONDecodeError:
                parsed = None
    if not isinstance(parsed, dict):
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        return {"status": "failed",
                "reason": (tail[-1][:300] if tail else f"exit {proc.returncode}"),
                "wall_s": wall_s}
    return {"status": "measured", "metrics": parsed, "wall_s": wall_s}


def _first_metric(metrics: Mapping[str, Any], aliases: Sequence[str]) -> float | None:
    """First finite numeric metric under any alias, at top level or under ``metrics``."""
    for key in aliases:
        for src in (metrics, metrics.get("metrics") or {}):
            val = src.get(key) if isinstance(src, Mapping) else None
            if isinstance(val, bool) or val is None:
                continue
            if isinstance(val, (int, float)):
                try:
                    fval = float(val)
                except OverflowError:
                    continue  # a whole number past the float range: try the next alias
                if math.isfinite(fval):
                    return fval
    return None


def _tokens_summary(metrics: Mapping[str, Any]) -> dict[str, Any] | None:
    """Normalize a leg's token summary for ``merge_token_summaries``."""
    for src in (metrics, metrics.get("metrics") or {}):
        if not isinstance(src, Mapping):
            continue
        raw = src.get("total_tokens_to_solve")
        if isinstance(raw, Mapping):
            return dict(raw)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) \
                and (isinstance(raw, int) or math.isfinite(raw)):
            return {"tasks": 1, "solved": 0, "total_tokens": int(raw)}
    return None


# ---------------------------------------------------------------------------
# Zero-regression promotion gate (parity with adapter_soup_lab.evaluate_promotion_gate)
# ---------------------------------------------------------------------------

def _finite(metrics: Mapping[str, Any], key: str, label: str) -> float:
    val = metrics.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{label} metric {key!r} is not a finite number: {val!r}")
    try:
        fval = float(val)
    except OverflowError:
        # a whole number past the float range overflows float(); the gate
        # refuses it with the same named error as any other non-finite value
        raise ValueError(f"{label} metric {key!r} is not a finite number: {val!r}") from None
    if not math.isfinite(fval):
        raise ValueError(f"{label} metric {key!r} is not a finite number: {val!r}")
    return fval


def zero_regression_gate(
    candidate: Mapping[str, Any],
    incumbent: Mapping[str, Any],
    *,
    sft_metrics: Mapping[str, Any] | None = None,
    primary: tuple[str, str] = DEFAULT_PRIMARY_METRIC,
    guards: Mapping[str, str] = DEFAULT_GUARD_METRICS,
    min_primary_gain: float = 1e-9,
) -> dict[str, Any]:
    """ELIGIBLE only on a strict primary-metric win with zero guard regressions."""
    p_name, p_dir = primary
    c_prim = _finite(candidate, p_name, "candidate")
    i_prim = _finite(incumbent, p_name, "incumbent")
    gain = (c_prim - i_prim) if p_dir == "higher" else (i_prim - c_prim)
    beats_primary = gain > min_primary_gain

    regressions: list[dict[str, Any]] = []
    for g_name, g_dir in guards.items():
        c_val = _finite(candidate, g_name, "candidate")
        refs = [("incumbent", incumbent)]
        if sft_metrics is not None and g_name in sft_metrics:
            refs.append(("sft", sft_metrics))
        for ref_name, ref_map in refs:
            if g_name not in ref_map:
                continue
            r_val = _finite(ref_map, g_name, ref_name)
            if (c_val < r_val) if g_dir == "higher" else (c_val > r_val):
                regressions.append({
                    "metric": g_name, "reference": ref_name,
                    "candidate": c_val, "ref_value": r_val, "direction": g_dir,
                })

    return {
        "eligible": bool(beats_primary and not regressions),
        "beats_primary": beats_primary,
        "primary_metric": p_name,
        "primary_gain": round(gain, 6),
        "regressions": regressions,
    }


# ---------------------------------------------------------------------------
# Grid evaluation
# ---------------------------------------------------------------------------

def evaluate_adapter(
    name: str,
    method: str,
    adapter_dir: Path,
    leg_cmds: Mapping[str, str],
    workdir: Path,
    timeout: float,
) -> dict[str, Any]:
    """Run every requested leg on one adapter; merge into a metrics row."""
    workdir.mkdir(parents=True, exist_ok=True)
    metrics: dict[str, Any] = {}
    legs: dict[str, Any] = {}
    token_summaries: list[dict[str, Any]] = []
    wall_s = 0.0
    failed_legs: list[str] = []

    for flag, canon, _direction, aliases in LEG_SPECS:
        template = leg_cmds.get(flag)
        if template is None:
            legs[flag] = {"status": "skipped", "reason": f"no --{flag}-cmd"}
            continue
        ctx = {
            "adapter_dir": str(adapter_dir), "name": name, "method": method,
            "workdir": str(workdir), "out": str(workdir / f"{name}.{flag}.json"),
        }
        leg = run_eval_leg(template, ctx, timeout)
        wall_s += leg["wall_s"]
        legs[flag] = leg
        if leg["status"] != "measured":
            failed_legs.append(flag)
            continue
        m = leg["metrics"]
        value = _first_metric(m, aliases)
        if value is not None:
            metrics[canon] = value
        else:
            failed_legs.append(flag)
            legs[flag]["status"] = "failed"
            legs[flag]["reason"] = f"receipt lacks {aliases[0]!r}"
        summary = _tokens_summary(m)
        if summary is not None:
            token_summaries.append(summary)
        for k in _TOKEN_FLAT_KEYS:
            v = m.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                metrics.setdefault(f"_{k}", 0.0)
                metrics[f"_{k}"] += float(v)

    merged = ta.merge_token_summaries(token_summaries) if token_summaries else None
    if merged is not None:
        metrics["total_tokens_to_solve"] = merged
        if merged.get("total_tokens"):
            metrics["total_tokens"] = merged["total_tokens"]
        completion = float(merged.get("completion_tokens") or 0.0)
        gen_s = float(merged.get("total_gen_s") or 0.0)
        if completion > 0 and gen_s > 0:
            metrics["tok_per_s"] = round(completion / gen_s, 2)
        elif completion > 0 and wall_s > 0:
            metrics["tok_per_s"] = round(completion / wall_s, 2)
    elif metrics.get("_completion_tokens"):
        completion = metrics["_completion_tokens"]
        metrics["completion_tokens"] = completion
        if wall_s > 0:
            metrics["tok_per_s"] = round(completion / wall_s, 2)
    for k in _TOKEN_FLAT_KEYS:
        metrics.pop(f"_{k}", None)

    metrics["wall_clock_s"] = round(wall_s, 3)
    return {
        "name": name, "method": method,
        "adapter_dir": str(adapter_dir),
        "metrics": metrics, "legs": legs, "failed_legs": failed_legs,
    }


def _pos_finite(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        fval = float(v)
    except OverflowError:
        return None  # a whole number past the float range is not a usable ratio
    return fval if math.isfinite(fval) and fval > 0 else None


def tco_multiplier(metrics: Mapping[str, Any],
                   incumbent: Mapping[str, Any]) -> float | None:
    """SemiAnalysis-style throughput-per-dollar multiplier vs the incumbent.

    ``tok_per_s`` per ``cost_per_h`` (USD/machine-hour), normalized so the
    incumbent is 1.0: >1.0 means more useful tokens per dollar, <1.0 fewer.
    A missing ``cost_per_h`` inherits the incumbent's — equal hardware turns
    the multiplier into a pure throughput ratio. Missing/invalid throughput
    yields ``None`` and renders ``--``.
    """
    cand_tps = _pos_finite(metrics.get("tok_per_s"))
    inc_tps = _pos_finite(incumbent.get("tok_per_s"))
    if cand_tps is None or inc_tps is None:
        return None
    inc_cost = _pos_finite(incumbent.get("cost_per_h")) or 1.0
    cand_cost = _pos_finite(metrics.get("cost_per_h")) or inc_cost
    return round((cand_tps / cand_cost) / (inc_tps / inc_cost), 4)


def tokens_per_solved(metrics: Mapping[str, Any]) -> float | None:
    """Unified total-tokens-per-solved-task from a merged token block."""
    tts = metrics.get("total_tokens_to_solve")
    if not isinstance(tts, Mapping):
        return None
    v = _pos_finite(tts.get("tokens_per_solved_task"))
    if v is not None:
        return v
    total = _pos_finite(tts.get("total_tokens"))
    solved = _pos_finite(tts.get("solved"))
    return round(total / solved, 1) if total and solved else None


def run_grid_eval(
    adapters: Sequence[Mapping[str, Any]],
    leg_cmds: Mapping[str, str],
    incumbent: Mapping[str, Any],
    *,
    sft_metrics: Mapping[str, Any] | None = None,
    primary: tuple[str, str] = DEFAULT_PRIMARY_METRIC,
    guards: Mapping[str, str] = DEFAULT_GUARD_METRICS,
    workdir: Path,
    timeout: float = 3600.0,
) -> dict[str, Any]:
    """Evaluate every adapter, gate each row, pick a winner if and only if strictly better."""
    rows: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    for a in adapters:
        row = evaluate_adapter(
            a["name"], a.get("method") or "adapter", Path(a["adapter_dir"]),
            leg_cmds, workdir, timeout,
        )
        if row["failed_legs"]:
            row["gate"] = {"eligible": False, "verdict": "INCOMPLETE",
                           "missing": row["failed_legs"]}
        else:
            try:
                row["gate"] = zero_regression_gate(
                    row["metrics"], incumbent,
                    sft_metrics=sft_metrics, primary=primary, guards=guards,
                )
            except ValueError as exc:
                row["gate"] = {"eligible": False, "verdict": "INCOMPLETE",
                               "reason": str(exc)}
        gate = row["gate"]
        row["metrics"]["tco_multiplier"] = tco_multiplier(row["metrics"], incumbent)
        if gate["eligible"] and (best is None or gate["primary_gain"] > best["gate"]["primary_gain"]):
            best = row
        rows.append(row)

    decision = "PROMOTE" if best is not None else "HOLD"
    return {
        "schema": SCHEMA,
        "decision": decision,
        "winner": best["name"] if best else None,
        "winner_metrics": best["metrics"] if best else None,
        "primary_metric": {"name": primary[0], "direction": primary[1]},
        "guard_metrics": dict(guards),
        "incumbent_metrics": dict(incumbent),
        "sft_metrics": dict(sft_metrics) if sft_metrics is not None else None,
        "candidates": rows,
    }


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------

def _fmt(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:g}" if v == int(v) else f"{v:.4f}"
    return str(v)


def _verdict(gate: Mapping[str, Any]) -> str:
    if gate.get("eligible"):
        return "ELIGIBLE"
    if gate.get("verdict") == "INCOMPLETE":
        detail = ",".join(gate.get("missing") or []) or gate.get("reason", "?")[:40]
        return f"INCOMPLETE ({detail})"
    regs = list(dict.fromkeys(r["metric"] for r in gate.get("regressions") or []))
    return "REGRESSED (" + ",".join(regs) + ")" if regs else "NO_GAIN"


def render_grid_markdown(report: Mapping[str, Any]) -> str:
    """Crisp Markdown comparison table: one row per adapter + incumbent row."""
    p_name = report["primary_metric"]["name"]
    guards = list(report["guard_metrics"].keys())
    cols = ["Adapter", "Method", p_name, *guards,
            "Tokens to Solve", "tok/solved", "Wall s", "tok/s", "TCO x", "Verdict"]

    def _row(name: str, method: str, m: Mapping[str, Any], verdict: str) -> str:
        tts = m.get("total_tokens_to_solve")
        tco = m.get("tco_multiplier")
        if tco is None and name == "(incumbent)":
            tco = tco_multiplier(m, m)
        cells = [name, method, _fmt(m.get(p_name)),
                 *(_fmt(m.get(g)) for g in guards),
                 ta.format_tokens_to_solve(tts) if isinstance(tts, Mapping) else _fmt(tts),
                 _fmt(tokens_per_solved(m)),
                 _fmt(m.get("wall_clock_s")), _fmt(m.get("tok_per_s")),
                 _fmt(tco), verdict]
        return "| " + " | ".join(cells) + " |"

    lines = [
        "# Gen-7 MoE Soup Grid Evaluation",
        "",
        f"Decision: **{report['decision']}**"
        + (f" (winner: `{report['winner']}`)" if report.get("winner") else " (incumbent retained)"),
        "",
        "| " + " | ".join(cols) + " |",
        "|" + "|".join(["---"] * len(cols)) + "|",
        _row("(incumbent)", "baseline", report["incumbent_metrics"], "BASELINE"),
    ]
    for r in report["candidates"]:
        lines.append(_row(r["name"], r.get("method") or "adapter", r["metrics"], _verdict(r["gate"])))
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_guards(items: Sequence[str] | None) -> dict[str, str]:
    guards = dict(DEFAULT_GUARD_METRICS)
    for item in items or []:
        name, _, direction = item.partition(":")
        if direction not in ("higher", "lower"):
            raise ValueError(f"--guard-metric needs name:higher|lower, got {item!r}")
        guards[name] = direction
    return guards


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Gen-7 MoE multi-checkpoint soup grid evaluator")
    ap.add_argument("--grid-dir", type=Path, required=True,
                    help="Directory of materialized adapter candidates (adapter_soup_lab --build-grid-only output)")
    ap.add_argument("--incumbent-metrics", type=Path, required=True,
                    help="JSON metrics for the incumbent flagship (zero-regression gate reference)")
    ap.add_argument("--sft-metrics", type=Path,
                    help="Optional Stage-1 SFT metrics (extra gate reference)")
    for flag, canon, direction, _aliases in LEG_SPECS:
        ap.add_argument(f"--{flag}-cmd",
                        help=f"eval command template for {canon} ({direction} is better); "
                             "supports {adapter_dir}, {name}, {method}, {workdir}, {out}")
    ap.add_argument("--adapter-glob", default="*",
                    help="subdir glob used when grid-dir has no sweep_manifest.json")
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N adapters")
    ap.add_argument("--primary-metric", default=DEFAULT_PRIMARY_METRIC[0])
    ap.add_argument("--guard-metric", action="append", default=[],
                    help="extra guard as name:higher|lower (defaults: python_bpb:lower, coding_canary:higher)")
    ap.add_argument("--leg-timeout", type=float, default=3600.0)
    ap.add_argument("--workdir", type=Path,
                    help="leg receipt dir (default: <grid-dir>/eval-work)")
    ap.add_argument("--out-json", type=Path, help="write the full receipt JSON here")
    ap.add_argument("--out-md", type=Path, help="write the Markdown comparison table here")
    args = ap.parse_args(argv)

    if not any(getattr(args, f"{flag}_cmd") for flag, *_ in LEG_SPECS):
        ap.error("at least one of --optbench-cmd, --canary-cmd, --bpb-cmd is required")

    incumbent = json.loads(args.incumbent_metrics.read_text(encoding="utf-8"))
    sft_m = json.loads(args.sft_metrics.read_text(encoding="utf-8")) if args.sft_metrics else None
    guards = _parse_guards(args.guard_metric)
    primary_dir = dict((canon, d) for _, canon, d, _ in LEG_SPECS).get(args.primary_metric, "higher")

    adapters = discover_adapters(args.grid_dir, args.adapter_glob)
    if args.limit:
        adapters = adapters[: args.limit]
    leg_cmds = {
        flag: getattr(args, f"{flag}_cmd")
        for flag, *_ in LEG_SPECS
        if getattr(args, f"{flag}_cmd")
    }
    workdir = args.workdir or (args.grid_dir / "eval-work")

    report = run_grid_eval(
        adapters, leg_cmds, incumbent,
        sft_metrics=sft_m,
        primary=(args.primary_metric, primary_dir),
        guards=guards,
        workdir=workdir,
        timeout=args.leg_timeout,
    )

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md = render_grid_markdown(report)
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    print(md)
    n_measured = sum(1 for r in report["candidates"] if not r["failed_legs"])
    if n_measured == 0:
        print("warning: every adapter failed at least one eval leg", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
