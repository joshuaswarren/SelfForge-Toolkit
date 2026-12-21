#!/usr/bin/env python3
"""Apple Silicon RSI-3 Trace Analyzer & Engine Promotion Reporter (#15675).

Reads harvested RSI-3 trace JSONLs from the Apple boxes (16m1mbp, spark —
or any host; a row's host is its ``host``/``machine``/``hostname`` field),
skips exact duplicate rows across overlapping exports, then re-grades every
attempt against the compiled-baseline contract
(``rsi3_real_baseline_grader``) so the win count is honest rather than
row-carried, and emits:

1. **The analysis** — attempts/wins/win-rate per host and per kernel
   family, with median + best verified speedup per kernel and the trace_id
   that measured it. Rendered as a Markdown table for the #15675 write-up
   plus a JSON receipt.

2. **The omarchy-mlx promotion queue** — for each Apple win that maps to
   a ``PRODUCTION_TARGETS`` engine kernel, the best trace per
   (family, backend) becomes one PR bundle: the unified patch (or raw
   candidate source when the baseline is absent), the verbatim matched
   ABBA receipt, a manifest, and a drafted ``pr_body.md``. Bundles group
   under ``export-manifest.json`` by target repo.

Zero fabricated runs: the analyzer executes nothing. Every number is
copied from the trace row that measured it; a win missing ABBA medians
still promotes but its receipt says exactly what the trace carried.

Usage:
    python3 scripts/rsi3_apple_report.py \
        --traces traces/16m1mbp.jsonl traces/spark.jsonl \
        --out-md report.md --out-json report.json --pr-dir out/prs
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rsi3_promote_wins as _promote  # noqa: E402 — same scripts/ dir, stdlib-only
import rsi3_real_baseline_grader as _grader  # noqa: E402
import rsi3_stage_verified_wins as _stg  # noqa: E402

SCHEMA = "selfforge-rsi3-apple-report/1"
APPLE_BACKENDS = ("vulkan", "metal")
DEFAULT_REPO = "joshuaswarren/omarchy-mlx"
_SOURCE_SUFFIX = {"vulkan": "comp", "metal": "metal", "cuda": "py"}


# ---------------------------------------------------------------------------
# Row -> analyzed attempt
# ---------------------------------------------------------------------------

def row_host(row: Mapping[str, Any]) -> str:
    for key in ("host", "machine", "hostname", "box"):
        v = row.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return "unknown"


def is_apple_row(row: Mapping[str, Any], backend: str) -> bool:
    if backend in APPLE_BACKENDS:
        return True
    idents = " ".join(str(row.get(k) or "") for k in
                      ("target_arch", "device", "gpu", "host", "machine")).lower()
    return "apple" in idents or "metal" in idents


def analyze_row(row: Mapping[str, Any], source: str) -> dict[str, Any]:
    """One trace row -> a graded attempt record. Grades are recomputed, never trusted."""
    src = _promote.extract_candidate_source(row)
    backend = _promote.detect_backend(row, src)
    grade = _grader.grade_proposal(dict(row))
    evidence = _stg.abba_evidence(dict(row))
    speedup = (grade.get("speedup_vs_compiled_baseline")
               or _promote.extract_prod_speedup(dict(row)) or None)
    return {
        "trace_id": row.get("trace_id"),
        "source_trace": source,
        "family": grade.get("kernel_family") or _promote.normalize_family(dict(row)),
        "backend": backend,
        "host": row_host(row),
        "apple": is_apple_row(row, backend),
        "grade": grade["grade"],
        "speedup": speedup,
        "parity_ok": grade.get("parity_pass"),
        "abba": evidence,
        "row": dict(row),
    }


def analyze(traces: Sequence[Path]) -> dict[str, Any]:
    rows = _promote.load_jsonl(list(traces))
    seen: set[str] = set()
    unique_rows = []
    exact_duplicates = 0
    for src, row in rows:
        key = json.dumps(row, sort_keys=True, separators=(",", ":"))
        if key in seen:
            exact_duplicates += 1
            continue
        seen.add(key)
        unique_rows.append((src, row))
    attempts = [analyze_row(r, src) for src, r in unique_rows]
    apple_attempts = [a for a in attempts if a["apple"]]
    apple_wins = [a for a in apple_attempts if a["grade"] == "win"]

    def _rates(items):
        n = len(items)
        w = sum(1 for a in items if a["grade"] == "win")
        return {"attempts": n, "wins": w,
                "win_rate": round(w / n, 4) if n else 0.0}

    by_host: dict[str, dict[str, Any]] = {}
    for a in attempts:
        h = by_host.setdefault(a["host"], {"attempts": 0, "wins": 0})
        h["attempts"] += 1
        h["wins"] += int(a["grade"] == "win")
    for h in by_host.values():
        h["win_rate"] = round(h["wins"] / h["attempts"], 4) if h["attempts"] else 0.0

    grade_counts: dict[str, int] = {}
    for a in attempts:
        grade_counts[a["grade"]] = grade_counts.get(a["grade"], 0) + 1

    return {
        "schema": SCHEMA,
        "traces": [str(p) for p in traces],
        "exact_duplicates": exact_duplicates,
        "totals": _rates(attempts),
        "apple": _rates(apple_attempts),
        "grade_counts": grade_counts,
        "by_host": by_host,
        "attempts": attempts,
        "apple_wins": apple_wins,
    }


# ---------------------------------------------------------------------------
# Per-kernel speedup table + promotion queue
# ---------------------------------------------------------------------------

def kernel_table(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Per (family, backend): attempts, wins, median/best verified speedup."""
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for a in report["attempts"]:
        if a["apple"]:
            buckets.setdefault((a["family"], a["backend"]), []).append(a)
    table = []
    for (fam, backend), items in sorted(buckets.items()):
        wins = [a for a in items if a["grade"] == "win" and a["speedup"]]
        speeds = [a["speedup"] for a in wins]
        best = max(wins, key=lambda a: a["speedup"], default=None)
        table.append({
            "family": fam, "backend": backend,
            "attempts": len(items), "wins": len(wins),
            "win_rate": round(len(wins) / len(items), 4) if items else 0.0,
            "median_speedup": round(statistics.median(speeds), 4) if speeds else None,
            "best_speedup": round(best["speedup"], 4) if best else None,
            "best_trace_id": best["trace_id"] if best else None,
            "best_host": best["host"] if best else None,
        })
    return table


def promotion_queue(report: Mapping[str, Any],
                    target_repo: str = DEFAULT_REPO) -> list[dict[str, Any]]:
    """Best Apple win per (family, backend) that maps to `target_repo`."""
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for a in report["apple_wins"]:
        row = a["row"]
        src = _promote.extract_candidate_source(row)
        target = _promote.map_production_target(row, src)
        if not target or target.get("target_repo") != target_repo:
            continue
        key = (a["family"], a["backend"])
        if key not in best or (a["speedup"] or 0) > (best[key]["speedup"] or 0):
            best[key] = {**a, "target": target}
    return sorted(best.values(),
                  key=lambda a: (-(a["speedup"] or 0), a["family"]))


# ---------------------------------------------------------------------------
# PR bundles
# ---------------------------------------------------------------------------

def _slug(a: Mapping[str, Any]) -> str:
    trace = str(a.get("trace_id") or "unknown")[:12]
    return re.sub(r"[^A-Za-z0-9_.-]+", "-",
                  f"{a['family']}-{a['backend']}-{trace}").strip("-")


def pr_title(a: Mapping[str, Any]) -> str:
    arch = str(a["row"].get("target_arch") or "apple-silicon")
    speedup = a.get("speedup")
    sp = f"{speedup:.2f}x" if isinstance(speedup, (int, float)) else "verified"
    return f"omarchy(rsi3): {a['family']} {sp} vs production on {arch}"


def pr_branch(a: Mapping[str, Any]) -> str:
    return f"rsi3/{_slug(a)}"


def pr_body(a: Mapping[str, Any], receipt: Mapping[str, Any]) -> str:
    row = a["row"]
    target = a["target"]
    abba = a.get("abba") or {}
    parity = receipt.get("parity") or {}
    lines = [
        "## Summary",
        "",
        f"RSI-3 verified win for `{a['family']}` on {row.get('target_arch') or 'Apple Silicon'} "
        f"({a['backend']}): **{a.get('speedup')}x vs the compiled production baseline** with "
        f"parity {'ok' if parity.get('ok') else 'FAILED'} (max_err {parity.get('max_err')}).",
        "",
        "#### Measured (harvested ABBA, verbatim — nothing re-measured)",
        "",
        "| field | value |",
        "|---|---|",
        f"| baseline median ms | {abba.get('baseline_median_ms')} |",
        f"| candidate median ms | {abba.get('candidate_median_ms')} |",
        f"| ABBA rounds | {abba.get('rounds')} |",
        f"| speedup vs compiled baseline | {receipt.get('speedup_vs_compiled_baseline')} |",
        f"| trace_id | `{a.get('trace_id')}` |",
        f"| host | {a.get('host')} |",
        f"| evidence key | {receipt.get('evidence_key')} |",
        "",
        f"Target: `{target['target_repo']}` -> `{target['target_shader']}`",
        "",
        "#### Test plan",
        "",
        f"- [ ] `omarchy_bench` `{target['bench_op']}` matched-ABBA on target hardware",
        "- [ ] parity vs `main` shader output",
        "",
        "Author-Model: devin/swe-2",
    ]
    return "\n".join(lines) + "\n"


def emit_pr_bundles(queue: Sequence[Mapping[str, Any]],
                    out_dir: str | Path) -> dict[str, Any]:
    """One PR bundle per queued win + a repo-grouped export manifest."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    candidates = []
    for a in queue:
        row = a["row"]
        slug = _slug(a)
        bundle = out / slug
        bundle.mkdir(parents=True, exist_ok=True)

        grade = {"kernel_family": a["family"], "backend": a["backend"],
                 "speedup_vs_compiled_baseline": a["speedup"],
                 "evidence_key": "abba_speedup_vs_ref_impl",
                 "baseline_kind": "compiled"}
        evidence = a.get("abba") or {"rounds": 0, "baseline_median_ms": None,
                                     "candidate_median_ms": None}
        receipt = _stg.build_receipt(
            row, grade, evidence, source_trace=a["source_trace"])

        patch = _stg.build_patch(row)
        src = _promote.extract_candidate_source(row)
        ext = _SOURCE_SUFFIX.get(a["backend"], "txt")
        if patch is not None:
            (bundle / "patch.diff").write_text(patch)
            artifact = "patch.diff"
        else:
            (bundle / f"source.{ext}").write_text(src)
            artifact = f"source.{ext}"
        (bundle / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        (bundle / "pr_body.md").write_text(pr_body(a, receipt))
        manifest = {
            "schema": "selfforge-rsi3-apple-pr/1",
            "candidate_id": slug,
            "family": a["family"], "backend": a["backend"],
            "speedup": a["speedup"], "trace_id": a["trace_id"],
            "host": a["host"],
            "target_repo": a["target"]["target_repo"],
            "target_shader": a["target"]["target_shader"],
            "suggested_branch": pr_branch(a),
            "suggested_title": pr_title(a),
            "artifact": artifact,
        }
        (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        candidates.append(manifest)

    by_repo: dict[str, list[str]] = {}
    for c in candidates:
        by_repo.setdefault(c["target_repo"], []).append(c["candidate_id"])
    export = {"schema": "selfforge-rsi3-apple-pr-export/1",
              "candidates": candidates, "by_repo": by_repo}
    (out / "export-manifest.json").write_text(json.dumps(export, indent=2) + "\n")
    return export


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

def _fmt(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:g}" if v == int(v) else f"{v:.4g}"
    return str(v)


def render_markdown(report: Mapping[str, Any],
                    table: Sequence[Mapping[str, Any]],
                    queue: Sequence[Mapping[str, Any]],
                    target_repo: str = DEFAULT_REPO) -> str:
    t, a = report["totals"], report["apple"]
    lines = [
        "# Apple Silicon RSI-3 Win Report",
        "",
        f"**{a['wins']} verified Apple wins / {a['attempts']} Apple attempts** "
        f"({a['win_rate'] * 100:.1f}% win rate) — {t['attempts']} total attempts "
        f"across {len(report['by_host'])} hosts.",
        "",
        "| Kernel | Backend | Attempts | Wins | Win% | Median speedup | Best | Host | Trace |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in table:
        lines.append(
            f"| {r['family']} | {r['backend']} | {r['attempts']} | {r['wins']} | "
            f"{r['win_rate'] * 100:.1f}% | {_fmt(r['median_speedup'])} | "
            f"{_fmt(r['best_speedup'])} | {r['best_host']} | `{r['best_trace_id']}` |")
    lines += ["", "| Host | Attempts | Wins | Win% |", "|---|---|---|---|"]
    for host, h in sorted(report["by_host"].items()):
        lines.append(f"| {host} | {h['attempts']} | {h['wins']} | {h['win_rate'] * 100:.1f}% |")
    gc = report["grade_counts"]
    lines += ["",
              "Grades: " + ", ".join(f"{k} {gc[k]}" for k in sorted(gc)),
              "",
              f"## {target_repo} promotion queue ({len(queue)} kernels)",
              "",
              "| Kernel | Backend | Speedup | Trace | Branch |",
              "|---|---|---|---|---|"]
    for a in queue:
        lines.append(
            f"| {a['family']} | {a['backend']} | {_fmt(a['speedup'])} | "
            f"`{a['trace_id']}` | `{pr_branch(a)}` |")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Apple Silicon RSI-3 trace analyzer + promotion reporter")
    ap.add_argument("--traces", nargs="+", type=Path, required=True,
                    help="harvested trace JSONL files (any mix of hosts)")
    ap.add_argument("--out-md", type=Path, help="write the Markdown report")
    ap.add_argument("--out-json", type=Path, help="write the JSON receipt")
    ap.add_argument("--pr-dir", type=Path, help="emit engine PR bundles here")
    ap.add_argument("--repo", default=DEFAULT_REPO,
                    help=f"engine repo to promote into (default: {DEFAULT_REPO})")
    args = ap.parse_args(argv)

    report = analyze(args.traces)
    table = kernel_table(report)
    queue = promotion_queue(report, target_repo=args.repo)
    report["kernel_table"] = table
    report["promotion_queue"] = [
        {k: a[k] for k in ("family", "backend", "speedup", "trace_id", "host", "target")}
        for a in queue]
    report.pop("attempts")
    report.pop("apple_wins")   # receipt stays compact

    if args.pr_dir:
        export = emit_pr_bundles(queue, args.pr_dir)
        report["pr_bundles"] = str(args.pr_dir)
        report["promoted"] = len(export["candidates"])
    if args.out_md:
        args.out_md.write_text(render_markdown(report, table, queue, args.repo))
    if args.out_json:
        args.out_json.write_text(json.dumps(report, indent=2) + "\n")

    a = report["apple"]
    print(f"{a['wins']} verified Apple wins / {a['attempts']} Apple attempts; "
          f"{len(queue)} kernels queued for {args.repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
