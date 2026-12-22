#!/usr/bin/env python3
"""Apple Silicon RSI-3 win-to-PR candidate bundler.

Scans verified wins from the live 16m1mbp RSI-3 loop
(`selfforge-apple-rsi3.service`, spool records
`selfforge-apple-rsi3-trace/1`), keeps only rows that clear every
promotion gate, and emits an omarchy-mlx patch bundle plus a
coreglass TCO/tok-s receipt per winner.

Gates (all required):

  schema        `schema == "selfforge-apple-rsi3-trace/1"`
  verdict       `verdict == "pass"`, `parity_pass`, `finite_ok`,
                `gpu_timestamps` all true
  bit-parity    `max_abs_err`/`max_rel_err` present and within one fp32
                ULP of the fp64 reference (2**-23 = 1.19e-7) — the
                loop's parity is 0-ULP at output precision; `--exact`
                demands literal 0.0
  abba          `abba_rounds >= --min-rounds` (matched-pairs timing) and
                `speedup_vs_prod >= --min-speedup` with medians that agree
  contamination `trace_id` names its `task_id`, `target_repo` is
                joshuaswarren/omarchy-mlx, `target_shader` stays inside
                `overlay/` with a shader extension, candidate source
                differs from baseline, and the candidate carries no
                host/IO contamination pattern

Usage:

    python3 scripts/apple_rsi3_bundle.py --wins spool/wins/done \
        --out bundles/apple-rsi3 --min-speedup 1.05
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
from pathlib import Path

SCHEMA = "selfforge-apple-rsi3-trace/1"
BUNDLE_SCHEMA = "selfforge/apple-rsi3-bundle/v1"
RECEIPT_SCHEMA = "coreglass/apple-rsi3-promotion/v1"
F32_ULP = 2.0 ** -23  # 1.19e-7 — one ULP of a normalized fp32 at ~1.0
TARGET_REPO = "joshuaswarren/omarchy-mlx"
SHADER_EXTS = {".comp", ".glsl", ".metal", ".wgsl", ".spv", ".frag", ".vert", ".cs"}
# Contamination patterns: a compute shader must not reach the host or IO.
CONTAMINATION = re.compile(
    r"#include|system\s*\(|exec\s*\(|popen|https?://|fopen|dlopen", re.IGNORECASE)


def load_wins(wins_dir: Path) -> list[dict]:
    """All valid win rows in a spool dir; malformed files are skipped, not fatal."""
    rows = []
    for path in sorted(wins_dir.glob("*.json")):
        try:
            d = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(d, dict):
            d["_file"] = path.name
            rows.append(d)
    return rows


def gate_win(row: dict, min_speedup: float, min_rounds: int,
             ulp_abs: float, ulp_rel: float, exact: bool) -> list[str]:
    """Zero or more gate findings; an empty list means the win is promotable."""
    findings = []
    if row.get("schema") != SCHEMA:
        findings.append(f"schema {row.get('schema')!r} != {SCHEMA}")
        return findings
    if row.get("verdict") != "pass":
        findings.append(f"verdict={row.get('verdict')!r}")
    for key in ("parity_pass", "finite_ok", "gpu_timestamps"):
        if row.get(key) is not True:
            findings.append(f"{key} is not true")
    task = str(row.get("task_id") or "")
    tid = str(row.get("trace_id") or "")
    if not task or not tid.startswith(task):
        findings.append(f"trace_id {tid!r} does not name task_id {task!r} — cross-task contamination")
    if row.get("target_repo") != TARGET_REPO:
        findings.append(f"target_repo {row.get('target_repo')!r} != {TARGET_REPO}")
    shader = str(row.get("target_shader") or "")
    if not shader.startswith("overlay/") or ".." in shader or Path(shader).suffix not in SHADER_EXTS:
        findings.append(f"target_shader {shader!r} outside overlay/ shader paths")
    base, cand = row.get("baseline_source"), row.get("candidate_source")
    if not (isinstance(base, str) and isinstance(cand, str) and base.startswith("#version")
            and cand.startswith("#version")):
        findings.append("missing or non-GLSL baseline/candidate source")
    elif base == cand:
        findings.append("candidate_source identical to baseline — no kernel change")
    elif CONTAMINATION.search(cand):
        findings.append("candidate source carries host/IO contamination pattern")
    aerr, rerr = row.get("max_abs_err"), row.get("max_rel_err")
    if not isinstance(aerr, (int, float)) or not isinstance(rerr, (int, float)):
        findings.append("missing max_abs_err/max_rel_err — parity evidence absent")
    elif exact:
        if aerr != 0.0 or rerr != 0.0:
            findings.append(f"not literal 0-ULP: max_abs_err={aerr} max_rel_err={rerr}")
    elif aerr > ulp_abs or rerr > ulp_rel:
        findings.append(f"parity outside one fp32 ULP: max_abs_err={aerr} max_rel_err={rerr}")
    rounds = row.get("abba_rounds")
    if not isinstance(rounds, int) or rounds < min_rounds:
        findings.append(f"abba_rounds={rounds} < {min_rounds} — unmatched timing pairs")
    sp = row.get("speedup_vs_prod")
    if not isinstance(sp, (int, float)) or sp < min_speedup:
        findings.append(f"speedup_vs_prod={sp} < {min_speedup}")
    base_ms, cand_ms = row.get("baseline_median_ms"), row.get("cand_median_ms")
    if not (isinstance(base_ms, (int, float)) and isinstance(cand_ms, (int, float))
            and base_ms > cand_ms > 0):
        findings.append("median timings missing or inconsistent with a win")
    return findings


def dedupe_best(rows: list[dict]) -> list[dict]:
    """Best speedup per task_id; newest timestamp breaks ties."""
    best: dict[str, dict] = {}
    for r in rows:
        cur = best.get(r["task_id"])
        if cur is None or (r["speedup_vs_prod"], str(r.get("ts"))) > \
                (cur["speedup_vs_prod"], str(cur.get("ts"))):
            best[r["task_id"]] = r
    return sorted(best.values(), key=lambda r: -r["speedup_vs_prod"])


def unified_patch(row: dict) -> str:
    """a/b unified diff of baseline -> candidate at the omarchy-mlx target path."""
    shader = row["target_shader"]
    return "".join(difflib.unified_diff(
        row["baseline_source"].splitlines(keepends=True),
        row["candidate_source"].splitlines(keepends=True),
        fromfile=f"a/{shader}", tofile=f"b/{shader}"))


def out_elems(row: dict) -> float | None:
    """Elements the kernel writes, from its recorded shape dict (N*K or N*M)."""
    shapes = row.get("shapes") if isinstance(row.get("shapes"), dict) else {}
    n = shapes.get("N")
    k = shapes.get("K", shapes.get("M"))
    if isinstance(n, (int, float)) and isinstance(k, (int, float)) and n * k > 0:
        return float(n) * float(k)
    if isinstance(n, (int, float)) and n > 0:
        return float(n)
    return None


def coreglass_receipt(row: dict) -> dict:
    """TCO/tok-s receipt for one promoted win; derived numbers carry prov=modeled."""
    base_ms, cand_ms = row["baseline_median_ms"], row["cand_median_ms"]
    elems = out_elems(row)
    receipt = {
        "schema": RECEIPT_SCHEMA,
        "task_id": row["task_id"],
        "op": row.get("op"),
        "kernel_family": row.get("kernel_family"),
        "target_shader": row["target_shader"],
        "device": row.get("device"),
        "driver": row.get("driver"),
        "measured": {
            "prov": "measured",
            "baseline_median_ms": base_ms,
            "candidate_median_ms": cand_ms,
            "speedup_vs_prod": row["speedup_vs_prod"],
            "abba_rounds": row["abba_rounds"],
            "max_abs_err": row["max_abs_err"],
            "max_rel_err": row["max_rel_err"],
        },
        "throughput": {
            "prov": "modeled",
            "rule": "output elements per second at the recorded medians",
            "elems_per_s_baseline": round(elems / (base_ms / 1e3), 1) if elems else None,
            "elems_per_s_candidate": round(elems / (cand_ms / 1e3), 1) if elems else None,
        },
        "tco": {
            "prov": "modeled",
            "rule": "GPU milliseconds saved per 1e6 dispatches at the recorded medians",
            "gpu_ms_saved_per_1e6_dispatches": round((base_ms - cand_ms) * 1e6, 1),
        },
        "provenance": {
            "trace_id": row.get("trace_id"),
            "proposer_model": row.get("proposer_model"),
            "loop": "selfforge-apple-rsi3",
        },
    }
    return receipt


def build_bundle(rows: list[dict], out_dir: Path) -> dict:
    """Write patches/, receipts/, winners/ + manifest.json for promoted wins."""
    bundle = out_dir
    for sub in ("patches", "receipts", "winners"):
        (bundle / sub).mkdir(parents=True, exist_ok=True)
    winners = []
    for row in rows:
        tid = row["trace_id"]
        (bundle / "patches" / f"{tid}.patch").write_text(unified_patch(row))
        (bundle / "receipts" / f"{tid}.json").write_text(
            json.dumps(coreglass_receipt(row), indent=1) + "\n")
        clean = {k: v for k, v in row.items() if k not in ("_file", "meta")}
        (bundle / "winners" / f"{tid}.json").write_text(
            json.dumps(clean, indent=1) + "\n")
        winners.append({"task_id": row["task_id"], "trace_id": tid,
                        "speedup_vs_prod": row["speedup_vs_prod"],
                        "max_abs_err": row["max_abs_err"],
                        "target_shader": row["target_shader"]})
    manifest = {"schema": BUNDLE_SCHEMA, "winners": winners, "count": len(winners),
                "target_repo": TARGET_REPO}
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--wins", type=Path, required=True,
                    help="spool dir of selfforge-apple-rsi3-trace/1 win JSONs")
    ap.add_argument("--out", type=Path, required=True, help="bundle output dir")
    ap.add_argument("--min-speedup", type=float, default=1.05)
    ap.add_argument("--min-rounds", type=int, default=4)
    ap.add_argument("--ulp-abs", type=float, default=F32_ULP)
    ap.add_argument("--ulp-rel", type=float, default=F32_ULP)
    ap.add_argument("--exact", action="store_true",
                    help="demand literal max_abs_err == max_rel_err == 0.0")
    args = ap.parse_args(argv)
    rows = load_wins(args.wins)
    promoted, rejected = [], []
    for row in rows:
        findings = gate_win(row, args.min_speedup, args.min_rounds,
                            args.ulp_abs, args.ulp_rel, args.exact)
        (rejected if findings else promoted).append((row, findings))
    best = dedupe_best([r for r, _ in promoted])
    manifest = build_bundle(best, args.out)
    print(f"scanned {len(rows)} wins: {len(best)} promotable "
          f"({len(rows) - len(promoted)} gated, {len(promoted) - len(best)} superseded) -> {args.out}")
    for w in manifest["winners"]:
        print(f"  {w['task_id']}: {w['speedup_vs_prod']}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
