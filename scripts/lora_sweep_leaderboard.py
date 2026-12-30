#!/usr/bin/env python3
r"""Rank full-157 LoRA evaluations and check a proposed promotion offline.

    python scripts/lora_sweep_leaderboard.py --baseline current=base/receipt.json \
        --run r8=r8/receipt.json --run r16=r16/receipt.json --verify r16 --out-dir board

Each trusted receipt names the evaluated weights and full-157 summary, relative
to the receipt (the four suite JSONLs sit beside the summary):
    {"family": "12B-Dense", "artifact": "adapter_model.safetensors",
     "artifact_sha256": "<64 lowercase hex digits>", "eval_summary": "eval/summary.json"}

Rank by Combined-157 solves, then unseen v5h and v4 passing-task geomeans,
then name. Deltas are run minus baseline. Eligibility requires more solves,
no suite or geomean regression, General-5 = 5 and Canary-50 >= 48. This checks
bytes and scores, not signatures or training contamination; it never promotes
or publishes a model. Exit 0 for a valid board, 1 if --verify selects a held
run, 2 for invalid evidence or usage. Output directory must be new.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from statistics import geometric_mean
from typing import Any

if __package__:
    from . import gen83_compare_and_promote as gate
    from .eval_artifacts import atomic_texts
else:
    import gen83_compare_and_promote as gate
    from eval_artifacts import atomic_texts

COMBINED = "combined_157"
V4_GM, V5H_GM = "optbench_v4_geomean", "optbench_v5h_geomean"


def _geomean(run: gate.EvalRun, suite: str) -> float:
    speeds = []
    for task, row in run.rows[suite].items():
        if not row["passed"]:
            continue
        speed = row.get("speedup")
        if not isinstance(speed, (int, float)) or isinstance(speed, bool) or speed <= 0:
            raise ValueError(f"{suite} {task}: invalid passing speedup")
        speeds.append(speed)
    # Match the full-157 evaluator's precision and empty-suite convention.
    mean = round(geometric_mean(speeds), 3) if speeds else 0.0
    claimed = run.summary[suite].get("geomean_speedup")
    if type(claimed) not in (int, float) or claimed != mean:
        raise ValueError(f"{suite}: geomean_speedup does not match passing tasks")
    return mean


def _metrics(run: gate.EvalRun) -> dict[str, int | float]:
    metrics = {suite: run.summary[suite]["passed"] for suite in gate.EXPECTED}
    passed = sum(metrics.values())
    gate.check_counts(run.summary.get(COMBINED), COMBINED, 157, passed)
    return {**metrics, COMBINED: passed, V4_GM: _geomean(run, gate.V4), V5H_GM: _geomean(run, gate.V5H)}


def _load(name: str, path: Path) -> dict[str, Any]:
    run = gate.load_eval_run(path)
    family = run.receipt.get("family")
    if not isinstance(family, str) or not family.strip():
        raise ValueError("missing model family")
    artifact = gate.relative_path(path.parent, run.receipt.get("artifact"), "artifact")
    if not artifact.is_file() or not artifact.stat().st_size:
        raise ValueError("expected a nonempty artifact file")
    with artifact.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != run.evidence["artifact_sha256"]:
            raise ValueError("artifact SHA-256 mismatch")
    return {"name": name, "family": family, "metrics": _metrics(run), "evidence": run.evidence}


def _read_run(spec: str) -> dict[str, Any]:
    name, _, path = spec.partition("=")
    if not path.strip() or not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise ValueError("expected NAME=RECEIPT")
    try:
        return _load(name, Path(path))
    except (OSError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name}: {exc}") from exc


def _compare(row: dict[str, Any], baseline: dict[str, Any]) -> None:
    metrics = row["metrics"]
    deltas = {k: round(value - baseline["metrics"][k], 3) for k, value in metrics.items()}
    reasons = [f"{key} regressed" for key, delta in deltas.items() if delta < 0]
    if deltas[COMBINED] == 0:
        reasons.append("combined_157 did not improve")
    for key, floor in gate.FLOORS.items():
        if metrics[key] < floor:
            reasons.append(f"{key} below {floor}")
    row.update(deltas=deltas, decision="hold" if reasons else "eligible", reasons=reasons)


def _rank(row: dict[str, Any]) -> tuple:
    scores = row["metrics"]
    return -scores[COMBINED], -scores[V5H_GM], -scores[V4_GM], row["name"]


def build_leaderboard(baseline: str, runs: list[str], verify: str | None = None) -> dict[str, Any]:
    base = _read_run(baseline)
    entries: dict[str, dict[str, Any]] = {}
    digests = {base["evidence"]["artifact_sha256"]}
    for spec in runs:
        row = _read_run(spec)
        name = row["name"]
        if name == base["name"] or name in entries:
            raise ValueError(f"duplicate run name: {name}")
        if row["family"] != base["family"]:
            raise ValueError(f"{name}: different model family from baseline")
        digest = row["evidence"]["artifact_sha256"]
        if digest in digests:
            raise ValueError(f"{name}: duplicate artifact SHA-256")
        digests.add(digest)
        _compare(row, base)
        entries[name] = row

    board = sorted(entries.values(), key=_rank)
    for rank, row in enumerate(board, 1):
        row["rank"] = rank
    report = {"schema": "lora-sweep-leaderboard/1", "family": base["family"], "baseline": base, "leaderboard": board}
    if verify is not None:
        if verify not in entries:
            raise ValueError("--verify must name a candidate run")
        report["verification"] = {"name": verify, "decision": entries[verify]["decision"]}
    return report


def _cell(row: dict[str, Any], key: str, total: int | None = None) -> str:
    value = row["metrics"][key]
    text = f"{value}/{total}" if total else f"{value:.3f}x"
    if "deltas" in row:
        delta = row["deltas"][key]
        text += f" ({delta:+d})" if total else f" ({delta:+.3f})"
    return text


def render_markdown(report: dict[str, Any]) -> str:
    lines = ["# LoRA sweep", "", "Deltas are relative to the baseline. Geomeans use passing tasks only.", "",
             "| Rank | Run | Combined-157 | OptBench-v4 geomean | Unseen v5h geomean | General-5 | Canary-50 | Decision | Artifact SHA-256 |",
             "|---:|---|---:|---:|---:|---:|---:|---|---|"]
    for row in [report["baseline"], *report["leaderboard"]]:
        cells = [str(row.get("rank", "–")), row["name"], _cell(row, COMBINED, 157), _cell(row, V4_GM),
                 _cell(row, V5H_GM), _cell(row, gate.GENERAL, 5), _cell(row, gate.CANARY, 50),
                 row.get("decision", "baseline"), f"`{row['evidence']['artifact_sha256']}`"]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    for row in report["leaderboard"]:
        if row["reasons"]:
            lines.append(f"- {row['name']}: " + "; ".join(row["reasons"]))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", required=True, metavar="NAME=RECEIPT")
    parser.add_argument("--run", required=True, action="append", metavar="NAME=RECEIPT")
    parser.add_argument("--verify", metavar="NAME", help="exit 1 if this candidate is held")
    parser.add_argument("--out-dir", required=True, type=Path, help="new directory for leaderboard.json and leaderboard.md")
    args = parser.parse_args(argv)
    try:
        report = build_leaderboard(args.baseline, args.run, args.verify)
        payload = json.dumps(report, allow_nan=False, indent=2) + "\n"
        args.out_dir.mkdir(parents=True, exist_ok=False)
        with atomic_texts(args.out_dir / "leaderboard.md", args.out_dir / "leaderboard.json") as (md, data):
            md.write(render_markdown(report))
            data.write(payload)
    except (OSError, ValueError) as exc:
        print(f"lora_sweep_leaderboard: {exc}", file=sys.stderr)
        return 2
    return 1 if report.get("verification", {}).get("decision") == "hold" else 0


if __name__ == "__main__":
    sys.exit(main())
