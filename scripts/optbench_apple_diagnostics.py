#!/usr/bin/env python3
"""OptBench-Apple run diagnostics, deterministic and stdlib-only.

* Failure clusters: failed receipt rows grouped by the failure signature in the
  verifier's ``reason``.
* Hodoscope export: ``--trace-out`` rows -> one trajectory JSON per task, the
  input of ``hodoscope analyze DIR`` (https://github.com/AR-FORUM/hodoscope,
  MIT) for unsupervised behaviour clusters. Hodoscope calls an LLM and an
  embedding API, so prompts and replies leave the host; this tool does not.
* Two checks taken from the INTELLECT-5-mini report
  (https://www.primeintellect.ai/pretraining): score every model without the
  tasks a ``checkpoint_contamination_audit.py`` report does not call clean, and
  put a 95% bootstrap interval on the solve rate. The interval resamples whole
  families, because variants of one kernel pass or fail together.

``optbench_apple_eval.py`` writes the same report into its run summary.

Usage:
    python3 scripts/optbench_apple_diagnostics.py report receipt.jsonl \
        [--audit audit/report.json]
    python3 scripts/optbench_apple_diagnostics.py three-seed c1.jsonl c2.jsonl c3.jsonl \
        [--baseline b1.jsonl b2.jsonl b3.jsonl]
    python3 scripts/optbench_apple_diagnostics.py hodoscope-export trace.jsonl \
        --out-dir runs/hodoscope/MODEL
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optbench_apple as apple  # noqa: E402  (the shared row_solved scorer)
from checkpoint_contamination_audit import SCHEMA as AUDIT_SCHEMA  # noqa: E402
from checkpoint_contamination_audit import VERDICTS  # noqa: E402
from code_bpb_harness import DEFAULT_BOOTSTRAPS, DEFAULT_SEED  # noqa: E402
from eval_artifacts import require_distinct_paths  # noqa: E402

SCHEMA = "optbench-apple-diagnostics/1"

# First match wins. The anchored entries come first: their free text can quote
# any of the later phrases.
_SIGNATURES = (
    (r"^compile error:", "compile_error"),
    (r"^verify error: (\w+)", "verify_crash"),
    (r"runtime error: (\w+)", "runtime_error"),
    (r"non-tensor output", "non_tensor"),
    (r"non-finite output", "non_finite"),
    (r"exact non-float mismatch|max_abs_err=", "numeric_mismatch"),
    (r"\bshape .* != ", "shape_mismatch"),
    (r"\bdtype .* != ", "dtype_mismatch"),
    (r"^speedup ", "below_speedup_floor"),
)


def failure_signature(reason: str | None) -> str:
    for pattern, name in _SIGNATURES:
        if m := re.search(pattern, reason or ""):
            return f"{name}:{m[1]}" if m.groups() else name
    return "other"


def failure_clusters(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Failed rows grouped by signature, largest cluster first."""
    failed = sorted((r for r in rows if not apple.row_solved(r)), key=lambda r: r["task_id"])
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in failed:
        groups[failure_signature(r.get("reason"))].append(r)
    return [{
        "signature": sig,
        "n": len(members),
        "share_of_failures": round(len(members) / len(failed), 4),
        "task_ids": [r["task_id"] for r in members],
        "families": dict(sorted(Counter(str(r.get("family")) for r in members).items())),
        "example_reason": str(members[0].get("reason") or "")[:200],
    } for sig, members in sorted(groups.items(), key=lambda g: (-len(g[1]), g[0]))]


def solve_rate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Solve rate with a percentile bootstrap 95% CI over task families."""
    out = clustered_mean([(str(r.get("family")), apple.row_solved(r)) for r in rows])
    out["pass_rate"] = out.pop("mean")
    return out


def clustered_mean(scores: Sequence[tuple[str, float]]) -> dict[str, Any]:
    """Task-weighted mean; resample whole families, including repeated draws."""
    families: dict[str, list[float]] = defaultdict(list)
    for family, score in scores:
        families[family].append(score)
    tallies = [(sum(v), len(v)) for _, v in sorted(families.items())]
    out: dict[str, Any] = {"n_tasks": len(scores), "n_families": len(tallies),
                           "mean": None, "ci95": None,
                           "bootstraps": DEFAULT_BOOTSTRAPS, "seed": DEFAULT_SEED}
    if not tallies:
        return out
    rng = random.Random(DEFAULT_SEED)
    draws = []
    for _ in range(DEFAULT_BOOTSTRAPS):
        solved, total = map(sum, zip(*rng.choices(tallies, k=len(tallies))))
        draws.append(solved / total)
    draws.sort()
    out["mean"] = round(sum(s for s, _ in tallies) / len(scores), 4)
    out["ci95"] = [round(draws[math.floor(0.025 * DEFAULT_BOOTSTRAPS)], 4),
                   round(draws[math.ceil(0.975 * DEFAULT_BOOTSTRAPS) - 1], 4)]
    return out


Receipt = Mapping[str, Mapping[str, Any]]


def _seed_scores(runs: Sequence[Receipt], families: Mapping[str, str]) -> dict[str, list[float]]:
    if len(runs) != 3:
        raise ValueError("expected exactly three seed receipts")
    for run in runs:
        if run.keys() != families.keys():
            raise ValueError("unmatched task IDs across seed receipts")
        for task, family in families.items():
            if not isinstance(family, str) or not family.strip() or run[task].get("family") != family:
                raise ValueError(f"{task}: missing or mismatched family")
    counts = [sum(apple.row_solved(run[t]) for run in runs) for t in families]
    return {"pass@1": [n / 3 for n in counts],
            "Best@3": [n > 0 for n in counts],
            "Worst@3": [n == 3 for n in counts]}


def three_seed_report(candidate: Sequence[Receipt],
                      baseline: Sequence[Receipt] | None = None) -> dict[str, Any]:
    """Reduce seeds within tasks, then bootstrap task scores and paired differences."""
    if not candidate or not candidate[0]:
        raise ValueError("empty candidate receipts")
    families = {t: candidate[0][t].get("family", "") for t in sorted(candidate[0])}
    new = _seed_scores(candidate, families)
    scores = {"candidate": new}
    if baseline is not None:
        base = _seed_scores(baseline, families)
        scores["baseline"] = base
        scores["paired_delta"] = {
            key: [a - b for a, b in zip(new[key], base[key])] for key in new}
    return {label: {metric: clustered_mean(list(zip(families.values(), values)))
                    for metric, values in metrics.items()}
            for label, metrics in scores.items()}


def load_audit(path: Path) -> dict[str, str]:
    """``{task_id: verdict}`` from a contamination audit ``report.json``."""
    report = json.loads(path.read_text(encoding="utf-8"))
    try:
        if report["schema"] != AUDIT_SCHEMA:
            raise ValueError(f"{path}: audit schema is not {AUDIT_SCHEMA}")
        verdicts = {t: d["verdict"] for t, d in report["documents"].items()}
    except (KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"{path}: malformed audit report ({e!r})") from e
    if bad := sorted(t for t, v in verdicts.items() if v not in VERDICTS):
        raise ValueError(f"{path}: audit has unknown verdicts for {bad[:5]}")
    return verdicts


def audit_exclusions(task_ids: Sequence[str], audit: Mapping[str, str]) -> dict[str, str]:
    """``{task_id: verdict}`` for every task that must not be scored."""
    if missing := sorted(set(task_ids) - audit.keys()):
        raise ValueError(f"audit does not cover {len(missing)} tasks: {missing[:5]}")
    return {t: audit[t] for t in sorted(set(task_ids)) if audit[t] != "clean"}


def diagnose(rows: Sequence[Mapping[str, Any]],
             audit: Mapping[str, str] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"schema": SCHEMA,
                           "failure_clusters": failure_clusters(rows),
                           "solve_rate": solve_rate(rows)}
    if audit is not None:
        excluded = audit_exclusions([r["task_id"] for r in rows], audit)
        out["clean"] = {"excluded": excluded,
                        "solve_rate": solve_rate([r for r in rows if r["task_id"] not in excluded])}
    return out


def _trajectory(row: Mapping[str, Any]) -> dict[str, Any]:
    task_id = str(row.get("task_id") or "")
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9._-]*", task_id):
        raise ValueError(f"unsafe task_id for a file name: {task_id!r}")
    trace = row.get("trace")
    if not isinstance(trace, Mapping):
        raise ValueError(f"{task_id}: no trace; export the eval's --trace-out file")
    # prompt_messages holds every turn except the last reply.
    messages = trace.get("prompt_messages")
    if not isinstance(messages, list):
        raise ValueError(f"{task_id}: trace prompt_messages is not a list")
    messages = list(messages)
    detail = trace.get("turns_detail")
    if detail is not None and not isinstance(detail, list):
        raise ValueError(f"{task_id}: trace turns_detail is not a list")
    if detail:
        last = detail[-1]
        if not isinstance(last, Mapping) or not isinstance(last.get("response"), str):
            raise ValueError(f"{task_id}: the last turn detail carries no response text")
        messages.append({"role": "assistant", "content": last["response"]})
    solved = apple.row_solved(row)
    meta = {k: row.get(k) for k in ("task_id", "tier", "family", "regime", "reason",
                                    "turns", "total_tokens")}
    meta |= {"score": float(solved),
             "cluster": "pass" if solved else failure_signature(row.get("reason"))}
    return {"id": task_id, "messages": messages, "metadata": meta}


def export_hodoscope(rows: Sequence[Mapping[str, Any]], out_dir: Path) -> None:
    """Write one Hodoscope trajectory per trace row. Validates every row first."""
    files = {f"{t['id']}.json": t for t in map(_trajectory, rows)}
    # Hodoscope reads every *.json in the directory, so a leftover would be analyzed too.
    if stale := sorted(p.name for p in out_dir.glob("*.json") if p.name not in files):
        raise ValueError(f"{out_dir} holds other JSON files, e.g. {stale[:3]}; use an empty directory")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, traj in files.items():
        (out_dir / name).write_text(json.dumps(traj, indent=2) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    import optbench_apple_compare as cmp  # compare imports this module

    ap = argparse.ArgumentParser(description="OptBench-Apple run diagnostics")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report", help="failure clusters and solve-rate CI of a receipt")
    r.add_argument("receipt", type=Path)
    r.add_argument("--audit", type=Path, default=None)
    s = sub.add_parser("three-seed", help="three matched seed runs per model, in seed order")
    s.add_argument("candidate", nargs=3, type=Path)
    s.add_argument("--baseline", nargs=3, type=Path)
    h = sub.add_parser("hodoscope-export", help="trace rows -> Hodoscope trajectory dir")
    h.add_argument("trace", type=Path)
    h.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)

    try:
        if args.cmd == "report":
            audit = load_audit(args.audit) if args.audit else None
            rows = list(cmp.load_rows(args.receipt).values())
            print(json.dumps(diagnose(rows, audit), indent=2))
        elif args.cmd == "three-seed":
            def load_seeds(paths):
                require_distinct_paths({f"seed {i}": p for i, p in enumerate(paths)})
                return [cmp.load_rows(p) for p in paths]

            baseline = load_seeds(args.baseline) if args.baseline else None
            print(json.dumps(three_seed_report(load_seeds(args.candidate), baseline), indent=2))
        else:
            rows = list(cmp.load_rows(args.trace).values())
            export_hodoscope(rows, args.out_dir)
            print(f"{len(rows)} trajectories -> {args.out_dir}")
    except (OSError, ValueError) as e:
        ap.error(str(e))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
