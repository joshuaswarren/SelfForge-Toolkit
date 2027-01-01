#!/usr/bin/env python3
r"""Offline release gate for the three SelfForge Gen-8.3 model families.

Supply one receipt per family and generation, for example:
    python scripts/gen83_compare_and_promote.py \
      --candidate 12B-Dense=gen83/12b.json \
      --candidate 30B-Dense=gen83/30b.json \
      --candidate 35B-A3B=gen83/35b.json \
      --baseline 12B-Dense=gen82/12b.json \
      --baseline 30B-Dense=gen82/30b.json \
      --baseline 35B-A3B=gen82/35b.json --out-dir release-gate

Each receipt is a JSON object from the trusted eval/release producer:
    {"schema": "gen83-eval-receipt/1", "family": "12B-Dense",
     "generation": "8.3", "artifact_sha256": "<evaluated artifact SHA-256>",
     "eval_summary": "eval/summary.json", "corpus_sha256": "<training corpus SHA-256>",
     "holdout": "holdout.json"}
Use generation "8.2" and omit corpus_sha256 and holdout for a baseline.
Paths are relative to the receipt. The full-157 evaluator's summary.json and
sibling <suite>.jsonl files are accepted as-is (baselines need only the two
OptBench legs). Holdout is the training admission report with sha256, counts,
rejections, suite (task ID inventory), and benches (including per-bench hits).
The gate validates evidence, not signatures, and cannot detect contamination
outside the screened corpus. Supply receipts from a trusted producer and
publish only the artifact identified by the approved digest.

Require zero contamination, General-5 = 5/5, Canary-50 >= 48/50 and no observed
solve-count regression on either paired OptBench suite. Exact two-sided
McNemar p-values describe discordance, not non-inferiority or a separate floor.
All three model decisions must promote for a batch promote. Exit 0 promotes,
1 holds, 2 is a CLI/output error. A new output directory receives receipt.json
and comparison.md. This command does not upload anything to Hugging Face.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Any

if __package__:
    from .winners_curse import mcnemar_exact_two_sided
else:
    from winners_curse import mcnemar_exact_two_sided

FAMILIES = ("12B-Dense", "30B-Dense", "35B-A3B")
GENERAL, CANARY, V4, V5H = "general_5", "coding_canary_50", "optbench_v4", "optbench_v5h"
EXPECTED = {
    GENERAL: frozenset(("arithmetic", "capital", "extract_year", "format_list", "summary_bound")),
    CANARY: frozenset(f"canary-{i:02d}" for i in range(1, 51)),
    V4: frozenset(f"opt-{i:03d}" for i in range(1, 61)),
    V5H: frozenset(f"v5-hld-{i:03d}" for i in range(1, 43)),
}
PAIRED = (V4, V5H)
FLOORS = {GENERAL: 5, CANARY: 48}
AUDIT_BENCHES = {GENERAL: GENERAL, CANARY: CANARY, V4: V4, V5H: "optbench-v5h"}
INPUT_SCHEMA = "gen83-eval-receipt/1"
OUTPUT_SCHEMA = "gen83-promotion-gate/1"


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    data: dict[str, Any] = {}
    for key, value in pairs:
        _require(key not in data, "duplicate JSON key")
        data[key] = value
    return data


def _nonfinite(token: str) -> None:
    raise ValueError(f"non-finite JSON constant: {token}")


def _finite_float(token: str) -> float:
    value = float(token)
    _require(isfinite(value), "non-finite JSON number")
    return value


def _object(text: str) -> dict[str, Any]:
    try:
        data = json.loads(text, object_pairs_hook=_unique_keys,
                          parse_constant=_nonfinite, parse_float=_finite_float)
    except RecursionError as exc:
        raise ValueError("JSON nesting exceeds parser limit") from exc
    _require(isinstance(data, dict), "expected a JSON object")
    return data


def _load(path: Path, label: str) -> tuple[str, str]:
    try:
        raw = path.read_bytes()
        return raw.decode("utf-8"), sha256(raw).hexdigest()
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError(f"cannot read {label}") from exc


def _digest(value: Any, label: str) -> str:
    _require(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None,
             f"invalid {label} SHA-256")
    return value


def relative_path(root: Path, value: Any, label: str) -> Path:
    _require(isinstance(value, str) and bool(value.strip()), f"missing {label} path")
    path = Path(value)
    _require(not path.is_absolute(), f"{label} path must be relative to the receipt")
    return root / path


def _task_ids(data: Any, suite: str) -> bool:
    expected = EXPECTED[suite]
    return (isinstance(data, list) and len(data) == len(expected)
            and all(isinstance(task, str) for task in data) and set(data) == expected)


def check_counts(score: Any, suite: str, total: int, passed: int) -> None:
    _require(isinstance(score, dict) and type(score.get("total")) is int
             and type(score.get("passed")) is int
             and score["total"] == total and score["passed"] == passed,
             f"{suite}: summary does not match per-task outcomes")


def _load_suite(text: str, suite: str, score: Any) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    id_key = "task_id" if suite in PAIRED else "id"
    for lineno, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = _object(line)
            task, passed = row.get(id_key), row.get("passed")
            if not isinstance(task, str) or task not in EXPECTED[suite]:
                raise ValueError("unexpected or missing task ID")
            _require(task not in rows, "duplicate task ID")
            _require(type(passed) is bool, "passed must be a boolean")
            if suite in PAIRED:
                _require(row.get("verdict") == ("pass" if passed else "fail"),
                         "verifier verdict does not match passed")
            rows[task] = row
        except ValueError as exc:
            raise ValueError(f"{suite} row {lineno}: {exc}") from exc
    _require(rows.keys() == EXPECTED[suite], f"{suite}: incomplete task coverage")
    check_counts(score, suite, len(rows), sum(r["passed"] for r in rows.values()))
    return rows


@dataclass
class EvalRun:
    path: Path
    receipt: dict[str, Any]
    summary: dict[str, Any]
    rows: dict[str, dict[str, dict[str, Any]]]
    evidence: dict[str, Any]

    def outcomes(self, suite: str) -> dict[str, bool]:
        return {task: row["passed"] for task, row in self.rows[suite].items()}


def load_eval_run(path: Path, *, release: tuple[str, str] | None = None) -> EvalRun:
    """Validate a full-157 bundle. Only Gen-8.2 release baselines may omit the guard suites."""
    text, receipt_sha = _load(path, "eval receipt")
    receipt = _object(text)
    required = tuple(EXPECTED)
    if release is not None:
        family, generation = release
        _require(receipt.get("schema") == INPUT_SCHEMA, f"expected {INPUT_SCHEMA}")
        _require(receipt.get("family") == family and receipt.get("generation") == generation,
                 f"expected {family} Gen-{generation}")
        if generation == "8.2":
            required = PAIRED
    return _load_suites(path, receipt, receipt_sha, required)


def _load_suites(path: Path, receipt: dict[str, Any], receipt_sha: str, required: tuple[str, ...]) -> EvalRun:
    artifact = _digest(receipt.get("artifact_sha256"), "evaluated artifact")
    summary_path = relative_path(path.parent, receipt.get("eval_summary"), "eval summary")
    text, summary_sha = _load(summary_path, "eval summary")
    summary = _object(text)
    rows, rows_sha = {}, {}
    for suite in required:
        text, rows_sha[suite] = _load(summary_path.with_name(suite + ".jsonl"), suite + " rows")
        rows[suite] = _load_suite(text, suite, summary.get(suite))
    return EvalRun(path, receipt, summary, rows, {"artifact_sha256": artifact, "receipt_sha256": receipt_sha,
                                                 "summary_sha256": summary_sha, "rows_sha256": rows_sha})


def _audit(candidate: EvalRun) -> dict[str, Any]:
    corpus = _digest(candidate.receipt.get("corpus_sha256"), "training corpus")
    path = relative_path(candidate.path.parent, candidate.receipt.get("holdout"), "holdout audit")
    text, audit_sha = _load(path, "holdout audit")
    audit = _object(text)
    _require(audit.get("sha256") == corpus, "holdout audit corpus SHA-256 does not match training receipt")
    counts, suites, benches = (audit.get(key) for key in ("counts", "suite", "benches"))
    _require(all(isinstance(x, dict) for x in (counts, suites, benches)), "incomplete holdout audit")
    scanned = counts.get("input")
    _require(type(scanned) is int and scanned > 0, "holdout audit must cover a nonempty training corpus")
    contaminated = counts.get("contaminated")
    _require(type(contaminated) is int and contaminated == 0, "holdout audit must report zero contaminated rows")
    _require(type(counts.get("clean")) is int and counts["clean"] == scanned and audit.get("rejections") == [],
             "holdout audit must pass every training row with no rejections")
    for suite, name in AUDIT_BENCHES.items():
        _require(_task_ids(suites.get(suite), suite), f"holdout audit has wrong task inventory for {suite}")
        bench = benches.get(name)
        n = len(EXPECTED[suite])
        _require(isinstance(bench, dict) and type(bench.get("task_ids")) is int and bench["task_ids"] == n
                 and type(bench.get("docs")) is int and bench["docs"] >= n
                 and type(bench.get("gram_count")) is int and bench["gram_count"] > 0,
                 f"holdout audit has an incomplete index for {suite}")
        _digest(bench.get("grams_sha256"), f"holdout {suite} index")
    _require(all(isinstance(b, dict) and type(b.get("hits")) is int and b["hits"] == 0 for b in benches.values()),
             "holdout audit must report zero hits on every indexed benchmark")
    return {"receipt_sha256": audit_sha, "corpus_sha256": corpus, "rows_scanned": scanned, "contaminated": 0}


def _compare(candidate: dict[str, bool], baseline: dict[str, bool]) -> dict[str, Any]:
    # Both arms have already been checked against the same full task registry.
    wins = sum(candidate[task] and not baseline[task] for task in candidate)
    losses = sum(baseline[task] and not candidate[task] for task in candidate)
    n = len(candidate)
    cand_pass, base_pass = sum(candidate.values()), sum(baseline.values())
    return {"n_paired": n, "candidate_passed": cand_pass, "baseline_passed": base_pass,
            "candidate_only": wins, "baseline_only": losses, "both_passed": cand_pass - wins,
            "neither_passed": n - base_pass - wins, "delta_passes": wins - losses,
            "delta_percentage_points": 100 * (wins - losses) / n,
            "mcnemar_p_two_sided_exact": mcnemar_exact_two_sided(wins, losses)}


def _model_gate(family: str, candidate_path: Path | None, baseline_path: Path | None) -> dict[str, Any]:
    reasons: list[str] = []

    def load(path: Path | None, generation: str) -> EvalRun | None:
        if path is None:
            reasons.append(f"missing Gen-{generation} receipt")
            return None
        try:
            return load_eval_run(path, release=(family, generation))
        except ValueError as exc:
            reasons.append(f"Gen-{generation}: {exc}")
            return None

    candidate = load(candidate_path, "8.3")
    baseline = load(baseline_path, "8.2")
    floors, comparisons, audit = {}, {}, None
    if candidate:
        for suite, floor in FLOORS.items():
            outcomes = candidate.outcomes(suite)
            passed, total = sum(outcomes.values()), len(outcomes)
            floors[suite] = {"passed": passed, "total": total, "min_passed": floor, "ok": passed >= floor}
            if passed < floor:
                reasons.append(f"{suite}: {passed}/{total} below {floor}/{total}")
        try:
            audit = _audit(candidate)
        except ValueError as exc:
            reasons.append(str(exc))
    if candidate and baseline:
        if candidate.evidence["artifact_sha256"] == baseline.evidence["artifact_sha256"]:
            reasons.append("Gen-8.3 and Gen-8.2 have the same artifact SHA-256")
        for suite in PAIRED:
            pair = comparisons[suite] = _compare(candidate.outcomes(suite), baseline.outcomes(suite))
            if pair["delta_passes"] < 0:
                reasons.append(f"{suite}: solve-count regression vs Gen-8.2 ({pair['delta_passes']})")
    return {"decision": "hold" if reasons else "promote", "reasons": reasons,
            "candidate": candidate.evidence if candidate else None,
            "baseline": baseline.evidence if baseline else None,
            "contamination_audit": audit, "floors": floors, "comparisons": comparisons}


def build_gate(candidates: dict[str, Path], baselines: dict[str, Path]) -> dict[str, Any]:
    _require((candidates.keys() | baselines.keys()) <= set(FAMILIES), "unknown model family")
    models = {family: _model_gate(family, candidates.get(family), baselines.get(family)) for family in FAMILIES}
    decision = "promote" if all(m["decision"] == "promote" for m in models.values()) else "hold"
    return {"schema": OUTPUT_SCHEMA, "decision": decision, "models": models,
            "policy": {"max_contaminated_rows": 0, "min_passed": dict(FLOORS), "min_optbench_delta_passes": 0}}


def render_markdown(report: dict[str, Any]) -> str:
    lines = ["# SelfForge Gen-8.3 release gate", "", f"**Batch decision: {report['decision'].upper()}**", "",
             "| Model | Decision | Contaminated | General-5 | Canary-50 | OptBench-v4 (Gen-8.3 vs 8.2) | Unseen-v5h (Gen-8.3 vs 8.2) |",
             "|---|---|---:|---:|---:|---|---|"]
    for family, model in report["models"].items():
        audit = model["contamination_audit"]
        cells = [family, model["decision"].upper(), str(audit["contaminated"]) if audit else "n/a"]
        for suite in FLOORS:
            score = model["floors"].get(suite)
            cells.append(f"{score['passed']}/{score['total']}" if score else "n/a")
        for suite in PAIRED:
            pair = model["comparisons"].get(suite)
            cells.append((f"{pair['candidate_passed']}/{pair['n_paired']} vs {pair['baseline_passed']}/{pair['n_paired']}; "
                          f"{pair['delta_passes']:+d} ({pair['delta_percentage_points']:+.2f} pp); "
                          f"p={pair['mcnemar_p_two_sided_exact']:.6g}") if pair else "n/a")
        lines.append("| " + " | ".join(cells) + " |")
    if report["decision"] == "hold":
        lines += ["", "Hold reasons:"]
        for family, model in report["models"].items():
            lines.extend(f"- **{family}:** {reason}" for reason in model["reasons"])
    return "\n".join(lines) + "\n"


def _assignments(items: list[str], flag: str) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for item in items:
        family, sep, path = item.partition("=")
        _require(bool(sep) and family in FAMILIES and bool(path.strip()), f"{flag} expects FAMILY=RECEIPT")
        _require(family not in paths, f"duplicate {flag} for {family}")
        paths[family] = Path(path)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag in ("--candidate", "--baseline"):
        parser.add_argument(flag, action="append", default=[], metavar="FAMILY=RECEIPT", help="repeat for each family")
    parser.add_argument("--out-dir", type=Path, required=True, help="new directory for receipt.json and comparison.md")
    args = parser.parse_args(argv)
    try:
        report = build_gate(_assignments(args.candidate, "--candidate"), _assignments(args.baseline, "--baseline"))
        args.out_dir.mkdir(parents=True, exist_ok=False)
        (args.out_dir / "comparison.md").write_text(render_markdown(report), encoding="utf-8")
        pending = args.out_dir / ".receipt.json.tmp"
        pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        pending.replace(args.out_dir / "receipt.json")
    except (OSError, ValueError) as exc:
        print(f"gen83_compare_and_promote: {exc}", file=sys.stderr)
        return 2
    return 0 if report["decision"] == "promote" else 1


if __name__ == "__main__":
    sys.exit(main())
