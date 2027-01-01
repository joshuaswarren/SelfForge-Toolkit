#!/usr/bin/env python3
"""Compare a frozen candidate with a baseline on all 42 OptBench-v5h tasks.

Read one JSONL row per task: task_id and boolean solved, or boolean passed
with a matching verdict. Exit 0 on a tie or improvement, 1 on a regression
or a missed floor, and 2 on invalid evidence, arguments or output errors.
This offline guard follows the Gen-8.3 solve-count rule. It does not promote.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

if __package__:
    from .eval_artifacts import atomic_text, require_distinct_paths
    from .gen83_compare_and_promote import _compare, _object, _require
    from .optbench_v5h import HELDOUT_MANIFEST_SHA256, load_tasks_v5h
else:
    from eval_artifacts import atomic_text, require_distinct_paths
    from gen83_compare_and_promote import _compare, _object, _require
    from optbench_v5h import HELDOUT_MANIFEST_SHA256, load_tasks_v5h

SCHEMA = "optbench-v5h-guard/1"


def _outcome(row: dict, task) -> bool:
    _require(row.get("error") is None and not row.get("skipped") and not row.get("skip"), "error or skip")
    solved = row.get("solved", row.get("passed"))
    _require(type(solved) is bool, "expected a boolean solved or passed value")
    if "passed" in row:
        _require(row["passed"] is solved, "passed must be boolean and agree with solved")
    if "verdict" in row or "solved" not in row:
        _require(row.get("verdict") == ("pass" if solved else "fail"), "missing or inconsistent verdict")
    for field in ("tier", "family", "regime", "variant"):
        if field in row:
            expected = getattr(task, field)
            _require(type(row[field]) is type(expected) and row[field] == expected,
                     f"{field} does not match {task.task_id}")
    return solved


def _load(path: Path, canonical: dict) -> dict[str, bool]:
    outcomes = {}
    with path.open(encoding="utf-8") as stream:
        for lineno, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = _object(line)
                task_id = row.get("task_id")
                _require(isinstance(task_id, str) and task_id in canonical, f"unknown task ID {task_id!r}")
                _require(task_id not in outcomes, f"duplicate task ID {task_id}")
                outcomes[task_id] = _outcome(row, canonical[task_id])
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: {exc}") from exc
    missing = sorted(canonical.keys() - outcomes.keys())
    _require(not missing, f"{path}: missing task IDs: {', '.join(missing)}")
    return outcomes


def _evaluate(baseline: Path, candidate: Path, min_pass: int | None) -> dict:
    tasks = {task.task_id: task for task in load_tasks_v5h()}
    _require(min_pass is None or 0 <= min_pass <= len(tasks), f"--min-pass must be between 0 and {len(tasks)}")
    base, cand = _load(baseline, tasks), _load(candidate, tasks)
    pair = _compare(cand, base)
    reasons = []
    if pair["delta_passes"] < 0:
        reasons.append(f"solve-count regression: {pair['candidate_passed']} vs {pair['baseline_passed']}")
    if min_pass is not None and pair["candidate_passed"] < min_pass:
        reasons.append(f"candidate {pair['candidate_passed']}/{len(tasks)} below --min-pass {min_pass}")
    return {"schema": SCHEMA, "ok": not reasons, "reasons": reasons, **pair,
            "task_ids_lost": sorted(t for t in tasks if base[t] and not cand[t]),
            "task_ids_gained": sorted(t for t in tasks if cand[t] and not base[t]),
            "min_pass": min_pass, "manifest_sha256": HELDOUT_MANIFEST_SHA256}


def _negative_control() -> int:
    rows = [{"task_id": task.task_id, "solved": True} for task in load_tasks_v5h()]
    with tempfile.TemporaryDirectory() as tmp:
        base, cand = Path(tmp) / "base.jsonl", Path(tmp) / "cand.jsonl"
        base.write_text("".join(json.dumps(row) + "\n" for row in rows))
        cand.write_bytes(base.read_bytes())
        honest = _evaluate(base, cand, None)
        rows[0]["solved"] = False
        cand.write_text("".join(json.dumps(row) + "\n" for row in rows))
        loss = _evaluate(base, cand, None)
    caught = not loss["ok"] and loss["delta_passes"] == -1 and loss["task_ids_lost"] == [rows[0]["task_id"]]
    print(json.dumps({"gate_caught": caught, "honest_pass": honest["ok"]}))
    return 0 if caught and honest["ok"] else 1


def _invalid(exc: Exception) -> dict:
    return {"schema": SCHEMA, "ok": False, "reasons": [str(exc)]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="baseline JSONL")
    parser.add_argument("--candidate", type=Path, help="frozen candidate JSONL")
    parser.add_argument("--out-json", type=Path, help="also write the report atomically to this file")
    parser.add_argument("--min-pass", type=int, help="optional candidate solve floor (0-42)")
    parser.add_argument("--negative-control", action="store_true", help="check an honest tie and a deliberate loss")
    args = parser.parse_args(argv)
    try:
        if args.negative_control:
            _require(not (args.baseline or args.candidate or args.out_json or args.min_pass is not None),
                     "use --negative-control alone")
            return _negative_control()
        _require(args.baseline and args.candidate, "--baseline and --candidate are required")
        paths = {"baseline": args.baseline, "candidate": args.candidate}
        if args.out_json:
            paths["out-json"] = args.out_json
        require_distinct_paths(paths)
        try:
            report = _evaluate(args.baseline, args.candidate, args.min_pass)
            code = 0 if report["ok"] else 1
        except (OSError, ValueError, RuntimeError) as exc:
            report, code = _invalid(exc), 2
        text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
        if args.out_json:
            with atomic_text(args.out_json) as stream:
                stream.write(text + "\n")
    except (OSError, ValueError, RuntimeError) as exc:
        print(json.dumps(_invalid(exc)))
        return 2
    print(text)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
