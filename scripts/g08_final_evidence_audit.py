#!/usr/bin/env python3
"""Semantic audit of G08 trajectories against their harvested input rows.

The schema validator checks shape and internal consistency. This audit additionally
proves that every trajectory is linked to a harvested row and that its loop fields,
patch hash, parity evidence, ABBA medians, and derived decision match that row.
With ``--receipts``, every keep row is also cross-checked against its
``selfforge-rsi3-abba-receipt/1`` evidence file.

    python3 scripts/g08_final_evidence_audit.py \
      --input data/receipts/g08_harvest_inputs.jsonl \
      --trajectories data/receipts/g08_rsi3_trajectories.jsonl \
      --receipts final-receipts --out data/receipts/g08_final_validation.json

Exit 0 when every row links cleanly and the count reaches the target; 1 otherwise.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
INPUT = REPO / "data/receipts/g08_harvest_inputs.jsonl"
TRAJECTORIES = REPO / "data/receipts/g08_rsi3_trajectories.jsonl"

sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))

from selfforge import rd_trajectory as rd  # noqa: E402
import rsi3_promote_wins as promote  # type: ignore  # noqa: E402
import rsi3_stage_verified_wins as stage  # type: ignore  # noqa: E402


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def close_enough(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-12 * max(1.0, abs(float(a)), abs(float(b)))
    return a == b


def _materialize_row(row: dict[str, Any]) -> dict[str, Any]:
    """Apply the stager's Python-repr sub-object materialization to one input row."""
    materialized = dict(row)
    for key in ("timing", "parity", "shape", "meta", "sweep", "compile_stats", "coreglass_profile"):
        parsed = stage._dict_field(materialized, key)  # the stager's exact coercion
        if parsed is not None:
            materialized[key] = parsed
    return materialized


def audit(input_paths: list[Path], trajectories_path: Path, receipts_dir: Path | None,
          *, target: int, loop_context_path: Path | None = None) -> dict[str, Any]:
    """The machine-readable semantic audit report."""
    problems: list[str] = []
    abba_receipts: dict[str, dict[str, Any]] = {}
    if receipts_dir is not None:
        for path in sorted(receipts_dir.glob("*.json")):
            try:
                receipt = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                problems.append(f"receipt unreadable: {path}")
                continue
            if receipt.get("schema") != "selfforge-rsi3-abba-receipt/1":
                problems.append(f"receipt {path.name}: wrong schema")
                continue
            trace = receipt.get("trace_id")
            if trace in abba_receipts:
                problems.append(f"receipt trace_id repeated: {trace}")
            abba_receipts[trace] = receipt

    loop_context = stage.load_loop_context(loop_context_path) if loop_context_path is not None else {}
    inputs: list[dict[str, Any]] = []
    for input_path in input_paths:
        inputs.extend(load_jsonl(input_path))
    by_trace: dict[str, dict[str, Any]] = {}
    for row in inputs:
        trace = row.get("trace_id")
        if trace in by_trace:
            problems.append(f"input trace_id repeated: {trace}")
        by_trace[trace] = row

    trajectories = load_jsonl(trajectories_path)
    if len(trajectories) != target:
        problems.append(f"trajectory count {len(trajectories)} != {target}")
    seen: set[str] = set()
    receipt_linked = 0
    counts: collections.Counter[tuple[str, str | None]] = collections.Counter()
    hardware: collections.Counter[str] = collections.Counter()
    parity_counts: collections.Counter[bool] = collections.Counter()
    for traj in trajectories:
        where = traj.get("trajectory_id", "<missing>")
        schema_problems = rd.validate(traj)
        problems.extend(f"{where}: {p}" for p in schema_problems)
        if schema_problems:
            continue
        if not where.startswith("rsi3:"):
            problems.append(f"{where}: does not use the rsi3: trace prefix")
            continue
        trace = where[len("rsi3:"):]
        if trace in seen:
            problems.append(f"{where}: duplicate trajectory")
            continue
        seen.add(trace)
        raw_source = by_trace.get(trace)
        if raw_source is None:
            problems.append(f"{where}: no harvested input row")
            continue
        source = _materialize_row(raw_source)
        extra = loop_context.get(trace, {})
        values = {
            key: source.get(key) if source.get(key) not in (None, "") else extra.get(key)
            for key in ("hypothesis", "commit_sha", "coreglass_profile")
        }
        hardware_value = next(
            (source[key] for key in ("hardware_id", "host", "machine", "hostname", "box")
             if isinstance(source.get(key), str) and source[key].strip()),
            None)
        if hardware_value is None:
            hardware_value = extra.get("hardware_id")
        expectations = {
            "hypothesis": traj["hypothesis"]["text"],
            "commit_sha": traj["commit_sha"],
            "hardware_id": traj["hardware_id"],
            "coreglass_profile": traj["coreglass_profile"],
        }
        resolved = {**values, "hardware_id": hardware_value}
        for key, expected in expectations.items():
            if resolved.get(key) != expected:
                problems.append(f"{where}: input {key} does not match trajectory")
        if hashlib.sha256(traj["patch"]["diff"].encode()).hexdigest() != traj["patch"]["sha256"]:
            problems.append(f"{where}: patch sha does not match patch diff")
        expected_patch = stage.build_patch(source)
        if expected_patch is None:
            problems.append(f"{where}: input row cannot reproduce a patch")
        elif expected_patch != traj["patch"]["diff"]:
            problems.append(f"{where}: patch diff does not match input row sources")

        parity_ok, parity_err = promote.extract_parity(source)
        if parity_ok != traj["bit_parity"]["ok"] or not close_enough(parity_err, traj["bit_parity"]["max_abs_err"]):
            problems.append(f"{where}: parity evidence does not match input row")
        evidence = stage.abba_evidence(source) if parity_ok else None
        abba = traj["matched_abba"]
        if parity_ok:
            if evidence is None:
                problems.append(f"{where}: parity-pass input lacks matched ABBA medians")
            elif abba is None:
                problems.append(f"{where}: trajectory lacks matched_abba despite parity pass")
            else:
                checks = (
                    ("rounds", evidence["rounds"], abba["rounds"]),
                    ("before_median", evidence["baseline_median_ms"], abba["before_median"]),
                    ("after_median", evidence["candidate_median_ms"], abba["after_median"]),
                )
                for name, harvested, committed in checks:
                    if not close_enough(harvested, committed):
                        problems.append(f"{where}: ABBA {name} {committed!r} != harvested {harvested!r}")
        elif abba is not None:
            problems.append(f"{where}: matched_abba present despite parity failure")

        expected_decision = rd.decide(traj["bit_parity"]["ok"], abba, traj["decision"]["min_speedup"])
        if traj["decision"] != expected_decision:
            problems.append(f"{where}: decision is not derived from parity and ABBA evidence")

        if receipts_dir is not None and traj["decision"]["verdict"] == "keep":
            receipt = abba_receipts.get(trace)
            if receipt is None:
                problems.append(f"{where}: keep row has no matched ABBA receipt")
            else:
                receipt_linked += 1
                if receipt.get("grade") != "win":
                    problems.append(f"{where}: ABBA receipt grade is {receipt.get('grade')!r}, not win")
                rp = receipt.get("parity") or {}
                if rp.get("ok") is not True or not close_enough(rp.get("max_err"), traj["bit_parity"]["max_abs_err"]):
                    problems.append(f"{where}: ABBA receipt parity does not match trajectory")
                ra = receipt.get("abba") or {}
                if abba is None:
                    problems.append(f"{where}: keep row has no trajectory matched_abba")
                else:
                    receipt_checks = (
                        ("rounds", ra.get("rounds"), abba["rounds"]),
                        ("before_median", ra.get("baseline_median_ms"), abba["before_median"]),
                        ("after_median", ra.get("candidate_median_ms"), abba["after_median"]),
                    )
                    for name, receipt_value, trajectory_value in receipt_checks:
                        if not close_enough(receipt_value, trajectory_value):
                            problems.append(
                                f"{where}: ABBA receipt {name} {receipt_value!r} != trajectory {trajectory_value!r}")
        counts[(traj["decision"]["verdict"], traj["decision"]["dead_end"])] += 1
        hardware[traj["hardware_id"]] += 1
        parity_counts[traj["bit_parity"]["ok"]] += 1

    return {
        "schema": "g08-final-validation/1",
        "trajectory_count": len(trajectories),
        "target": target,
        "input_rows": len(inputs),
        "decision_counts": {
            f"{k[0]}/{k[1]}": v
            for k, v in sorted(counts.items(), key=lambda item: (item[0][0], str(item[0][1])))
        },
        "hardware_counts": dict(hardware.most_common()),
        "parity_counts": {str(k): v for k, v in parity_counts.items()},
        "abba_receipt_rows": receipt_linked,
        "problems": problems,
        "ok": not problems and len(trajectories) == target,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, action="append", default=None,
                        help="harvested input JSONL; repeat for multiple inputs")
    parser.add_argument("--trajectories", type=Path, default=TRAJECTORIES)
    parser.add_argument("--out", type=Path, default=None,
                        help="write the JSON report here as well as stdout")
    parser.add_argument("--target", type=int, default=500)
    parser.add_argument("--receipts", type=Path, default=None,
                        help="directory of selfforge-rsi3-abba-receipt/1 JSON files")
    parser.add_argument("--loop-context", type=Path, default=None,
                        help="RSI loop journal used by the stager for missing loop fields")
    args = parser.parse_args(argv)
    input_paths = args.input if args.input is not None else [INPUT]
    result = audit(input_paths, args.trajectories, args.receipts,
                   target=args.target, loop_context_path=args.loop_context)
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
