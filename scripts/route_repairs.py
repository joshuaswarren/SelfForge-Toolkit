#!/usr/bin/env python3
"""Choose the cheapest repair on public failures, then check one frozen arm with Gen-8."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import gen8_promotion_gate as gate
import optbench_v5

TIERS = ("harness", "rewrite", "training")


def route(census: Path) -> dict:
    """One row per failed practice task. Every attempted tier must cover the same cluster."""
    public = {task.task_id for task in optbench_v5.load_tasks_v5()}
    attempts = None
    seen = set()
    solved = dict.fromkeys(TIERS, 0)
    with census.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("task_id"), str):
                raise ValueError("expected one practice failure per row")
            task = row["task_id"]
            if task not in public or task in seen or row.get("solved") is not False:
                raise ValueError(f"expected a unique failed public task: {task}")
            seen.add(task)
            results = row.get("repairs", {})
            if not isinstance(results, dict) or set(results) != set(TIERS[:len(results)]):
                raise ValueError("attempt harness, rewrite and training in order")
            if attempts is not None and attempts != len(results):
                raise ValueError("incomplete repair coverage across practice tasks")
            attempts = len(results)
            for tier, passed in results.items():
                if not isinstance(passed, bool):
                    raise ValueError(f"{task}: need a boolean outcome for {tier}")
                solved[tier] += passed
    if not seen:
        raise ValueError("empty failure cluster")
    tried = TIERS[:attempts]
    for tier in tried:
        if solved[tier] == len(seen):
            if tier != tried[-1]:
                raise ValueError("stop at the first repair that solves the cluster")
            return {"action": "verify", "tier": tier, "tasks": len(seen)}
    if attempts == len(TIERS):
        return {"action": "retry-exhausted", "tasks": len(seen)}
    return {"action": "try", "tier": TIERS[attempts], "tasks": len(seen)}


def _leg(path: Path, leg: str) -> dict:
    data = gate.load_leg(leg, path, paired_rows=True)
    if not data["coverage"]["ok"]:
        raise ValueError(f"{path}: need complete per-item outcomes for {leg}")
    return data


def verify(root: Path, decision: dict) -> dict:
    if decision["action"] != "verify":
        raise ValueError("no frozen repair to verify")
    folder = root / decision["tier"]
    if decision["tier"] == "rewrite":
        patch = folder / "patch.gguf"
        if not patch.is_file() or not 0 < patch.stat().st_size < 100_000:
            raise ValueError("rewrite requires a nonempty patch.gguf under 100 KB")
    baseline = _leg(root / "baseline-v5h.jsonl", gate.LEG_V5H)
    candidate = {leg: _leg(folder / f"{leg}.jsonl", leg) for leg in gate.LEGS}
    return gate.build_gate(candidate, {gate.LEG_V5H: baseline})


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("census", type=Path, help="one cluster of public failures as JSONL")
    parser.add_argument("--verify", type=Path, help="folder of baseline and frozen tier results")
    args = parser.parse_args(argv)
    try:
        decision = route(args.census)
        if args.verify:
            decision["gate"] = verify(args.verify, decision)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(decision, allow_nan=False))
    return int(decision["action"] == "retry-exhausted" or
               ("gate" in decision and not decision["gate"]["promoted"]))


if __name__ == "__main__":
    raise SystemExit(main())
