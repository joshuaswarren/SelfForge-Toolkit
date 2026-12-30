#!/usr/bin/env python3
r"""Validate flat JSONL or emit Adaption Labs AutoScientist create kwargs, entirely offline.

    python scripts/autoscientist_recipe.py validate wins.jsonl --corpus optbench-v4 --method sft
    python scripts/autoscientist_recipe.py recipe pairs.jsonl --corpus agentic-rsi --method dpo \
        --dataset-id "$DATASET_ID"

Use a snapshot of the processed schema. DPO requires an adapted preference_pairs
dataset; raw uploads only support SFT. Never submit benchmark holdouts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

from commontraces_watch import scan_text
from dataset_rlvr_hygiene_gate import _finite_float, _strict_object
import gen8_dataset_hygiene as hygiene

SFT_TARGETS = {"optbench-v4": "source", "optbench-v5h": "source", "agentic-rsi": "response"}
# AutoScientist roles, training_method and minimum effective dataset size (not snapshot size).
METHODS = {
    "sft": (("prompt", "completion"), "instruction", 1000),
    "dpo": (("prompt", "chosen", "rejected"), "alignment", 12000),
}


def _identifier(value: str, kind: str) -> str:
    part = r"[A-Za-z0-9_][A-Za-z0-9_.-]*"
    pattern = f"{part}(/{part})?" if kind == "model" else part
    if not re.fullmatch(pattern, value) or scan_text(value):
        raise ValueError(f"invalid {kind} identifier")
    return value


def _mapping(args, first: dict) -> dict[str, str]:
    roles, _, _ = METHODS[args.method]
    columns = args.columns or roles
    if not args.columns and args.method == "sft" and "completion" not in first:
        columns = ("prompt", SFT_TARGETS[args.corpus])
    if len(columns) != len(roles) or len(set(columns)) != len(roles):
        raise ValueError(f"expected {len(roles)} distinct columns for {', '.join(roles)}")
    return {role: _identifier(name, "column") for role, name in zip(roles, columns)}


def _check_columns(row: dict, mapping: dict[str, str]) -> None:
    for role, column in mapping.items():
        value = row.get(column)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{role} requires nonblank text in column {column}")
    if "chosen" in mapping and row[mapping["chosen"]].strip() == row[mapping["rejected"]].strip():
        raise ValueError("identical chosen and rejected responses")


def _check_training_row(row: dict) -> None:
    if row.get("split", "train") != "train":
        raise ValueError("not a training split")
    if row.get("verified", True) is not True or row.get("solved", True) is not True:
        raise ValueError("unverified row")
    if row.get("verdict", "pass") != "pass" or row.get("outcome", "win") != "win":
        raise ValueError("failed rollout")
    if scan_text("\n".join(hygiene._leaves(row))):
        raise ValueError("private data detected")
    # Screen all fields without interpreting unrelated metadata as chat messages.
    if hygiene.contamination_hits({"record": row}, hygiene.heldout_benches()):
        raise ValueError("held-out benchmark overlap")


def _parse(line: bytes) -> dict:
    try:
        row = json.loads(line.decode("utf-8"), object_pairs_hook=_strict_object,
                         parse_float=_finite_float, parse_constant=_finite_float)
        json.dumps(row, ensure_ascii=False).encode("utf-8")
    except (ValueError, RecursionError) as exc:
        raise ValueError("invalid JSON or duplicate key") from exc
    if not isinstance(row, dict):
        raise ValueError("expected a JSON object")
    return row


def validate(args, *, training: bool = False) -> dict:
    """Fix one mapping for the whole snapshot; never log examples or input paths."""
    mapping = None
    count = 0
    with args.jsonl.open("rb") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = _parse(line)
                if mapping is None:
                    mapping = _mapping(args, row)
                _check_columns(row, mapping)
                if training:
                    _check_training_row(row)
            except ValueError as exc:
                raise ValueError(f"line {number}: {exc}") from exc
            count += 1
    if mapping is None:
        raise ValueError("empty dataset")
    _, method, minimum = METHODS[args.method]
    return {"corpus": args.corpus, "rows": count, "minimum_effective_rows": minimum,
            "training_method": method, "column_mapping": mapping}


def recipe(args) -> dict:
    request = {"dataset_id": _identifier(args.dataset_id, "dataset"), "max_iterations": 1}
    if args.model is not None:
        request["model"] = _identifier(args.model, "model")
    report = validate(args, training=True)
    minimum = report["minimum_effective_rows"]
    if report["rows"] < minimum:
        print(f"Snapshot below minimum: confirm at least {minimum} effective rows before launch.", file=sys.stderr)
    request["training_method"] = report["training_method"]
    request["column_mapping"] = report["column_mapping"]
    if args.method == "dpo":
        request["alignment_dpo_fraction"] = 1.0
    return request


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("validate", help="check columns only, including on evaluation snapshots")
    emit = commands.add_parser("recipe", help="screen training rows and print AutoScientist create kwargs")
    for sub in (check, emit):
        sub.add_argument("jsonl", type=Path, help="local snapshot with the processed dataset's columns")
        sub.add_argument("--corpus", required=True, choices=SFT_TARGETS)
        sub.add_argument("--method", required=True, choices=METHODS)
        sub.add_argument("--columns", nargs="+", help="in role order: prompt completion OR prompt chosen rejected")
    emit.add_argument("--dataset-id", required=True, help="processed dataset ID (preference_pairs for DPO)")
    emit.add_argument("--model", help="optional supported base model ID")
    args = parser.parse_args(argv)
    try:
        result = recipe(args) if args.command == "recipe" else validate(args)
    except OSError:
        print("cannot read dataset", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
