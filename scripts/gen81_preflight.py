#!/usr/bin/env python3
"""Gen-8.1 preflight validator: refuse a run before anything is allocated on a GPU.

The config and its curated-rows file are checked against the three standing
Gen-8.1 rules. Only the standard library and PyYAML are imported, so this runs
where there is no torch and no CUDA device:

    curated rows   at least 1200 rows in the JSONL file
    dense lr       the dense stage's learning rate is above 0 and at most 3e-5
    post_step      a Fisher-catalyzed step: kind fisher_catalyzed, lambda and rho
                   above 0 and at most 1, fisher_on retained or new

The post_step bounds are the ones ``scripts/catalyst_merge.py`` enforces when it
writes a merge. This file mirrors them, and ``tests/test_gen81_preflight.py``
holds the two together.

Config (YAML). Both sections are required: a recipe cannot drop a rule by
leaving its section out.

    dense:
      lr: 3.0e-5
    post_step:
      kind: fisher_catalyzed
      lambda: 0.25
      rho: 0.2
      fisher_on: retained

Write a rate with a decimal point (3.0e-5, not 3e-5): PyYAML reads ``3e-5`` as
the text "3e-5", and text is refused.

Rows are counted, not judged. Every non-blank line must be a JSON object; what
is in the rows, duplicates and topics stay with the corpus builder
(``applesilicon_specialist_corpus.load_pairs``). This does not look for the
Fisher file or the catalyst adapter.

Exit status: 0 the run may start; 1 refused, every broken rule listed; 2 bad
input (a file that cannot be read or parsed).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

MIN_CURATED_ROWS = 1200
DENSE_LR_CAP = 3e-5
POST_STEP_KIND = "fisher_catalyzed"
FISHER_ON = ("retained", "new")  # catalyst_merge.FISHER_ON


class BadInput(ValueError):
    """A file that cannot be read or parsed."""


def count_curated_rows(path: Path) -> int:
    """Count the JSON objects in a JSONL file; blank lines are not rows."""
    count = 0
    try:
        with path.open(encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as e:
                    raise BadInput(f"{path}:{lineno}: not JSON ({e.msg})") from None
                if not isinstance(row, dict):
                    raise BadInput(
                        f"{path}:{lineno}: row is {type(row).__name__}, not an object")
                count += 1
    except OSError as e:
        raise BadInput(f"{path}: {e.strerror}") from None
    return count


def load_config(path: Path) -> dict[str, Any]:
    """Read a YAML config whose top level is a mapping."""
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise BadInput(f"{path}: {e.strerror}") from None
    except yaml.YAMLError as e:
        raise BadInput(f"{path}: not YAML ({str(e).splitlines()[0]})") from None
    if not isinstance(config, dict):
        raise BadInput(f"{path}: top level is {type(config).__name__}, not a mapping")
    return config


def _positive_number(value: Any) -> float | None:
    """A finite number above 0, or None. ``True`` is not a number here."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) and number > 0 else None


def _not_a_number(name: str, value: Any) -> str:
    if isinstance(value, str):
        return (f"{name}: {value!r} is a string, not a number "
                f"(write exponents with a decimal point, 3.0e-5)")
    return f"{name}: {value!r} is not a positive finite number"


def check_dense_lr(dense: Any) -> list[str]:
    """The dense stage's learning rate: present, positive, finite, at most the cap."""
    if not isinstance(dense, Mapping):
        return ["dense: section is missing" if dense is None
                else f"dense: section is {type(dense).__name__}, not a mapping"]
    if "lr" not in dense:
        return ["dense.lr: missing"]
    lr = _positive_number(dense["lr"])
    if lr is None:
        return [_not_a_number("dense.lr", dense["lr"])]
    if lr > DENSE_LR_CAP:
        return [f"dense.lr: {dense['lr']!r} is above the cap of {DENSE_LR_CAP:g}"]
    return []


def check_post_step(post_step: Any) -> list[str]:
    """A Fisher-catalyzed post-step, within the bounds catalyst_merge enforces."""
    if not isinstance(post_step, Mapping):
        return ["post_step: section is missing" if post_step is None
                else f"post_step: section is {type(post_step).__name__}, not a mapping"]
    problems = []
    for key, allowed in (("kind", (POST_STEP_KIND,)), ("fisher_on", FISHER_ON)):
        if key not in post_step:
            problems.append(f"post_step.{key}: missing")
        elif post_step[key] not in allowed:
            wanted = f"must be {allowed[0]}" if len(allowed) == 1 else f"must be one of {allowed}"
            problems.append(f"post_step.{key}: {post_step[key]!r}, {wanted}")
    for key in ("lambda", "rho"):
        if key not in post_step:
            problems.append(f"post_step.{key}: missing")
            continue
        number = _positive_number(post_step[key])
        if number is None:
            problems.append(_not_a_number(f"post_step.{key}", post_step[key]))
        elif number > 1:
            problems.append(f"post_step.{key}: {post_step[key]!r} is above 1")
    return problems


def validate(config: Mapping[str, Any], curated_rows: int) -> list[str]:
    """Every broken rule, in config order. An empty list means the run may start."""
    problems = []
    if curated_rows < MIN_CURATED_ROWS:
        problems.append(f"curated rows: {curated_rows}, fewer than {MIN_CURATED_ROWS}")
    problems += check_dense_lr(config.get("dense"))
    problems += check_post_step(config.get("post_step"))
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Refuse a Gen-8.1 run that breaks a standing rule, before a GPU is allocated")
    ap.add_argument("--config", type=Path, required=True, help="Gen-8.1 config (YAML)")
    ap.add_argument("--curated", type=Path, required=True, help="curated rows (JSONL)")
    args = ap.parse_args(argv)
    try:
        config = load_config(args.config)
        rows = count_curated_rows(args.curated)
    except BadInput as e:
        print(f"BAD INPUT  {e}", file=sys.stderr)
        return 2

    dense, post = config.get("dense"), config.get("post_step")
    summary = (f"curated rows {rows} (at least {MIN_CURATED_ROWS}); "
               f"dense.lr {dense.get('lr') if isinstance(dense, Mapping) else None} "
               f"(at most {DENSE_LR_CAP:g}); post_step "
               + (" ".join(f"{key} {post.get(key)}" for key in
                           ("kind", "lambda", "rho", "fisher_on"))
                  if isinstance(post, Mapping) else repr(post)))
    problems = validate(config, rows)
    if problems:
        print(summary)
        for problem in problems:
            print(f"REFUSED  {problem}")
        return 1
    print(f"PASS  {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
