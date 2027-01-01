#!/usr/bin/env python3
"""Require a local oracle pass for every sampled 594B rollout (at least 300).

    python3 scripts/g21_rollout_gate.py --samples samples.jsonl --receipts receipts.jsonl

Use the original tools/fireworks_sampler.py stdout and the separate output of
scripts/verify_594b_rollouts.py from trusted local workers. Receipt order may
vary; their line numbers refer to the original sample file. CI checks coverage,
bindings and evidence, not the origin of unsigned files. It never samples,
executes answers or fills in missing grades.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_594b_rollouts as local  # noqa: E402

MIN_ROLLOUTS = 300


def _index_receipts(lines: Iterable[bytes]) -> dict[int, dict]:
    indexed = {}
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = local.decode_row(line)
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"receipts line {number}: invalid JSON or duplicate key") from exc
        source = row.get("line") if isinstance(row, dict) else None
        if type(source) is not int or source < 1:
            raise ValueError(f"receipts line {number}: invalid sample line")
        if source in indexed:
            raise ValueError(f"duplicate receipt for sample line {source}")
        indexed[source] = row
    return indexed


def check(samples: Iterable[bytes], receipts: Iterable[bytes]) -> Counter[str]:
    pending = _index_receipts(receipts)
    verified = Counter()
    for binding, task, _ in local.prepared_samples(samples):
        line = binding["line"]
        if task is None:
            raise ValueError(f"sample line {line}: {binding['reason']}")
        row = pending.pop(line, None)
        if row is None:
            raise ValueError(f"sample line {line}: missing local verifier receipt")
        for key, expected in binding.items():
            if row.get(key) != expected:
                raise ValueError(f"sample line {line}: receipt {key} mismatch")
        if row.get("verdict") != "pass":
            raise ValueError(f"sample line {line}: no passing verdict")
        if binding["verifier"] == "unit":
            evidence = {"verdict": "pass"}
        elif binding["verifier"] in ("cuda", "metal"):
            evidence = local.kernel_evidence(task, row)
            if evidence["verdict"] != "pass":
                raise ValueError(f"sample line {line}: {evidence['reason']}")
        else:
            raise ValueError(f"sample line {line}: unsupported verifier")
        # A pass in the local v1 schema never carries a failure, skip or other fields.
        if row != {**binding, **evidence}:
            raise ValueError(f"sample line {line}: unexpected receipt fields")
        verified[binding["verifier"]] += 1
    if pending:
        raise ValueError(f"receipt for unknown sample line {min(pending)}")
    if verified.total() < MIN_ROLLOUTS:
        raise ValueError(f"verified {verified.total()} rollouts; need at least {MIN_ROLLOUTS}")
    return verified


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--receipts", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        with args.samples.open("rb") as samples, args.receipts.open("rb") as receipts:
            counts = check(samples, receipts)
    except (OSError, ValueError) as exc:
        print(f"G21 rollout gate failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"verified": counts.total(), "by_verifier": counts}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
