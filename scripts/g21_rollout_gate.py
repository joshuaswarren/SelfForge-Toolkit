#!/usr/bin/env python3
"""Check a submitted batch of 594B rollouts against its local verifier receipts (at least 300).

    python3 scripts/g21_rollout_gate.py --samples samples.jsonl --receipts receipts.jsonl \\
        [--inference pairs.jsonl --rsi attempts.jsonl --remnic memory/ --probes probes.jsonl]

``samples.jsonl`` is the original tools/fireworks_sampler.py stdout; ``receipts.jsonl`` is the
separate output of scripts/verify_594b_rollouts.py from trusted local workers (for example a CUDA
host that ran with --allow-kernel-execution). Receipt order may vary; their line numbers refer to
the original sample file. The same reference flags the workers used re-derive the bindings here;
without flags the committed, zero-contamination-screened references of
scripts/g21_rollout_batch.py are used.

The gate never executes an answer and fills in no grade. It fails on a missing or extra receipt,
a receipt bound to another line (schema, input_sha256, trace_id, trace_sha256, target), an owner
the references do not confirm, an overall verdict other than pass or any oracle that did not pass,
a kernel line whose task or verified trace is not the one that owns the prompt, kernel evidence
under the task's threshold (unit passes carry the worker's verdict), a sample the teacher verifier
refuses, a repeated trace_id, malformed JSON, or fewer than 300 rollouts.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bugfix_gauntlet as gauntlet  # noqa: E402
import g21_rollout_batch as batch  # noqa: E402
import verify_594b_rollouts as local  # noqa: E402
from selfforge import teacher_rollout_verifier as teacher  # noqa: E402

MIN_ROLLOUTS = 300


def _decode(line: bytes, where: str) -> dict[str, Any]:
    try:
        row = json.loads(line.decode("utf-8"), object_pairs_hook=teacher._object_without_duplicate_keys)
        if not isinstance(row, dict):
            raise ValueError("not a JSON object")
        return row
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{where}: invalid JSON or duplicate key") from exc


def _index_receipts(lines: Iterable[bytes]) -> dict[int, dict]:
    indexed: dict[int, dict] = {}
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        row = _decode(line, f"receipts line {number}")
        source = row.get("line")
        if type(source) is not int or source < 1:
            raise ValueError(f"receipts line {number}: invalid sample line")
        if source in indexed:
            raise ValueError(f"duplicate receipt for sample line {source}")
        indexed[source] = row
    return indexed


def _task_id(task: Any) -> str:
    return task.id if isinstance(task, gauntlet.Task) else task.task_id


def check(samples: Iterable[bytes], receipts: Iterable[bytes], refs: local.References) -> Counter[str]:
    """Counts by kernel verifier; raises ValueError naming the first line that does not check out."""
    pending = _index_receipts(receipts)
    verified: Counter[str] = Counter()
    seen: set[str] = set()
    for number, line in enumerate(samples, 1):
        if not line.strip():
            continue
        where = f"sample line {number}"
        trace = _decode(line, where)
        try:
            report, question, _, owners = local.bind(trace, refs, seen)
        except ValueError as exc:
            raise ValueError(f"{where}: {exc}") from None
        row = pending.pop(number, None)
        if row is None:
            raise ValueError(f"{where}: missing local verifier receipt")
        binding = {"schema": local.SCHEMA, "input_sha256": hashlib.sha256(line.rstrip(b"\r\n")).hexdigest(),
                   "trace_id": report.trace_id, "trace_sha256": trace["trace_sha256"], "target": report.target,
                   "owners": owners}
        for key, expected in binding.items():
            if row.get(key) != expected:
                raise ValueError(f"{where}: receipt {key} mismatch")
        oracles = row.get("oracles")
        if row.get("verdict") != "pass" or not isinstance(oracles, dict) or any(
                not isinstance(oracles.get(o), dict) or oracles[o].get("verdict") != "pass" for o in local.ORACLES):
            raise ValueError(f"{where}: no pass from all four oracles")
        kernel = oracles["kernel"]
        verifier = kernel.get("verifier")
        task = refs.tasks.get(question) if isinstance(question, str) else None
        if verifier in ("unit", "cuda", "metal"):
            if task is None or kernel.get("task_id") != _task_id(task):
                raise ValueError(f"{where}: kernel task_id is not the task that owns the prompt")
            if verifier != ("unit" if isinstance(task, gauntlet.Task) else "cuda" if isinstance(task, local.v5.TaskV5)
                            else "metal"):
                raise ValueError(f"{where}: kernel verifier {verifier!r} is not the task's backend")
            if verifier != "unit":
                evidence = local.kernel_evidence(task, kernel)
                if evidence["verdict"] != "pass":
                    raise ValueError(f"{where}: {evidence['reason']}")
        elif verifier == "verified-trace":
            verified_trace = refs.traces.get(question) if isinstance(question, str) else None
            if verified_trace is None or kernel.get("trace_id") != verified_trace.trace_id:
                raise ValueError(f"{where}: kernel trace_id is not the verified trace that owns the prompt")
        elif verifier != "parse":
            raise ValueError(f"{where}: unsupported kernel verifier {verifier!r}")
        verified[str(verifier)] += 1
    if pending:
        raise ValueError(f"receipt for unknown sample line {min(pending)}")
    if verified.total() < MIN_ROLLOUTS:
        raise ValueError(f"verified {verified.total()} rollouts; need at least {MIN_ROLLOUTS}")
    return verified


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--receipts", required=True, type=Path)
    parser.add_argument("--kernel-traces", type=Path, nargs="*", default=[])
    parser.add_argument("--inference", type=Path, nargs="*", default=[])
    parser.add_argument("--rsi", type=Path, nargs="*", default=[])
    parser.add_argument("--remnic", type=Path)
    parser.add_argument("--probes", type=Path)
    args = parser.parse_args(argv)
    try:
        explicit = args.kernel_traces or args.inference or args.rsi or args.remnic is not None
        refs = (local.load_references(kernel_traces=args.kernel_traces, inference=args.inference, rsi=args.rsi,
                                      remnic=args.remnic, probes=args.probes) if explicit
                else batch.references()[0])
        with args.samples.open("rb") as samples, args.receipts.open("rb") as receipts:
            counts = check(samples, receipts, refs)
    except (OSError, ValueError) as exc:
        print(f"G21 rollout gate failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"verified": counts.total(), "by_verifier": counts}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
