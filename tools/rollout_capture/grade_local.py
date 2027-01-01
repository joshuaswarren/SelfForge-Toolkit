#!/usr/bin/env python3
"""Build the committed G21 sample capture: deterministic synthetic rollouts on stdout.

Pipes 12 sealed ``selfforge-teacher-rollout/1`` rows (synthetic fixture
responses for the py-token-ledger gauntlet unit - no network, no GPU, no
secret) to stdout, for the G21 done-condition receipt:

    python3 tools/rollout_capture/grade_local.py > samples.jsonl
    # grade them locally, then split receipts by verdict:
    python3 scripts/verify_594b_rollouts.py --allow-kernel-execution samples.jsonl \\
        > receipts.jsonl

The committed receipt lives in ``data/receipts/g21_local_verifier_receipt/``;
keep it out of ``data/g21/`` - that directory feeds the 300-rollout promotion
gate, and an evidence receipt that deliberately fails 6 of 12 lines must never
enter it (see docs/g21-local-verifier-receipt.md).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import verify_594b_rollouts as local  # noqa: E402
from selfforge import teacher_rollout_verifier as teacher  # noqa: E402


def main() -> None:
    task = next(t for t in local.gauntlet.load_tasks(local.gauntlet.DEFAULT_TASKS)
                if t.id == "py-token-ledger")
    prompt = local.gauntlet.build_prompt(task)
    fix = task.fix.read_text(encoding="utf-8")
    expected = "[t for t in self._times if t > cutoff]"
    if fix.count(expected) != 1:
        raise ValueError("pinned token-ledger fixture changed")
    cases = {
        "pass": (
            expected,
            "[t for t in self._times if cutoff < t]",
            "[stamp for stamp in self._times if stamp > cutoff]",
            "list(filter(lambda t: t > cutoff, self._times))",
            "list(t for t in self._times if t > cutoff)",
            "[t for t in self._times if bool(t > cutoff)]",
        ),
        "fail": tuple(f"[t for t in self._times if t {op} cutoff]"
                      for op in (">=", "<", "<=", "==", "!=")) + ("list(self._times)",),
    }
    for kind, replacements in cases.items():
        for i, replacement in enumerate(replacements, 1):
            backend, arch = ("cuda", "sm_89") if i % 2 else ("metal", "apple-m4")
            trace = teacher.seal_teacher_rollout({
                "schema": teacher.SCHEMA,
                "trace_id": f"fixture-{kind}-{i:03d}",
                "teacher": {"model": teacher.INKLING_2_SMALL_594B_MODEL,
                            "parameter_count": teacher.TEACHER_PARAMETER_COUNT},
                "target": {"backend": backend, "arch": arch},
                "task_id": task.id,
                "vocab_size": 100,
                "tokens": [8],
                "logits": [{"indices": [8], "values": [1.0]}],
                "messages": [{"role": "user", "content": prompt}],
                "response": fix.replace(expected, replacement),
            })
            print(json.dumps(trace, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
