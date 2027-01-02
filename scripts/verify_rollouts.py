#!/usr/bin/env python3
"""594B rollout verifier scaffold (G21).

Validates rollout records against pluggable oracles so the 594B rollout
pipeline has one local gate before GPU time is spent. Three oracle slots
are planned:

  * ``unit``   -- implemented today: pure-CPU reference comparison of
    ``output`` against ``expected`` (numeric compare honors ``atol``;
    everything else compares exactly). This is the oracle CI and offline
    replays use.
  * ``cuda``   -- hook only. The real CUDA unit verifier (run the
    rollout's kernel on CUDA and diff against the unit reference)
    installs through ``load_plugin`` / ``register_oracle``; until then a
    rollout asking for it records an ``error``, never a silent pass.
  * ``metal``  -- same hook contract, Apple GPU oracle, not yet written.

Records are JSONL dicts: ``rollout_id``, ``oracle`` (default ``unit``),
``output``, ``expected``, optional ``atol``. Output is a
``verify-rollouts/1`` receipt; the run verdict is PASS only when every
rollout passed, so an empty run or an uninstalled oracle fails the gate.

Plugins: ``--plugin file.py:func`` imports the file and calls
``func(register)``; the plugin installs its oracles via ``register``
(the same callable as ``register_oracle``).

Usage:
    python3 scripts/verify_rollouts.py --rollouts rollouts.jsonl \\
        --out receipt.json
    python3 scripts/verify_rollouts.py --rollouts rollouts.jsonl \\
        --plugin cuda_verifier.py:install
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Callable

SCHEMA = "verify-rollouts/1"

# An oracle grades one rollout record -> bool. It must not swallow
# errors: raising records an ``error`` verdict, which fails the run.
Oracle = Callable[[dict], bool]

ORACLES: dict[str, Oracle] = {}


def register_oracle(name: str, fn: Oracle) -> None:
    """Install an oracle under ``name`` (the CUDA/Metal hook point)."""
    if not callable(fn):
        raise TypeError(f"oracle {name!r} must be callable, got {fn!r}")
    ORACLES[name] = fn


def load_plugin(spec: str) -> None:
    """Load ``file.py:func`` and call ``func(register_oracle)``."""
    path, _, func = spec.partition(":")
    if not path or not func:
        raise ValueError(f"--plugin wants 'file.py:func', got {spec!r}")
    mod_name = f"_verify_rollouts_plugin_{Path(path).stem}"
    mod_spec = importlib.util.spec_from_file_location(mod_name, path)
    if mod_spec is None or mod_spec.loader is None:
        raise ValueError(f"cannot import plugin file {path!r}")
    module = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(module)
    getattr(module, func)(register_oracle)


def unit_oracle(record: dict) -> bool:
    out, expected = record["output"], record["expected"]
    atol = float(record.get("atol", 0.0))
    if isinstance(out, (int, float)) and isinstance(expected, (int, float)):
        return math.isclose(out, expected, rel_tol=1e-9, abs_tol=atol)
    return out == expected


register_oracle("unit", unit_oracle)


def verify_rollouts(records: list[dict],
                    oracles: dict[str, Oracle] | None = None
                    ) -> dict:
    """Grade every record; errors and fails both fail the whole run."""
    oracles = ORACLES if oracles is None else oracles
    verdicts, counts = [], Counter()
    for rec in records:
        name = rec.get("oracle", "unit")
        fn = oracles.get(name)
        if fn is None:
            v = {"rollout_id": rec.get("rollout_id"), "oracle": name,
                 "verdict": "error",
                 "detail": f"no {name!r} oracle registered (stub hook)"}
        else:
            try:
                ok = bool(fn(rec))
            except Exception as e:  # noqa: BLE001 - a failed grade is data
                v = {"rollout_id": rec.get("rollout_id"), "oracle": name,
                     "verdict": "error", "detail": f"oracle raised: {e}"}
            else:
                v = {"rollout_id": rec.get("rollout_id"), "oracle": name,
                     "verdict": "pass" if ok else "fail"}
        counts[v["verdict"]] += 1
        verdicts.append(v)
    passed = bool(verdicts) and counts["fail"] == 0 and counts["error"] == 0
    return {"schema": SCHEMA, "n_rollouts": len(records),
            "summary": dict(counts), "verdicts": verdicts,
            "verdict": "PASS" if passed else "FAIL"}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="verify rollout records "
                                            "against unit/CUDA/Metal "
                                            "oracles")
    p.add_argument("--rollouts", required=True,
                   help="JSONL rollout records to verify")
    p.add_argument("--out", default=None,
                   help="write the verify-rollouts/1 receipt JSON here "
                        "(default: stdout)")
    p.add_argument("--plugin", action="append", default=[],
                   metavar="FILE:FUNC",
                   help="oracle plugin; FUNC(register) installs oracles, "
                        "e.g. the CUDA unit verifier")
    args = p.parse_args(argv)
    for spec in args.plugin:
        load_plugin(spec)
    records = [json.loads(line)
               for line in Path(args.rollouts).read_text().splitlines()
               if line.strip()]
    receipt = verify_rollouts(records)
    text = json.dumps(receipt, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text + "\n")
    else:
        print(text)
    return 0 if receipt["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
