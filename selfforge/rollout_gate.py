"""The gate between the 594B sampler and SFT export: no local oracle pass, no export.

:func:`gate_rollouts` feeds sampled units to an oracle one at a time and hands
back only those it passed. The default oracle is the local verifier,
``scripts/verify_594b_rollouts.py``, which picks the CUDA, Metal or unit-test
grader that owns the prompt. The first unit without a pass raises
:class:`ExportAborted`, whose ``receipt`` names the unit and the failed oracle.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from functools import partial
import hashlib
import json
from typing import Any

from scripts import verify_594b_rollouts as local

ABORT_SCHEMA = "selfforge-594b-export-abort/1"
Trace = dict[str, Any]
# Lazily turns JSONL lines into one receipt per line, in order.
Oracle = Callable[[Iterable[bytes]], Iterator[dict[str, Any]]]


class ExportAborted(ValueError):
    """A sampled unit has no local oracle pass, so nothing may be exported."""

    def __init__(self, reason: str, passed: int, failed: dict[str, Any] | None):
        self.receipt = {
            "schema": ABORT_SCHEMA,
            "ok": False,
            "reason": reason,
            "passed_before_abort": passed,
            "failed": failed,
        }
        unit = f"unit {passed + 1}"
        if failed and failed.get("trace_id"):
            unit += f" ({failed['trace_id']})"
        super().__init__(f"SFT export aborted at {unit}: {reason}")


def local_oracle(*, allow_kernel_execution: bool = False) -> Oracle:
    """The merged local verifier. Kernels fail unless their execution is allowed."""
    return partial(local.receipts, allow_kernel_execution=allow_kernel_execution)


def gate_rollouts(traces: Iterable[Trace], oracle: Oracle) -> Iterator[tuple[Trace, dict[str, Any]]]:
    """Yield each trace with its passing receipt; raise at the first one without.

    The next trace is not requested until the current one has passed, so a
    failure also stops the sampler.
    """
    pending: list[tuple[Trace, str]] = []

    def lines() -> Iterator[bytes]:
        for trace in traces:
            line = json.dumps(trace).encode()
            pending.append((trace, hashlib.sha256(line).hexdigest()))
            yield line + b"\n"

    passed = 0
    for receipt in oracle(lines()):
        if receipt.get("verdict") != "pass":
            reason = receipt.get("reason") or "no passing verdict"
            if receipt.get("findings"):
                reason += ": " + ", ".join(receipt["findings"])
            raise ExportAborted(reason, passed, receipt)
        # A pass counts only for the exact unit that was just handed over.
        if len(pending) != 1 or receipt.get("input_sha256") != pending[0][1]:
            raise ExportAborted("oracle receipt does not match the sampled unit", passed, receipt)
        trace, _ = pending.pop()
        passed += 1
        yield trace, receipt
    if pending:
        raise ExportAborted("oracle returned no receipt", passed, None)
