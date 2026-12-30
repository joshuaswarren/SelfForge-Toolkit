#!/usr/bin/env python3
"""Grade captured Inkling 2 Small (594B) answers locally, one JSONL receipt per rollout.

    python3 scripts/verify_594b_rollouts.py samples.jsonl > receipts.jsonl
    python3 scripts/verify_594b_rollouts.py --allow-kernel-execution < kernels.jsonl

Input is tools/fireworks_sampler.py stdout: one sealed selfforge-teacher-rollout/1
per line, including messages and response. The first user message must match a
public OptBench-v5, OptBench-Apple or bugfix-gauntlet prompt. If supplied, task_id
must agree. Only the local task supplies references, tests and timing thresholds.

CUDA and Metal require --allow-kernel-execution on a disposable, network-isolated
worker without secrets: OptBench executes generated Python in a fresh process,
NOT a security sandbox. Unit-test patches always use the gauntlet sandbox. No
provider requests, CPU fallback, or credit for skipped tests. Exit 0 for all
pass, 1 for any failure, 2 for empty or unreadable input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bugfix_gauntlet as gauntlet  # noqa: E402
import optbench_apple as apple  # noqa: E402
import optbench_apple_eval as apple_eval  # noqa: E402
import optbench_v5 as v5  # noqa: E402
import optbench_v5_eval as v5_eval  # noqa: E402
from selfforge import teacher_rollout_verifier as teacher  # noqa: E402

SCHEMA = "selfforge-594b-rollout-receipt/1"
Task = v5.TaskV5 | apple.TaskApple | gauntlet.Task


def _catalog() -> dict[str, Task]:
    """Bind the actual question, not a sampler-supplied grader name, to its oracle."""
    tasks = {}
    for cases, prompt in (
        (v5.load_tasks_v5(), v5.task_prompt_v5),
        (apple.load_tasks_apple(), apple.task_prompt_apple),
        (gauntlet.load_tasks(gauntlet.DEFAULT_TASKS), gauntlet.build_prompt),
    ):
        for task in cases:
            question = prompt(task)
            if question in tasks:
                raise ValueError("ambiguous local task prompt")
            tasks[question] = task
    return tasks


def _fail(reason: str) -> dict[str, Any]:
    return {"verdict": "fail", "reason": reason}


def _unit(task: gauntlet.Task, response: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as scratch:
        result = gauntlet.run_task(
            task, lambda prompt, max_tokens: (response, None), Path(scratch),
            max_tokens=8192, allow_unsafe=False,
        )
    if result.skipped or not result.passed:
        return _fail(result.skip_reason or result.error or "unit tests failed")
    return {"verdict": "pass"}


def _kernel(task: v5.TaskV5 | apple.TaskApple, response: str) -> dict[str, Any]:
    if isinstance(task, v5.TaskV5):
        source = v5_eval.extract_candidate_source(response)
        verify, device = v5.verify_v5_pair, "cuda"
    else:
        # PyTorch's MPSFallback.mm enables fallback for any value except unset or "0".
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
            return _fail("disable MPS CPU fallback for Metal verification")
        source = apple_eval.extract_candidate_source(response)
        verify, device = apple.verify_apple_pair_isolated, "mps"
    if not source:
        return _fail("no kernel source")
    result = verify(source, task, device=device, timing_iters=16, min_speedup=task.min_speedup)
    if result.get("verdict") != "pass":
        return _fail(result.get("reason") or "kernel verification failed")
    speedup = result.get("speedup")
    if type(speedup) not in (int, float) or not task.min_speedup <= speedup < math.inf:
        return _fail("missing or insufficient measured speedup")
    error = result.get("max_abs_err")
    if type(error) not in (int, float) or not 0 <= error < math.inf:
        return _fail("missing or invalid parity measurement")
    return {"verdict": "pass", "speedup": speedup, "max_abs_err": error}


def _grade(trace: dict, catalog: dict[str, Task], receipt: dict, allow_kernel_execution: bool) -> dict:
    messages = trace.get("messages")
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        return _fail("invalid messages")
    question = next((m.get("content") for m in messages if m.get("role") == "user"), None)
    task = catalog.get(question) if isinstance(question, str) else None
    if task is None:
        return _fail("unknown task prompt")
    if isinstance(task, gauntlet.Task):
        receipt.update(task_id=task.id, verifier="unit")
    else:
        receipt.update(task_id=task.task_id, verifier="cuda" if isinstance(task, v5.TaskV5) else "metal")
    if trace.get("task_id", receipt["task_id"]) != receipt["task_id"]:
        return _fail("task_id does not match prompt")
    response = trace.get("response")
    if not isinstance(response, str) or not response.strip():
        return _fail("missing response")
    if isinstance(task, gauntlet.Task):
        return _unit(task, response)
    if receipt["target"] != receipt["verifier"]:
        return _fail("kernel target does not match task")
    if not allow_kernel_execution:
        return _fail("kernel execution requires --allow-kernel-execution")
    return _kernel(task, response)


def receipts(lines: Iterable[bytes], *, allow_kernel_execution: bool = False) -> Iterator[dict]:
    catalog = _catalog()
    seen: set[str] = set()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        receipt = {
            "schema": SCHEMA, "line": number,
            "input_sha256": hashlib.sha256(line.rstrip(b"\r\n")).hexdigest(),
        }
        try:
            trace = json.loads(line.decode("utf-8"), object_pairs_hook=teacher._object_without_duplicate_keys)
        except (ValueError, RecursionError):
            yield {**receipt, **_fail("invalid JSON or duplicate key")}
            continue
        try:
            report = teacher.verify_teacher_rollout(trace)
            receipt.update(trace_id=report.trace_id, target=report.target)
            if not report.accepted:
                result = _fail("teacher verification failed")
                receipt["findings"] = [f.code for f in report.findings]
            elif report.trace_id in seen:
                result = _fail("duplicate trace_id")
            else:
                seen.add(report.trace_id)
                receipt["trace_sha256"] = trace["trace_sha256"]
                result = _grade(trace, catalog, receipt, allow_kernel_execution)
        except Exception as exc:  # one broken verifier must not lose the rest of the stream
            result = _fail(f"verifier error: {type(exc).__name__}")
        yield {**receipt, **result}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("samples", nargs="?", type=argparse.FileType("rb"), default="-")
    parser.add_argument("--allow-kernel-execution", action="store_true",
                        help="execute generated Python on an isolated CUDA or Metal host")
    args = parser.parse_args(argv)
    count = failed = 0
    try:
        for row in receipts(args.samples, allow_kernel_execution=args.allow_kernel_execution):
            print(json.dumps(row, sort_keys=True, allow_nan=False), flush=True)
            count += 1
            failed += row["verdict"] != "pass"
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not count:
        parser.error("no sampled rollouts")
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
