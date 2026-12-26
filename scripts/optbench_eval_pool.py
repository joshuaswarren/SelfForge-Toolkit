#!/usr/bin/env python3
"""Parallel multi-worker eval machinery: ordered task pool, sandboxed
verify subprocesses, and a content-addressed verdict cache (#17938).

An OptBench/Canary eval run spends wall time on two independent
resources per task: the endpoint chat round-trip (network-bound) and
the local kernel verify (``exec`` of model-generated code under torch).
The serial driver interleaves them task-by-task, 180 deep, so chat and
verify never overlap and every candidate is re-verified even when the
model resubmits an identical kernel.

The pieces here cut that wall time:

* ``run_eval_ordered`` — generic ordered parallel map over tasks: each
  task's eval runs on a worker thread, and rows are emitted in input
  order even though work finishes out of order (receipt determinism +
  incremental durability both kept).
* ``SandboxedVerifier`` — runs each verify in a separate
  ``ProcessPoolExecutor`` worker. Model-generated ``exec`` runs in the
  child, never in the driver (the sandbox), and several verifies run at
  once while other tasks wait on the endpoint.
* ``VerdictCache`` — content-addressed verdict cache keyed on the
  sha256 of the candidate source plus every task field and verify
  parameter that changes the outcome. A resubmitted identical kernel —
  a repeat turn, a suite rerun, a regression-gate re-check — replays
  the recorded verdict instead of re-executing it.

``run_eval_ordered`` and ``SandboxedVerifier`` are driver-agnostic: any
module-level worker function can run under the sandbox, so a canary or
tool-call evaluator can share the same machinery.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _verify_worker(payload: tuple) -> dict[str, Any]:
    """Sandbox worker entry: runs in a child process.

    Re-imports inside the worker so the payload resolves under both
    fork and spawn start methods."""
    src, task, device, timing_iters, min_speedup, timeout_s = payload
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import optbench_v5 as v5  # noqa: E402
    kwargs = {}
    if timeout_s is not None:
        kwargs["timeout_s"] = timeout_s
    return v5.verify_v5_pair(
        src, task, device=device,
        timing_iters=timing_iters, min_speedup=min_speedup, **kwargs)


class SandboxedVerifier:
    """Verify candidates in a pool of child processes.

    ``worker_fn`` must be a module-level function (picklable); the
    default ``_verify_worker`` calls ``optbench_v5.verify_v5_pair``.
    Thread-safe: ``submit`` may be called from several eval threads at
    once, and several verifies proceed concurrently."""

    def __init__(self, workers: int, worker_fn: Callable | None = None):
        self.workers = max(1, int(workers))
        self._pool = ProcessPoolExecutor(max_workers=self.workers)
        self._worker_fn = worker_fn or _verify_worker
        self.completed = 0
        self._lock = threading.Lock()

    def __call__(self, src: str, task: Any, *, device: str = "cuda",
                 timing_iters: int = 0, min_speedup: float = 0.0,
                 timeout_s: float | None = None) -> dict[str, Any]:
        payload = (src, task, device, timing_iters, min_speedup, timeout_s)
        verdict = self._pool.submit(self._worker_fn, payload).result()
        with self._lock:
            self.completed += 1
        return verdict

    def shutdown(self) -> None:
        self._pool.shutdown(wait=True)

    def __enter__(self) -> "SandboxedVerifier":
        return self

    def __exit__(self, *exc) -> bool:
        self.shutdown()
        return False


class VerdictCache:
    """Content-addressed compiled-kernel verdict cache.

    The key is the sha256 of canonical JSON covering the candidate
    source hash, the full task repr (every field that changes the
    verdict), the device, the distribution set, the timing iterations
    and the task's speedup floor — a hit replays the recorded verdict
    dict verbatim, a miss executes and stores. Files are one JSON
    document per key, written atomically, so concurrent workers and
    later runs share the cache safely."""

    def __init__(self, directory: str | Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()

    @staticmethod
    def _task_fingerprint(task: Any) -> dict[str, Any]:
        """Stable per-task fingerprint. ``repr()`` is not it — a plain
        object's repr carries its address. Prefer the canonical export
        row (TaskV5.to_public_row), else the instance's own fields."""
        to_row = getattr(task, "to_public_row", None)
        if callable(to_row):
            return {"public_row": to_row()}
        fields = getattr(task, "__dict__", None)
        if fields:
            return {"fields": {
                k: (v if isinstance(v, (str, int, float, bool, list, dict,
                                        type(None))) else repr(v))
                for k, v in sorted(fields.items())}}
        return {"repr": repr(task)}

    @classmethod
    def key(cls, src: str, task: Any, *, device: str,
            dists: Sequence[str], timing_iters: int,
            extra: Mapping[str, Any] | None = None) -> str:
        canon = {
            "verifier": "optbench_v5.verify_v5_pair",
            "src_sha256": hashlib.sha256(src.encode("utf-8")).hexdigest(),
            "task_id": getattr(task, "task_id", None),
            "task": cls._task_fingerprint(task),
            "device": device,
            "dists": list(dists),
            "timing_iters": int(timing_iters),
            "extra": dict(extra or {}),
        }
        return hashlib.sha256(
            json.dumps(canon, sort_keys=True).encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        return self.dir / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._path(key)
        if not path.exists():
            with self._lock:
                self.misses += 1
            return None
        with self._lock:
            self.hits += 1
        return json.loads(path.read_text())

    def put(self, key: str, verdict: Mapping[str, Any]) -> None:
        path = self._path(key)
        fd, tmp = tempfile.mkstemp(dir=str(self.dir), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(dict(verdict), fh)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def wrap(self, verify_fn: Callable, *, device: str = "cuda",
             dists: Sequence[str] = ("uniform", "sparse", "unaligned"),
             timing_iters: int = 0,
             extra: Mapping[str, Any] | None = None) -> Callable:
        """Wrap a ``verify_fn(src, task)`` with cache lookup."""
        extra = dict(extra or {})

        def cached(src: str, task: Any) -> dict[str, Any]:
            key = self.key(src, task, device=device,
                           dists=dists, timing_iters=timing_iters,
                           extra=extra)
            hit = self.get(key)
            if hit is not None:
                return dict(hit)
            verdict = dict(verify_fn(src, task))
            self.put(key, verdict)
            return verdict
        return cached


def run_eval_ordered(
    items: Sequence[Any],
    work_fn: Callable[[Any], dict[str, Any]],
    *,
    workers: int = 1,
    on_row: Callable[[int, dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Run ``work_fn(item)`` over ``items`` on ``workers`` threads.

    Returns the rows in input order. ``on_row(index, row)`` fires once
    per item in input order too — as soon as the contiguous prefix of
    finished work reaches it — so the caller can stream receipt rows to
    disk deterministically without losing incremental durability.
    ``workers <= 1`` is the plain serial path."""
    rows: list[Any] = [None] * len(items)
    if workers <= 1:
        for i, item in enumerate(items):
            rows[i] = work_fn(item)
            if on_row is not None:
                on_row(i, rows[i])
        return rows
    done: dict[int, dict[str, Any]] = {}
    next_emit = 0
    with ThreadPoolExecutor(max_workers=workers) as tp:
        futures = {tp.submit(work_fn, item): i
                   for i, item in enumerate(items)}
        for fut in as_completed(futures):
            done[futures[fut]] = fut.result()
            while next_emit in done:
                rows[next_emit] = done.pop(next_emit)
                if on_row is not None:
                    on_row(next_emit, rows[next_emit])
                next_emit += 1
    return rows


def _sleep_verify(payload: tuple) -> dict[str, Any]:
    """Bench/test worker: sleeps ``payload[1]`` seconds in the child and
    returns a passing verdict carrying its pid (sandbox proof)."""
    src, delay, device, timing_iters, min_speedup, timeout_s = payload
    time.sleep(float(delay))
    return {"verdict": "pass", "speedup": 2.0, "worker_pid": os.getpid()}
