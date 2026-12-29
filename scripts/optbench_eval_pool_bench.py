#!/usr/bin/env python3
"""Benchmark for the parallel eval pool (#17938): serial vs pooled wall
time and verdict-cache replay — synthetic task units, no GPU/endpoint.

Each synthetic task spends ``--chat-s`` seconds in a "chat" sleep
(endpoint round-trip stand-in) and ``--verify-s`` seconds inside a
real sandboxed verify subprocess. Compares:

  A) serial:     workers=1, in-process verify      (the old driver)
  B) pooled:     --workers threads + sandbox pool
  C) cached:     same pooled run replayed against a warm verdict cache

Usage: python3 scripts/optbench_eval_pool_bench.py [--tasks 24] [--workers 8]
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optbench_eval_pool as pool  # noqa: E402


@dataclass
class FakeTask:
    task_id: str
    verify_s: float


def _bench_verify(payload: tuple) -> dict:
    """Sandboxed verify stand-in: sleeps inside the child like a real
    torch verify, returns a passing verdict stamped with its pid."""
    src, task, device, timing_iters, min_speedup, timeout_s = payload
    time.sleep(task.verify_s)
    return {"verdict": "pass", "worker_pid": __import__("os").getpid()}


def run_once(tasks, *, workers, chat_s, verifier, verify_fn):
    """One suite pass: work_fn sleeps the chat, then calls verify_fn."""
    def work(task):
        time.sleep(chat_s)
        row = verify_fn(f"def forward(x): return x  # {task.task_id}", task)
        row["task_id"] = task.task_id
        return row

    t0 = time.monotonic()
    rows = pool.run_eval_ordered(tasks, work, workers=workers)
    wall = time.monotonic() - t0
    assert all(r["verdict"] == "pass" for r in rows)
    assert [r["task_id"] for r in rows] == [t.task_id for t in tasks]
    return wall


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", type=int, default=24)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chat-s", type=float, default=0.05)
    ap.add_argument("--verify-s", type=float, default=0.10)
    args = ap.parse_args(argv)

    tasks = [FakeTask(f"task-{i:03d}", args.verify_s) for i in range(args.tasks)]

    # A) serial baseline: one worker, verifies inline (old driver shape).
    def inline_verify(src, task):
        row = _bench_verify((src, task, "cpu", 0, 0.0, None))
        row["task_id"] = task.task_id
        return row
    t0 = time.monotonic()
    rows = pool.run_eval_ordered(
        tasks,
        lambda task: (time.sleep(args.chat_s),
                      inline_verify("def forward(x): return x", task))[1],
        workers=1)
    serial_wall = time.monotonic() - t0
    assert all(r["verdict"] == "pass" for r in rows)

    # B) pooled: task threads overlap chats; verifies run in subprocesses.
    with pool.SandboxedVerifier(args.workers, worker_fn=_bench_verify) as sv:
        def sandboxed(src, task):
            return sv(src, task, device="cpu", timing_iters=0,
                      min_speedup=0.0)
        pooled_wall = run_once(tasks, workers=args.workers,
                               chat_s=args.chat_s, verifier=sv,
                               verify_fn=sandboxed)

        # C) warm verdict cache: identical sources replay, no child runs.
        with tempfile.TemporaryDirectory() as cdir:
            cache = pool.VerdictCache(cdir)
            cached = cache.wrap(sandboxed, device="cpu", timing_iters=0)
            run_once(tasks, workers=args.workers, chat_s=args.chat_s,
                     verifier=sv, verify_fn=cached)
            completed_before = sv.completed
            cached_wall = run_once(tasks, workers=args.workers,
                                   chat_s=args.chat_s, verifier=sv,
                                   verify_fn=cached)
            cache_proven = sv.completed == completed_before and cache.hits == len(tasks)

    print(f"serial (workers=1, in-process verify): {serial_wall:.3f}s")
    print(f"pooled (workers={args.workers}, sandboxed verify): {pooled_wall:.3f}s"
          f"  speedup {serial_wall / pooled_wall:.2f}x")
    print(f"pooled + warm verdict cache:            {cached_wall:.3f}s"
          f"  speedup {serial_wall / cached_wall:.2f}x")
    print(f"cache: {cache.hits} hits / {cache.misses} misses,"
          f" zero subprocess verifies on the warm pass: {cache_proven}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
