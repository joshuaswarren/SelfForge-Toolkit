"""Parallel eval pool: ordered runner, sandboxed verify, verdict cache (#17938)."""
from __future__ import annotations

import os
import sys
import tempfile
import time
from multiprocessing import Manager
from pathlib import Path
from threading import Barrier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import optbench_eval_pool as pool  # noqa: E402


def _pid_worker(payload):
    """Sandbox worker returning the child's pid (proves process isolation)."""
    return {"verdict": "pass", "worker_pid": os.getpid()}


def _barrier_worker(payload):
    payload[1].wait()
    return _pid_worker(payload)


class FakeTask:
    def __init__(self, task_id):
        self.task_id = task_id


# ---------------------------------------------------------- run_eval_ordered

def test_serial_mode_runs_every_item_in_order():
    seen = []
    rows = pool.run_eval_ordered(
        list("abcdef"), lambda x: {"item": x}, workers=1,
        on_row=lambda i, r: seen.append(i))
    assert [r["item"] for r in rows] == list("abcdef")
    assert seen == list(range(6))


def test_pooled_rows_come_back_in_input_order_even_when_work_finishes_out_of_order():
    # later items finish first (descending sleep) but rows + on_row stay ordered
    items = [(i, 0.04 - i * 0.005) for i in range(6)]
    emitted = []

    def work(item):
        i, delay = item
        time.sleep(delay)
        return {"idx": i}

    rows = pool.run_eval_ordered(
        items, work, workers=6, on_row=lambda i, r: emitted.append((i, r["idx"])))
    assert [r["idx"] for r in rows] == list(range(6))
    assert emitted == [(i, i) for i in range(6)]


# ---------------------------------------------------------- SandboxedVerifier

def test_verify_runs_in_a_child_process_not_the_driver():
    """The sandbox claim: model code exec happens outside the driver pid."""
    with pool.SandboxedVerifier(2, worker_fn=_pid_worker) as sv:
        verdict = sv("src", FakeTask("t"), device="cpu")
    assert verdict["verdict"] == "pass"
    assert verdict["worker_pid"] != os.getpid()


def test_sandboxed_verifies_run_concurrently():
    with Manager() as manager, pool.SandboxedVerifier(4, worker_fn=_barrier_worker) as sv:
        ready = manager.Barrier(4, timeout=10)
        verdicts = pool.run_eval_ordered(
            [ready] * 4, lambda barrier: sv("src", barrier, device="cpu"), workers=4)
    assert len({v["worker_pid"] for v in verdicts}) == sv.completed == 4


def test_verify_workers_one_still_runs_in_a_child():
    with pool.SandboxedVerifier(1, worker_fn=_pid_worker) as sv:
        verdict = sv("src", FakeTask("t"), device="cpu")
    assert verdict["worker_pid"] != os.getpid()


# ------------------------------------------------------------- VerdictCache

def test_cache_replays_the_same_verdict_without_running_the_fn():
    calls = []

    def verify(src, task):
        calls.append(src)
        return {"verdict": "fail", "reason": "uniform: boom"}

    with tempfile.TemporaryDirectory() as d:
        cache = pool.VerdictCache(d)
        cached = cache.wrap(verify, device="cpu", timing_iters=0)
        t = FakeTask("t-1")
        first = cached("def forward(x): return x", t)
        second = cached("def forward(x): return x", t)
        assert first == second == {"verdict": "fail", "reason": "uniform: boom"}
        assert calls == ["def forward(x): return x"]
        assert (cache.hits, cache.misses) == (1, 1)


def test_cache_key_tracks_src_task_and_params():
    with tempfile.TemporaryDirectory() as d:
        cache = pool.VerdictCache(d)
        t = FakeTask("t-1")
        base = cache.key("s", t, device="cpu", dists=("uniform",), timing_iters=0)
        assert base != cache.key("s2", t, device="cpu", dists=("uniform",), timing_iters=0)
        assert base != cache.key("s", FakeTask("t-2"), device="cpu", dists=("uniform",), timing_iters=0)
        assert base != cache.key("s", t, device="cuda", dists=("uniform",), timing_iters=0)
        assert base != cache.key("s", t, device="cpu", dists=("uniform",), timing_iters=16)
        assert base != cache.key("s", t, device="cpu", dists=("sparse",), timing_iters=0)


def test_cache_persists_across_instances(tmp_path):
    cache = pool.VerdictCache(tmp_path)
    cached = cache.wrap(lambda s, t: {"verdict": "pass"}, device="cpu", timing_iters=0)
    cached("src", FakeTask("t"))
    fresh = pool.VerdictCache(tmp_path)
    fresh_cached = fresh.wrap(lambda s, t: {"verdict": "pass"}, device="cpu", timing_iters=0)
    assert fresh_cached("src", FakeTask("t")) == {"verdict": "pass"}
    assert fresh.hits == 1


def test_cache_entry_files_are_one_json_per_key(tmp_path):
    cache = pool.VerdictCache(tmp_path)
    key = cache.key("s", FakeTask("t"), device="cpu", dists=("uniform",), timing_iters=0)
    cache.put(key, {"verdict": "pass", "speedup": 2.0})
    assert (tmp_path / f"{key}.json").is_file()
    assert cache.get(key) == {"verdict": "pass", "speedup": 2.0}


# ------------------------------------------------- end-to-end eval pipeline

def test_parallel_eval_pipeline_reuses_cached_sandbox_verdicts(tmp_path):
    tasks = [FakeTask(f"t-{i}") for i in range(4)]
    ready = Barrier(len(tasks), timeout=10)

    with pool.SandboxedVerifier(4, worker_fn=_pid_worker) as sv:
        cache = pool.VerdictCache(tmp_path)
        verify = cache.wrap(lambda s, t: sv(s, t, device="cpu"), device="cpu")

        def work(task):
            # Prove the eval workers overlap without timing process startup.
            ready.wait()
            return {**verify("src", task), "task_id": task.task_id}

        rows = pool.run_eval_ordered(tasks, work, workers=4)
        assert [r["task_id"] for r in rows] == [t.task_id for t in tasks]
        assert all(r["verdict"] == "pass" and r["worker_pid"] != os.getpid() for r in rows)
        assert sv.completed == len(tasks)
        assert cache.misses == len(tasks)

        assert pool.run_eval_ordered(tasks, work, workers=4) == rows
        assert sv.completed == len(tasks)
        assert cache.hits == len(tasks)
