"""Parallel eval pool: ordered runner, sandboxed verify, verdict cache (#17938)."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import optbench_eval_pool as pool  # noqa: E402


def _pid_worker(payload):
    """Sandbox worker returning the child's pid (proves process isolation)."""
    return {"verdict": "pass", "worker_pid": os.getpid()}


def _sleep_worker(payload):
    """Sandbox worker sleeping `task` seconds — a verify-cost stand-in."""
    src, task, device, timing_iters, min_speedup, timeout_s = payload
    time.sleep(float(task))
    return {"verdict": "pass", "slept": task}


class FakeTask:
    def __init__(self, task_id, verify_s=0.0):
        self.task_id = task_id
        self.verify_s = verify_s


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


def test_pooled_eval_is_at_least_2x_faster_than_serial():
    """The >=2x claim: 8 units of 0.08s work on 8 workers must finish well
    under half the serial time."""
    items = list(range(8))

    def work(i):
        time.sleep(0.08)
        return {"idx": i}

    t0 = time.monotonic()
    pool.run_eval_ordered(items, work, workers=1)
    serial_wall = time.monotonic() - t0

    t0 = time.monotonic()
    rows = pool.run_eval_ordered(items, work, workers=8)
    pooled_wall = time.monotonic() - t0

    assert [r["idx"] for r in rows] == items
    assert pooled_wall < serial_wall / 2


# ---------------------------------------------------------- SandboxedVerifier

def test_verify_runs_in_a_child_process_not_the_driver():
    """The sandbox claim: model code exec happens outside the driver pid."""
    with pool.SandboxedVerifier(2, worker_fn=_pid_worker) as sv:
        verdict = sv("src", FakeTask("t"), device="cpu")
    assert verdict["verdict"] == "pass"
    assert verdict["worker_pid"] != os.getpid()


def test_sandboxed_verifies_run_concurrently():
    """4 verifies x 0.12s on 4 child processes < half the serial 0.48s."""
    with pool.SandboxedVerifier(4, worker_fn=_sleep_worker) as sv:
        t0 = time.monotonic()
        verdicts = pool.run_eval_ordered(
            [FakeTask(f"t{i}", 0.12) for i in range(4)],
            lambda t: sv("src", t.verify_s, device="cpu"),
            workers=4)
        wall = time.monotonic() - t0
    assert [v["slept"] for v in verdicts] == [0.12] * 4
    assert wall < 0.4
    assert sv.completed == 4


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

def test_parallel_eval_pipeline_is_faster_and_cache_makes_reruns_near_free():
    """The composed path: chat sleep + sandboxed verify per task; second
    run hits the warm cache and skips every subprocess verify."""
    tasks = [FakeTask(f"t-{i}", 0.08) for i in range(6)]
    chat_s = 0.03

    with tempfile.TemporaryDirectory() as d:
        with pool.SandboxedVerifier(4, worker_fn=_sleep_worker) as sv:
            cache = pool.VerdictCache(d)
            verify = cache.wrap(
                lambda s, t: sv(s, t.verify_s, device="cpu"),
                device="cpu", timing_iters=0)

            def work(task):
                time.sleep(chat_s)
                row = verify("src", task)
                row["task_id"] = task.task_id
                return row

            t0 = time.monotonic()
            rows = pool.run_eval_ordered(tasks, work, workers=4)
            first_wall = time.monotonic() - t0
            assert [r["task_id"] for r in rows] == [t.task_id for t in tasks]

            serial_floor = len(tasks) * (chat_s + 0.08)
            assert first_wall < serial_floor / 2  # >=2x pooled

            completed = sv.completed
            t0 = time.monotonic()
            rows2 = pool.run_eval_ordered(tasks, work, workers=4)
            cached_wall = time.monotonic() - t0
            assert sv.completed == completed  # zero verifies ran
            assert cache.hits == len(tasks)
            assert [r["task_id"] for r in rows2] == [t.task_id for t in tasks]
            assert cached_wall < first_wall / 2
