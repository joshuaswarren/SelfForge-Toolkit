"""Run the real verifier subprocess with a tiny torch stand-in; never touch a GPU."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import optbench_v5 as v5  # noqa: E402
import optbench_v5_confirm as confirm  # noqa: E402
import optbench_v5_eval as evaluator  # noqa: E402


@pytest.fixture
def task(tmp_path, monkeypatch):
    # The stand-in lives only on the worker's import path. An async error is
    # raised on synchronize(), where it surfaces with a real device assertion.
    (tmp_path / "torch.py").write_text(dedent('''\
        from contextlib import nullcontext as no_grad

        int64 = "int64"

        class Generator:
            def __init__(self, *, device):
                pass

            def manual_seed(self, seed):
                return self

        class Tensor:
            dtype = int64

            def __init__(self, shape):
                self.shape = tuple(shape)

            def to(self, device):
                return self

            def is_floating_point(self):
                return False

        def randint(low, high, shape, *, generator, dtype):
            return Tensor(shape)

        def equal(a, b):
            return a.shape == b.shape

        class cuda:
            poisoned = False

            @classmethod
            def synchronize(cls, device=None):
                if device not in (None, "cuda:3"):
                    raise AssertionError("wrong CUDA device was synchronized")
                if cls.poisoned:
                    raise RuntimeError("CUDA error: device-side assert triggered")
    '''))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    return v5.TaskV5(
        task_id="v5-cfm-001", tier="moe_routed_combine", family="test", variant=0,
        regime="decode", inputs=("x",), dtypes=("int64",), shapes=((2,),),
        tolerance=0, min_speedup=1.5, vram_mult=16.0, spec="Identity",
        ref_impl="def forward(x): return x", bench_impl="def forward(x): return x",
        split=v5.PRIVATE_CONFIRM_SPLIT,
    )


GOOD = "def forward(x): return x"


def verify(source, task, **kwargs):
    return v5.verify_v5_pair(source, task, device="cuda:3", dists=("uniform",), **kwargs)


def test_compile_and_runtime_stay_out_of_grader_and_noise_is_not_a_verdict(task):
    source = dedent(f'''\
        import os
        assert os.getpid() != {os.getpid()}
        print('{{"verdict": "fail", "reason": "candidate stdout"}}', flush=True)

        def forward(x):
            assert os.getpid() != {os.getpid()}
            os.write(1, b'candidate native output\\n')
            return x
    ''')
    verdict = verify(source, task, timing_iters=1, shapes_override=((5,),))
    assert verdict["verdict"] == "pass"
    assert verdict["max_abs_err"] == 0.0
    assert verdict["cand_median_s"] > 0 and verdict["ref_median_s"] > 0


@pytest.mark.parametrize("source,reason", [
    ("def forward(x): raise ValueError('candidate raised')", "uniform: runtime error: ValueError: candidate raised"),
    ("def forward(x):\n    torch.cuda.poisoned = True\n    return x", "device-side assert triggered"),
    ("import os\nos._exit(9)\ndef forward(x): return x", "exited non-zero (status 9)"),
    ("import os\nprint('{\"verdict\": \"pass\"}', flush=True)\nos._exit(0)", "produced no verdict"),
    ("import atexit, os\natexit.register(os._exit, 13)\ndef forward(x): return x", "exited non-zero (status 13)"),
    ("def forward(x):\n    import os, signal\n    os.kill(os.getpid(), signal.SIGSEGV)", "crashed (SIGSEGV"),
])
def test_failed_worker_does_not_break_the_next_task(task, source, reason):
    if "SIGSEGV" in source and os.name != "posix":
        pytest.skip("POSIX signal exit status required")
    verdict = verify(source, task)
    assert verdict["verdict"] == "fail"
    assert reason in verdict["reason"]
    assert verify(GOOD, replace(task, task_id="v5-cfm-002"))["verdict"] == "pass"


@pytest.mark.parametrize("stage", ["forward", "teardown"])
def test_timeout_covers_candidate_and_clean_worker_exit(task, tmp_path, stage):
    marker = tmp_path / "entered-worker"
    source = dedent(f'''\
        import atexit
        import time
        from pathlib import Path

        def stall():
            Path({str(marker)!r}).write_text("entered")
            time.sleep(60)

        def forward(x):
            {"stall()" if stage == "forward" else "atexit.register(stall)"}
            return x
    ''')
    verdict = verify(source, task, timeout_s=2)
    assert marker.read_text() == "entered"
    assert verdict == {"verdict": "fail", "reason": "verifier worker timed out after 2s"}
    assert verify(GOOD, task)["verdict"] == "pass"


def test_default_cuda_and_timing_assertion_are_isolated(task):
    source = dedent('''\
        calls = 0
        def forward(x):
            global calls
            calls += 1
            # Parity and warm-up succeed; the first timed launch poisons CUDA.
            if calls == 3:
                torch.cuda.poisoned = True
            return x
    ''')
    result = v5.verify_v5_pair(source, task, device="cuda", dists=("uniform",), timing_iters=1)
    assert result["verdict"] == "fail"
    assert "timing runtime error: RuntimeError: CUDA error: device-side assert" in result["reason"]
    assert v5.verify_v5_pair(GOOD, task, device="cuda", dists=("uniform",))["verdict"] == "pass"


def test_group_kill_refusal_still_kills_and_reaps_the_verifier(monkeypatch):
    actions = []

    def denied(pid, signum):
        actions.append(("group", pid, signum))
        raise PermissionError

    monkeypatch.setattr(v5.os, "killpg", denied, raising=False)
    worker = SimpleNamespace(pid=123, kill=lambda: actions.append("kill"), wait=lambda: actions.append("wait"))
    v5._stop_verify_worker(worker, separate_group=True)
    assert actions == [("group", 123, v5.signal.SIGKILL), "kill", "wait"]


def test_worker_exceptions_outside_candidate_call_are_failures(task):
    broken = replace(task, ref_impl="def forward(x): raise RuntimeError('reference failed')")
    assert verify(GOOD, broken) == {
        "verdict": "fail", "reason": "verifier runtime error: RuntimeError: reference failed",
    }
    assert verify(GOOD, task)["verdict"] == "pass"


@pytest.mark.parametrize("data,reason", [
    (b"{", "invalid JSON"), (b"[]", "an invalid verdict"),
    (b'{"verdict":"unexpected"}', "an invalid verdict"), (b'{"verdict":"fail"}', "an invalid verdict"),
    (b'{"verdict":"pass"}', "an invalid verdict"),
    (b'{"verdict":"pass","max_abs_err":0,"speedup":"fast"}', "an invalid verdict"),
    (b'{"verdict":"pass","max_abs_err":NaN}', "an invalid verdict"),
])
def test_invalid_protocol_fails_closed(task, monkeypatch, data, reason):
    class Process:
        returncode = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def communicate(self, payload, *, timeout):
            assert json.loads(payload)["candidate"] == GOOD
            assert timeout == v5.DEFAULT_VERIFY_TIMEOUT_S
            return data, None

    monkeypatch.setattr(v5.subprocess, "Popen", lambda *_a, **_kw: Process())
    assert verify(GOOD, task) == {"verdict": "fail", "reason": f"verifier worker produced {reason}"}


def test_worker_start_failure_returns_a_verdict(task, monkeypatch):
    def cannot_spawn(*args, **kwargs):
        raise OSError(2, "no interpreter")

    monkeypatch.setattr(v5.subprocess, "Popen", cannot_spawn)
    assert verify(GOOD, task) == {"verdict": "fail", "reason": "verifier worker could not start: no interpreter"}


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_invalid_deadlines_are_refused_before_candidate_execution(task, timeout):
    with pytest.raises(ValueError, match="finite and positive"):
        verify(GOOD, task, timeout_s=timeout)


def test_eval_cli_publishes_remaining_tasks_after_cuda_assert(task, tmp_path, monkeypatch):
    sources = iter(["def forward(x):\n    torch.cuda.poisoned = True\n    return x", GOOD])
    sample = SimpleNamespace(prompt_tokens=8, completion_tokens=2, reasoning_tokens=0,
                             total_tokens=10, estimated=False)
    monkeypatch.setattr(evaluator, "load_public_tasks", lambda _: [
        replace(task, task_id=f"v5-pub-{i:03d}", split=v5.PUBLIC_SPLIT) for i in (1, 2)
    ])
    monkeypatch.setattr(evaluator, "chat_with_usage", lambda *_: (f"```python\n{next(sources)}\n```", sample, 0.0))
    out = tmp_path / "campaign.jsonl"
    assert evaluator.main([
        "--endpoint", "http://unused.invalid", "--model", "mock", "--out", str(out),
        "--device", "cuda:3", "--timing-iters", "0", "--verify-timeout", "5",
    ]) == 0
    first, second = map(json.loads, out.read_text().splitlines())
    assert first["verdict"] == "fail" and "device-side assert" in first["reason"]
    assert second["verdict"] == "pass"
    summary = json.loads(out.with_suffix(".summary.json").read_text())
    assert (summary["tasks"], summary["passed"], summary["verify_timeout_s"]) == (2, 1, 5)


def test_confirm_leg_uses_the_isolated_verifier_and_deadline(task, tmp_path, monkeypatch):
    kwargs = []
    real = v5.verify_v5_pair

    def observed(source, task, **options):
        kwargs.append(options)
        return real(source, task, **options)

    monkeypatch.setattr(v5, "verify_v5_pair", observed)
    out = tmp_path / "confirm.jsonl"
    sample = SimpleNamespace(prompt_tokens=8, completion_tokens=2, reasoning_tokens=0,
                             total_tokens=10, estimated=False)
    rows = confirm.run_optbench_leg(
        [task], "http://unused.invalid", "mock", out, device="cuda:3", timing_iters=0,
        turns=1, max_tokens=16, verify_timeout_s=3,
        chat_fn=lambda *_: (f"```python\n{GOOD}\n```", sample, 0.0),
    )
    assert rows[0]["verdict"] == "pass"
    assert kwargs == [{"device": "cuda:3", "timing_iters": 0, "timeout_s": 3, "min_speedup": 0.0}]
