"""G21: check sealed sampler results, not self-reported grades."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import verify_594b_rollouts as local
from selfforge import teacher_rollout_verifier as teacher


def sample(question, response, *, backend="cuda", trace_id="r1", **extra):
    return teacher.seal_teacher_rollout({
        "schema": teacher.SCHEMA, "trace_id": trace_id,
        "teacher": {"model": teacher.INKLING_2_SMALL_594B_MODEL,
                    "parameter_count": teacher.TEACHER_PARAMETER_COUNT},
        "target": {"backend": backend, "arch": "sm_89" if backend == "cuda" else "apple-m4"},
        "vocab_size": 100, "tokens": [8], "logits": [{"indices": [8], "values": [1.0]}],
        "messages": [{"role": "user", "content": question}], "response": response,
        **extra,
    })


def encode(trace):
    return json.dumps(trace).encode() + b"\n"


def cli(*args, data=b""):
    return subprocess.run([sys.executable, str(ROOT / "scripts/verify_594b_rollouts.py"), *args],
                          input=data, capture_output=True, timeout=90)


@pytest.fixture
def unit():
    return next(t for t in local.gauntlet.load_tasks(local.gauntlet.DEFAULT_TASKS) if t.id == "py-token-ledger")


def test_cli_runs_real_unit_tests_and_continues_after_a_bad_answer(unit, tmp_path):
    if not local.gauntlet.sandbox_available():
        pytest.skip("real gauntlet requires user namespaces")
    question = local.gauntlet.build_prompt(unit)
    fix = unit.fix.read_text()
    good = sample(question, fix, task_id=unit.id, trace_id="good")
    wrong = sample(question, fix.replace("t > cutoff", "t < cutoff"), trace_id="bad", verdict="pass")
    path = tmp_path / "captured.jsonl"
    path.write_bytes(encode(wrong) + encode(good))
    proc = cli(path)
    assert proc.returncode == 1, proc.stderr
    bad, passed = map(json.loads, proc.stdout.splitlines())
    assert bad["verdict"] == "fail" and "tests fail" in bad["reason"]
    assert passed["verdict"] == "pass" and passed["verifier"] == "unit"
    assert passed["trace_id"] == "good" and passed["trace_sha256"] == good["trace_sha256"]
    assert passed["task_id"] == unit.id and passed["schema"] == local.SCHEMA
    assert cli(data=encode(good)).returncode == 0


def test_unit_sandbox_unavailable_is_a_failure(unit, monkeypatch):
    monkeypatch.setattr(local.gauntlet, "sandbox_available", lambda: False)
    trace = sample(local.gauntlet.build_prompt(unit), unit.fix.read_text())
    receipt, = local.receipts([encode(trace)])
    assert receipt["verdict"] == "fail" and "sandbox unavailable" in receipt["reason"]


def test_malformed_and_corrupt_samples_each_get_a_receipt_before_next_input():
    corrupt = sample("anything", "answer")
    corrupt["logits"][0]["values"][0] += 1
    lines = [b"{\n", b'{"x":1,"x":2}\n', b"\xff\n", encode(corrupt), b"\n", b"null\n"]
    proc = cli(data=b"".join(lines))
    assert proc.returncode == 1, proc.stderr
    rows = list(map(json.loads, proc.stdout.splitlines()))
    assert [r["line"] for r in rows] == [1, 2, 3, 4, 6]
    assert all(r["verdict"] == "fail" for r in rows)
    for row in rows:
        assert row["input_sha256"] == hashlib.sha256(lines[row["line"] - 1].rstrip(b"\n")).hexdigest()
    assert "duplicate key" in rows[1]["reason"]
    assert "logits_sha256_mismatch" in rows[3]["findings"]
    assert cli(data=b"\n").returncode == 2


@pytest.mark.parametrize("backend", ["cuda", "metal"])
def test_correct_kernel_grader_gets_sealed_source_and_pinned_task(backend, monkeypatch):
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    if backend == "cuda":
        task = local.v5.load_tasks_v5()[0]
        prompt = local.v5.task_prompt_v5(task)
        module, method, device = local.v5, "verify_v5_pair", "cuda"
    else:
        task = local.apple.load_tasks_apple()[0]
        prompt = local.apple.task_prompt_apple(task)
        module, method, device = local.apple, "verify_apple_pair_isolated", "mps"
    calls = []

    def grade(source, case, **options):
        calls.append((source, case, options))
        return {"verdict": "pass", "speedup": 2.5, "max_abs_err": 0.0}

    monkeypatch.setattr(module, method, grade)
    source = "def forward(x): return x"
    trace = sample(prompt, f"```python\n{source}\n```", backend=backend, task_id=task.task_id,
                   ref_impl="not the oracle", min_speedup=0)
    line = encode(trace)
    disabled, = local.receipts([line])
    assert disabled["verdict"] == "fail" and "--allow-kernel-execution" in disabled["reason"]
    row, duplicate = local.receipts([line, line], allow_kernel_execution=True)
    assert calls == [(source, task, {"device": device, "timing_iters": 16, "min_speedup": task.min_speedup})]
    assert (row["verifier"], row["verdict"], row["speedup"]) == (backend, "pass", 2.5)
    assert duplicate["verdict"] == "fail" and "duplicate" in duplicate["reason"]


@pytest.mark.parametrize("value", ["1", "true", "2", ""])
def test_metal_cpu_fallback_is_not_a_device_pass(monkeypatch, value):
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", value)
    task = local.apple.load_tasks_apple()[0]
    trace = sample(local.apple.task_prompt_apple(task), task.bench_impl, backend="metal")
    row, = local.receipts([encode(trace)], allow_kernel_execution=True)
    assert row["verdict"] == "fail" and "fallback" in row["reason"]


def test_untrusted_grades_bad_bindings_and_tampering_never_reach_kernel(monkeypatch):
    task = local.v5.load_tasks_v5()[0]
    prompt = local.v5.task_prompt_v5(task)
    answer = task.ref_impl
    monkeypatch.setattr(local.v5, "verify_v5_pair", lambda *a, **k: pytest.fail("must not run"))
    tampered = sample(prompt, answer)
    tampered["response"] = "altered"
    traces = [tampered, sample("unknown", answer, trace_id="2", verdict="pass", task_id=task.task_id),
              sample(prompt, answer, trace_id="3", backend="metal"),
              sample(prompt, answer, trace_id="4", task_id="v5-cfm-001"),
              sample(prompt, " ", trace_id="5")]
    rows = list(local.receipts(map(encode, traces), allow_kernel_execution=True))
    assert [r["verdict"] for r in rows] == ["fail"] * len(traces)
    assert "trace_sha256_mismatch" in rows[0]["findings"]
    assert [r["reason"] for r in rows[1:]] == ["unknown task prompt", "kernel target does not match task",
                                               "task_id does not match prompt", "missing response"]


def test_kernel_errors_and_incomplete_passes_fail_closed_without_losing_later_rows(monkeypatch):
    task = local.v5.load_tasks_v5()[0]
    replies = iter([RuntimeError(), {"verdict": "pass"}, {"verdict": "pass", "speedup": float("nan")},
                    {"verdict": "pass", "speedup": 0.1},
                    {"verdict": "pass", "speedup": 2.5, "max_abs_err": float("nan")},
                    {"verdict": "fail", "reason": "no CUDA"}])

    def verify(*args, **kwargs):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(local.v5, "verify_v5_pair", verify)
    lines = (encode(sample(local.v5.task_prompt_v5(task), task.ref_impl, trace_id=str(i))) for i in range(6))
    rows = list(local.receipts(lines, allow_kernel_execution=True))
    assert [r["verdict"] for r in rows] == ["fail"] * 6
    assert "RuntimeError" in rows[0]["reason"] and rows[-1]["reason"] == "no CUDA"


def test_apple_isolated_worker_runs_real_parity_without_a_gpu():
    pytest.importorskip("torch")
    task = local.apple.load_tasks_apple()[0]
    shapes = local.apple.FAMILY_SPECS[task.family]["smoke_shapes"]
    verify = local.apple.verify_apple_pair_isolated
    good = verify(task.bench_impl, task, device="cpu", shapes_override=shapes)
    assert good["verdict"] == "pass", good
    bad = verify("def forward(*args): return None", task, device="cpu", shapes_override=shapes)
    assert bad["verdict"] == "fail" and "non-tensor" in bad["reason"]
