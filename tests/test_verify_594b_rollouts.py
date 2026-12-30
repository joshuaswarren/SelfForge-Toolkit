"""G21: check sealed sampler results against the kernel, inference, RSI and Remnic oracles, not self-reported grades."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import verify_594b_rollouts as local
from selfforge import teacher_rollout_verifier as teacher

# The three records and two of the probes of data/swap-replay: a record is recalled when every
# query token is a substring of its path or content, so only the two swap-replay paths answer.
MEMORY = {
    "facts/2026-12-01/upgrade-pack-baselines.md": "An upgrade-pack baseline freezes one model's per-case verdicts "
    "on one suite; a replay mismatch means the grader or the recorded outputs drifted.",
    "procedures/2026-12-20/swap-replay-runbook.md": "Swap replay runs offline on frozen bytes; it never executes "
    "a swap model, and 100% parity means the pack survives the swap intact.",
    "facts/2026-11-03/swap-replay-eval-suite.md": "The pre-exec suite pairs the same git command against two repo "
    "states; the label lives in the facts block, not the command text.",
}
PAIR = {"id": "coding-1", "prompt": "Write a Python function that returns the n-th Fibonacci number using iteration.",
        "response": "```python\ndef fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```\nIt runs in O(n) time."}
WIN = {"schema": "selfforge-rsi3-verified-trace/6", "trace_id": "win-1", "task_id": "task-win",
       "verified": True, "op": "rmsnorm", "shape": {"B": 4, "D": 64}, "dtype": "float32", "ref_impl": "torch",
       "baseline_code": "def ref_fn(x):\n    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)\n",
       "optimized_code": "@triton.jit\ndef kernel(X, Y, D: tl.constexpr):\n    pid = tl.program_id(0)\n"
                         "    x = tl.load(X + pid * D + tl.arange(0, D)).to(tl.float32)\n"
                         "    y = x * tl.rsqrt(tl.sum(x * x, 0) / D + 1e-6)\n"
                         "    tl.store(Y + pid * D + tl.arange(0, D), y)\n",
       "speedup_vs_ref_impl": 5.2971, "max_abs_err": 0.000122}
PROBES = [{"id": "runbook", "snapshot": "remnic", "query": "swap replay offline",
           "expect": ["procedures/2026-12-20/swap-replay-runbook.md"]},
          {"id": "swap-replay-docs", "snapshot": "remnic", "query": "swap replay",
           "expect": ["facts/2026-11-03/swap-replay-eval-suite.md", "procedures/2026-12-20/swap-replay-runbook.md"]}]
UNOWNED = "What is the capital of France?"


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


def jsonl(path: Path, rows) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def remnic(root: Path, records: dict[str, str], tamper: dict[str, str] | None = None) -> Path:
    """A Remnic `export --format json` directory whose manifest lists every record."""
    root.mkdir()
    files = [{"path": p, "sha256": hashlib.sha256(t.encode()).hexdigest(), "bytes": len(t.encode())}
             for p, t in records.items()]
    manifest = {"format": "openclaw-engram-export", "schemaVersion": 1, "files": files}
    (root / "manifest.json").write_text(json.dumps(manifest))
    out = [{"path": p, "content": (tamper or {}).get(p, t)} for p, t in records.items()]
    (root / "bundle.json").write_text(json.dumps({"manifest": manifest, "records": out}))
    return root


def rsi_row(**changes):
    return {"trace_id": "attempt-1", "task_id": "coding-1", "prompt": PAIR["prompt"], "source": PAIR["response"],
            "verdict": "pass", "meta": {"finish_reason": "stop"}, **changes}


def cli(*args: Any, data: bytes = b"") -> subprocess.CompletedProcess:
    proc = subprocess.run([sys.executable, str(ROOT / "scripts/verify_594b_rollouts.py"), *map(str, args)],
                          input=data, capture_output=True, timeout=180)
    proc.stderr, proc.stdout = proc.stderr.decode(), proc.stdout.decode()  # type: ignore[attr-defined]
    return proc


class Files:
    """The reference files of one test, under its tmp dir."""

    def __init__(self, root: Path):
        self.memory = remnic(root / "memory", MEMORY)
        self.probes = jsonl(root / "probes.jsonl", PROBES)
        self.pairs = jsonl(root / "pairs.jsonl", [PAIR])
        self.attempts = jsonl(root / "attempts.jsonl", [rsi_row()])
        self.wins = jsonl(root / "wins.jsonl", [WIN])

    def load(self, **changes: Any) -> local.References:
        files = {"kernel_traces": [self.wins], "inference": [self.pairs], "rsi": [self.attempts],
                 "remnic": self.memory, "probes": self.probes, **changes}
        return local.load_references(**files)

    def args(self, **changes: Any) -> list[str]:
        files = {"--kernel-traces": self.wins, "--inference": self.pairs, "--rsi": self.attempts,
                 "--remnic": self.memory, "--probes": self.probes, **changes}
        return [item for flag, path in files.items() for item in (flag, path)]


@pytest.fixture
def files(tmp_path):
    return Files(tmp_path)


@pytest.fixture
def refs(files):
    return files.load()


@pytest.fixture
def unit():
    return next(t for t in local.gauntlet.load_tasks(local.gauntlet.DEFAULT_TASKS) if t.id == "py-token-ledger")


def score(traces, refs, **options):
    return list(local.receipts([encode(t) for t in traces], refs, **options))


def verdicts(row):
    return {o: row["oracles"][o]["verdict"] for o in local.ORACLES}


ALL_PASS = {o: "pass" for o in local.ORACLES}


# ---- kernel oracle ------------------------------------------------------------------


def test_cli_runs_real_unit_tests_and_continues_after_a_bad_answer(unit, refs, files, tmp_path):
    if not local.gauntlet.sandbox_available():
        pytest.skip("real gauntlet requires user namespaces")
    question = local.gauntlet.build_prompt(unit)
    fix = unit.fix.read_text()
    good = sample(question, fix, task_id=unit.id, trace_id="good", verdict="pass", finish_reason="stop")
    wrong = sample(question, fix.replace("t > cutoff", "t < cutoff"), trace_id="bad", verdict="pass",
                   finish_reason="stop")
    path = tmp_path / "captured.jsonl"
    path.write_bytes(encode(wrong) + encode(good))
    proc = cli(*files.args(), path)
    assert proc.returncode == 1, proc.stderr
    bad, passed = map(json.loads, proc.stdout.splitlines())
    assert bad["verdict"] == "fail" and "unit tests failed" in bad["oracles"]["kernel"]["reason"]
    assert bad["oracles"]["rsi"]["findings"] == ["self_reported_pass"]  # a stamped pass is not a grade
    assert passed["verdict"] == "pass" and verdicts(passed) == ALL_PASS
    assert passed["owners"] == {"kernel": unit.id}
    assert passed["oracles"]["kernel"]["verifier"] == "unit"
    assert passed["oracles"]["rsi"]["basis"] == "attempt row clear; self-reported pass agrees with execution"
    assert passed["trace_id"] == "good" and passed["trace_sha256"] == good["trace_sha256"]
    assert passed["schema"] == local.SCHEMA == "selfforge-594b-rollout-receipt/2"
    assert cli(*files.args(), data=encode(good)).returncode == 0


def test_unit_sandbox_unavailable_is_a_failure(unit, refs, monkeypatch):
    monkeypatch.setattr(local.gauntlet, "sandbox_available", lambda: False)
    row, = score([sample(local.gauntlet.build_prompt(unit), unit.fix.read_text(), finish_reason="stop")], refs)
    assert row["verdict"] == "fail" and "sandbox unavailable" in row["oracles"]["kernel"]["reason"]


@pytest.mark.parametrize("backend", ["cuda", "metal"])
def test_correct_kernel_grader_gets_sealed_source_and_pinned_task(backend, refs, monkeypatch):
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
    disabled, = local.receipts([line], refs)
    assert disabled["verdict"] == "fail" and "--allow-kernel-execution" in disabled["oracles"]["kernel"]["reason"]
    row, duplicate = local.receipts([line, line], refs, allow_kernel_execution=True)
    assert calls == [(source, task, {"device": device, "timing_iters": 16, "min_speedup": task.min_speedup})]
    assert (row["oracles"]["kernel"]["verifier"], row["verdict"], row["oracles"]["kernel"]["speedup"]) == (
        backend, "pass", 2.5)
    assert duplicate["verdict"] == "fail" and "duplicate" in duplicate["reason"]


@pytest.mark.parametrize("value", ["1", "true", "2", ""])
def test_metal_cpu_fallback_is_not_a_device_pass(refs, monkeypatch, value):
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", value)
    task = local.apple.load_tasks_apple()[0]
    row, = score([sample(local.apple.task_prompt_apple(task), task.bench_impl, backend="metal")], refs,
                 allow_kernel_execution=True)
    assert row["oracles"]["kernel"]["verdict"] == "fail" and "fallback" in row["oracles"]["kernel"]["reason"]


def test_untrusted_grades_bad_bindings_and_tampering_never_reach_kernel(refs, monkeypatch):
    task = local.v5.load_tasks_v5()[0]
    prompt = local.v5.task_prompt_v5(task)
    answer = task.ref_impl
    monkeypatch.setattr(local.v5, "verify_v5_pair", lambda *a, **k: pytest.fail("must not run"))
    tampered = sample(prompt, answer)
    tampered["response"] = "altered"
    traces = [tampered, sample(UNOWNED, answer, trace_id="2", task_id=task.task_id),
              sample(prompt, answer, trace_id="3", backend="metal"),
              sample(prompt, answer, trace_id="4", task_id="v5-cfm-001"),
              sample(prompt, " ", trace_id="5")]
    rows = score(traces, refs, allow_kernel_execution=True)
    assert [r["verdict"] for r in rows] == ["fail"] * len(traces)
    assert "trace_sha256_mismatch" in rows[0]["findings"]
    assert [r["reason"] for r in rows[1:]] == [
        "no verified reference owns this prompt", "kernel: kernel target does not match task",
        "kernel: task_id does not match prompt", "missing response"]
    assert verdicts(rows[1]) == ALL_PASS  # four passes, but nothing vouches for the prompt


def test_kernel_errors_and_incomplete_passes_fail_closed_without_losing_later_rows(refs, monkeypatch):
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
    rows = list(local.receipts(lines, refs, allow_kernel_execution=True))
    assert [r["verdict"] for r in rows] == ["fail"] * 6
    reasons = [r["oracles"]["kernel"]["reason"] for r in rows]
    assert "RuntimeError" in reasons[0] and reasons[-1] == "no CUDA"


def test_verified_kernel_trace_is_matched_byte_for_byte_and_cites_its_measurement(refs):
    prompt = local.kernel_trace_prompt(WIN)
    good, = score([sample(prompt, f"```python\n{WIN['optimized_code']}\n```", task_id="task-win")], refs)
    assert good["verdict"] == "pass" and good["owners"] == {"kernel": "win-1"}
    assert good["oracles"]["kernel"] == {
        "verdict": "pass", "basis": "byte-identical to the verified kernel", "verifier": "verified-trace",
        "trace_id": "win-1", "task_id": "task-win", "schema": WIN["schema"],
        "speedup_vs_ref_impl": 5.2971, "max_abs_err": 0.000122}
    changed = WIN["optimized_code"].replace("float32", "float16")
    bad, = score([sample(prompt, f"```python\n{changed}\n```", task_id="task-win")], refs)
    assert bad["verdict"] == "fail" and "not the verified kernel" in bad["oracles"]["kernel"]["reason"]
    assert bad["oracles"]["kernel"]["trace_id"] == "win-1"  # the receipt still names the reference it missed
    wrong_id, = score([sample(prompt, WIN["optimized_code"], task_id="other")], refs)
    assert "task_id does not match prompt" in wrong_id["oracles"]["kernel"]["reason"]


def test_the_kernel_trace_prompt_is_built_from_the_row_alone():
    apple = {**WIN, "schema": "selfforge-apple-rsi3-trace/1", "verdict": "pass", "baseline_source": "void main() {}",
             "candidate_source": "kernel void main() {}", "shapes": {"N": 8}}
    del apple["verified"]
    prompt = local.kernel_trace_prompt(apple)
    assert prompt.startswith("Write a kernel for `rmsnorm` on shapes {\"N\": 8} that matches this baseline")
    assert "```glsl\nvoid main() {}\n```" in prompt and "```glsl block" in prompt
    assert "```python\ndef ref_fn(x):" in local.kernel_trace_prompt(WIN)


@pytest.mark.parametrize("reply, verdict", [
    ("Here you go:\n```python\ndef f(:\n```\n", "fail"),
    ("```python\ndef f(x):\n    return x\n```\n```python\nimport os\n```\n", "pass"),
    ("def f(x):\n    return x\n", "pass"),  # bare code is a program too
    ("def f(:\n", "fail"),
    ("No code here, just prose about kernels.", "pass"),
    ("```bash\nnot python ((\n```\n", "pass"),  # only python fences are programs
])
def test_unowned_prompt_programs_must_parse(refs, reply, verdict):
    row, = score([sample(UNOWNED, reply, trace_id="p")], refs)
    assert (row["oracles"]["kernel"]["verdict"], row["oracles"]["kernel"]["verifier"]) == (verdict, "parse")
    assert row["verdict"] == "fail"  # nobody owns the prompt, however clean the reply
    if verdict == "fail":
        assert "does not parse" in row["oracles"]["kernel"]["reason"]


# ---- inference oracle ---------------------------------------------------------------


def test_inference_oracle_requires_every_reference_measurement(refs):
    good, = score([sample(PAIR["prompt"], PAIR["response"] + "\nfib(10) is 55.", finish_reason="stop")], refs)
    assert good["oracles"]["inference"] == {"verdict": "pass", "reference": "coding-1", "measurements": 2,
                                            "citations": 0, "basis": "carries all 2 reference measurements"}
    assert good["owners"] == {"inference": "coding-1", "rsi": "attempt-1"} and good["verdict"] == "pass"
    bad, = score([sample(PAIR["prompt"], "```python\ndef fib(n):\n    return n\n```\nRuns in linear time.")], refs)
    assert bad["oracles"]["inference"]["verdict"] == "fail"
    assert "missing 2 of 2 reference measurements: 0, 1" in bad["oracles"]["inference"]["reason"]


def test_measurements_drop_commas_and_keep_versions():
    assert local.measurements("4,224 reports at 5.27.0 on a 2560 x 2560 matrix, 1.5x") == {
        "4224", "5.27.0", "2560", "1.5"}


def test_a_citation_of_a_technique_the_corpus_does_not_hold_fails(refs):
    bogus = PAIR["response"] + "\n\nSee lxe/inference-optimization:techniques/methodology/no-such-technique.md."
    row, = score([sample(PAIR["prompt"], bogus, finish_reason="stop")], refs)
    assert row["oracles"]["inference"]["verdict"] == "fail"
    assert "cites a technique the corpus does not hold: methodology/no-such-technique" in row["oracles"]["inference"]["reason"]
    known = sample(PAIR["prompt"], PAIR["response"] + "\n\n(techniques/coding-1.md)", finish_reason="stop")
    assert score([known], refs)[0]["oracles"]["inference"]["basis"] == "carries all 2 reference measurements"


# ---- rsi oracle ---------------------------------------------------------------------


@pytest.mark.parametrize("changes, code", [
    ({"verdict": "pass", "finish_reason": "length"}, "truncated_pass"),
    ({"verdict": "pass"}, "truncated_pass"),  # no finish reason is not stop
    ({"verdict": "accepted"}, "verdict_value"),
    ({"meta": "stop"}, "meta_type"),
])
def test_rsi_oracle_refuses_a_rollout_that_cannot_be_an_attempt_row(refs, changes, code):
    row, = score([sample(PAIR["prompt"], PAIR["response"], **changes)], refs)
    assert row["oracles"]["rsi"]["findings"] == [code] and row["verdict"] == "fail"


def test_rsi_oracle_reads_finish_reason_from_meta_and_accepts_honest_failures(refs):
    row, = score([sample(PAIR["prompt"], PAIR["response"], verdict="fail", meta={"finish_reason": "length"})], refs)
    assert row["oracles"]["rsi"] == {"verdict": "pass", "basis": "attempt row clear"} and row["verdict"] == "pass"


# ---- remnic oracle ------------------------------------------------------------------


def test_remnic_oracle_checks_recall_against_the_verified_store(refs):
    runbook = MEMORY["procedures/2026-12-20/swap-replay-runbook.md"]
    good, = score([sample("swap replay offline", f"From memory: {runbook}", finish_reason="stop")], refs)
    assert good["owners"] == {"remnic": "recall"} and good["verdict"] == "pass"
    assert good["oracles"]["remnic"]["basis"] == "carries the 1 record(s) the probe expects"
    both = "\n\n".join(MEMORY[p] for p in PROBES[1]["expect"])
    assert score([sample("swap replay", both, finish_reason="stop")], refs)[0]["verdict"] == "pass"
    missing, = score([sample("swap replay", MEMORY[PROBES[1]["expect"][0]])], refs)
    assert "recall is not the expected memory: missing ['procedures/2026-12-20/swap-replay-runbook.md']" \
        in missing["oracles"]["remnic"]["reason"]
    other = MEMORY["facts/2026-12-01/upgrade-pack-baselines.md"]
    foreign, = score([sample("swap replay offline", runbook + "\n\n" + other)], refs)
    assert ", carries ['facts/2026-12-01/upgrade-pack-baselines.md']" in foreign["oracles"]["remnic"]["reason"]


def test_remnic_oracle_resolves_cited_memory_paths(refs):
    path = "procedures/2026-12-20/swap-replay-runbook.md"
    good, = score([sample(UNOWNED, f"See {path} for the procedure.")], refs)
    assert good["oracles"]["remnic"] == {"verdict": "pass", "basis": "cited memory paths resolve"}
    bad, = score([sample(UNOWNED, "See facts/2099-01-01/nothing.md for details.")], refs)
    assert "cites a memory path the store does not hold: facts/2099-01-01/nothing.md" in bad["oracles"]["remnic"]["reason"]
    other, = score([sample(UNOWNED, "Edit scripts/verify_594b_rollouts.py and docs/distill-export.md.")], refs)
    assert other["oracles"]["remnic"]["verdict"] == "pass"  # a repo path is not a memory path


def test_without_a_store_nothing_passes(refs):
    bare = local.References(refs.tasks, refs.traces, refs.pairs, refs.rsi, None)
    row, = score([sample(local.kernel_trace_prompt(WIN), WIN["optimized_code"], task_id="task-win")], bare)
    assert verdicts(row) == {"kernel": "pass", "inference": "pass", "rsi": "pass", "remnic": "fail"}
    assert row["oracles"]["remnic"]["reason"] == "no verified Remnic store" and row["verdict"] == "fail"


# ---- the all-four rule and bad input -------------------------------------------------


def test_a_rollout_passes_only_with_an_owner_and_four_passes(refs):
    rows = score([sample(UNOWNED, "Paris.", trace_id="u"),
                  sample(PAIR["prompt"], PAIR["response"], trace_id="o", verdict="accepted"),
                  sample(PAIR["prompt"], PAIR["response"], trace_id="k", finish_reason="stop")], refs)
    assert [r["verdict"] for r in rows] == ["fail", "fail", "pass"]
    assert verdicts(rows[0]) == ALL_PASS and rows[0]["reason"] == "no verified reference owns this prompt"
    assert verdicts(rows[1]) == {"kernel": "pass", "inference": "pass", "rsi": "fail", "remnic": "pass"}
    assert rows[1]["reason"] == ("rsi: attempt row fails the local verifier: verdict_value: verdict 'accepted' "
                                 "is not one of ('pass', 'fail')")


def test_malformed_and_corrupt_samples_each_get_a_receipt_before_next_input(files, refs):
    corrupt = sample("anything", "answer")
    corrupt["logits"][0]["values"][0] += 1
    lines = [b"{\n", b'{"x":1,"x":2}\n', b"\xff\n", encode(corrupt), b"\n", b"null\n"]
    proc = cli(*files.args(), data=b"".join(lines))
    assert proc.returncode == 1, proc.stderr
    rows = list(map(json.loads, proc.stdout.splitlines()))
    assert [r["line"] for r in rows] == [1, 2, 3, 4, 6]
    assert all(r["verdict"] == "fail" and verdicts(r) == {o: "fail" for o in local.ORACLES} for r in rows)
    for row in rows:
        assert row["input_sha256"] == hashlib.sha256(lines[row["line"] - 1].rstrip(b"\n")).hexdigest()
    assert "duplicate JSON key" in rows[1]["reason"] and rows[1]["oracles"]["kernel"]["reason"] == \
        "rollout rejected: duplicate JSON key 'x'"
    assert "logits_sha256_mismatch" in rows[3]["findings"]
    assert cli(*files.args(), data=b"\n").returncode == 2


def test_cli_refuses_references_that_are_not_verified(tmp_path, files):
    base = ["--remnic", files.memory, "--probes", files.probes]
    unverified = jsonl(tmp_path / "unverified.jsonl", [{**WIN, "verified": False}])
    proc = cli(*base, "--kernel-traces", unverified, data=b"")
    assert proc.returncode == 2 and "kernel trace is not verified" in proc.stderr
    mutated = jsonl(tmp_path / "mutated.jsonl", [rsi_row(source=" ")])
    proc = cli(*base, "--rsi", mutated, data=b"")
    assert proc.returncode == 2 and "empty_source" in proc.stderr
    twice = jsonl(tmp_path / "twice.jsonl", [PAIR, {**PAIR, "response": "other"}])
    proc = cli(*base, "--inference", twice, data=b"")
    assert proc.returncode == 2 and "ambiguous inference prompt" in proc.stderr
    tampered = remnic(tmp_path / "tampered", MEMORY, tamper={next(iter(MEMORY)): "wiped"})
    proc = cli("--remnic", tampered, "--probes", files.probes, data=b"")
    assert proc.returncode == 2 and "manifest_mismatch" in proc.stderr
    wrong = jsonl(tmp_path / "wrong.jsonl", [{**PROBES[0], "expect": ["facts/2026-11-03/swap-replay-eval-suite.md"]}])
    proc = cli("--remnic", files.memory, "--probes", wrong, data=b"")
    assert proc.returncode == 2 and "does not recall the records it expects" in proc.stderr
    proc = cli("--remnic", files.memory, data=b"")
    assert proc.returncode == 2 and "--remnic and --probes go together" in proc.stderr


def test_apple_isolated_worker_runs_real_parity_without_a_gpu():
    pytest.importorskip("torch")
    task = local.apple.load_tasks_apple()[0]
    shapes = local.apple.FAMILY_SPECS[task.family]["smoke_shapes"]
    verify = local.apple.verify_apple_pair_isolated
    good = verify(task.bench_impl, task, device="cpu", shapes_override=shapes)
    assert good["verdict"] == "pass", good
    bad = verify("def forward(*args): return None", task, device="cpu", shapes_override=shapes)
    assert bad["verdict"] == "fail" and "non-tensor" in bad["reason"]
