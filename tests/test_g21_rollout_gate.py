"""G21: an independently captured batch needs four oracle passes for every original line."""
from __future__ import annotations

from collections import Counter
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from test_verify_594b_rollouts import encode, sample

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import g21_rollout_batch as batch  # noqa: E402
import g21_rollout_gate as gate  # noqa: E402
import verify_594b_rollouts as local  # noqa: E402


@pytest.fixture(scope="module")
def refs():
    """The committed references, which is what the gate uses without flags."""
    return batch.references()[0]


@pytest.fixture(scope="module")
def refs_batch(refs):
    """Real /2 receipt shapes over the committed references; only execution is doubled."""
    cuda = local.v5.load_tasks_v5()[0]
    metal = local.apple.load_tasks_apple()[0]
    unit = next(t for t in local.gauntlet.load_tasks(local.gauntlet.DEFAULT_TASKS) if t.id == "py-token-ledger")
    win = sorted(refs.traces.values(), key=lambda t: t.trace_id)[0]
    prompt = sorted(refs.pairs)[0]
    query = sorted(refs.store.probes)[0]
    memory = "\n\n".join(refs.store.contents[path] for path in refs.store.probes[query])
    cases = [  # (question, response, target, extra): one per kernel verifier plus the other owners
        (local.v5.task_prompt_v5(cuda), "def forward(x): return x", "cuda", {}),
        (local.apple.task_prompt_apple(metal), "def forward(x): return x", "metal", {}),
        (local.gauntlet.build_prompt(unit), unit.fix.read_text(), "metal", {}),
        (win.prompt, f"```python\n{win.code}\n```", "cuda", {"task_id": win.task_id}),
        (prompt, refs.pairs[prompt].response, "metal", {}),
        (query, memory, "cuda", {}),
    ]
    samples = []
    for i in range(301):
        question, response, target, extra = cases[i % len(cases)]
        samples.append(encode(sample(question, response, backend=target, trace_id=f"control-{i}",
                                     finish_reason="stop", **extra)))

    def kernel(*args, **kwargs):
        return {"verdict": "pass", "speedup": 2.5, "max_abs_err": 0.0}

    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
        patch.setattr(local.v5, "verify_v5_pair", kernel)
        patch.setattr(local.apple, "verify_apple_pair_isolated", kernel)
        patch.setattr(local, "_unit", lambda *args: {"verdict": "pass", "basis": "unit tests pass"})
        rows = list(local.receipts(samples, refs, allow_kernel_execution=True))
    assert all(r["verdict"] == "pass" for r in rows)
    return samples, rows


@pytest.mark.parametrize("size,run_id", [(300, ""), (301, "1234")])
def test_ci_accepts_out_of_order_passes_then_rejects_one_missing(refs, refs_batch, size, run_id, tmp_path):
    # Exercise the actual CI pipeline, including the exit status through tee.
    workflow = yaml.safe_load((ROOT / ".github/workflows/g21-rollout-gate.yml").read_text())
    job = workflow["jobs"]["g21-rollout-gate"]
    step = next(s for s in job["steps"] if "scripts/g21_rollout_gate.py" in s.get("run", ""))
    assert not job.get("continue-on-error") and not step.get("continue-on-error")
    (tmp_path / "scripts").symlink_to(ROOT / "scripts", target_is_directory=True)
    env = {**os.environ, "RUN_ID": run_id, "RUNNER_TEMP": str(tmp_path),
           "GITHUB_STEP_SUMMARY": str(tmp_path / "summary")}

    def run():
        return subprocess.run(["bash", "-euo", "pipefail", "-c", step["run"]], cwd=tmp_path, env=env,
                              capture_output=True, text=True, timeout=300)

    samples, rows = refs_batch
    directory = tmp_path / ("g21-rollouts" if run_id else "data/g21")
    directory.mkdir(parents=True)
    (directory / "samples.jsonl").write_bytes(b"".join(samples[:size]))
    sidecar = directory / "receipts.jsonl"
    sidecar.write_bytes(b"".join(map(encode, reversed(rows[:size]))))
    proc = run()
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == {"verified": size, "by_verifier": dict(Counter(
        r["oracles"]["kernel"]["verifier"] for r in rows[:size]))}
    sidecar.write_bytes(b"".join(map(encode, rows[:size - 1])))
    proc = run()
    assert proc.returncode != 0 and f"sample line {size}: missing" in proc.stderr
    sidecar.unlink()
    assert run().returncode != 0


def test_short_empty_duplicate_and_orphan_batches_fail(refs, refs_batch):
    samples, rows = refs_batch
    for n in (0, 299):
        with pytest.raises(ValueError, match="need at least 300"):
            gate.check(samples[:n], map(encode, rows[:n]), refs)
    with pytest.raises(ValueError, match="duplicate trace_id"):
        gate.check(samples[:300] + [samples[0]], map(encode, rows), refs)
    with pytest.raises(ValueError, match="duplicate receipt"):
        gate.check(samples, map(encode, rows[:300] + [rows[0]]), refs)
    with pytest.raises(ValueError, match="unknown sample line"):
        gate.check(samples[:300], map(encode, rows), refs)


def kernel_line(**change):
    return lambda row: row["oracles"]["kernel"].update(change)


@pytest.mark.parametrize("change,reason", [
    (lambda r: r.update(schema="selfforge-teacher-rollout-verify/1"), "schema"),
    (lambda r: r.update(line=True), "invalid sample line"),
    (lambda r: r.update(trace_id="control-1"), "trace_id"),
    (lambda r: r.update(target="metal"), "target"),
    (lambda r: r.update(input_sha256="0" * 64), "input_sha256"),
    (lambda r: r.update(trace_sha256="0" * 64), "trace_sha256"),
    (lambda r: r.update(verdict="fail"), "all four oracles"),
    (lambda r: r.update(verdict="skip"), "all four oracles"),
    (lambda r: r.update(owners={}), "owners"),
    (lambda r: r.update(owners={"inference": "nobody"}), "owners"),
    (lambda r: r["oracles"].pop("remnic"), "all four oracles"),
    (kernel_line(task_id="py-token-ledger"), "task_id"),  # line 1 is a CUDA task
    (kernel_line(verifier="unit"), "backend"),
    (kernel_line(verifier="remote"), "unsupported"),
    (kernel_line(verifier="verified-trace"), "trace_id"),
    (kernel_line(speedup=0.01), "speedup"),
    (kernel_line(speedup=float("inf")), "speedup"),
    (kernel_line(max_abs_err=True), "parity"),
    (kernel_line(max_abs_err=-1), "parity"),
])
def test_one_invalid_receipt_fails_even_with_300_other_passes(refs, refs_batch, change, reason):
    samples, rows = refs_batch
    bad = copy.deepcopy(rows[0])
    change(bad)
    with pytest.raises(ValueError, match=reason):
        gate.check(samples, map(encode, [bad, *rows[1:]]), refs)


def test_gate_revalidates_samples_and_never_executes_responses(refs, refs_batch, monkeypatch):
    samples, rows = refs_batch
    monkeypatch.setattr(local, "_unit", lambda *args: pytest.fail("unit execution in CI"))
    monkeypatch.setattr(local, "_kernel", lambda *args: pytest.fail("kernel execution in CI"))
    assert gate.check(samples, map(encode, rows), refs).total() == 301
    tampered = json.loads(samples[0]) | {"response": "different answer", "verdict": "pass"}
    with pytest.raises(ValueError, match="teacher verification failed"):
        gate.check([encode(tampered), *samples[1:]], map(encode, rows), refs)
    with pytest.raises(ValueError, match="input_sha256"):
        gate.check([b" " + samples[0], *samples[1:]], map(encode, rows), refs)
    with pytest.raises(ValueError, match="parity"):
        metal = copy.deepcopy(rows[1])
        del metal["oracles"]["kernel"]["max_abs_err"]
        gate.check(samples, map(encode, [rows[0], metal, *rows[2:]]), refs)


@pytest.mark.parametrize("bad", [b"{", b"\xff", b'{"verdict":"fail","verdict":"pass"}'])
def test_malformed_json_is_not_ignored(refs, refs_batch, bad):
    samples, rows = refs_batch
    with pytest.raises(ValueError, match="invalid JSON"):
        gate.check([bad, *samples], map(encode, rows), refs)
    with pytest.raises(ValueError, match="invalid JSON"):
        gate.check(samples, [bad, *map(encode, rows)], refs)
