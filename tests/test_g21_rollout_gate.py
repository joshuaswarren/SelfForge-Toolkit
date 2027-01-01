"""G21: an independently captured batch needs a pass for every original line."""
from __future__ import annotations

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
import g21_rollout_gate as gate
import verify_594b_rollouts as local


@pytest.fixture(scope="module")
def batch():
    """Produce real v1 receipt shapes offline; only the execution backends are doubles."""
    cuda = local.v5.load_tasks_v5()[0]
    metal = local.apple.load_tasks_apple()[0]
    unit = next(t for t in local.gauntlet.load_tasks(local.gauntlet.DEFAULT_TASKS) if t.id == "py-token-ledger")
    cases = [
        (local.v5.task_prompt_v5(cuda), "def forward(x): return x", "cuda"),
        (local.apple.task_prompt_apple(metal), "def forward(x): return x", "metal"),
        (local.gauntlet.build_prompt(unit), unit.fix.read_text(), "metal"),
    ]
    samples = []
    for i in range(301):
        question, response, target = cases[i % len(cases)]
        samples.append(encode(sample(question, response, backend=target, trace_id=f"control-{i}")))

    def kernel(*args, **kwargs):
        return {"verdict": "pass", "speedup": 2.5, "max_abs_err": 0.0}

    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
        patch.setattr(local.v5, "verify_v5_pair", kernel)
        patch.setattr(local.apple, "verify_apple_pair_isolated", kernel)
        patch.setattr(local, "_unit", lambda *args: {"verdict": "pass"})
        rows = list(local.receipts(samples, allow_kernel_execution=True))
    assert all(r["verdict"] == "pass" for r in rows)
    return samples, rows


@pytest.mark.parametrize("size,run_id", [(300, ""), (301, "1234")])
def test_ci_accepts_out_of_order_passes_then_rejects_one_missing(batch, size, run_id, tmp_path):
    # Exercise the actual CI pipeline, including the exit status through tee.
    workflow = yaml.safe_load((ROOT / ".github/workflows/g21-rollout-gate.yml").read_text())
    job = workflow["jobs"]["g21-rollout-gate"]
    step = next(s for s in job["steps"] if "scripts/g21_rollout_gate.py" in s.get("run", ""))
    assert not job.get("continue-on-error") and not step.get("continue-on-error")
    (tmp_path / "scripts").symlink_to(ROOT / "scripts", target_is_directory=True)
    env = {**os.environ, "RUN_ID": run_id, "RUNNER_TEMP": str(tmp_path),
           "GITHUB_STEP_SUMMARY": str(tmp_path / "summary")}

    def run():
        return subprocess.run(["bash", "-ec", step["run"]], cwd=tmp_path, env=env,
                              capture_output=True, timeout=30)

    samples, rows = batch
    directory = tmp_path / ("g21-rollouts" if run_id else "data/g21")
    directory.mkdir(parents=True)
    sidecar = directory / "receipts.jsonl"
    (directory / "samples.jsonl").write_bytes(b"".join(samples[:size]))
    sidecar.write_bytes(b"".join(map(encode, reversed(rows[:size]))))
    proc = run()
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == {"verified": size, "by_verifier": {
        "cuda": size - 200, "metal": 100, "unit": 100,
    }}
    sidecar.write_bytes(b"".join(map(encode, rows[:size - 1])))
    proc = run()
    assert proc.returncode != 0 and f"sample line {size}: missing".encode() in proc.stderr
    sidecar.unlink()
    assert run().returncode != 0


def test_short_empty_duplicate_and_orphan_batches_fail(batch):
    samples, rows = batch
    for n in (0, 299):
        with pytest.raises(ValueError, match="need at least 300"):
            gate.check(samples[:n], map(encode, rows[:n]))
    with pytest.raises(ValueError, match="duplicate trace_id"):
        gate.check(samples[:300] + [samples[0]], map(encode, rows))
    with pytest.raises(ValueError, match="duplicate receipt"):
        gate.check(samples, map(encode, rows[:300] + [rows[0]]))
    with pytest.raises(ValueError, match="unknown sample line"):
        gate.check(samples[:300], map(encode, rows))


@pytest.mark.parametrize("change,reason", [
    ({"schema": "selfforge-teacher-rollout-verify/1"}, "schema"),
    ({"line": True}, "invalid sample line"),
    ({"trace_id": "control-1"}, "trace_id"),
    ({"target": "metal"}, "target"),
    ({"task_id": "py-token-ledger"}, "task_id"),
    ({"verifier": "unit"}, "verifier"),
    ({"verifier": "remote"}, "verifier"),
    ({"input_sha256": "0" * 64}, "input_sha256"),
    ({"trace_sha256": "0" * 64}, "trace_sha256"),
    ({"verdict": "fail"}, "verdict"),
    ({"verdict": "skip"}, "verdict"),
    ({"skipped": True}, "unexpected"),
    ({"speedup": 0.01}, "speedup"),
    ({"speedup": float("inf")}, "speedup"),
    ({"max_abs_err": True}, "parity"),
    ({"max_abs_err": -1}, "parity"),
    ({"max_abs_err": float("nan")}, "parity"),
])
def test_one_invalid_receipt_fails_even_with_300_other_passes(batch, change, reason):
    samples, rows = batch
    with pytest.raises(ValueError, match=reason):
        gate.check(samples, map(encode, [rows[0] | change, *rows[1:]]))


def test_gate_revalidates_samples_and_never_executes_responses(batch, monkeypatch):
    samples, rows = batch
    monkeypatch.setattr(local, "_unit", lambda *args: pytest.fail("unit execution in CI"))
    monkeypatch.setattr(local, "_kernel", lambda *args: pytest.fail("kernel execution in CI"))
    assert gate.check(samples, map(encode, rows)).total() == 301
    tampered = json.loads(samples[0]) | {"response": "different answer", "verdict": "pass"}
    with pytest.raises(ValueError, match="teacher verification failed"):
        gate.check([encode(tampered), *samples[1:]], map(encode, rows))
    with pytest.raises(ValueError, match="input_sha256"):
        gate.check([b" " + samples[0], *samples[1:]], map(encode, rows))
    with pytest.raises(ValueError, match="parity"):
        metal = rows[1].copy()
        del metal["max_abs_err"]
        gate.check(samples, map(encode, [rows[0], metal, *rows[2:]]))


@pytest.mark.parametrize("bad", [b"{", b"\xff", b'{"verdict":"fail","verdict":"pass"}'])
def test_malformed_json_is_not_ignored(batch, bad):
    samples, rows = batch
    with pytest.raises(ValueError, match="invalid JSON"):
        gate.check([bad, *samples], map(encode, rows))
    with pytest.raises(ValueError, match="invalid JSON"):
        gate.check(samples, [bad, *map(encode, rows)])
