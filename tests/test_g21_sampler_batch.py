"""G21: the Fireworks 594B sampler budget is wired to the local four-oracle gate before export."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import g21_rollout_batch as batch  # noqa: E402
import g21_rollout_gate as gate  # noqa: E402
import g21_sampler_batch as sampler  # noqa: E402

RECEIPT = ROOT / "data/receipts/g21_sampler_receipt.json"
FAMILIES = {"kernel", "inference", "rsi", "remnic"}


def _sampled(pool, count=sampler.MIN_ROLLOUTS):
    lines = []
    for number in range(count):
        entry = pool[number % len(pool)]
        answer = {"response": entry["response"], "task_id": entry.get("task_id")}
        trace = sampler.sealed(number + 1, entry["family"], entry["prompt"], answer)
        lines.append(json.dumps(trace, sort_keys=True).encode("utf-8") + b"\n")
    return lines


def test_fireworks_sampler_batch_gates_300_rollouts_and_records_zero_paid_calls(tmp_path):
    out = tmp_path / "g21-sampler"
    assert sampler.main(["--out-dir", str(out)]) == 0
    receipt = json.loads((out / "receipt.json").read_text())
    assert receipt == json.loads(RECEIPT.read_text())
    assert receipt["schema"] == "selfforge-g21-fireworks-sampler/1" and receipt["ok"]
    assert receipt["paid_api_calls"] == 0
    sampler_receipt = receipt["sampler"]
    assert sampler_receipt["local"] is True and sampler_receipt["requests"] == 300
    assert sampler_receipt["distinct_prompts"] >= 60
    assert set(sampler_receipt["families"]) == FAMILIES
    assert all(count > 0 for count in sampler_receipt["families"].values())
    session = sampler_receipt["session"]
    assert (session["max_rollouts"], session["used"], session["remaining"]) == (300, 300, 0)
    assert session["expired"] is False
    assert receipt["gate"]["verified"] == 300

    rollouts = (out / "rollouts.jsonl").read_bytes()
    receipts = (out / "receipts.jsonl").read_bytes()
    assert len(rollouts.splitlines()) == len(receipts.splitlines()) == 300
    assert receipt["export"]["rollouts"]["sha256"] == hashlib.sha256(rollouts).hexdigest()
    assert receipt["export"]["receipts"]["sha256"] == hashlib.sha256(receipts).hexdigest()
    refs, _ = batch.references()
    counts = gate.check(iter(rollouts.splitlines(keepends=True)),
                        iter(receipts.splitlines(keepends=True)), refs)
    assert counts.total() == 300


def test_gate_refuses_to_export_when_one_rollout_fails_a_verifier(tmp_path, monkeypatch):
    refs, report = batch.references()
    pool = sampler.prompt_pool(refs)
    assert pool[0]["family"] == "kernel"
    lines = _sampled(pool)
    broken = dict(pool[0], response="```python\ndef not_the_kernel():\n    return 0\n```\n")
    lines[0] = json.dumps(sampler.sealed(1, "kernel", pool[0]["prompt"], broken), sort_keys=True).encode() + b"\n"
    session = {"used": 300, "max_rollouts": 300, "expired": False}
    monkeypatch.setattr(sampler, "_sample", lambda pool, requests: (b"".join(lines), session))

    out = tmp_path / "out"
    with pytest.raises(ValueError, match="no pass from all four oracles"):
        sampler.run(refs, report, out)
    assert not out.exists()


def test_prompt_pool_covers_the_four_reference_families():
    refs, _ = batch.references()
    pool = sampler.prompt_pool(refs)
    assert {entry["family"] for entry in pool} == FAMILIES
    assert len({entry["prompt"] for entry in pool}) >= 60
    requests = sampler.build_requests(pool)
    assert [request["index"] for request in requests] == list(range(1, 301))
    assert {request["prompt"] for request in requests} == {entry["prompt"] for entry in pool}


def test_local_sampler_refuses_a_prompt_no_reference_owns(tmp_path):
    answers = tmp_path / "answers.json"
    answers.write_text("{}")
    payload = {"teacher": "x", "request": {"index": 1, "family": "kernel", "prompt": "an unowned prompt"}}
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "g21_sampler_batch.py"), "--emit-answers", str(answers)],
        input=json.dumps(payload), capture_output=True, text=True,
    )
    assert proc.returncode == 1
    assert "no local replay answer" in proc.stderr


def test_check_refuses_a_stale_receipt(tmp_path, monkeypatch, capsys):
    stale = tmp_path / "stale.json"
    stale.write_text(json.dumps({"schema": "something else"}))
    monkeypatch.setattr(sampler, "run", lambda refs, report, out: {
        "schema": "selfforge-g21-fireworks-sampler/1", "ok": True, "paid_api_calls": 0,
        "gate": {"verified": 300}})
    assert sampler.main(["--out-dir", str(tmp_path / "out"), "--check", str(stale)]) == 1
    assert "stale" in capsys.readouterr().err
