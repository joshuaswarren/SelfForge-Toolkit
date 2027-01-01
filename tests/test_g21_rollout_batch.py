"""G21 oracle receipt: the control batch, the four oracles and the SFT gate agree rollout by rollout.

Run: python -m pytest tests/test_g21_rollout_batch.py
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import g21_rollout_batch as batch  # noqa: E402
import verify_594b_rollouts as local  # noqa: E402
from selfforge import distill_export  # noqa: E402
from selfforge import teacher_rollout_verifier as teacher  # noqa: E402

COMMITTED = ROOT / "data/receipts/g21_oracle_receipt.json"
SAMPLE = ROOT / "data/distill_export_sample"
FOUR = {o: "pass" for o in local.ORACLES}


@pytest.fixture
def small(monkeypatch):
    """The committed references with control sizes a unit test can afford."""
    monkeypatch.setattr(batch, "PAIR", (2, 1, 1))
    monkeypatch.setattr(batch, "PROBE", (2, 1))
    monkeypatch.setattr(batch, "TRACE_NEGATIVE_EVERY", 7)
    monkeypatch.setattr(batch, "UNOWNED", 1)
    refs, report = batch.references()
    return refs, report


def control_run(refs, report, tmp_path, min_rollouts=1):
    samples = b"".join(batch.encode(t) for t in batch.control_batch(refs))
    return batch.run(refs, report, samples, source=batch.CONTROL, sft_dir=tmp_path / "sft", min_rollouts=min_rollouts)


@pytest.fixture
def report(small):
    return small[1]


@pytest.fixture
def refs(small):
    return small[0]


def test_references_are_verified_then_screened_for_contamination(small):
    refs, report = small
    k, i, r, m = report["kernel_traces"], report["inference"], report["rsi"], report["remnic"]
    assert report["trace_verifier"] == {"ok": True, "rsi_rows": 17, "remnic_records": 3}
    # 112 verified kernel rows: 4 share a Triton idiom with the training corpora and 51 repeat a prompt
    # (a task's verified tuning candidates share one canonical prompt), leaving 57 distinct prompts.
    assert (k["rows"], k["verified"], k["clean"], k["overlapping"], k["prompts"]) == (923, 112, 108, 4, 57)
    assert (i["rows"], i["clean"], i["overlapping"]) == (6, 6, 0)
    assert (r["rows"], r["clean"], r["overlapping"]) == (17, 17, 0)
    assert (m["records"], m["clean"], m["probes"], m["overlapping"]) == (3, 3, 4, 0)
    assert len(refs.traces) == k["prompts"] and len(refs.pairs) == i["clean"] and len(refs.rsi) == 6
    assert len(refs.store.probes) == m["probes"]
    assert report["train"]["rows"] == 947 and sorted(report["train"]["files"]) == [
        "data/applesilicon_m5m6_specialist_pairs.jsonl", "data/kernelbench_cuda_corpus.jsonl",
        "data/lxe_inference_techniques_pairs.jsonl"]
    assert len(report["train"]["sha256"]) == 64 and not any(p.startswith("/") for p in report["train"]["files"])


def kernel_row(trace_id: str, speedup: float, **extra):
    row = {"schema": "selfforge-apple-rsi3-trace/1", "op": "softmax_f32", "shapes": {"N": 4},
           "baseline_source": "kernel void base() {}", "task_id": "t1",
           "candidate_source": "kernel void " + trace_id + "() {}", "speedup_vs_prod": speedup,
           "trace_id": trace_id}
    return {**row, **extra}


def test_ambiguous_kernel_prompts_take_the_fastest_verified_candidate():
    slow = kernel_row("c1", 1.02, candidate_source="kernel void slow() {}")
    fast = kernel_row("c2", 1.30, candidate_source="kernel void fast() {}")
    tie = kernel_row("c3", 1.30, candidate_source="kernel void tie() {}")
    for rows in ([slow, fast, tie], [tie, fast, slow]):
        traces = batch.kernel_references(rows)
        assert len(traces) == 1
        chosen = next(iter(traces.values()))
        assert chosen.trace_id == "c3"  # highest speedup, newest timestamp, then trace_id
        assert chosen.code == "kernel void tie() {}"


def test_a_training_set_that_holds_the_traces_leaves_no_clean_references():
    with pytest.raises(batch.Refused, match="no clean inference pair remains"):
        batch.references(train=[batch.HARVEST])  # the harvest rows cannot be their own zero-contamination screen


def test_control_batch_positives_pass_and_export_and_negatives_fail_their_oracle(refs, report, tmp_path):
    receipt, receipts = control_run(refs, report, tmp_path)
    assert receipt["ok"] and receipt["problems"] == []
    controls = receipt["batch"]["controls"]
    assert receipt["batch"]["source"] == batch.CONTROL and receipt["batch"]["rollouts"] == len(receipts)
    negatives = -(-len(refs.traces) // 7)  # every seventh trace mutates
    assert controls == {"pass": len(refs.traces) + 2 * len(refs.pairs) + 2 * len(refs.store.probes),
                        "fail": negatives + 2 * len(refs.pairs) + len(refs.store.probes) + batch.UNOWNED + 2}
    assert receipt["verdicts"]["pass"] == controls["pass"] == receipt["export"]["admitted"]
    assert receipt["verdicts"]["fail"] == controls["fail"]
    assert receipt["export"]["excluded"] == {"oracle_fail": controls["fail"]}
    assert set(receipt["export"]["failing"]) == {"kernel", "inference", "rsi", "remnic", "verdict"}

    passed = {line.split()[0] for line in receipt["lines"] if line.endswith("verdict=pass exported=yes")}
    assert len(passed) == controls["pass"]
    for line in receipt["lines"]:
        marks = dict(token.split("=") for token in line.split()[1:5])
        assert set(marks) == set(local.ORACLES) and set(marks.values()) <= {"pass", "fail"}
        assert line.endswith("exported=yes") == (all(v == "pass" for v in marks.values()) and line.split()[0] in passed)
    for family, entry in receipt["export"]["families"].items():
        rows = [json.loads(line) for line in (tmp_path / "sft" / f"distill-sft-{family.rsplit('-', 1)[1].lower()}.jsonl")
                .read_text().splitlines()]
        assert len(rows) == entry["rows"] == controls["pass"] and {row["trace_id"] for row in rows} == passed
        assert all(row["oracles"] == FOUR for row in rows)

    samples = [json.loads(line) for line in b"".join(batch.encode(t) for t in batch.control_batch(refs)).splitlines()]
    negatives = {t["trace_id"]: t["control"] for t in samples if t["control"]["expect"] == "fail"}
    for row in receipts:
        spec = negatives.get(row["trace_id"])
        if spec and spec["oracle"] in local.ORACLES:
            assert row["oracles"][spec["oracle"]]["verdict"] == "fail", row["trace_id"]
        if spec and spec["oracle"] == "none":
            assert row["verdict"] == "fail" and all(row["oracles"][o]["verdict"] == "pass" for o in local.ORACLES)
            assert row["reason"] == "no verified reference owns this prompt"


def test_the_floor_of_300_rollouts_fails_a_short_batch(refs, report, tmp_path):
    receipt, _ = control_run(refs, report, tmp_path, min_rollouts=300)
    assert not receipt["ok"] and receipt["problems"] == [f"{receipt['batch']['rollouts']} rollouts scored; need at least 300"]


def test_a_capture_is_scored_without_controls_and_kept_private(refs, report, tmp_path, capsys):
    # A Fireworks capture carries no control field: the same answers, sealed as plain rollouts.
    positives = [t for t in batch.control_batch(refs) if t["control"]["expect"] == "pass"][:3]
    plain = [{k: v for k, v in t.items() if k not in ("control", "origin", "trace_sha256")} for t in positives]
    plain.append({"schema": plain[0]["schema"], "trace_id": "capture-unowned",
                  "teacher": plain[0]["teacher"], "target": plain[0]["target"], "vocab_size": 100, "tokens": [8],
                  "logits": [{"indices": [8], "values": [1.0]}],
                  "messages": [{"role": "user", "content": "What is the capital of France?"}], "response": "Paris."})
    capture = tmp_path / "captured.jsonl"
    capture.write_bytes(b"".join(batch.encode(teacher.seal_teacher_rollout(t)) for t in plain))
    out = tmp_path / "out"
    assert batch.main(["--samples", str(capture), "--artifact-dir", str(out), "--min-rollouts", "1"]) == 0
    receipt = json.loads((out / "receipt.json").read_text())
    distinct = len({t["messages"][0]["content"] for t in plain})
    assert receipt["batch"] == {"source": "samples", "rollouts": 4, "distinct_prompts": distinct, "min_rollouts": 1,
                                "controls": {"pass": 0, "fail": 0}}
    assert receipt["verdicts"] == {"pass": 3, "fail": 1} and receipt["export"]["failing"] == {"verdict": 1}
    assert sorted(p.name for p in out.iterdir()) == ["receipt.json", "receipts.jsonl"]  # no samples, no SFT text
    assert len((out / "receipts.jsonl").read_text().splitlines()) == 4
    assert "batch source: samples" in capsys.readouterr().out


def test_check_mode_reports_a_stale_receipt(tmp_path, capsys, small):
    stale = tmp_path / "stale.json"
    stale.write_text(json.dumps({"schema": batch.SCHEMA, "ok": True, "lines": []}))
    common = ["--min-rollouts", "1"]
    assert batch.main(["--artifact-dir", str(tmp_path / "stale-out"), "--check", str(stale), *common]) == 1
    assert "stale; this run's receipt differs in" in capsys.readouterr().err
    assert batch.main(["--artifact-dir", str(tmp_path / "good"), *common]) == 0
    assert batch.main(["--artifact-dir", str(tmp_path / "again"), "--check", str(tmp_path / "good/receipt.json"),
                       *common]) == 0
    assert "reproduces from this run" in capsys.readouterr().out
    assert (tmp_path / "again/receipt.json").read_bytes() == (tmp_path / "good/receipt.json").read_bytes()


def test_mutate_kernel_changes_the_program():
    assert batch.mutate_kernel("x = tl.float32\n") == "x = tl.float16\n"
    assert batch.mutate_kernel("a1b") == "a2b"
    assert batch.mutate_kernel("a\nb\n") == "a\n"


def test_committed_receipt_reproduces_from_the_checkout(tmp_path, capsys):
    assert COMMITTED.is_file()
    out = tmp_path / "out"
    assert batch.main(["--artifact-dir", str(out), "--check", str(COMMITTED)]) == 0, capsys.readouterr().err
    assert (out / "receipt.json").read_bytes() == COMMITTED.read_bytes()
    assert (out / "samples.jsonl").is_file() and (out / "sft/distill-sft-12b.jsonl").is_file()
    receipt = json.loads(COMMITTED.read_text())
    assert receipt["ok"] and receipt["schema"] == batch.SCHEMA
    assert receipt["batch"]["source"] == batch.CONTROL and receipt["batch"]["rollouts"] >= 300
    assert len(receipt["lines"]) == receipt["batch"]["rollouts"]
    assert receipt["verdicts"]["pass"] == receipt["export"]["admitted"] == receipt["batch"]["controls"]["pass"]
    assert receipt["export"]["excluded"] == {"oracle_fail": receipt["batch"]["controls"]["fail"]}
    assert {entry["rows"] for entry in receipt["export"]["families"].values()} == {receipt["verdicts"]["pass"]}


def test_committed_distill_sample_reproduces_its_receipts(tmp_path):
    for line in (SAMPLE / "SHA256SUMS").read_text().splitlines():
        digest, path = line.split()
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
    command = [sys.executable, str(ROOT / "scripts/verify_594b_rollouts.py"),
               "--inference", str(SAMPLE / "inference-pairs.jsonl"),
               "--rsi", str(ROOT / "data/rsi_trace_harvest_sample/traces.jsonl"),
               "--remnic", str(ROOT / "data/swap-replay/memory"),
               "--probes", str(ROOT / "data/swap-replay/recall-probes.jsonl"),
               str(SAMPLE / "verified-rollout-batch.jsonl")]
    proc = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 1 and proc.stdout == (SAMPLE / "oracle-receipts.jsonl").read_text()
    out = tmp_path / "out"
    assert distill_export.main([str(SAMPLE / "verified-rollout-batch.jsonl"), "--model", "both", "--out-dir", str(out),
                                "--oracle-receipts", str(SAMPLE / "oracle-receipts.jsonl")]) == 0
    committed = json.loads((SAMPLE / "receipt.json").read_text())
    for family, entry in committed["families"].items():
        slug = family.rsplit("-", 1)[1].lower()
        assert hashlib.sha256((out / f"distill-sft-{slug}.jsonl").read_bytes()).hexdigest() == entry["sha256"]
    assert committed["oracle"] == {"schema": local.SCHEMA, "oracles": list(local.ORACLES), "receipts": 5,
                                   "admitted": 4, "excluded": {}, "failing": {}}  # the corrupt row is rejected earlier
