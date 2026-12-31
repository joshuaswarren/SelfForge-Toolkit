"""G21: the SFT artifact is bound to every approved source rollout, or it is not written."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest

from test_g21_rollout_gate import batch  # noqa: F401  (301 synthetic rollouts with passing receipts)
from test_verify_594b_rollouts import encode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import g21_sft_artifact as artifact
from selfforge import distill_export
from selfforge import teacher_rollout_verifier as teacher


@pytest.fixture
def run(batch, tmp_path):  # noqa: F811
    samples, rows = batch
    paths = tmp_path / "samples.jsonl", tmp_path / "receipts.jsonl"

    def call(*mode, samples=samples, rows=rows):
        paths[0].write_bytes(b"".join(samples))
        paths[1].write_bytes(b"".join(map(encode, rows)))
        return artifact.main(["--samples", str(paths[0]), "--receipts", str(paths[1]), *map(str, mode)])

    return call


def test_artifact_binds_both_students_to_every_source_rollout(batch, run, tmp_path):  # noqa: F811
    samples, rows = batch
    out = tmp_path / "out"
    assert run("--out-dir", out) == 0
    receipt = json.loads((out / "receipt.json").read_text())

    # Recompute every hash from the source bytes, not from the module under test.
    assert receipt["source"] == {
        "samples_sha256": hashlib.sha256(b"".join(samples)).hexdigest(),
        "receipts_sha256": hashlib.sha256(b"".join(map(encode, rows))).hexdigest(),
        "rollouts": 301, "by_verifier": {"cuda": 101, "metal": 100, "unit": 100},
    }
    traces = [json.loads(line) for line in samples]
    assert [r["input_sha256"] for r in receipt["rollouts"]] == [
        hashlib.sha256(line.rstrip(b"\n")).hexdigest() for line in samples]
    assert [r["trace_sha256"] for r in receipt["rollouts"]] == [t["trace_sha256"] for t in traces]

    assert set(receipt["families"]) == {"SelfForge-12B", "SelfForge-35B"}
    for family, entry in receipt["families"].items():
        data = (out / entry["file"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == entry["sha256"]
        sft = [json.loads(line) for line in data.splitlines()]
        assert entry["rows"] == len(sft) == 301
        assert entry["distinct_texts"] == 3  # the fixture repeats three answers; the receipt must say so
        for row, trace in zip(sft, traces, strict=True):
            assert (row["family"], row["trace_sha256"]) == (family, trace["trace_sha256"])
            assert trace["messages"][0]["content"] in row["prompt"] and trace["response"] in row["completion"]

    sums = dict(reversed(line.split("  ")) for line in (out / "SHA256SUMS").read_text().splitlines())
    assert sums == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.name != "SHA256SUMS"}


def test_verify_accepts_the_artifact_and_refuses_any_drift(batch, run, tmp_path, capsys):  # noqa: F811
    samples, rows = batch
    out = tmp_path / "out"
    assert run("--out-dir", out) == 0 and run("--verify", out) == 0

    # Another batch that also clears the gate is still not the source of this artifact.
    assert run("--verify", out, samples=samples[:300], rows=rows[:300]) == distill_export.REFUSE
    assert "does not match the source rollouts" in capsys.readouterr().err

    # A consistent forgery (row edited, both digests recomputed) passes sha256sum but not a rebuild.
    sft, receipt, sums = out / "distill-sft-12b.jsonl", out / "receipt.json", out / "SHA256SUMS"
    old = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (sft, receipt)]
    sft.write_bytes(sft.read_bytes().replace(b"return x", b"return y", 1))
    receipt.write_text(receipt.read_text().replace(old[0], hashlib.sha256(sft.read_bytes()).hexdigest()))
    text = sums.read_text()
    for digest, path in zip(old, (sft, receipt)):
        text = text.replace(digest, hashlib.sha256(path.read_bytes()).hexdigest())
    sums.write_text(text)
    assert run("--verify", out) == distill_export.REFUSE
    assert "distill-sft-12b.jsonl" in capsys.readouterr().err

    sums.unlink()
    assert run("--verify", out) == distill_export.REFUSE
    assert "missing ['SHA256SUMS']" in capsys.readouterr().err


def test_a_batch_the_gate_refuses_writes_nothing(batch, run, tmp_path, capsys):  # noqa: F811
    samples, rows = batch
    failed = [*rows[:-1], {**rows[-1], "verdict": "fail"}]
    for error, change in (
        ("need at least 300", {"samples": samples[:299], "rows": rows[:299]}),
        ("missing local verifier receipt", {"rows": rows[:-1]}),
        ("no passing verdict", {"rows": failed}),
    ):
        assert run("--out-dir", tmp_path / "out", **change) == distill_export.REFUSE
        assert error in capsys.readouterr().err
        assert {p.name for p in tmp_path.iterdir()} == {"samples.jsonl", "receipts.jsonl"}


def test_an_approved_rollout_one_student_cannot_render_refuses_the_batch(batch, run, tmp_path, capsys):  # noqa: F811
    samples, rows = batch
    trace = json.loads(samples[0])
    del trace["trace_sha256"]
    trace["messages"].insert(0, {"role": "system", "content": "Be brief."})  # Gemma has no system turn
    line = encode(teacher.seal_teacher_rollout(trace))
    binding = next(artifact.local.prepared_samples([line]))[0]
    assert run("--out-dir", tmp_path / "out", samples=[line, *samples[1:]],
               rows=[{**rows[0], **binding}, *rows[1:]]) == distill_export.REFUSE
    assert "not every approved rollout renders" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_an_existing_artifact_is_never_overwritten(run, tmp_path):
    out = tmp_path / "out"
    assert run("--out-dir", out) == 0
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert run("--out-dir", out) == distill_export.REFUSE
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
