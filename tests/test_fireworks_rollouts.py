"""Offline integration of the 594B sampler, local verifier and SFT exporter."""
import hashlib
from itertools import islice
import json
from pathlib import Path
import subprocess
import sys

import pytest

from selfforge import distill_export, fireworks_rollouts as rollouts
from selfforge import teacher_rollout_verifier as verifier

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data/distill_export_sample/verified-rollout-batch.jsonl"


def test_dry_run_writes_300_distinct_verified_examples_per_student(tmp_path):
    out = tmp_path / "g21"
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/fireworks_rollouts.py"),
         "--dry-run", "--out-dir", str(out)],
        cwd=tmp_path, capture_output=True, text=True, check=True,
    )
    receipt = json.loads(result.stdout)
    assert receipt == json.loads((out / "receipt.json").read_text())
    assert receipt["sampler"] == {
        "dry_run": True, "rollouts": 3, "units_per_rollout": [100, 100, 100],
        "targets": {"cuda": 200, "metal": 100},
    }
    assert receipt["ok"] and receipt["answer_only"] and not receipt["unrenderable"]
    assert receipt["batch"] == {
        "traces": 300, "verified": 300, "rejected_verifier": 0, "rejection_codes": {},
    }
    assert set(receipt["families"]) == {"SelfForge-12B", "SelfForge-35B"}
    sources = [trace for request in rollouts._DRY_RUN for trace in rollouts._synthetic_rollout(request)]
    for family, output in receipt["families"].items():
        # ``out`` is artifact-relative, so resolve it against the artifact.
        data = (out / output["out"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == output["sha256"]
        rows = [json.loads(line) for line in data.splitlines()]
        assert len(rows) == output["rows"] == 300
        assert len({row["trace_id"] for row in rows}) == len({row["prompt"] for row in rows}) == 300
        for row, source in zip(rows, sources, strict=True):
            assert row["trace_id"] == source["trace_id"]
            assert row["trace_sha256"] == source["trace_sha256"]
            assert row["teacher"] == verifier.INKLING_2_SMALL_594B_MODEL
            assert row["target"] == source["target"]
            assert row["family"] == family
            assert source["messages"][0]["content"] in row["prompt"]
            assert source["response"] in row["completion"]
            assert row["text"] == row["prompt"] + row["completion"]


def test_sampler_stops_at_first_bad_logit_before_export(tmp_path):
    clean, *_, corrupt = verifier.load_traces(SAMPLE)

    def sample(request):
        assert request == "first"
        yield clean
        yield corrupt
        pytest.fail("sampler resumed after a failed verification")

    with pytest.raises(ValueError, match="logits_sha256_mismatch"):
        rollouts.sample_and_export(["first", "second"], sample, tmp_path)
    assert not list(tmp_path.iterdir())


def test_replay_preserves_original_receipts_and_never_reseals(tmp_path):
    cuda, _, metal, *_ = verifier.load_traces(SAMPLE)
    first, second = tmp_path / "first.jsonl", tmp_path / "second.jsonl"
    first.write_text(json.dumps(cuda))
    second.write_text(json.dumps(metal))

    def replay(out):
        return rollouts.main(["--rollouts", str(first), str(second),
                              "--out-dir", str(out), "--model", "SelfForge-35B"])

    assert replay(tmp_path / "good") == 0
    rows = distill_export.load_batch(tmp_path / "good/distill-sft-35b.jsonl")
    assert [row["trace_sha256"] for row in rows] == [cuda["trace_sha256"], metal["trace_sha256"]]
    metal["response"] = "changed after sampling"
    second.write_text(json.dumps(metal))
    assert replay(tmp_path / "bad") == distill_export.REFUSE
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize(("indices", "error"), [
    ([0, 0], "duplicate trace_id"),
    ([0, 3], "not all sampled units"),  # a system message is not renderable for 12B
    ([0, None], "rollout 2 returned no teacher units"),
])
def test_no_partial_exports(indices, error, tmp_path):
    traces = verifier.load_traces(SAMPLE)
    with pytest.raises(ValueError, match=error):
        rollouts.sample_and_export(indices, lambda i: [] if i is None else [traces[i]], tmp_path)
    assert not list(tmp_path.iterdir())


def test_dry_run_checks_the_written_files_before_publication(monkeypatch, tmp_path, capsys):
    write = distill_export.write_outputs

    def truncated(receipt, families, out_dir):
        receipt = write(receipt, families, out_dir)
        # ``out`` is artifact-relative, so truncate the file where it landed.
        (Path(out_dir) / receipt["families"]["SelfForge-35B"]["out"]).write_bytes(b"")
        return receipt

    monkeypatch.setattr(distill_export, "write_outputs", truncated)
    assert rollouts.main(["--dry-run", "--out-dir", str(tmp_path / "out")]) == distill_export.REFUSE
    assert "does not match export receipt" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_dry_run_refuses_short_rollouts(monkeypatch, tmp_path, capsys):
    sample = rollouts._synthetic_rollout
    monkeypatch.setattr(rollouts, "_synthetic_rollout", lambda request: islice(sample(request), 99))
    assert rollouts.main(["--dry-run", "--out-dir", str(tmp_path)]) == distill_export.REFUSE
    assert "at least 300" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())
