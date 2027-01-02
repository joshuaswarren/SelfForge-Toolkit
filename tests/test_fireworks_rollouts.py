"""Offline integration of the 594B sampler, local verifier and SFT exporter."""
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from selfforge import distill_export, fireworks_rollouts as rollouts, rollout_gate
from selfforge import teacher_rollout_verifier as verifier

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data/distill_export_sample/verified-rollout-batch.jsonl"
local = rollout_gate.local


def pass_all(lines, **_):
    """An oracle double: the SAMPLE prompts belong to no local benchmark task."""
    for line in lines:
        yield {"input_sha256": hashlib.sha256(line.rstrip(b"\n")).hexdigest(),
               "target": json.loads(line)["target"]["backend"], "verifier": "double", "verdict": "pass"}


def unit_rollout(edit=lambda fix: fix):
    """One sealed synthetic 594B rollout answering a real local unit-test task."""
    task = next(t for t in local.gauntlet.load_tasks(local.gauntlet.DEFAULT_TASKS) if t.id == "py-token-ledger")
    return verifier.seal_teacher_rollout({
        "schema": verifier.SCHEMA, "trace_id": "synthetic-unit",
        "teacher": {"model": verifier.INKLING_2_SMALL_594B_MODEL,
                    "parameter_count": verifier.TEACHER_PARAMETER_COUNT},
        "target": {"backend": "cuda", "arch": "sm_89"},
        "vocab_size": 100, "tokens": [8], "logits": [{"indices": [8], "values": [1.0]}],
        "messages": [{"role": "user", "content": local.gauntlet.build_prompt(task)}],
        "response": edit(task.fix.read_text()),
    })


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
        "oracle": {"passed": 300, "by_verifier": {"synthetic-offset": 300}},
    }
    assert receipt["oracle"] == {
        "schema": distill_export.RECEIPT_SCHEMA, "oracles": list(distill_export.ORACLES),
        "receipts": 0, "prescreened": rollouts.PRESCREENED_ORACLE,
        "admitted": 300, "excluded": {}, "failing": {},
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


def test_dry_run_publishes_sums_that_verify_against_every_file(tmp_path):
    """SHA256SUMS must describe the artifact as published, receipt included.

    main() finalises receipt.json (sampler.dry_run, absolute out paths) after
    write_outputs has already sealed the sums. Without a second seal the
    published SHA256SUMS fails sha256sum -c on the artifact's own receipt, so
    integrity cannot be checked without the sources.
    """
    out = tmp_path / "g21"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/fireworks_rollouts.py"),
         "--dry-run", "--out-dir", str(out)],
        cwd=tmp_path, capture_output=True, text=True, check=True,
    )
    # The published receipt is the finalised one, not the exporter's draft.
    assert json.loads((out / "receipt.json").read_text())["sampler"]["dry_run"] is True
    # SHA256SUMS lists exactly the files it can verify: the SFTs and the receipt.
    listed = {line.split("  ", 1)[1]: line.split("  ", 1)[0] for line in
              (out / "SHA256SUMS").read_text().splitlines()}
    assert set(listed) == {p.name for p in out.iterdir() if p.name != "SHA256SUMS"}
    for name, digest in listed.items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest, name
    # sha256sum -c reads the file the same way it would in a shell.
    checked = subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=out,
                             capture_output=True, text=True)
    assert checked.returncode == 0, checked.stderr + checked.stdout
    assert "receipt.json: OK" in checked.stdout


def test_failed_oracle_aborts_the_export_with_a_named_receipt(monkeypatch, tmp_path, capsys):
    sample = rollouts._synthetic_rollout
    asked = []

    def one_wrong_answer(request):
        for trace in sample(request):
            asked.append(trace["trace_id"])
            if trace["trace_id"] == "synthetic-594b-apple-m4-max-007":
                # Resealed: every digest is valid, only the answer is wrong.
                trace = verifier.seal_teacher_rollout(trace | {"response": "0"})
                assert verifier.verify_teacher_rollout(trace).accepted
            yield trace

    out, abort = tmp_path / "sft", tmp_path / "sft.abort.json"
    monkeypatch.setattr(rollouts, "_synthetic_rollout", one_wrong_answer)
    assert rollouts.main(["--dry-run", "--out-dir", str(out)]) == distill_export.REFUSE
    assert list(tmp_path.iterdir()) == [abort]
    receipt = json.loads(abort.read_text())
    assert receipt["schema"] == rollout_gate.ABORT_SCHEMA and receipt["ok"] is False
    assert receipt["reason"] == "expected offset 8256"
    assert receipt["passed_before_abort"] == 107 and len(asked) == 108
    assert receipt["failed"]["trace_id"] == asked[-1] == "synthetic-594b-apple-m4-max-007"
    assert receipt["failed"]["verifier"] == "synthetic-offset" and receipt["failed"]["verdict"] == "fail"
    captured = capsys.readouterr()
    assert str(abort) in captured.err and not captured.out

    # The aborted run does not block a retry, whose success clears the receipt.
    monkeypatch.setattr(rollouts, "_synthetic_rollout", sample)
    assert rollouts.main(["--dry-run", "--out-dir", str(out)]) == 0
    assert list(tmp_path.iterdir()) == [out]


def test_replay_exports_only_what_the_real_unit_tests_pass(tmp_path):
    captured, out = tmp_path / "rollout.jsonl", tmp_path / "sft"

    def replay():
        return subprocess.run(
            [sys.executable, str(ROOT / "scripts/fireworks_rollouts.py"),
             "--rollouts", str(captured), "--out-dir", str(out)],
            cwd=tmp_path, capture_output=True, text=True, timeout=90)

    captured.write_text(json.dumps(unit_rollout(lambda fix: fix.replace("t > cutoff", "t < cutoff"))))
    assert replay().returncode == distill_export.REFUSE
    assert not out.exists()
    failed = json.loads((tmp_path / "sft.abort.json").read_text())["failed"]
    assert (failed["task_id"], failed["verifier"], failed["verdict"]) == ("py-token-ledger", "unit", "fail")

    # Without this control the abort above could be a sandbox that grades nothing.
    captured.write_text(json.dumps(unit_rollout()))
    proc = replay()
    if proc.returncode and not os.environ.get("GAUNTLET_REQUIRE_SANDBOX"):
        pytest.skip(f"this host cannot run the gauntlet sandbox: {proc.stderr}")
    assert proc.returncode == 0, proc.stderr
    assert "tests fail" in failed["reason"]
    receipt = json.loads(proc.stdout)
    assert receipt["sampler"]["oracle"] == {"passed": 1, "by_verifier": {"unit": 1}}
    assert receipt["oracle"]["prescreened"] == rollouts.PRESCREENED_ORACLE


@pytest.mark.parametrize("allow", [False, True])
def test_kernels_run_only_when_allowed(allow, monkeypatch, tmp_path):
    task = local.v5.load_tasks_v5()[0]
    trace = unit_rollout() | {"messages": [{"role": "user", "content": local.v5.task_prompt_v5(task)}],
                              "response": "def forward(x): return x"}
    captured, out = tmp_path / "rollout.jsonl", tmp_path / "sft"
    captured.write_text(json.dumps(verifier.seal_teacher_rollout(trace)))
    monkeypatch.setattr(local.v5, "verify_v5_pair", lambda *a, **k: (
        {"verdict": "pass", "speedup": 2.5, "max_abs_err": 0.0} if allow else pytest.fail("must not run")))
    argv = ["--rollouts", str(captured), "--out-dir", str(out)]
    if allow:
        assert rollouts.main([*argv, "--allow-kernel-execution"]) == 0
        receipt = json.loads((out / "receipt.json").read_text())
        assert receipt["sampler"]["oracle"]["by_verifier"] == {"cuda": 1}
        assert receipt["oracle"]["prescreened"] == rollouts.PRESCREENED_ORACLE
    else:
        assert rollouts.main(argv) == distill_export.REFUSE
        assert "--allow-kernel-execution" in json.loads((tmp_path / "sft.abort.json").read_text())["reason"]


@pytest.mark.parametrize(("oracle", "reason"), [
    (lambda lines: iter(()), None),  # never read the input: nothing was graded
    (lambda lines: (row for _ in lines for row in ()), "no receipt"),
    (lambda lines: ({"verdict": "pass", "input_sha256": "0" * 64} for _ in lines), "does not match"),
    (lambda lines: ({"input_sha256": hashlib.sha256(line.rstrip(b"\n")).hexdigest()} for line in lines),
     "no passing verdict"),
])
def test_an_oracle_that_does_not_grade_each_unit_exports_nothing(oracle, reason, tmp_path):
    with pytest.raises(ValueError, match=reason):
        rollouts.sample_and_export([0], lambda _: verifier.load_traces(SAMPLE)[:1], tmp_path, oracle=oracle)
    assert not list(tmp_path.iterdir())


def test_sampler_stops_at_first_bad_logit_before_export(tmp_path):
    *_, corrupt = verifier.load_traces(SAMPLE)
    clean = next(rollouts._synthetic_rollout(rollouts._DRY_RUN[0]))

    def sample(request):
        assert request == "first"
        yield clean
        yield corrupt
        pytest.fail("sampler resumed after a failed verification")

    def oracle(lines):
        # A double for the first unit only; the real verifier grades the corrupt one.
        lines = iter(lines)
        yield from pass_all([next(lines)])
        yield from local.receipts(lines)

    with pytest.raises(rollout_gate.ExportAborted, match="logits_sha256_mismatch"):
        rollouts.sample_and_export(["first", "second"], sample, tmp_path, oracle=oracle)
    assert not list(tmp_path.iterdir())


def test_replay_preserves_original_receipts_and_never_reseals(monkeypatch, tmp_path):
    monkeypatch.setattr(local, "receipts", pass_all)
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
        rollouts.sample_and_export(indices, lambda i: [] if i is None else [traces[i]], tmp_path,
                                   oracle=pass_all)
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
