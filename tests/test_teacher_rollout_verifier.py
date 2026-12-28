"""CUDA/Metal unit verifier controls for 594B teacher-rollout traces.

The fixtures are unit-scale sparse traces: they name the production 594B
Inkling teacher and backend target, but carry only the sampled token plus a
small probe head. That keeps the audit deterministic in CPU CI while exercising
exactly the validation logic used for CUDA and Metal rollout artifacts.
"""
from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from selfforge.teacher_rollout_verifier import (
    INKLING_2_SMALL_594B_MODEL,
    SCHEMA,
    TEACHER_PARAMETER_COUNT,
    logits_sha256,
    main,
    seal_teacher_rollout,
    trace_sha256,
    verify_file,
    verify_teacher_rollout,
)

VOCAB_SIZE = 262_144
EXPECTED_DIGESTS = {
    "cuda": (
        "658946134ca8c416754daddf349aa5588e0d1c2fecc58cd657826afc805fc23a",
        "5ad80a4d91f2fe6dcf5949b5e5e4210389015ac2179b2c1e6163437e30d92e8a",
    ),
    "metal": (
        "e68e055c5ddd2a0c8774216c7a04def121fba626563c5f6c0d949dbd88478023",
        "6ab53ac08dbee7865d045b5cae23653b39f7761d22edf675b9464fdecd803a78",
    ),
}


def valid_594b_trace(target: str) -> dict:
    """A sealed, structurally valid unit trace for the 594B teacher."""
    cuda = target == "cuda"
    unsigned = {
        "schema": SCHEMA,
        "trace_id": f"inkling-594b-{target}-unit-0001",
        "teacher": {
            "model": INKLING_2_SMALL_594B_MODEL,
            "parameter_count": TEACHER_PARAMETER_COUNT,
        },
        "target": {
            "backend": target,
            "arch": "sm_89" if cuda else "apple-m4-max",
        },
        "vocab_size": VOCAB_SIZE,
        "tokens": [1523, 88291, 17],
        "logits": [
            {
                "indices": [400, 1523, 100000],
                "values": [1.25, 8.5, -2.0] if cuda else [1.2500001, 8.499999, -2.0],
            },
            {
                "indices": [12, 88, 88291],
                "values": [-0.5, 2.25, 9.125] if cuda else [-0.5, 2.2500002, 9.124999],
            },
            {
                "indices": [17, 300, 5000],
                "values": [10.0, 0.125, -4.75] if cuda else [9.999999, 0.1250001, -4.75],
            },
        ],
    }
    return seal_teacher_rollout(unsigned)


def mutate(trace: dict, fn) -> dict:
    changed = copy.deepcopy(trace)
    fn(changed)
    return changed


def codes(report) -> list[str]:
    return [finding.code for finding in report.findings]


@pytest.mark.parametrize("target", ["cuda", "metal"])
def test_verifier_accepts_valid_594b_teacher_trace_on_target(target):
    trace = valid_594b_trace(target)

    # The fixture receipts are pinned, so acceptance cannot pass merely because
    # the test re-computed whatever digest implementation is under test.
    assert (trace["logits_sha256"], trace["trace_sha256"]) == EXPECTED_DIGESTS[target]
    report = verify_teacher_rollout(trace)

    assert report.accepted, [finding.to_dict() for finding in report.findings]
    assert report.ok is True
    assert report.target == target
    assert report.trace_id == f"inkling-594b-{target}-unit-0001"
    assert report.token_count == 3
    assert report.logit_rows == 3
    assert report.vocab_size == VOCAB_SIZE


@pytest.mark.parametrize("target", ["cuda", "metal"])
def test_verifier_rejects_corrupted_logits_on_target(target):
    corrupted = mutate(
        valid_594b_trace(target),
        # One ULP is corruption too: the verifier is an integrity gate, not a
        # numerical-tolerance comparison.
        lambda row: row["logits"][0]["values"].__setitem__(1, 8.500000000000002),
    )

    report = verify_teacher_rollout(corrupted)

    assert not report.accepted
    assert "logits_sha256_mismatch" in codes(report)
    assert "trace_sha256_mismatch" in codes(report)


@pytest.mark.parametrize("target", ["cuda", "metal"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_logits_are_rejected_before_receipt_comparison(target, bad):
    corrupted = mutate(
        valid_594b_trace(target),
        lambda row: row["logits"][1]["values"].__setitem__(2, bad),
    )

    report = verify_teacher_rollout(corrupted)

    assert not report.accepted
    assert "nonfinite_logit" in codes(report)


@pytest.mark.parametrize("target", ["cuda", "metal"])
def test_resealed_sparse_row_missing_sampled_token_is_rejected(target):
    corrupted = mutate(
        valid_594b_trace(target),
        lambda row: row["logits"][0].update(
            indices=[400, 401, 100000], values=[1.25, 8.5, -2.0]
        ),
    )
    corrupted = seal_teacher_rollout(corrupted)

    report = verify_teacher_rollout(corrupted)

    assert not report.accepted
    assert codes(report) == ["sampled_token_missing"]


def test_canonical_logit_digest_distinguishes_signed_zero():
    base = valid_594b_trace("cuda")
    positive = copy.deepcopy(base["logits"])
    negative = copy.deepcopy(base["logits"])
    positive[2]["values"][1] = 0.0
    negative[2]["values"][1] = -0.0

    assert positive[2]["values"][1] == negative[2]["values"][1]
    assert logits_sha256(positive, VOCAB_SIZE) != logits_sha256(negative, VOCAB_SIZE)


def test_seal_is_deterministic_and_trace_digest_excludes_only_itself():
    trace = valid_594b_trace("metal")
    unsigned = copy.deepcopy(trace)
    del unsigned["logits_sha256"], unsigned["trace_sha256"]

    assert seal_teacher_rollout(unsigned) == trace
    assert trace_sha256(trace) == trace["trace_sha256"]
    changed = copy.deepcopy(trace)
    changed["trace_sha256"] = "0" * 64
    # Changing the receipt field itself does not alter what the receipt covers;
    # verification catches the mismatch instead of recursively re-sealing it.
    assert trace_sha256(changed) == trace["trace_sha256"]


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (lambda row: row["teacher"].update(model="accounts/fireworks/models/not-the-teacher"), "teacher_model"),
        (lambda row: row["teacher"].update(parameter_count=595_000_000_000), "teacher_parameter_count"),
        (lambda row: row["teacher"].update(parameter_count=float(TEACHER_PARAMETER_COUNT)), "teacher_parameter_count"),
        (lambda row: row["target"].update(backend="vulkan"), "target_backend"),
        (lambda row: row["target"].update(backend=["cuda"]), "target_backend"),
        (lambda row: row["target"].update(backend={"name": "cuda"}), "target_backend"),
        (lambda row: row["target"].update(arch=""), "target_arch"),
        (lambda row: row.update(schema="wrong-schema"), "schema"),
        (lambda row: row.update(trace_id=""), "trace_id"),
    ],
)
def test_teacher_target_and_envelope_errors_are_fail_closed(change, expected):
    corrupted = mutate(valid_594b_trace("cuda"), change)
    report = verify_teacher_rollout(corrupted)

    assert not report.accepted
    assert expected in codes(report)
    # Envelope corruption also breaks the whole-trace receipt.
    assert "trace_sha256_mismatch" in codes(report)


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (lambda row: row.update(tokens=[1523, 88291]), "logits_length"),
        (lambda row: row.update(vocab_size=0), "vocab_size_type"),
        (lambda row: row["tokens"].__setitem__(0, True), "token_type"),
        (lambda row: row["tokens"].__setitem__(0, VOCAB_SIZE), "token_range"),
        (lambda row: row["logits"][0].update(indices=[400, 400, 100000]), "logit_index_order"),
        (lambda row: row["logits"][0]["indices"].__setitem__(2, VOCAB_SIZE), "logit_index_range"),
        (lambda row: row["logits"][0]["values"].__setitem__(0, "1.25"), "logit_value_type"),
        (lambda row: row["logits"][0].pop("values"), "logit_row_type"),
    ],
)
def test_malformed_tokens_and_sparse_logit_rows_are_rejected(change, expected):
    corrupted = mutate(valid_594b_trace("metal"), change)
    report = verify_teacher_rollout(corrupted)

    assert not report.accepted
    assert expected in codes(report)


@pytest.mark.parametrize(
    ("backend", "arch"),
    [("cuda", "apple-m4-max"), ("metal", "sm_89")],
)
def test_backend_and_arch_family_mismatch_is_rejected(backend, arch):
    corrupted = mutate(
        valid_594b_trace(backend),
        lambda row: row["target"].update(arch=arch),
    )
    report = verify_teacher_rollout(corrupted)

    assert not report.accepted
    assert "target_arch_backend" in codes(report)


def test_oversized_integer_inputs_are_findings_not_verifier_crashes():
    huge_vocab = mutate(valid_594b_trace("cuda"), lambda row: row.update(vocab_size=2**64))
    report = verify_teacher_rollout(huge_vocab)
    assert not report.accepted and "vocab_size_range" in codes(report)

    huge_value = mutate(
        valid_594b_trace("metal"),
        lambda row: row["logits"][0]["values"].__setitem__(0, 10**400),
    )
    report = verify_teacher_rollout(huge_value)
    assert not report.accepted and "nonfinite_logit" in codes(report)


def test_missing_or_malformed_receipts_are_rejected():
    missing = valid_594b_trace("cuda")
    del missing["logits_sha256"]
    report = verify_teacher_rollout(missing)
    assert not report.accepted and "logits_sha256_type" in codes(report)

    malformed = valid_594b_trace("cuda")
    malformed["trace_sha256"] = "F" * 64
    report = verify_teacher_rollout(malformed)
    assert not report.accepted and "trace_sha256_type" in codes(report)


def test_verify_file_accepts_jsonl_with_both_cuda_and_metal_traces(tmp_path: Path):
    path = tmp_path / "teacher-traces.jsonl"
    rows = [valid_594b_trace("cuda"), valid_594b_trace("metal")]
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")

    reports = verify_file(path)

    assert len(reports) == 2
    assert [report.target for report in reports] == ["cuda", "metal"]
    assert all(report.accepted for report in reports)


def test_cli_exit_zero_only_when_every_trace_is_accepted(tmp_path: Path, capsys):
    valid_path = tmp_path / "valid.jsonl"
    valid_path.write_text(json.dumps(valid_594b_trace("cuda"), sort_keys=True) + "\n", encoding="utf-8")
    assert main([str(valid_path)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["ok"] is True and summary["accepted"] == 1 and summary["rejected"] == 0

    corrupted = valid_594b_trace("metal")
    corrupted["logits"][2]["values"][0] = 10.000001
    mixed_path = tmp_path / "mixed.jsonl"
    mixed_path.write_text(
        json.dumps(valid_594b_trace("metal"), sort_keys=True) + "\n"
        + json.dumps(corrupted, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    assert main([str(mixed_path)]) == 1
    summary = json.loads(capsys.readouterr().out)
    assert summary["ok"] is False and summary["accepted"] == 1 and summary["rejected"] == 1
    rejected = summary["results"][1]
    assert rejected["target"] == "metal"
    assert "logits_sha256_mismatch" in {finding["code"] for finding in rejected["findings"]}


def test_cli_malformed_input_is_a_usage_error(tmp_path: Path, capsys):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"schema": 1, "schema": 2}\n', encoding="utf-8")

    assert main([str(path)]) == 2
    error = json.loads(capsys.readouterr().err)
    assert error["ok"] is False and "duplicate JSON key" in error["error"]


def test_scripts_cli_wrapper_accepts_cuda_and_metal_jsonl(tmp_path: Path):
    path = tmp_path / "teacher-traces.jsonl"
    path.write_text(
        json.dumps(valid_594b_trace("cuda"), sort_keys=True) + "\n"
        + json.dumps(valid_594b_trace("metal"), sort_keys=True) + "\n",
        encoding="utf-8",
    )
    script = Path(__file__).resolve().parent.parent / "scripts" / "teacher_rollout_verifier.py"

    completed = subprocess.run(
        [sys.executable, str(script), str(path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=15,
    )

    assert completed.returncode == 0, completed.stderr
    summary = json.loads(completed.stdout)
    assert summary["ok"] is True and summary["accepted"] == 2


def test_report_require_raises_with_machine_readable_codes():
    corrupted = valid_594b_trace("cuda")
    corrupted["logits"][0]["values"][0] += 0.25
    report = verify_teacher_rollout(corrupted)

    with pytest.raises(ValueError, match="logits_sha256_mismatch"):
        report.require()
