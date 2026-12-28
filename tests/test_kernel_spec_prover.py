"""Tests for the SMT/solver-backed kernel specification proof track."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("z3", reason="kernel spec proofs require z3-solver")

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import kernel_spec_prover as ksp  # noqa: E402


def test_committed_manifest_verifies_and_receipt_machine_checks(tmp_path):
    receipt = ksp.verify_manifest(ksp.DEFAULT_MANIFEST)

    assert receipt["schema"] == ksp.SCHEMA
    assert receipt["verdict"] == "PASS"
    assert receipt["n_specs"] == 6
    assert receipt["n_passed"] == 6
    assert receipt["splits"]["training"] == {"specs": 2, "passed": 2}
    assert receipt["splits"]["verification"] == {"specs": 4, "passed": 4}
    assert {row["status"] for row in receipt["specs"]} == {"unsat"}
    assert all(len(row["sha256"]) == 64 for row in receipt["specs"])
    assert len(receipt["payload_sha256"]) == 64

    receipt_path = tmp_path / "receipt.json"
    ksp.write_json(receipt_path, receipt)
    report = ksp.check_receipt(receipt_path)
    assert report["schema"] == ksp.CHECK_SCHEMA
    assert report["verdict"] == "PASS"
    assert report["findings"] == []


def test_verification_split_filter_selects_only_verification_proofs():
    receipt = ksp.verify_manifest(ksp.DEFAULT_MANIFEST, split="verification")

    assert receipt["verdict"] == "PASS"
    assert receipt["n_specs"] == 4
    assert {row["split"] for row in receipt["specs"]} == {"verification"}
    assert receipt["split_filter"] == "verification"


def test_wrong_expected_status_is_an_honest_fail(tmp_path):
    (tmp_path / "false.smt2").write_text(
        "(set-logic QF_BV)\n(assert false)\n", encoding="utf-8"
    )
    manifest = {
        "schema": ksp.MANIFEST_SCHEMA,
        "track": "test-track",
        "proofs": [{
            "id": "false-is-not-sat",
            "path": "false.smt2",
            "expected": "sat",
            "property": "test negative control",
        }],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    receipt = ksp.verify_manifest(manifest_path)

    assert receipt["verdict"] == "FAIL"
    assert receipt["n_failed"] == 1
    row = receipt["specs"][0]
    assert row["status"] == "unsat"
    assert row["pass"] is False


def test_spec_path_cannot_escape_manifest_directory(tmp_path):
    outside = tmp_path.parent / f"{tmp_path.name}-outside.smt2"
    outside.write_text("(set-logic QF_BV)\n(assert true)\n", encoding="utf-8")
    manifest = {
        "schema": ksp.MANIFEST_SCHEMA,
        "track": "test-track",
        "proofs": [{
            "id": "escape",
            "path": f"../{outside.name}",
            "expected": "sat",
        }],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    receipt = ksp.verify_manifest(manifest_path)

    assert receipt["verdict"] == "FAIL"
    assert receipt["specs"][0]["status"] == "error"
    assert "manifest directory" in receipt["specs"][0]["detail"]


def test_checker_rejects_a_tampered_payload_digest(tmp_path):
    receipt = ksp.verify_manifest(ksp.DEFAULT_MANIFEST)
    receipt_path = tmp_path / "receipt.json"
    ksp.write_json(receipt_path, receipt)

    stored = json.loads(receipt_path.read_text(encoding="utf-8"))
    stored["verdict"] = "PASS"
    stored["specs"][0]["elapsed_ms"] = 0
    receipt_path.write_text(json.dumps(stored), encoding="utf-8")

    report = ksp.check_receipt(receipt_path)
    assert report["verdict"] == "FAIL"
    assert any("payload_sha256 mismatch" in finding for finding in report["findings"])


def test_checker_recomputes_evidence_even_if_digest_is_repaired(tmp_path):
    receipt = ksp.verify_manifest(ksp.DEFAULT_MANIFEST)
    receipt["specs"][0]["status"] = "sat"
    receipt["payload_sha256"] = ksp.payload_digest(receipt)
    receipt_path = tmp_path / "receipt.json"
    ksp.write_json(receipt_path, receipt)

    report = ksp.check_receipt(receipt_path)

    assert report["verdict"] == "FAIL"
    assert not any("payload_sha256 mismatch" in finding for finding in report["findings"])
    assert any("status:" in finding for finding in report["findings"])


def test_checker_rejects_tampered_solver_verifier_and_split_provenance(tmp_path):
    receipt = ksp.verify_manifest(ksp.DEFAULT_MANIFEST)
    receipt["solver"]["version"] = "0.0.0"
    receipt["verifier"]["sha256"] = "0" * 64
    receipt["splits"]["verification"]["passed"] = 0
    receipt["payload_sha256"] = ksp.payload_digest(receipt)
    receipt_path = tmp_path / "receipt.json"
    ksp.write_json(receipt_path, receipt)

    report = ksp.check_receipt(receipt_path)

    assert report["verdict"] == "FAIL"
    assert any(finding.startswith("solver:") for finding in report["findings"])
    assert any(finding.startswith("verifier:") for finding in report["findings"])
    assert any(finding.startswith("splits:") for finding in report["findings"])


def test_interactive_solver_script_is_rejected_as_a_spec_error(tmp_path):
    (tmp_path / "interactive.smt2").write_text(
        "(set-logic QF_BV)\n(assert true)\n(check-sat)\n", encoding="utf-8"
    )
    manifest = {
        "schema": ksp.MANIFEST_SCHEMA,
        "track": "test-track",
        "proofs": [{
            "id": "interactive",
            "path": "interactive.smt2",
            "expected": "unsat",
        }],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    receipt = ksp.verify_manifest(manifest_path)

    assert receipt["verdict"] == "FAIL"
    row = receipt["specs"][0]
    assert row["status"] == "error"
    assert "disallowed top-level" in row["detail"]


def test_cli_verify_and_check_with_an_explicit_manifest(tmp_path):
    receipt_path = tmp_path / "kernel-receipt.json"

    assert ksp.main(["verify", "--split", "verification", "--out", str(receipt_path)]) == 0
    assert receipt_path.exists()
    assert ksp.main([
        "check",
        "--receipt", str(receipt_path),
        "--manifest", "specs/kernel/manifest.json",
    ]) == 0
