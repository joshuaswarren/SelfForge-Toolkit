"""Tests for the offline Lean 4 kernel-spec SFT exporter.

These tests run the real pinned Lean 4.5.0 kernel. They fail instead of
skipping when ``LEAN_KERNEL_SPEC_REQUIRE_LEAN=1``, which is how CI proves the
kernel-backed acceptance and rejection paths are live.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import export_lean_spec_sft as exporter  # noqa: E402

LEAN = os.environ.get("LEAN_KERNEL_SPEC_LEAN") or shutil.which("lean")
REQUIRE = os.environ.get("LEAN_KERNEL_SPEC_REQUIRE_LEAN") == "1"
if LEAN is None and REQUIRE:
    pytest.fail("LEAN_KERNEL_SPEC_REQUIRE_LEAN=1 but no Lean toolchain is on PATH")
pytestmark = pytest.mark.skipif(LEAN is None, reason="no Lean toolchain on PATH")
FIXTURE = REPO / "tests/fixtures/lean_sft_export/accepted"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_export(manifest: Path, out: Path) -> dict:
    result = exporter.export(manifest, out, LEAN)
    assert out.is_file()
    return result


@pytest.fixture
def fixture_suite(tmp_path: Path) -> Path:
    suite = tmp_path / "suite"
    shutil.copytree(FIXTURE, suite)
    return suite


def rows(out: Path) -> list[dict]:
    return [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]


def test_export_accepts_kernel_checked_proof_and_records_provenance(fixture_suite, tmp_path):
    out = tmp_path / "rows.jsonl"
    result = run_export(fixture_suite / "manifest.json", out)

    assert result["rows"] == 1
    assert result["sha256"] == sha256(out)
    row = rows(out)[0]
    assert row["schema"] == "lean-spec-sft/1"
    assert row["split"] == "training"
    assert row["source_sha256"] == sha256(fixture_suite / "add_zero.lean")
    assert row["lean_version"] == exporter.LEAN_BUILD
    assert row["proof_receipt"]["source_sha256"] == row["source_sha256"]
    assert row["proof_receipt"]["toolchain"]["version"] == row["lean_version"]
    assert row["proof_receipt"]["status"] == "proved"
    canonical = json.dumps(row["proof_receipt"], ensure_ascii=False, sort_keys=True,
                           separators=(",", ":")).encode()
    assert hashlib.sha256(canonical).hexdigest() == row["proof_receipt_sha256"]
    answer = row["messages"][-1]
    assert answer["role"] == "assistant"
    assert answer["content"] == (fixture_suite / "add_zero.lean").read_text(encoding="utf-8")


def test_two_exports_produce_the_same_checksum(fixture_suite, tmp_path):
    first, second = tmp_path / "first.jsonl", tmp_path / "second.jsonl"
    one = run_export(fixture_suite / "manifest.json", first)
    two = run_export(fixture_suite / "manifest.json", second)
    assert one["sha256"] == two["sha256"]
    assert first.read_bytes() == second.read_bytes()


def test_failing_proof_is_rejected(fixture_suite, tmp_path):
    source = fixture_suite / "add_zero.lean"
    broken = source.read_text(encoding="utf-8").replace("exact congrArg Nat.succ ih", "rfl")
    source.write_text(broken, encoding="utf-8")
    out = tmp_path / "rows.jsonl"
    result = run_export(fixture_suite / "manifest.json", out)
    assert result["rows"] == 0
    assert result["rejected"] and result["rejected"][0]["reason"] == "failed"


def test_sorry_proof_is_rejected_before_kernel(fixture_suite, tmp_path):
    source = fixture_suite / "add_zero.lean"
    source.write_text(source.read_text(encoding="utf-8").replace(
        "induction n with\n  | zero => rfl\n  | succ n ih => exact congrArg Nat.succ ih", "sorry"),
        encoding="utf-8")
    out = tmp_path / "rows.jsonl"
    result = run_export(fixture_suite / "manifest.json", out)
    assert result["rows"] == 0
    assert result["rejected"][0]["reason"] == "refused"
    assert "sorry" in result["rejected"][0]["detail"]


def test_unapproved_axiom_is_rejected_by_kernel_audit(fixture_suite, tmp_path):
    # Lean 4.5.0 accepts this term, but its transitive axiom report is unapproved.
    source = fixture_suite / "add_zero.lean"
    source.write_text(
        "theorem trust_compiler_fixture : True := Lean.trustCompiler\n"
        "#print axioms trust_compiler_fixture\n"
        "#check @trust_compiler_fixture\n",
        encoding="utf-8",
    )
    manifest_path = fixture_suite / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["proofs"][0]["theorems"] = [{"name": "trust_compiler_fixture", "statement": "True"}]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    out = tmp_path / "rows.jsonl"
    result = run_export(manifest_path, out)
    assert result["rows"] == 0
    rejection = result["rejected"][0]
    assert rejection["reason"] == "failed"
    assert "depends on disallowed axiom(s): Lean.trustCompiler" in rejection["detail"]


def test_unlisted_private_theorem_is_refused(fixture_suite, tmp_path):
    source = fixture_suite / "add_zero.lean"
    source.write_text(
        source.read_text(encoding="utf-8") + "\nprivate theorem unlisted : True := trivial\n",
        encoding="utf-8",
    )
    result = run_export(fixture_suite / "manifest.json", tmp_path / "rows.jsonl")
    assert result["rows"] == 0
    assert result["rejected"][0]["reason"] == "refused"


def test_duplicate_is_rejected(fixture_suite, tmp_path):
    manifest_path = fixture_suite / "manifest.json"
    shutil.copyfile(fixture_suite / "add_zero.lean", fixture_suite / "copy.lean")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    copy = manifest["proofs"][0].copy()
    copy["id"] = "a-copy"
    copy["path"] = "copy.lean"
    manifest["proofs"].append(copy)
    manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    out = tmp_path / "rows.jsonl"
    result = run_export(manifest_path, out)
    assert result["rows"] == 1
    assert any(rejection["reason"] == "duplicate" for rejection in result["rejected"])


def test_verification_split_is_rejected(fixture_suite, tmp_path):
    manifest_path = fixture_suite / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["proofs"][0]["split"] = "verification"
    manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    out = tmp_path / "rows.jsonl"
    result = run_export(manifest_path, out)
    assert result["rows"] == 0
    assert result["rejected"][0]["reason"] == "held_out"


@pytest.mark.parametrize(
    ("proof_id", "theorem", "statement"),
    [
        ("kernel-zero-add", "kernel_zero_add", "∀ (n : Nat), 0 + n = n"),
        ("bitxor-comm", "bitxor_comm", "∀ (a b : Bit), bitXor a b = bitXor b a"),
        ("clamp-index", "clamp_index_zero_when_empty", "∀ (i : Nat), clampIndex i 0 = 0"),
        # Statement-only collision: a renamed theorem over a benchmark statement
        # is still the held-out problem.
        ("renamed-novel", "my_zero_add", "∀ (n : Nat), 0 + n = n"),
        # Name-only collision: the benchmark theorem name is reserved outright.
        ("named-novel", "kernel_zero_add", "∀ (n : Nat), n + 0 = n"),
    ],
)
def test_coreglass_benchmark_problems_are_rejected(fixture_suite, tmp_path,
                                                   proof_id, theorem, statement):
    # The exporter must reject a candidate that names or states a pinned
    # Coreglass benchmark problem, even when the proof bytes are novel. The
    # held-out check runs before the kernel, so any well-formed file works as
    # the candidate's source.
    manifest_path = fixture_suite / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    proof = manifest["proofs"][0]
    proof["id"] = proof_id
    proof["theorems"] = [{"name": theorem, "statement": statement}]
    manifest["proofs"] = [proof]
    manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    out = tmp_path / "rows.jsonl"
    result = run_export(manifest_path, out)
    assert result["rows"] == 0
    assert result["rejected"][0]["reason"] == "held_out"


def test_missing_installation_fails_closed(fixture_suite, tmp_path):
    with pytest.raises(exporter.verifier.LeanUnavailable):
        exporter.export(fixture_suite / "manifest.json", tmp_path / "rows.jsonl",
                        str(REPO / "bin/nonexistent"))
    assert not (tmp_path / "rows.jsonl").exists()


def test_elan_shim_is_refused(fixture_suite, tmp_path, monkeypatch):
    elan = shutil.which("elan")
    if elan is None:
        pytest.skip("elan is not installed on this host")
    monkeypatch.setenv("PATH", str(Path(elan).parent))
    with pytest.raises(exporter.verifier.LeanUnavailable):
        exporter.export(fixture_suite / "manifest.json", tmp_path / "rows.jsonl")
    assert not (tmp_path / "rows.jsonl").exists()


def test_row_receipt_seals_exporter_and_holdout_provenance(fixture_suite, tmp_path):
    out = tmp_path / "rows.jsonl"
    run_export(fixture_suite / "manifest.json", out)

    receipt = rows(out)[0]["proof_receipt"]
    assert receipt["exporter_sha256"] == sha256(REPO / "scripts/export_lean_spec_sft.py")
    assert receipt["holdout_index_sha256"] == sha256(
        REPO / "specs/kernel/lean/benchmark_holdout.json"
    )
    assert receipt["manifest_sha256"] == sha256(fixture_suite / "manifest.json")


def test_alpha_renamed_holdout_statement_is_rejected_by_kernel_probe(fixture_suite, tmp_path):
    # Renaming the bound variables defeats the whitespace-only text check, so
    # this must be caught by the kernel-level restatement probe instead.
    manifest_path = fixture_suite / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    proof = manifest["proofs"][0]
    proof["id"] = "renamed-alpha"
    proof["theorems"] = [{"name": "my_zero_add", "statement": "∀ (m : Nat), 0 + m = m"}]
    manifest["proofs"] = [proof]
    manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (fixture_suite / "add_zero.lean").write_text(
        "theorem my_zero_add : ∀ (m : Nat), 0 + m = m := fun m => Nat.zero_add m\n"
        "#print axioms my_zero_add\n"
        "#check @my_zero_add\n",
        encoding="utf-8",
    )

    out = tmp_path / "rows.jsonl"
    result = run_export(manifest_path, out)
    assert result["rows"] == 0
    rejection = result["rejected"][0]
    assert rejection["reason"] == "held_out"
    assert "restatement" in rejection["detail"]


def test_identity_collision_is_a_duplicate(fixture_suite, tmp_path):
    # A different id, path, bytes and statement but the same theorem name as an
    # accepted row is still one training problem, not a second one.
    manifest_path = fixture_suite / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mul = json.loads(json.dumps(manifest["proofs"][0]))
    mul.update({
        "id": "mul-one",
        "path": "mul_one.lean",
        "property": "Multiplying by one is the identity.",
        "theorems": [{"name": "add_zero_right", "statement": "∀ (n : Nat), n * 1 = n"}],
    })
    manifest["proofs"].append(mul)
    manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (fixture_suite / "mul_one.lean").write_text(
        "theorem add_zero_right (n : Nat) : n * 1 = n := Nat.mul_one n\n"
        "#print axioms add_zero_right\n"
        "#check @add_zero_right\n",
        encoding="utf-8",
    )

    out = tmp_path / "rows.jsonl"
    result = run_export(manifest_path, out)
    assert result["rows"] == 1
    assert any(rejection["reason"] == "duplicate" for rejection in result["rejected"])


def test_instance_declaration_is_refused(fixture_suite, tmp_path):
    # An instance silently reinterprets the identifiers a pinned statement
    # uses, so it is refused before the kernel ever runs.
    source = fixture_suite / "add_zero.lean"
    source.write_text(
        source.read_text(encoding="utf-8") + "\ninstance : Inhabited Nat := ⟨0⟩\n",
        encoding="utf-8",
    )
    out = tmp_path / "rows.jsonl"
    result = run_export(fixture_suite / "manifest.json", out)
    assert result["rows"] == 0
    rejection = result["rejected"][0]
    assert rejection["reason"] == "refused"
    assert "instance" in rejection["detail"]


def test_probe_parser_maps_diagnostics_to_example_lines():
    output = (
        "info: probe.lean:14:37: alternative 'zero' has not been declared\n"
        "probe.lean:16:3: error: unknown identifier 'Bit'\n"
    )
    assert exporter._probe_error_lines(output) == {14, 16}
