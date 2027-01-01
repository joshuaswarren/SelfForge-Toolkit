import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import lean_kernel_proof_gate as gate  # noqa: E402


def passing_evidence():
    return {
        "ok": True,
        "suite": {"sha256": "1" * 64},
        "lean": {"version": "Lean (version 4.5.0, pinned)"},
        "cases": [
            {
                "file": spec,
                "ok": True,
                "failures": [],
                "axiom_report": [f"'{name}' does not depend on any axioms" for name in theorems],
            }
            for spec, theorems in gate.REQUIRED.items()
        ],
    }


def run(tmp_path, evidence):
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps(evidence), encoding="utf-8")
    return gate.main([str(path)])


def test_every_spec_is_reported_when_all_proofs_pass(tmp_path, capsys):
    assert run(tmp_path, passing_evidence()) == 0
    out = capsys.readouterr().out
    for spec in gate.REQUIRED:
        assert f"| {spec} | PASS |" in out


def test_failing_proof_fails_the_gate_and_only_that_spec(tmp_path, capsys):
    evidence = passing_evidence()
    evidence["ok"] = False
    evidence["cases"][1].update(ok=False, failures=["lean exited 1"])
    assert run(tmp_path, evidence) == 1
    out = capsys.readouterr().out
    assert "| 02_bit_lanes.lean | FAIL | lean exited 1 |" in out
    assert out.count("PASS") == len(gate.REQUIRED) - 1


def test_missing_proof_file_fails_the_gate(tmp_path, capsys):
    evidence = passing_evidence()
    del evidence["cases"][2]
    assert run(tmp_path, evidence) == 1
    assert "| 03_memory_bounds.lean | FAIL | missing: no benchmark result |" in capsys.readouterr().out


def test_missing_theorem_fails_even_when_the_file_passes(tmp_path, capsys):
    evidence = passing_evidence()
    evidence["cases"][0]["axiom_report"].pop()
    assert run(tmp_path, evidence) == 1
    assert "missing proof: kernel_add_assoc" in capsys.readouterr().out


def test_unlisted_spec_fails_so_the_required_list_stays_complete(tmp_path, capsys):
    evidence = passing_evidence()
    evidence["cases"].append({"file": "04_new.lean", "ok": True, "failures": [], "axiom_report": []})
    assert run(tmp_path, evidence) == 1
    assert "| 04_new.lean | FAIL | not listed in REQUIRED |" in capsys.readouterr().out


def test_no_evidence_file_fails_every_spec(tmp_path, capsys):
    assert gate.main([str(tmp_path / "absent.json")]) == 1
    assert capsys.readouterr().out.count("FAIL") == len(gate.REQUIRED)

# --write / --check: the committed receipt gate (missing / stale / regression).

def write_receipt(tmp_path, evidence, name="receipt.json"):
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps(evidence), encoding="utf-8")
    out = tmp_path / name
    assert gate.main(["--write", str(path), "--out", str(out)]) == 0
    return out


def test_write_then_check_roundtrip_passes(tmp_path, capsys):
    receipt = write_receipt(tmp_path, passing_evidence())
    stored = json.loads(receipt.read_text(encoding="utf-8"))
    assert stored["schema"] == gate.RECEIPT_SCHEMA
    assert stored["coreglass_ref"] == gate.COREGLASS_REF
    assert stored["suite_sha256"] == "1" * 64
    assert stored["ok"] is True
    assert set(stored["theorems"][next(iter(gate.REQUIRED))].values()) == {"proved"}
    assert gate.main(["--check", str(receipt)]) == 0
    assert "PASS" in capsys.readouterr().out


def test_write_is_deterministic(tmp_path):
    one = write_receipt(tmp_path, passing_evidence(), name="one.json")
    two = write_receipt(tmp_path, passing_evidence(), name="two.json")
    assert one.read_bytes() == two.read_bytes()


def test_missing_receipt_fails_check(tmp_path, capsys):
    assert gate.main(["--check", str(tmp_path / "absent.json")]) == 1
    assert "missing receipt" in capsys.readouterr().err


def test_edited_receipt_fails_check(tmp_path, capsys):
    receipt = write_receipt(tmp_path, passing_evidence())
    stored = json.loads(receipt.read_text(encoding="utf-8"))
    stored["ok"] = False
    receipt.write_text(json.dumps(stored), encoding="utf-8")
    assert gate.main(["--check", str(receipt)]) == 1
    assert "edited after the fact" in capsys.readouterr().err


def test_receipt_for_a_failing_proof_is_a_regression(tmp_path, capsys):
    evidence = passing_evidence()
    evidence["cases"][1]["axiom_report"].pop()
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps(evidence), encoding="utf-8")
    assert gate.main(["--write", str(path), "--out", str(tmp_path / "r.json")]) == 1
    assert gate.main(["--check", str(tmp_path / "r.json")]) == 1
    assert "bitxor_assoc missing" in capsys.readouterr().err


def test_stale_suite_bytes_fail_check(tmp_path, capsys):
    receipt = write_receipt(tmp_path, passing_evidence())
    suite = tmp_path / "suite"
    suite.mkdir()
    for spec in gate.REQUIRED:
        (suite / spec).write_text("theorem changed : True := True.intro\n", encoding="utf-8")
    assert gate.main(["--check", str(receipt), "--suite", str(suite)]) == 1
    assert "stale" in capsys.readouterr().err


def test_matching_suite_bytes_pass_check(tmp_path):
    suite = tmp_path / "suite"
    suite.mkdir()
    for spec in gate.REQUIRED:
        (suite / spec).write_text("theorem unchanged : True := True.intro\n", encoding="utf-8")
    evidence = passing_evidence()
    evidence["suite"]["sha256"] = gate.suite_digest(suite)
    receipt = write_receipt(tmp_path, evidence)
    assert gate.main(["--check", str(receipt), "--suite", str(suite)]) == 0


def test_receipt_from_another_coreglass_ref_is_stale(tmp_path, capsys):
    receipt = write_receipt(tmp_path, passing_evidence())
    stored = json.loads(receipt.read_text(encoding="utf-8"))
    stored["coreglass_ref"] = "0" * 40
    receipt.write_text(json.dumps(gate.with_payload_digest(stored)), encoding="utf-8")
    assert gate.main(["--check", str(receipt)]) == 1
    assert "stale" in capsys.readouterr().err


def test_ci_checkout_ref_matches_the_gate_pin():
    ci = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert f"ref: {gate.COREGLASS_REF}" in ci


def test_ci_uploads_benchmark_output_and_receipt_as_an_artifact():
    ci = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    job = ci.split("  lean4-kernel-proofs:\n", 1)[1].split("\n  python:\n", 1)[0]
    assert "uses: actions/upload-artifact@v4" in job
    assert "name: lean4-kernel-proof-benchmark" in job
    assert "coreglass/out/lean-proof-evidence.json" in job
    assert "coreglass/out/lean-kernel-proofs-receipt.json" in job
    assert "if-no-files-found: error" in job
