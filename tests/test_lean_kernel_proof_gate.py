import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import lean_kernel_proof_gate as gate  # noqa: E402


def passing_evidence():
    return {
        "ok": True,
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
