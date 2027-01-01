"""Tests for the Lean 4 kernel-spec proof track.

The hermetic tests drive the runner against a fake ``lean`` binary so the gate
logic (refusals, axiom audit, statement pin, receipt seal) is exercised without
a toolchain. The tests that need the real pinned Lean skip unless one is on
PATH, and fail instead of skipping when ``LEAN_KERNEL_SPEC_REQUIRE_LEAN=1`` —
which is how the CI job proves the gate is actually running the kernel.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import lean_kernel_spec_prover as lksp  # noqa: E402

REQUIRE_LEAN = os.environ.get("LEAN_KERNEL_SPEC_REQUIRE_LEAN") == "1"
REAL_LEAN = os.environ.get("LEAN_KERNEL_SPEC_LEAN") or shutil.which("lean")

PINNED_VERSION = "Lean (version 4.5.0, commit fake, Release)"

FAKE_LEAN = '''#!/usr/bin/env python3
"""Stand-in for the Lean CLI: replays a canned kernel verdict."""
import os
import re
import sys
import time

mode = os.environ.get("FAKE_LEAN_MODE", "pass")
if sys.argv[1] == "--version":
    print(os.environ.get("FAKE_LEAN_VERSION", "Lean (version 4.5.0, commit fake, Release)"))
    sys.exit(0)

path = sys.argv[1]
source = open(path, encoding="utf-8").read()
names = re.findall(r"^#print axioms (\\S+)", source, re.M)
statement = os.environ.get("FAKE_LEAN_STATEMENT", "relu 0 = 0")

if mode == "hang":
    time.sleep(30)
if mode == "fail":
    print(f"{path}:1:0: error: type mismatch")
    sys.exit(1)
if mode == "silent":
    sys.exit(0)
repeats = 2 if mode == "duplicate" else 1
for _ in range(repeats):
    for name in names:
        if mode == "sorry":
            print(f"'{name}' depends on axioms: [sorryAx]")
        elif mode == "extra-axiom":
            print(f"'{name}' depends on axioms: [propext, Lean.ofReduceBool]")
        else:
            print(f"'{name}' does not depend on any axioms")
        print(f"{name} : {statement}")
sys.exit(0)
'''

GOOD_SOURCE = """def relu (x : Nat) : Nat := if x = 0 then 0 else x

theorem {name} : relu 0 = 0 := by decide

#print axioms {name}
#check @{name}
"""


def require_real_lean() -> str:
    if REAL_LEAN is None:
        if REQUIRE_LEAN:
            pytest.fail("LEAN_KERNEL_SPEC_REQUIRE_LEAN=1 but no Lean toolchain is on PATH")
        pytest.skip("no Lean toolchain on PATH")
    return REAL_LEAN


def fake_lean(tmp_path: Path) -> str:
    path = tmp_path / "fake-lean"
    path.write_text(FAKE_LEAN, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def write_suite(
    tmp_path: Path,
    *,
    source: str | None = None,
    name: str = "relu_zero_preserving",
    statement: str = "relu 0 = 0",
    split: str = "training",
    lean_version: str = "4.5.0",
    smt_spec: str | None = None,
) -> Path:
    (tmp_path / f"{name}.lean").write_text(
        source if source is not None else GOOD_SOURCE.format(name=name), encoding="utf-8"
    )
    proof = {
        "id": "relu-zero-preserving",
        "path": f"{name}.lean",
        "split": split,
        "theorems": [{"name": name, "statement": statement}],
        "timeout_ms": 60000,
        "property": "The signed 32-bit ReLU kernel maps zero to zero.",
    }
    if smt_spec is not None:
        proof["smt_spec"] = smt_spec
    manifest = {
        "schema": lksp.MANIFEST_SCHEMA,
        "track": "test-track",
        "lean": {"version": lean_version, "archive_sha256": "0" * 64},
        "proofs": [proof],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest_path


def entry_for(manifest_path: Path) -> dict:
    _, entries = lksp.load_manifest(manifest_path)
    return entries[0]


# --- static refusals: nothing reaches the kernel ------------------------------


def banned_source(kind: str) -> str:
    source = GOOD_SOURCE.format(name="relu_zero_preserving")
    if kind in {"sorry", "admit", "native_decide"}:
        return source.replace(":= by decide", f":= by {kind}")
    if kind in {"axiom", "opaque"}:
        return source.replace("theorem relu_zero_preserving", f"{kind} relu_zero_preserving")
    return f"{kind} def helper : Nat := 0\n" + source


@pytest.mark.parametrize(
    "kind",
    ["sorry", "admit", "native_decide", "axiom", "opaque", "unsafe", "partial", "import",
     "implemented_by", "extern"],
)
def test_banned_constructs_are_refused_without_running_the_kernel(tmp_path, kind):
    manifest = write_suite(tmp_path, source=banned_source(kind))
    row = lksp.verify_spec(entry_for(manifest), manifest.parent, "/bin/false")

    assert row["status"] == "refused"
    assert row["pass"] is False
    assert "banned construct" in row["detail"]
    assert kind in row["detail"]


def test_a_proof_without_an_axiom_audit_is_refused(tmp_path):
    source = GOOD_SOURCE.format(name="relu_zero_preserving").replace(
        "#print axioms relu_zero_preserving\n", ""
    )
    manifest = write_suite(tmp_path, source=source)
    row = lksp.verify_spec(entry_for(manifest), manifest.parent, "/bin/false")

    assert row["status"] == "refused"
    assert "no '#print axioms' audit" in row["detail"]


def test_a_proof_without_a_statement_print_is_refused(tmp_path):
    source = GOOD_SOURCE.format(name="relu_zero_preserving").replace(
        "#check @relu_zero_preserving\n", ""
    )
    manifest = write_suite(tmp_path, source=source)
    row = lksp.verify_spec(entry_for(manifest), manifest.parent, "/bin/false")

    assert row["status"] == "refused"
    assert "no '#check @relu_zero_preserving' statement print" in row["detail"]


def test_a_theorem_that_is_not_declared_is_refused(tmp_path):
    source = GOOD_SOURCE.format(name="relu_zero_preserving").replace(
        "theorem relu_zero_preserving", "def relu_zero_preserving"
    )
    manifest = write_suite(tmp_path, source=source)
    row = lksp.verify_spec(entry_for(manifest), manifest.parent, "/bin/false")

    assert row["status"] == "refused"
    assert "is not declared as a theorem or lemma" in row["detail"]


def test_prose_may_mention_a_banned_construct(tmp_path):
    source = "-- this file never uses sorry or an axiom\n" + GOOD_SOURCE.format(
        name="relu_zero_preserving"
    )
    manifest = write_suite(tmp_path, source=source)
    row = lksp.verify_spec(entry_for(manifest), manifest.parent, fake_lean(tmp_path))

    assert row["status"] == "proved"
    assert row["pass"] is True


def test_unterminated_block_comment_is_refused(tmp_path):
    source = "/- oops\n" + GOOD_SOURCE.format(name="relu_zero_preserving")
    manifest = write_suite(tmp_path, source=source)
    row = lksp.verify_spec(entry_for(manifest), manifest.parent, "/bin/false")

    assert row["status"] == "refused"
    assert "unterminated block comment" in row["detail"]


def test_unterminated_string_is_refused(tmp_path):
    source = 'def label : String := "oops\n' + GOOD_SOURCE.format(name="relu_zero_preserving")
    manifest = write_suite(tmp_path, source=source)
    row = lksp.verify_spec(entry_for(manifest), manifest.parent, "/bin/false")

    assert row["status"] == "refused"
    assert "unterminated string literal" in row["detail"]


FORGED_SOURCE = """def relu (x : Nat) : Nat := if x = 0 then 0 else x

#eval IO.println "'relu_zero_preserving' does not depend on any axioms"
#eval IO.println "relu_zero_preserving : relu 0 = 0"

theorem relu_zero_preserving : True := trivial

#print axioms relu_zero_preserving
#check @relu_zero_preserving
"""


def test_forged_kernel_output_is_refused(tmp_path):
    """`#eval` can print lines the parsers would otherwise trust."""
    manifest = write_suite(tmp_path, source=FORGED_SOURCE)
    row = lksp.verify_spec(entry_for(manifest), manifest.parent, fake_lean(tmp_path))

    assert row["status"] == "refused"
    assert row["pass"] is False
    assert "banned" in row["detail"]


def test_a_character_literal_cannot_hide_a_banned_construct(tmp_path):
    source = (
        "def quote : Char := '\"'\n"
        + GOOD_SOURCE.format(name="relu_zero_preserving").replace(":= by decide", ":= by sorry")
    )
    manifest = write_suite(tmp_path, source=source)
    row = lksp.verify_spec(entry_for(manifest), manifest.parent, "/bin/false")

    assert row["status"] == "refused"
    assert "sorry" in row["detail"]


def test_a_character_literal_alone_is_harmless(tmp_path):
    source = "def quote : Char := '\"'\n" + GOOD_SOURCE.format(name="relu_zero_preserving")
    manifest = write_suite(tmp_path, source=source)
    row = lksp.verify_spec(entry_for(manifest), manifest.parent, fake_lean(tmp_path))

    assert row["status"] == "proved"


def test_duplicate_audit_directives_are_refused(tmp_path):
    source = GOOD_SOURCE.format(name="relu_zero_preserving") + "#print axioms relu_zero_preserving\n"
    manifest = write_suite(tmp_path, source=source)
    row = lksp.verify_spec(entry_for(manifest), manifest.parent, "/bin/false")

    assert row["status"] == "refused"
    assert "exactly one is required" in row["detail"]


def test_auditing_a_theorem_the_manifest_does_not_name_is_refused(tmp_path):
    source = GOOD_SOURCE.format(name="relu_zero_preserving") + "#check @relu\n"
    manifest = write_suite(tmp_path, source=source)
    row = lksp.verify_spec(entry_for(manifest), manifest.parent, "/bin/false")

    assert row["status"] == "refused"
    assert "unexpected directive" in row["detail"]


# --- report parsing ----------------------------------------------------------


def test_parse_axiom_report_reads_both_shapes_and_keeps_duplicates():
    output = (
        "'a' does not depend on any axioms\n"
        "'b' depends on axioms: [propext, Quot.sound]\n"
        "file.lean:3:0: information: 'c' depends on axioms: [sorryAx]\n"
        "'a' depends on axioms: [sorryAx]\n"
    )
    assert lksp.parse_axiom_report(output) == {
        "a": [[], ["sorryAx"]],
        "b": [["propext", "Quot.sound"]],
        "c": [["sorryAx"]],
    }


def test_parse_check_report_joins_wrapped_types_and_keeps_duplicates():
    output = (
        "foo : ∀ (a b : Nat),\n"
        "  a < b →\n"
        "    a + 1 ≤ b\n"
        "bar : True\n"
        "foo : True\n"
    )
    assert lksp.parse_check_report(output) == {
        "foo": ["∀ (a b : Nat), a < b → a + 1 ≤ b", "True"],
        "bar": ["True"],
    }


def test_normalize_statement_ignores_whitespace_only():
    assert lksp.normalize_statement("∀ (x : Nat),\n  x = x") == lksp.normalize_statement(
        "∀ (x : Nat), x = x"
    )


# --- kernel verdicts ---------------------------------------------------------


def test_a_clean_proof_is_recorded_as_proved(tmp_path):
    manifest = write_suite(tmp_path)
    row = lksp.verify_spec(entry_for(manifest), manifest.parent, fake_lean(tmp_path))

    assert row["status"] == "proved"
    assert row["pass"] is True
    assert row["theorems"]["relu_zero_preserving"] == {
        "statement": "relu 0 = 0",
        "kernel_statement": "relu 0 = 0",
        "status": "proved",
        "axioms": [],
    }
    assert len(row["sha256"]) == 64
    assert row["bytes"] == len((tmp_path / "relu_zero_preserving.lean").read_bytes())


def test_sorry_ax_fails_the_row(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_LEAN_MODE", "sorry")
    manifest = write_suite(tmp_path)
    row = lksp.verify_spec(entry_for(manifest), manifest.parent, fake_lean(tmp_path))

    assert row["status"] == "failed"
    assert row["pass"] is False
    assert row["theorems"]["relu_zero_preserving"]["status"] == "failed"
    assert "sorryAx" in row["detail"]


def test_an_unexpected_axiom_fails_the_row(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_LEAN_MODE", "extra-axiom")
    manifest = write_suite(tmp_path)
    row = lksp.verify_spec(entry_for(manifest), manifest.parent, fake_lean(tmp_path))

    assert row["status"] == "failed"
    assert "Lean.ofReduceBool" in row["detail"]


def test_a_kernel_error_fails_the_row(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_LEAN_MODE", "fail")
    manifest = write_suite(tmp_path)
    row = lksp.verify_spec(entry_for(manifest), manifest.parent, fake_lean(tmp_path))

    assert row["status"] == "failed"
    assert row["pass"] is False
    assert "lean exited 1" in row["detail"]


def test_a_silent_kernel_leaves_the_theorem_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_LEAN_MODE", "silent")
    manifest = write_suite(tmp_path)
    row = lksp.verify_spec(entry_for(manifest), manifest.parent, fake_lean(tmp_path))

    assert row["status"] == "failed"
    assert row["theorems"]["relu_zero_preserving"]["status"] == "missing"


def test_duplicate_kernel_reports_fail_the_row(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_LEAN_MODE", "duplicate")
    manifest = write_suite(tmp_path)
    row = lksp.verify_spec(entry_for(manifest), manifest.parent, fake_lean(tmp_path))

    assert row["status"] == "failed"
    assert row["pass"] is False
    assert "exactly one of each is required" in row["detail"]


def test_a_proof_of_a_weaker_statement_fails_the_row(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_LEAN_STATEMENT", "True")
    manifest = write_suite(tmp_path)
    row = lksp.verify_spec(entry_for(manifest), manifest.parent, fake_lean(tmp_path))

    assert row["status"] == "failed"
    assert row["theorems"]["relu_zero_preserving"]["status"] == "failed"
    assert "proves a different statement" in row["detail"]


def test_a_hanging_kernel_is_recorded_as_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_LEAN_MODE", "hang")
    manifest = write_suite(tmp_path)
    _, entries = lksp.load_manifest(manifest)
    entries[0]["timeout_ms"] = 300
    row = lksp.verify_spec(entries[0], manifest.parent, fake_lean(tmp_path))

    assert row["status"] == "error"
    assert row["pass"] is False
    assert "TimeoutExpired" in row["detail"]


# --- manifest and toolchain --------------------------------------------------


def test_unknown_manifest_fields_are_rejected(tmp_path):
    manifest = write_suite(tmp_path)
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["proofs"][0]["surprise"] = 1
    manifest.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(lksp.ManifestError, match="unknown field"):
        lksp.load_manifest(manifest)


def test_a_theorem_without_a_pinned_statement_is_rejected(tmp_path):
    manifest = write_suite(tmp_path)
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["proofs"][0]["theorems"] = [{"name": "relu_zero_preserving"}]
    manifest.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(lksp.ManifestError, match="must pin the theorem's type"):
        lksp.load_manifest(manifest)


def test_a_missing_smt_reference_is_rejected(tmp_path):
    manifest = write_suite(tmp_path, smt_spec="../nope.smt2")

    with pytest.raises(lksp.ManifestError, match="missing smt_spec"):
        lksp.verify_manifest(manifest, root=tmp_path, lean="/bin/false")


def test_a_drifted_toolchain_is_not_silently_accepted(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_LEAN_VERSION", "Lean (version 4.6.0, commit fake, Release)")
    manifest = write_suite(tmp_path)

    with pytest.raises(lksp.ToolchainMismatch):
        lksp.verify_manifest(manifest, root=tmp_path, lean=fake_lean(tmp_path))


def test_a_missing_toolchain_is_inconclusive_not_a_pass(tmp_path):
    manifest = write_suite(tmp_path)

    with pytest.raises(lksp.LeanUnavailable):
        lksp.verify_manifest(manifest, root=tmp_path, lean=str(tmp_path / "no-such-lean"))


def test_the_split_filter_selects_only_that_split(tmp_path):
    manifest = write_suite(tmp_path, split="training")

    with pytest.raises(lksp.ManifestError, match="no proofs for split"):
        lksp.verify_manifest(manifest, root=tmp_path, split="verification", lean=fake_lean(tmp_path))


# --- receipt and machine check ----------------------------------------------


def test_a_fresh_receipt_machine_checks(tmp_path):
    lean = fake_lean(tmp_path)
    manifest = write_suite(tmp_path)
    receipt = lksp.verify_manifest(manifest, root=tmp_path, lean=lean)

    assert receipt["schema"] == lksp.SCHEMA
    assert receipt["verdict"] == "PASS"
    assert receipt["n_specs"] == 1
    assert receipt["n_passed"] == 1
    assert receipt["n_theorems"] == 1
    assert receipt["n_theorems_proved"] == 1
    assert receipt["splits"] == {
        "training": {"specs": 1, "passed": 1, "theorems": 1, "theorems_proved": 1}
    }
    assert len(receipt["payload_sha256"]) == 64

    receipt_path = tmp_path / "receipt.json"
    lksp.write_json(receipt_path, receipt)
    report = lksp.check_receipt(receipt_path, manifest_path=manifest, root=tmp_path, lean=lean)

    assert report["schema"] == lksp.CHECK_SCHEMA
    assert report["verdict"] == "PASS"
    assert report["findings"] == []


def test_an_edited_receipt_fails_even_with_a_repaired_seal(tmp_path):
    lean = fake_lean(tmp_path)
    manifest = write_suite(tmp_path)
    receipt = lksp.verify_manifest(manifest, root=tmp_path, lean=lean)
    receipt["specs"][0]["theorems"]["relu_zero_preserving"]["status"] = "proved"
    receipt["specs"][0]["sha256"] = "f" * 64
    receipt["n_passed"] = 1
    receipt["verdict"] = "PASS"
    receipt_path = tmp_path / "receipt.json"
    lksp.write_json(receipt_path, lksp.with_payload_digest(receipt))

    report = lksp.check_receipt(receipt_path, manifest_path=manifest, root=tmp_path, lean=lean)

    assert report["verdict"] == "FAIL"
    assert any("sha256" in finding for finding in report["findings"])


def test_a_broken_seal_fails_the_check(tmp_path):
    lean = fake_lean(tmp_path)
    manifest = write_suite(tmp_path)
    receipt = lksp.verify_manifest(manifest, root=tmp_path, lean=lean)
    receipt["verdict"] = "PASS"
    receipt["payload_sha256"] = "0" * 64
    receipt_path = tmp_path / "receipt.json"
    lksp.write_json(receipt_path, receipt)

    report = lksp.check_receipt(receipt_path, manifest_path=manifest, root=tmp_path, lean=lean)

    assert report["verdict"] == "FAIL"
    assert any("payload_sha256 mismatch" in finding for finding in report["findings"])


def test_a_proof_regression_after_the_receipt_fails_the_check(tmp_path, monkeypatch):
    lean = fake_lean(tmp_path)
    manifest = write_suite(tmp_path)
    receipt = lksp.verify_manifest(manifest, root=tmp_path, lean=lean)
    receipt_path = tmp_path / "receipt.json"
    lksp.write_json(receipt_path, receipt)

    monkeypatch.setenv("FAKE_LEAN_MODE", "sorry")
    report = lksp.check_receipt(receipt_path, manifest_path=manifest, root=tmp_path, lean=lean)

    assert report["verdict"] == "FAIL"
    assert any("theorems" in finding for finding in report["findings"])


def test_stale_suite_bytes_fail_the_check(tmp_path):
    lean = fake_lean(tmp_path)
    manifest = write_suite(tmp_path)
    receipt = lksp.verify_manifest(manifest, root=tmp_path, lean=lean)
    receipt_path = tmp_path / "receipt.json"
    lksp.write_json(receipt_path, receipt)

    proof = tmp_path / "relu_zero_preserving.lean"
    proof.write_text(proof.read_text(encoding="utf-8") + "\n-- touched\n", encoding="utf-8")
    report = lksp.check_receipt(receipt_path, manifest_path=manifest, root=tmp_path, lean=lean)

    assert report["verdict"] == "FAIL"
    assert any("sha256" in finding for finding in report["findings"])


def test_a_receipt_cannot_narrow_the_check_to_one_split(tmp_path):
    """A re-sealed receipt must not be able to point the check at a weaker slice."""
    lean = fake_lean(tmp_path)
    manifest = write_suite(tmp_path)
    receipt = lksp.verify_manifest(manifest, root=tmp_path, lean=lean)
    receipt["split_filter"] = "training"
    receipt_path = tmp_path / "receipt.json"
    lksp.write_json(receipt_path, lksp.with_payload_digest(receipt))

    report = lksp.check_receipt(receipt_path, manifest_path=manifest, root=tmp_path, lean=lean)

    assert report["verdict"] == "FAIL"
    assert any(finding.startswith("split_filter") for finding in report["findings"])


def test_a_receipt_cannot_redirect_the_check_to_another_manifest(tmp_path):
    lean = fake_lean(tmp_path)
    manifest = write_suite(tmp_path)
    receipt = lksp.verify_manifest(manifest, root=tmp_path, lean=lean)
    other = tmp_path / "elsewhere.json"
    other.write_text(manifest.read_text(encoding="utf-8"), encoding="utf-8")
    receipt["manifest_path"] = "elsewhere.json"
    receipt_path = tmp_path / "receipt.json"
    lksp.write_json(receipt_path, lksp.with_payload_digest(receipt))

    report = lksp.check_receipt(receipt_path, manifest_path=manifest, root=tmp_path, lean=lean)

    assert report["verdict"] == "FAIL"
    assert any(finding.startswith("manifest_path") for finding in report["findings"])


def test_main_reports_exit_codes(tmp_path, capsys):
    lean = fake_lean(tmp_path)
    manifest = write_suite(tmp_path)
    out = tmp_path / "receipt.json"

    assert lksp.main(["--lean", lean, "verify", "--manifest", str(manifest), "--out", str(out)]) == 0
    capsys.readouterr()
    assert lksp.main(
        ["--lean", lean, "check", "--receipt", str(out), "--manifest", str(manifest)]
    ) == 0
    capsys.readouterr()

    missing = tmp_path / "absent.json"
    assert lksp.main(
        ["--lean", lean, "check", "--receipt", str(missing), "--manifest", str(manifest)]
    ) == 2


def test_main_is_inconclusive_without_a_toolchain(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("LEAN_KERNEL_SPEC_LEAN", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    manifest = write_suite(tmp_path)

    assert lksp.main(["verify", "--manifest", str(manifest), "--out", str(tmp_path / "r.json")]) == 3
    assert "unverified, not accepted" in capsys.readouterr().err


# --- the committed suite, against the real pinned kernel --------------------


def test_committed_receipt_is_sealed_against_the_current_manifest():
    stored = json.loads((REPO / lksp.DEFAULT_RECEIPT).read_text(encoding="utf-8"))

    assert stored["schema"] == lksp.SCHEMA
    assert stored["payload_sha256"] == lksp.payload_digest(stored)
    assert stored["manifest_sha256"] == lksp._sha256_file(REPO / lksp.DEFAULT_MANIFEST)
    assert stored["verdict"] == "PASS"
    assert stored["verifier"]["sha256"] == lksp._sha256_file(REPO / "scripts/lean_kernel_spec_prover.py")


def test_committed_suite_proves_and_its_receipt_machine_checks():
    lean = require_real_lean()
    receipt = lksp.verify_manifest(lksp.DEFAULT_MANIFEST, lean=lean)

    assert receipt["verdict"] == "PASS"
    assert receipt["n_specs"] == 6
    assert receipt["n_passed"] == 6
    assert receipt["n_theorems"] == receipt["n_theorems_proved"]
    assert receipt["splits"]["training"]["specs"] == 2
    assert receipt["splits"]["verification"]["specs"] == 4
    assert {row["status"] for row in receipt["specs"]} == {"proved"}
    for row in receipt["specs"]:
        for record in row["theorems"].values():
            assert record["status"] == "proved"
            assert set(record["axioms"]) <= lksp.ALLOWED_AXIOMS
            assert lksp.normalize_statement(record["kernel_statement"]) == lksp.normalize_statement(
                record["statement"]
            )

    report = lksp.check_receipt(lksp.DEFAULT_RECEIPT, lean=lean)
    assert report["verdict"] == "PASS"
    assert report["findings"] == []


def test_the_real_kernel_rejects_a_sorry_and_a_weakened_statement(tmp_path):
    lean = require_real_lean()
    suite = REPO / "specs/kernel/lean"
    source = (suite / "relu_zero_preserving.lean").read_text(encoding="utf-8")

    manifest = write_suite(tmp_path, source=source.replace(":= by decide", ":= by sorry"))
    sorry_row = lksp.verify_spec(entry_for(manifest), manifest.parent, lean)
    assert sorry_row["status"] == "refused"

    manifest = write_suite(
        tmp_path,
        source=source.replace(
            "theorem relu_zero_preserving : relu 0 = 0 := by decide",
            "theorem relu_zero_preserving : True := trivial",
        ),
    )
    weak_row = lksp.verify_spec(entry_for(manifest), manifest.parent, lean)
    assert weak_row["status"] == "failed"
    assert "proves a different statement" in weak_row["detail"]

    manifest = write_suite(
        tmp_path,
        source=source.replace(
            "theorem relu_zero_preserving : relu 0 = 0 := by decide",
            "theorem relu_zero_preserving : relu 0 = 1 := by decide",
        ),
    )
    wrong_row = lksp.verify_spec(entry_for(manifest), manifest.parent, lean)
    assert wrong_row["status"] == "failed"
    assert wrong_row["pass"] is False

    # With a real toolchain this file compiles and prints exactly the reports a
    # clean proof would; the runner must still refuse it rather than parse them.
    forged = (
        source.replace(
            "theorem relu_zero_preserving : relu 0 = 0 := by decide",
            "theorem relu_zero_preserving : True := trivial",
        )
        + "#eval IO.println \"'relu_zero_preserving' does not depend on any axioms\"\n"
        + "#eval IO.println \"relu_zero_preserving : relu 0 = 0\"\n"
    )
    manifest = write_suite(tmp_path, source=forged)
    forged_row = lksp.verify_spec(entry_for(manifest), manifest.parent, lean)
    assert forged_row["status"] == "refused"
    assert forged_row["pass"] is False
