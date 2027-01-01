"""G21 CI gate tests: four-oracle distill artifact must be checksummed and source-bound."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "distill_export_sample"
WORKFLOW = ROOT / ".github" / "workflows" / "g21-distill-artifact-gate.yml"
sys.path.insert(0, str(ROOT / "scripts"))

import g21_distill_artifact_gate as gate  # noqa: E402


def _copy_sample(tmp_path: Path) -> Path:
    dest = tmp_path / "artifact"
    shutil.copytree(SAMPLE, dest)
    return dest


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _recompute_checksums(artifact_dir: Path, *, update_receipt_family: str | None = None) -> None:
    """Recompute receipt family sha256 (if requested) and SHA256SUMS so only the target defect remains."""
    if update_receipt_family is not None:
        receipt_path = artifact_dir / "receipt.json"
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        filename = gate.EXPECTED_FILES[update_receipt_family]
        receipt["families"][update_receipt_family]["sha256"] = _sha256(artifact_dir / filename)
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [
        f"{_sha256(artifact_dir / name)}  {name}\n"
        for name in sorted(gate.ARTIFACT_FILES)
    ]
    (artifact_dir / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")


def test_committed_four_oracle_sample_passes_gate():
    report = gate.check_artifact(SAMPLE)
    assert report["schema"] == gate.SCHEMA
    assert report["ok"] is True
    assert report["checksums_verified"] is True
    assert set(report["families"]) == {"SelfForge-12B", "SelfForge-35B"}
    assert report["families"]["SelfForge-12B"]["rows"] == 3
    assert report["families"]["SelfForge-35B"]["rows"] == 4
    assert report["source_bound_rows"] == {"SelfForge-12B": 3, "SelfForge-35B": 4}


def test_cli_check_and_negative_control_succeed_on_sample(capsys):
    assert gate.main(["check", "--artifact-dir", str(SAMPLE)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["checksums_verified"] is True

    assert gate.main(["negative-control", "--artifact-dir", str(SAMPLE)]) == 0
    nc = json.loads(capsys.readouterr().out)
    assert nc["ok"] is True
    assert nc["negative_controls"] >= 12


def test_fails_when_sha256sums_file_is_missing(tmp_path):
    art = _copy_sample(tmp_path)
    (art / "SHA256SUMS").unlink()
    with pytest.raises(gate.GateError, match="SHA256SUMS"):
        gate.check_artifact(art)


@pytest.mark.parametrize("filename", ["distill-sft-12b.jsonl", "distill-sft-35b.jsonl", "receipt.json"])
def test_fails_when_checksum_entry_is_missing_from_sha256sums(tmp_path, filename):
    art = _copy_sample(tmp_path)
    kept = [
        line for line in (art / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
        if not line.endswith(f"  {filename}")
    ]
    (art / "SHA256SUMS").write_text("\n".join(kept) + "\n", encoding="utf-8")
    with pytest.raises(gate.GateError, match=f"SHA256SUMS.*{filename}"):
        gate.check_artifact(art)


@pytest.mark.parametrize("filename", ["distill-sft-12b.jsonl", "distill-sft-35b.jsonl"])
def test_fails_when_sft_checksum_in_sha256sums_does_not_match(tmp_path, filename):
    art = _copy_sample(tmp_path)
    lines = []
    for line in (art / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if line.endswith(f"  {filename}"):
            digest, rest = line.split("  ", 1)
            flipped = ("0" if digest[0] != "0" else "1") + digest[1:]
            lines.append(f"{flipped}  {rest}")
        else:
            lines.append(line)
    (art / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(gate.GateError, match=f"SHA256SUMS mismatch.*{filename}"):
        gate.check_artifact(art)


@pytest.mark.parametrize("family", ["SelfForge-12B", "SelfForge-35B"])
def test_fails_when_receipt_family_checksum_is_missing(tmp_path, family):
    art = _copy_sample(tmp_path)
    receipt_path = art / "receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    del receipt["families"][family]["sha256"]
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _recompute_checksums(art)
    with pytest.raises(gate.GateError, match=f"{family}.*sha256"):
        gate.check_artifact(art)


@pytest.mark.parametrize("family", ["SelfForge-12B", "SelfForge-35B"])
@pytest.mark.parametrize("field", ["input_sha256", "trace_sha256"])
def test_fails_when_source_rollout_hash_binding_is_missing_even_with_valid_checksums(tmp_path, family, field):
    art = _copy_sample(tmp_path)
    sft_path = art / gate.EXPECTED_FILES[family]
    rows = [json.loads(line) for line in sft_path.read_text(encoding="utf-8").splitlines()]
    del rows[0][field]
    sft_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    _recompute_checksums(art, update_receipt_family=family)
    with pytest.raises(gate.GateError, match=f"{family}.*{field}"):
        gate.check_artifact(art)


@pytest.mark.parametrize("family", ["SelfForge-12B", "SelfForge-35B"])
def test_fails_when_source_rollout_hash_does_not_bind_to_source_batch(tmp_path, family):
    art = _copy_sample(tmp_path)
    sft_path = art / gate.EXPECTED_FILES[family]
    rows = [json.loads(line) for line in sft_path.read_text(encoding="utf-8").splitlines()]
    rows[0]["input_sha256"] = "0" * 64
    sft_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    _recompute_checksums(art, update_receipt_family=family)
    with pytest.raises(gate.GateError, match="does not bind to any verified source rollout line"):
        gate.check_artifact(art)


def test_fails_when_receipt_uses_prescreened_instead_of_four_oracle(tmp_path):
    art = _copy_sample(tmp_path)
    receipt_path = art / "receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["oracle"]["prescreened"] = "scripts.g21_rollout_gate.local_verifier"
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _recompute_checksums(art)
    with pytest.raises(gate.GateError, match="prescreened"):
        gate.check_artifact(art)


def test_fails_when_row_is_missing_a_four_oracle_pass(tmp_path):
    art = _copy_sample(tmp_path)
    sft_path = art / "distill-sft-12b.jsonl"
    rows = [json.loads(line) for line in sft_path.read_text(encoding="utf-8").splitlines()]
    del rows[0]["oracles"]["remnic"]
    sft_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    _recompute_checksums(art, update_receipt_family="SelfForge-12B")
    with pytest.raises(gate.GateError, match="four-oracle passes"):
        gate.check_artifact(art)


def test_fails_when_completion_is_tampered_with_preserved_hashes_and_recomputed_checksums(tmp_path):
    art = _copy_sample(tmp_path)
    sft_path = art / "distill-sft-12b.jsonl"
    rows = [json.loads(line) for line in sft_path.read_text(encoding="utf-8").splitlines()]
    rows[0]["completion"] = "tampered completion<turn|>\n"
    rows[0]["text"] = rows[0]["prompt"] + rows[0]["completion"]
    sft_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    _recompute_checksums(art, update_receipt_family="SelfForge-12B")
    with pytest.raises(gate.GateError, match="does not match its source rollouts"):
        gate.check_artifact(art)


def test_cli_returns_nonzero_refuse_code_when_checksum_or_binding_is_missing(tmp_path):
    art = _copy_sample(tmp_path)
    (art / "SHA256SUMS").unlink()
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "g21_distill_artifact_gate.py"), "check", "--artifact-dir", str(art)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == gate.REFUSE
    assert "SHA256SUMS" in proc.stderr


def test_ci_workflow_runs_gate_and_negative_controls_on_pr_and_main():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "pull_request:" in text
    assert "branches: [main]" in text
    assert "g21_distill_artifact_gate.py negative-control" in text
    assert "g21_distill_artifact_gate.py check" in text
    assert "sha256sum -c SHA256SUMS" in text
    assert "tests/test_g21_distill_artifact_gate.py" in text
