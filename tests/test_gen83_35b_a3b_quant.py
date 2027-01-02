"""Fail-closed checks for the Gen-8.3 quant build inputs (no model downloads).

The merge-equivalence test builds a synthetic qwen4_moe fixture (a few MiB,
same tensor naming as the real snapshot, n-gram PLE table stored as shard
slices), runs the streaming fuse and a real PEFT ``merge_and_unload`` side by
side, and requires every fused tensor to match PEFT bit for bit. It is skipped
where torch is not installed.
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.gen83_35b_a3b_manifest import (
    build_manifest,
    checkpoint_version_tag,
    parse_sha256sums,
    verify_manifest,
)
from scripts.gen83_35b_a3b_merge import verify_forge_receipt, verify_inputs

ROOT = Path(__file__).resolve().parents[1]
FORGE_RECEIPT = ROOT / "data/receipts/gen83_35b_a3b_forge_receipt.json"
ARCHIVED_QUANT_RECEIPT = ROOT / "data/receipts/gen83_35b_a3b_quant_smoke.json"
QUANT_CI_SCRIPT = ROOT / "scripts/gen83_35b_a3b_quant_ci.sh"
MANIFEST_CLI = ROOT / "scripts/gen83_35b_a3b_manifest.py"
LLAMA_COMMIT = "7b923e60af99239b876f33c192b736623ab573cf"


@pytest.fixture
def inputs(tmp_path):
    receipt = json.loads((ROOT / "data/receipts/gen83_35b_a3b_forge_receipt.json").read_text())
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    base.mkdir()
    adapter.mkdir()
    (base / "config.json").write_bytes(b"base config fixture")
    receipt["base_model"]["config_sha256"] = hashlib.sha256(b"base config fixture").hexdigest()
    checkpoint = receipt["checkpoint"]
    for name in (
        "adapter_config.json",
        "adapter_model.safetensors",
        "chat_template.jinja",
        "tokenizer.json",
        "tokenizer_config.json",
    ):
        (adapter / name).write_text(name)
        checkpoint["files_sha256"][f"adapter/{name}"] = hashlib.sha256(name.encode()).hexdigest()
    checkpoint["adapter_model_safetensors_sha256"] = checkpoint["files_sha256"][
        "adapter/adapter_model.safetensors"
    ]
    return receipt, base, adapter


def test_pinned_inputs_match(inputs):
    verify_inputs(*inputs)


@pytest.mark.parametrize("path", ["base/config.json", "adapter/adapter_config.json",
                                  "adapter/adapter_model.safetensors"])
def test_modified_input_is_rejected(inputs, path, tmp_path):
    (tmp_path / path).write_bytes(b"different file")
    with pytest.raises(ValueError, match="base config differs|checkpoint hash mismatch"):
        verify_inputs(*inputs)


def test_unsuccessful_forge_job_is_rejected(inputs):
    receipt, *_ = inputs
    receipt["forge_job"]["state"] = "failed"
    with pytest.raises(ValueError, match="expected a successful"):
        verify_inputs(*inputs)


def test_conflicting_adapter_digest_is_rejected(inputs):
    receipt, *_ = inputs
    receipt["checkpoint"]["adapter_model_safetensors_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="inconsistent adapter hashes"):
        verify_inputs(*inputs)


@pytest.mark.parametrize(
    "corrupted_file", [None, "adapter_model.safetensors", "tokenizer.json"]
)
def test_preflight_checks_pinned_tag_and_checkpoint_bytes(inputs, tmp_path, corrupted_file):
    receipt, _, adapter = inputs
    path = tmp_path / "forge.json"
    path.write_text(json.dumps(receipt))
    digest = receipt["checkpoint"]["adapter_model_safetensors_sha256"]
    expected_tag = f"gen8.3-35b-a3b-ckpt-{digest[:12]}"
    preflight = [
        sys.executable, str(MANIFEST_CLI), "preflight",
        "--forge-receipt", str(path), "--adapter-dir", str(adapter), "--expected-tag",
    ]
    valid = subprocess.run([*preflight, expected_tag], capture_output=True, text=True)
    assert valid.returncode == 0, valid.stderr
    assert valid.stdout.strip() == expected_tag

    if corrupted_file is None:
        bad_tag = "gen8.3-35b-a3b-ckpt-000000000000"
        invalid = subprocess.run([*preflight, bad_tag], capture_output=True, text=True)
        assert "checkpoint version tag mismatch" in invalid.stderr
    else:
        file = adapter / corrupted_file
        contents = file.read_bytes()
        file.write_bytes(bytes([contents[0] ^ 1]) + contents[1:])
        invalid = subprocess.run([*preflight, expected_tag], capture_output=True, text=True)
        assert f"checkpoint hash mismatch: {corrupted_file}" in invalid.stderr
    assert invalid.returncode == 1
    assert not invalid.stdout


@pytest.fixture
def quant_workspace(tmp_path):
    work = tmp_path / "work"
    mlx_dir = work / "mlx-4bit"
    evidence = tmp_path / "evidence"
    mlx_dir.mkdir(parents=True)
    evidence.mkdir()
    (mlx_dir / "config.json").write_text('{"quantization":{"bits":4,"group_size":64}}\n')
    (mlx_dir / "model-00001-of-00007.safetensors").write_bytes(b"mlx-quant-weights-fixture")
    (mlx_dir / "model-00002-of-00007.safetensors").write_bytes(b"mlx-quant-weights-fixture-2")
    (mlx_dir / "README.md").write_text("excluded readme\n")
    gguf_file = work / "model-Q4_K_M.gguf"
    gguf_file.write_bytes(b"GGUF-quant-weights-fixture")

    def write_inference(backend: str) -> Path:
        path = evidence / f"{backend}-inference.json"
        path.write_text(
            json.dumps(
                {
                    "backend": backend,
                    "device": "Metal",
                    "machine": "Mac13,2",
                    "macos": "26.6.2",
                    "arch": "arm64",
                    "prompt": "Name three common colors in a short sentence.",
                    "completion": "Red, blue, and yellow are common colors.",
                    "completion_tokens": 11,
                    "crashes": 0,
                    "seconds": 1.25,
                },
                indent=2,
            )
            + "\n"
        )
        return path

    return {
        "work": work,
        "mlx_dir": mlx_dir,
        "gguf_file": gguf_file,
        "evidence": evidence,
        "mlx_inference": write_inference("mlx"),
        "gguf_inference": write_inference("gguf"),
    }


def test_checkpoint_version_tag_is_deterministic_and_bound_to_adapter_digest():
    forge = json.loads(FORGE_RECEIPT.read_text())
    expected_prefix = forge["checkpoint"]["adapter_model_safetensors_sha256"][:12]
    assert checkpoint_version_tag(forge) == f"gen8.3-35b-a3b-ckpt-{expected_prefix}"
    assert (
        checkpoint_version_tag(forge, "mlx")
        == f"gen8.3-35b-a3b-ckpt-{expected_prefix}-mlx-4bit-g64"
    )
    assert (
        checkpoint_version_tag(forge, "gguf")
        == f"gen8.3-35b-a3b-ckpt-{expected_prefix}-gguf-q4_k_m"
    )
    # Changing the trained checkpoint hash moves the tag.
    alt = json.loads(FORGE_RECEIPT.read_text())
    alt_digest = "a" * 64
    alt["checkpoint"]["adapter_model_safetensors_sha256"] = alt_digest
    alt["checkpoint"]["files_sha256"]["adapter/adapter_model.safetensors"] = alt_digest
    assert checkpoint_version_tag(alt) == f"gen8.3-35b-a3b-ckpt-{alt_digest[:12]}"


def test_build_and_verify_manifest_roundtrip_and_idempotency(quant_workspace):
    ws = quant_workspace
    receipt = build_manifest(
        forge_receipt_path=FORGE_RECEIPT,
        mlx_dir=ws["mlx_dir"],
        gguf_file=ws["gguf_file"],
        mlx_inference_path=ws["mlx_inference"],
        gguf_inference_path=ws["gguf_inference"],
        evidence_dir=ws["evidence"],
        llama_commit=LLAMA_COMMIT,
        work_root=ws["work"],
        toolkit_commit="b" * 40,
    )
    expected_tag = "gen8.3-35b-a3b-ckpt-ac7eedc81d35"
    assert receipt["version_tag"] == expected_tag
    assert receipt["quants"]["mlx"]["version_tag"] == f"{expected_tag}-mlx-4bit-g64"
    assert receipt["quants"]["gguf"]["version_tag"] == f"{expected_tag}-gguf-q4_k_m"
    assert receipt["checksums_file"] == "SHA256SUMS"
    assert all(f["path"] != "mlx-4bit/README.md" for f in receipt["quants"]["mlx"]["files"])

    sums_path = ws["evidence"] / "SHA256SUMS"
    tag_path = ws["evidence"] / "VERSION_TAG"
    receipt_path = ws["evidence"] / "receipt.json"
    assert tag_path.read_text() == f"{expected_tag}\n"

    # Real sha256sum -c validates the generated SHA256SUMS against built files.
    checked = subprocess.run(
        ["sha256sum", "-c", str(sums_path)],
        cwd=ws["work"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert checked.returncode == 0, checked.stderr

    verify_manifest(
        FORGE_RECEIPT,
        receipt_path,
        artifacts_root=ws["work"],
        checksums_path=sums_path,
        version_tag_path=tag_path,
        require_version_tag=True,
    )

    # Idempotency: a second build produces identical bytes for all three outputs.
    first_bytes = {p.name: p.read_bytes() for p in (receipt_path, sums_path, tag_path)}
    build_manifest(
        forge_receipt_path=FORGE_RECEIPT,
        mlx_dir=ws["mlx_dir"],
        gguf_file=ws["gguf_file"],
        mlx_inference_path=ws["mlx_inference"],
        gguf_inference_path=ws["gguf_inference"],
        evidence_dir=ws["evidence"],
        llama_commit=LLAMA_COMMIT,
        work_root=ws["work"],
        toolkit_commit="b" * 40,
    )
    second_bytes = {p.name: p.read_bytes() for p in (receipt_path, sums_path, tag_path)}
    assert second_bytes == first_bytes


@pytest.mark.parametrize(
    "mutation",
    [
        {"crashes": 1},
        {"completion": "   "},
        {"completion_tokens": 0},
        {"backend": "gguf"},
        {"device": "CPU"},
    ],
)
def test_build_refuses_failed_smoke_record(quant_workspace, mutation):
    ws = quant_workspace
    record = json.loads(ws["mlx_inference"].read_text())
    record.update(mutation)
    ws["mlx_inference"].write_text(json.dumps(record))
    with pytest.raises(ValueError, match="smoke|backend|device|crashes|completion"):
        build_manifest(
            forge_receipt_path=FORGE_RECEIPT,
            mlx_dir=ws["mlx_dir"],
            gguf_file=ws["gguf_file"],
            mlx_inference_path=ws["mlx_inference"],
            gguf_inference_path=ws["gguf_inference"],
            evidence_dir=ws["evidence"],
            llama_commit=LLAMA_COMMIT,
            work_root=ws["work"],
        )


def test_verify_rejects_tampered_artifact_checksum_and_version_tag(quant_workspace):
    ws = quant_workspace
    build_manifest(
        forge_receipt_path=FORGE_RECEIPT,
        mlx_dir=ws["mlx_dir"],
        gguf_file=ws["gguf_file"],
        mlx_inference_path=ws["mlx_inference"],
        gguf_inference_path=ws["gguf_inference"],
        evidence_dir=ws["evidence"],
        llama_commit=LLAMA_COMMIT,
        work_root=ws["work"],
    )
    receipt_path = ws["evidence"] / "receipt.json"
    sums_path = ws["evidence"] / "SHA256SUMS"
    tag_path = ws["evidence"] / "VERSION_TAG"

    # 1. Tampered artifact bytes on disk.
    orig_gguf = ws["gguf_file"].read_bytes()
    ws["gguf_file"].write_bytes(b"corrupted-gguf-payload")
    with pytest.raises(ValueError, match="artifact digest|artifact size"):
        verify_manifest(
            FORGE_RECEIPT, receipt_path, artifacts_root=ws["work"], require_version_tag=True
        )
    ws["gguf_file"].write_bytes(orig_gguf)

    # 2. Tampered SHA256SUMS.
    orig_sums = sums_path.read_text()
    sums_path.write_text(orig_sums.replace(orig_sums[:4], "ffff", 1))
    with pytest.raises(ValueError, match="SHA256SUMS mismatch"):
        verify_manifest(
            FORGE_RECEIPT, receipt_path, checksums_path=sums_path, require_version_tag=True
        )
    sums_path.write_text(orig_sums)

    # 3. Tampered VERSION_TAG file.
    orig_tag = tag_path.read_text()
    tag_path.write_text("gen8.3-35b-a3b-ckpt-000000000000\n")
    with pytest.raises(ValueError, match="VERSION_TAG mismatch"):
        verify_manifest(
            FORGE_RECEIPT, receipt_path, version_tag_path=tag_path, require_version_tag=True
        )
    tag_path.write_text(orig_tag)

    # 4. Tampered top-level and per-quant version_tag in receipt.json.
    data = json.loads(receipt_path.read_text())
    data["version_tag"] = "gen8.3-35b-a3b-ckpt-000000000000"
    bad_receipt = ws["evidence"] / "bad-receipt.json"
    bad_receipt.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="version_tag mismatch"):
        verify_manifest(FORGE_RECEIPT, bad_receipt, require_version_tag=True)

    bad_qtag = json.loads(receipt_path.read_text())
    bad_qtag["quants"]["gguf"]["version_tag"] = bad_qtag["quants"]["mlx"]["version_tag"]
    bad_qtag_receipt = ws["evidence"] / "bad-qtag-receipt.json"
    bad_qtag_receipt.write_text(json.dumps(bad_qtag))
    with pytest.raises(ValueError, match="gguf: version_tag mismatch"):
        verify_manifest(FORGE_RECEIPT, bad_qtag_receipt, require_version_tag=True)

    # 5. Path traversal entry in receipt.json.
    traversal = json.loads(receipt_path.read_text())
    traversal["quants"]["gguf"]["files"][0]["path"] = "../escape.gguf"
    bad_path_receipt = ws["evidence"] / "bad-path-receipt.json"
    bad_path_receipt.write_text(json.dumps(traversal))
    with pytest.raises(ValueError, match="unsafe artifact path"):
        verify_manifest(FORGE_RECEIPT, bad_path_receipt, require_version_tag=True)


def test_verify_and_build_reject_symlinks_and_malformed_inputs(
    quant_workspace, tmp_path, monkeypatch
):
    ws = quant_workspace
    build_manifest(
        forge_receipt_path=FORGE_RECEIPT,
        mlx_dir=ws["mlx_dir"],
        gguf_file=ws["gguf_file"],
        mlx_inference_path=ws["mlx_inference"],
        gguf_inference_path=ws["gguf_inference"],
        evidence_dir=ws["evidence"],
        llama_commit=LLAMA_COMMIT,
        work_root=ws["work"],
    )
    receipt_path = ws["evidence"] / "receipt.json"
    sums_path = ws["evidence"] / "SHA256SUMS"

    # Relative mlx_dir/gguf_file/work_root paths work cleanly, including omitted work_root via cwd
    # and symlinked ancestor directories (e.g. macOS /var -> /private/var).
    rel_evidence = tmp_path / "ev-relative"
    build_manifest(
        forge_receipt_path=FORGE_RECEIPT,
        mlx_dir=Path("mlx-4bit"),
        gguf_file=Path("model-Q4_K_M.gguf"),
        mlx_inference_path=ws["mlx_inference"],
        gguf_inference_path=ws["gguf_inference"],
        evidence_dir=rel_evidence,
        llama_commit=LLAMA_COMMIT,
        work_root=ws["work"],
    )
    verify_manifest(
        FORGE_RECEIPT,
        rel_evidence / "receipt.json",
        artifacts_root=ws["work"],
        checksums_path=rel_evidence / "SHA256SUMS",
        version_tag_path=rel_evidence / "VERSION_TAG",
        require_version_tag=True,
    )

    real_parent = tmp_path / "real-parent"
    real_parent.mkdir()
    ws["work"].rename(real_parent / "work")
    link_parent = tmp_path / "link-parent"
    link_parent.symlink_to(real_parent)
    ancestor_work = link_parent / "work"
    ancestor_ev = tmp_path / "ev-ancestor"
    build_manifest(
        forge_receipt_path=FORGE_RECEIPT,
        mlx_dir=Path("mlx-4bit"),
        gguf_file=Path("model-Q4_K_M.gguf"),
        mlx_inference_path=ws["mlx_inference"],
        gguf_inference_path=ws["gguf_inference"],
        evidence_dir=ancestor_ev,
        llama_commit=LLAMA_COMMIT,
        work_root=ancestor_work,
    )
    verify_manifest(
        FORGE_RECEIPT,
        ancestor_ev / "receipt.json",
        artifacts_root=ancestor_work,
        checksums_path=ancestor_ev / "SHA256SUMS",
        version_tag_path=ancestor_ev / "VERSION_TAG",
        require_version_tag=True,
    )
    # Absolute mlx_dir/gguf_file paths under a symlinked ancestor (matching quant_ci.sh) also pass.
    ancestor_abs_ev = tmp_path / "ev-ancestor-abs"
    build_manifest(
        forge_receipt_path=FORGE_RECEIPT,
        mlx_dir=ancestor_work / "mlx-4bit",
        gguf_file=ancestor_work / "model-Q4_K_M.gguf",
        mlx_inference_path=ws["mlx_inference"],
        gguf_inference_path=ws["gguf_inference"],
        evidence_dir=ancestor_abs_ev,
        llama_commit=LLAMA_COMMIT,
        work_root=ancestor_work,
    )
    verify_manifest(
        FORGE_RECEIPT,
        ancestor_abs_ev / "receipt.json",
        artifacts_root=ancestor_work,
        checksums_path=ancestor_abs_ev / "SHA256SUMS",
        version_tag_path=ancestor_abs_ev / "VERSION_TAG",
        require_version_tag=True,
    )
    link_parent.unlink()
    (real_parent / "work").rename(ws["work"])

    # Symlinked work_root / artifacts_root itself is rejected.
    ws["work"].rename(real_parent / "work")
    ws["work"].symlink_to(real_parent / "work")
    with pytest.raises(ValueError, match="symlinked artifact root"):
        build_manifest(
            forge_receipt_path=FORGE_RECEIPT,
            mlx_dir=ws["work"] / "mlx-4bit",
            gguf_file=ws["work"] / "model-Q4_K_M.gguf",
            mlx_inference_path=ws["mlx_inference"],
            gguf_inference_path=ws["gguf_inference"],
            evidence_dir=tmp_path / "ev-symroot",
            llama_commit=LLAMA_COMMIT,
            work_root=ws["work"],
        )
    with pytest.raises(ValueError, match="symlinked artifact root"):
        verify_manifest(FORGE_RECEIPT, receipt_path, artifacts_root=ws["work"])
    ws["work"].unlink()
    (real_parent / "work").rename(ws["work"])

    monkeypatch.chdir(ws["work"])
    cwd_evidence = tmp_path / "ev-cwd"
    build_manifest(
        forge_receipt_path=FORGE_RECEIPT,
        mlx_dir=Path("mlx-4bit"),
        gguf_file=Path("model-Q4_K_M.gguf"),
        mlx_inference_path=ws["mlx_inference"],
        gguf_inference_path=ws["gguf_inference"],
        evidence_dir=cwd_evidence,
        llama_commit=LLAMA_COMMIT,
    )
    verify_manifest(
        FORGE_RECEIPT,
        cwd_evidence / "receipt.json",
        artifacts_root=Path.cwd(),
        checksums_path=cwd_evidence / "SHA256SUMS",
        version_tag_path=cwd_evidence / "VERSION_TAG",
        require_version_tag=True,
    )

    # In-root symlink aliasing an existing artifact is rejected by verify_manifest.
    alias = ws["work"] / "alias.gguf"
    alias.symlink_to(ws["gguf_file"])
    symlink_receipt = json.loads(receipt_path.read_text())
    symlink_receipt["quants"]["gguf"]["files"][0]["path"] = "alias.gguf"
    symlink_receipt_path = ws["evidence"] / "symlink-receipt.json"
    symlink_receipt_path.write_text(json.dumps(symlink_receipt))
    with pytest.raises(ValueError, match="symlinked artifact path"):
        verify_manifest(FORGE_RECEIPT, symlink_receipt_path, artifacts_root=ws["work"])
    alias.unlink()

    # Symlink inside mlx_dir (even pointing at README.md or another file) is rejected by build.
    mlx_link = ws["mlx_dir"] / "extra.json"
    mlx_link.symlink_to(ws["mlx_dir"] / "config.json")
    with pytest.raises(ValueError, match="symlinked artifact path"):
        build_manifest(
            forge_receipt_path=FORGE_RECEIPT,
            mlx_dir=ws["mlx_dir"],
            gguf_file=ws["gguf_file"],
            mlx_inference_path=ws["mlx_inference"],
            gguf_inference_path=ws["gguf_inference"],
            evidence_dir=tmp_path / "ev-symlink",
            llama_commit=LLAMA_COMMIT,
            work_root=ws["work"],
        )
    mlx_link.unlink()

    # Non-finite float overflow (1e400) and duplicate JSON keys fail closed cleanly.
    overflow_inf = ws["evidence"] / "overflow-mlx.json"
    overflow_inf.write_text(ws["mlx_inference"].read_text().replace("1.25", "1e400"))
    with pytest.raises(ValueError, match="non-finite JSON float"):
        build_manifest(
            forge_receipt_path=FORGE_RECEIPT,
            mlx_dir=ws["mlx_dir"],
            gguf_file=ws["gguf_file"],
            mlx_inference_path=overflow_inf,
            gguf_inference_path=ws["gguf_inference"],
            evidence_dir=tmp_path / "ev-overflow",
            llama_commit=LLAMA_COMMIT,
            work_root=ws["work"],
        )

    dup_receipt = ws["evidence"] / "dup.json"
    dup_receipt.write_text('{"schema": "a", "schema": "b"}')
    with pytest.raises(ValueError, match="duplicate JSON key"):
        verify_manifest(FORGE_RECEIPT, dup_receipt)

    # Failed coherence.passed in smoke record is rejected.
    bad_coh = ws["evidence"] / "bad-coherence.json"
    coh_data = json.loads(ws["mlx_inference"].read_text())
    coh_data["coherence"] = {"passed": False, "reason": "degenerate"}
    bad_coh.write_text(json.dumps(coh_data))
    with pytest.raises(ValueError, match="coherence.passed"):
        build_manifest(
            forge_receipt_path=FORGE_RECEIPT,
            mlx_dir=ws["mlx_dir"],
            gguf_file=ws["gguf_file"],
            mlx_inference_path=bad_coh,
            gguf_inference_path=ws["gguf_inference"],
            evidence_dir=tmp_path / "ev-coh",
            llama_commit=LLAMA_COMMIT,
            work_root=ws["work"],
        )

    # Strict SHA256SUMS parsing rejects CRLF, unsorted lines, blank lines, backslashes, and ".".
    lines = sums_path.read_text().splitlines()
    assert len(lines) >= 2
    with pytest.raises(ValueError, match="LF line endings"):
        parse_sha256sums("\r\n".join(lines) + "\r\n")
    with pytest.raises(ValueError, match="sorted by path"):
        parse_sha256sums("\n".join(reversed(lines)) + "\n")
    with pytest.raises(ValueError, match="blank line"):
        parse_sha256sums(lines[0] + "\n\n" + lines[1] + "\n")
    with pytest.raises(ValueError, match="unsafe artifact path"):
        parse_sha256sums(f"{'0' * 64}  bad\\name.bin\n")
    with pytest.raises(ValueError, match="unsafe artifact path"):
        parse_sha256sums(f"{'0' * 64}  .\n")
    crlf_sums = ws["evidence"] / "CRLF_SHA256SUMS"
    crlf_sums.write_bytes((sums_path.read_text().replace("\n", "\r\n")).encode("utf-8"))
    with pytest.raises(ValueError, match="LF line endings"):
        verify_manifest(FORGE_RECEIPT, receipt_path, checksums_path=crlf_sums)


@pytest.mark.parametrize(
    "mutator,match",
    [
        (lambda r: r.update({"forge_job": None}), "expected a successful"),
        (lambda r: r.update({"checkpoint": None}), "invalid checkpoint"),
        (lambda r: r["checkpoint"].update({"files_sha256": []}), "invalid files_sha256"),
        (lambda r: r.update({"forge_job_id": ""}), "invalid forge_job_id"),
        (lambda r: r.update({"base_model": None}), "invalid base_model"),
    ],
)
def test_malformed_forge_receipt_types_raise_value_error(mutator, match, tmp_path):
    forge = json.loads(FORGE_RECEIPT.read_text())
    mutator(forge)
    with pytest.raises(ValueError, match=match):
        verify_forge_receipt(forge)
    bad_path = tmp_path / "bad-forge.json"
    bad_path.write_text(json.dumps(forge))
    with pytest.raises(ValueError, match=match):
        verify_manifest(bad_path, ARCHIVED_QUANT_RECEIPT)


def test_archived_mac_studio_quant_receipt_matches_forge_checkpoint():
    verified = verify_manifest(FORGE_RECEIPT, ARCHIVED_QUANT_RECEIPT)
    assert verified["forge_job_id"] == "dh-57db786d6e114a63996f13a84abecf54"
    assert len(verified["quants"]["mlx"]["files"]) == 15
    assert len(verified["quants"]["gguf"]["files"]) == 1
    with pytest.raises(ValueError, match="version_tag mismatch"):
        verify_manifest(FORGE_RECEIPT, ARCHIVED_QUANT_RECEIPT, require_version_tag=True)


def test_cli_build_verify_and_build_script_contract(quant_workspace):
    ws = quant_workspace
    proc = subprocess.run(
        [sys.executable, str(MANIFEST_CLI), "version-tag", "--forge-receipt", str(FORGE_RECEIPT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "gen8.3-35b-a3b-ckpt-ac7eedc81d35"

    build_proc = subprocess.run(
        [
            sys.executable,
            str(MANIFEST_CLI),
            "build",
            "--forge-receipt",
            str(FORGE_RECEIPT),
            "--mlx-dir",
            str(ws["mlx_dir"]),
            "--gguf-file",
            str(ws["gguf_file"]),
            "--mlx-inference",
            str(ws["mlx_inference"]),
            "--gguf-inference",
            str(ws["gguf_inference"]),
            "--evidence-dir",
            str(ws["evidence"]),
            "--llama-commit",
            LLAMA_COMMIT,
            "--work-root",
            str(ws["work"]),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert build_proc.returncode == 0, build_proc.stderr

    verify_proc = subprocess.run(
        [
            sys.executable,
            str(MANIFEST_CLI),
            "verify",
            "--forge-receipt",
            str(FORGE_RECEIPT),
            "--quant-receipt",
            str(ws["evidence"] / "receipt.json"),
            "--artifacts-root",
            str(ws["work"]),
            "--checksums",
            str(ws["evidence"] / "SHA256SUMS"),
            "--version-tag-file",
            str(ws["evidence"] / "VERSION_TAG"),
            "--require-version-tag",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert verify_proc.returncode == 0, verify_proc.stderr

    # CLI verify fails closed (exit 1) when a tag file mismatches.
    bad_tag_file = ws["evidence"] / "BAD_VERSION_TAG"
    bad_tag_file.write_text("gen8.3-35b-a3b-ckpt-deadbeef0000\n")
    fail_proc = subprocess.run(
        [
            sys.executable,
            str(MANIFEST_CLI),
            "verify",
            "--forge-receipt",
            str(FORGE_RECEIPT),
            "--quant-receipt",
            str(ws["evidence"] / "receipt.json"),
            "--version-tag-file",
            str(bad_tag_file),
            "--require-version-tag",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert fail_proc.returncode == 1
    assert "VERSION_TAG mismatch" in fail_proc.stderr

    syntax = subprocess.run(["bash", "-n", str(QUANT_CI_SCRIPT)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr
    script_text = QUANT_CI_SCRIPT.read_text()
    preflight = script_text.index('gen83_35b_a3b_manifest.py" preflight')
    assert preflight < script_text.index("log_run base-download")
    assert preflight < script_text.index("log_run mlx-build")
    assert preflight < script_text.index("log_run gguf-build")
    assert '--model-name "SelfForge-${version_tag}"' in script_text
    assert '--expected-model-name "SelfForge-${version_tag}"' in script_text

    smoke_syntax = subprocess.run(
        [sys.executable, "-m", "py_compile", str(ROOT / "scripts/gen83_35b_a3b_smoke.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert smoke_syntax.returncode == 0, smoke_syntax.stderr
    smoke_text = (ROOT / "scripts/gen83_35b_a3b_smoke.py").read_text()
    assert 'reader.get_field("general.name")' in smoke_text


# A shrunken copy of the pinned Qwen4-35B-A3B config: 8 hybrid layers (3, 4 and
# 7 full-attention), 8 routed experts, a 2-slice PLE n-gram table at layer 1,
# and a one-block vision tower. Only the shapes matter; from_config derives
# them so the fixture tensors always fit the architecture.
TINY_CONFIG = {
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "image_token_id": 3,
    "language_model_only": False,
    "model_type": "qwen4_moe",
    "tie_word_embeddings": False,
    "text_config": {
        "attention_bias": False, "attention_dropout": 0.0, "bos_token_id": 1,
        "dtype": "bfloat16", "eos_token_id": 1, "full_attention_interval": 4,
        "hc_count": 2, "hc_lowrank": 8, "head_dim": 8, "heads_per_ngram": 1,
        "hidden_act": "silu", "hidden_size": 32, "indexer_budget": 64,
        "indexer_compress_ratio": 4, "indexer_head_dim": 16, "indexer_kv_heads": 1,
        "indexer_n_heads": 2, "initializer_range": 0.02,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention",
                        "full_attention", "full_attention", "linear_attention",
                        "linear_attention", "full_attention"],
        # linear-attention dims stay at the real values so the fused model
        # instantiates the same Metal gated-delta-net kernel specializations
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16,
        "linear_num_value_heads": 32, "linear_value_head_dim": 128,
        "make_ngram_vocab_size_divisible_by": 512, "mamba_ssm_dtype": "float32",
        "max_position_embeddings": 512, "model_type": "qwen4_moe_text",
        "moe_intermediate_size": 32, "mtp": {"hybrid": True, "layer_types": ["full_attention"],
                                             "num_hidden_layers": 1},
        "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": False, "ngram_size": 3,
        "ngram_vocab_size_base": 2048, "num_attention_heads": 4, "num_experts": 8,
        "num_experts_per_tok": 2, "num_hidden_layers": 8, "num_key_value_heads": 2,
        "output_gate_type": "sigmoid", "output_router_logits": False, "pad_token_id": None,
        # ple_embed_dim equals hidden_size, as in the real snapshot (the PLE
        # key projection must map hidden -> heads*head_dim)
        "partial_rotary_factor": 0.25, "ple_conv_kernel_size": 4, "ple_embed_dim": 32,
        "ple_layer_ids": [2], "rms_norm_eps": 1e-06,
        "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10],
                            "partial_rotary_factor": 0.25, "rope_theta": 10000000,
                            "rope_type": "default"},
        "router_aux_loss_coef": 0.001, "shared_expert_intermediate_size": 32,
        "split_ngram_parts": 2, "tie_word_embeddings": False, "use_cache": True,
        "vocab_size": 256,
    },
    "video_token_id": 4,
    "vision_config": {"deepstack_visual_indexes": [], "depth": 1, "hidden_act": "gelu_pytorch_tanh",
                      "hidden_size": 16, "in_channels": 3, "initializer_range": 0.02,
                      "intermediate_size": 32, "model_type": "qwen4_moe_vision", "num_heads": 2,
                      "num_position_embeddings": 16, "out_hidden_size": 32, "patch_size": 2,
                      "spatial_merge_size": 1, "temporal_patch_size": 1},
    "vision_end_token_id": 6,
    "vision_start_token_id": 5,
}

# PLE bookkeeping buffers the HF loader recomputes deterministically instead of
# reading from the snapshot; they are not weights and PEFT does not carry them.
RECOMPUTED_BUFFERS = ("ngram_heads_offsets", "layer_multipliers", "ngram_heads_vocab_sizes")


def _build_fixture(tmp_path):
    """Random qwen4_moe shards with the real tensor naming plus a matching
    synthetic adapter over the q/k/v/o projections of layers 3 and 7."""
    import torch
    from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration
    from safetensors.torch import save_file

    config = Qwen4MoeConfig(**TINY_CONFIG)
    with torch.device("meta"):
        model = Qwen4MoeForConditionalGeneration._from_config(config)
    shapes = {name: tuple(tensor.shape) for name, tensor in model.state_dict().items()}

    root = tmp_path
    base, adapter = root / "fixture-base", root / "fixture-adapter"
    base.mkdir()
    adapter.mkdir()
    generator = torch.Generator().manual_seed(10815)
    names = sorted(shapes)
    shard_of = {name: f"model-{i % 3 + 1:05d}-of-00003.safetensors" for i, name in enumerate(names)}
    shards: dict[str, dict] = {}
    for name in names:
        if name.endswith(RECOMPUTED_BUFFERS):
            # the real checkpoint carries these as int64 (45-bit multipliers and
            # friends); the GGUF writer packs them as UINT64 arrays
            shards.setdefault(shard_of[name], {})[name] = torch.arange(
                shapes[name][0], dtype=torch.int64) + 1
            continue
        shards.setdefault(shard_of[name], {})[name] = torch.randn(
            shapes[name], dtype=torch.bfloat16, generator=generator)
    ngram_key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    ngram_shard = shard_of[ngram_key]
    ngram = shards[ngram_shard].pop(ngram_key)
    shard_of.pop(ngram_key)
    halves = ngram.shape[0] // 2
    for part in (0, 1):
        sliced = (f"{ngram_key[:-len('.weight')]}.shard_{part}.weight")
        shards[ngram_shard][sliced] = ngram[part * halves:(part + 1) * halves].clone()
        shard_of[sliced] = ngram_shard
    for shard, tensors in shards.items():
        save_file(tensors, base / shard, metadata={"format": "pt"})
    weight_map = {name: shard for shard, tensor in shards.items() for name in tensor}
    (base / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": 0}, "weight_map": weight_map}))
    (base / "config.json").write_text(json.dumps(TINY_CONFIG))
    (base / "generation_config.json").write_text("{}")

    adapter_tensors = {}
    for layer in (3, 7):
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            out_dim, in_dim = shapes[f"model.language_model.layers.{layer}.self_attn.{proj}.weight"]
            stem = f"base_model.model.model.language_model.layers.{layer}.self_attn.{proj}"
            adapter_tensors[f"{stem}.lora_A.weight"] = torch.randn(
                4, in_dim, dtype=torch.float32, generator=generator) / 8
            adapter_tensors[f"{stem}.lora_B.weight"] = torch.randn(
                out_dim, 4, dtype=torch.float32, generator=generator) / 8
    save_file(adapter_tensors, adapter / "adapter_model.safetensors", metadata={"format": "pt"})
    (adapter / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "r": 4, "lora_alpha": 8, "use_dora": False, "use_rslora": False,
        "lora_bias": False, "modules_to_save": None, "fan_in_fan_out": False,
        "task_type": "CAUSAL_LM",
        "target_modules": r"model\.language_model\.layers\.(?:3|7)\.self_attn\.(?:q|k|v|o)_proj",
    }))
    (adapter / "tokenizer.json").write_text("{}")
    (adapter / "tokenizer_config.json").write_text("{}")
    (adapter / "chat_template.jinja").write_text("{{ prompt }}")
    return base, adapter, adapter_tensors


def test_streaming_fuse_is_bit_exact_against_peft(tmp_path):
    pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    torch = pytest.importorskip("torch")
    from transformers import Qwen4MoeForConditionalGeneration
    from safetensors.torch import load_file

    from scripts.gen83_35b_a3b_merge import load_adapter, merge_streaming

    base, adapter, adapter_tensors = _build_fixture(tmp_path)
    modules, parsed = load_adapter(adapter)
    assert len(modules) == 8
    fused = tmp_path / "fused"
    assert merge_streaming(modules, parsed, base, fused) == 8

    reference = Qwen4MoeForConditionalGeneration.from_pretrained(
        base, dtype=torch.bfloat16, local_files_only=True,
    )
    merged = peft.PeftModel.from_pretrained(
        reference, adapter, local_files_only=True).merge_and_unload(safe_merge=True)
    state = merged.state_dict()

    weight_map = json.loads((fused / "model.safetensors.index.json").read_text())["weight_map"]
    assert weight_map == json.loads(
        (base / "model.safetensors.index.json").read_text())["weight_map"]
    ngram_slices: dict[str, dict[int, "torch.Tensor"]] = {}
    for shard in sorted(set(weight_map.values())):
        for name, tensor in load_file(fused / shard).items():
            if name.endswith(RECOMPUTED_BUFFERS):
                continue
            if ".ngram_embedding.shard_" in name:
                stem = name[: name.rindex(".shard_")] + ".weight"
                ngram_slices.setdefault(stem, {})[int(name[name.rindex("shard_") + 6])] = tensor
                continue
            assert tensor.dtype == torch.bfloat16
            assert torch.equal(tensor, state[name].to(torch.bfloat16)), name
    for key, slices in ngram_slices.items():
        whole = torch.cat([slices[i] for i in sorted(slices)])
        assert torch.equal(whole, state[key].to(torch.bfloat16)), key
    for key in adapter_tensors:
        assert key[len("base_model.model."):-len(".lora_A.weight")] in modules


def test_fuse_rejects_non_float32_adapter(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    from scripts.gen83_35b_a3b_merge import load_adapter

    _base, adapter, adapter_tensors = _build_fixture(tmp_path)
    first = sorted(adapter_tensors)[0]
    save_file({**adapter_tensors, first: adapter_tensors[first].to(torch.bfloat16)},
              adapter / "adapter_model.safetensors", metadata={"format": "pt"})
    with pytest.raises(ValueError, match="must be float32"):
        load_adapter(adapter)


def test_fuse_rejects_module_missing_from_base(tmp_path):
    pytest.importorskip("torch")
    from scripts.gen83_35b_a3b_merge import load_adapter, target_modules_in_base

    base, adapter, *_ = _build_fixture(tmp_path)
    modules, _config = load_adapter(adapter)
    modules["model.language_model.layers.99.self_attn.q_proj"] = modules.pop(
        "model.language_model.layers.3.self_attn.q_proj")
    with pytest.raises(ValueError, match="target module missing from the base index"):
        target_modules_in_base(modules, base / "model.safetensors.index.json")
