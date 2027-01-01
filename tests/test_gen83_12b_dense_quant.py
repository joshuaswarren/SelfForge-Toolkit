"""Fail-closed checks for the Gen-8.3 12B quant build pipeline (no model downloads)."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.gen83_12b_dense_manifest import (
    build_manifest,
    checkpoint_version_tag,
    verify_manifest,
)
from scripts.gen83_12b_dense_merge import verify_inputs

ROOT = Path(__file__).resolve().parents[1]
FORGE_RECEIPT = ROOT / "data/receipts/gen83_12b_dense_forge_receipt.json"
ARCHIVED_QUANT_RECEIPT = ROOT / "data/receipts/gen83_12b_dense_quant_smoke.json"
QUANT_CI_SCRIPT = ROOT / "scripts/gen83_12b_dense_quant_ci.sh"
MANIFEST_CLI = ROOT / "scripts/gen83_12b_dense_manifest.py"


@pytest.fixture
def inputs(tmp_path):
    receipt = json.loads(FORGE_RECEIPT.read_text())
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    base.mkdir()
    adapter.mkdir()
    (base / "config.json").write_bytes(b"base config fixture")
    receipt["base_model"]["config_sha256"] = hashlib.sha256(b"base config fixture").hexdigest()
    checkpoint = receipt["checkpoint"]
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        (adapter / name).write_text(name)
        checkpoint["files_sha256"][f"adapter/{name}"] = hashlib.sha256(name.encode()).hexdigest()
    checkpoint["adapter_model_safetensors_sha256"] = checkpoint["files_sha256"][
        "adapter/adapter_model.safetensors"
    ]
    return receipt, base, adapter


@pytest.fixture
def quant_workspace(tmp_path):
    work = tmp_path / "work"
    mlx_dir = work / "mlx-4bit"
    evidence = tmp_path / "evidence"
    mlx_dir.mkdir(parents=True)
    evidence.mkdir()
    (mlx_dir / "config.json").write_text('{"quantization":{"bits":4,"group_size":64}}\n')
    (mlx_dir / "model-00001-of-00001.safetensors").write_bytes(b"mlx-quant-weights-fixture")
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


def test_checkpoint_version_tag_is_deterministic_and_bound_to_adapter_digest():
    forge = json.loads(FORGE_RECEIPT.read_text())
    expected_prefix = forge["checkpoint"]["adapter_model_safetensors_sha256"][:12]
    assert checkpoint_version_tag(forge) == f"gen8.3-12b-dense-ckpt-{expected_prefix}"
    assert (
        checkpoint_version_tag(forge, "mlx")
        == f"gen8.3-12b-dense-ckpt-{expected_prefix}-mlx-4bit-g64"
    )
    assert (
        checkpoint_version_tag(forge, "gguf")
        == f"gen8.3-12b-dense-ckpt-{expected_prefix}-gguf-q4_k_m"
    )
    # Changing the trained checkpoint hash moves the tag.
    alt = json.loads(FORGE_RECEIPT.read_text())
    alt_digest = "a" * 64
    alt["checkpoint"]["adapter_model_safetensors_sha256"] = alt_digest
    alt["checkpoint"]["files_sha256"]["adapter/adapter_model.safetensors"] = alt_digest
    assert checkpoint_version_tag(alt) == f"gen8.3-12b-dense-ckpt-{alt_digest[:12]}"


def test_build_and_verify_manifest_roundtrip_and_idempotency(quant_workspace):
    ws = quant_workspace
    llama_commit = "7b923e60af99239b876f33c192b736623ab573cf"
    receipt = build_manifest(
        forge_receipt_path=FORGE_RECEIPT,
        mlx_dir=ws["mlx_dir"],
        gguf_file=ws["gguf_file"],
        mlx_inference_path=ws["mlx_inference"],
        gguf_inference_path=ws["gguf_inference"],
        evidence_dir=ws["evidence"],
        llama_commit=llama_commit,
        work_root=ws["work"],
        toolkit_commit="b" * 40,
    )
    expected_tag = "gen8.3-12b-dense-ckpt-63df10abd2b7"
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
        llama_commit=llama_commit,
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
            llama_commit="7b923e60af99239b876f33c192b736623ab573cf",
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
        llama_commit="7b923e60af99239b876f33c192b736623ab573cf",
        work_root=ws["work"],
    )
    receipt_path = ws["evidence"] / "receipt.json"
    sums_path = ws["evidence"] / "SHA256SUMS"
    tag_path = ws["evidence"] / "VERSION_TAG"

    # 1. Tampered artifact bytes on disk.
    orig_gguf = ws["gguf_file"].read_bytes()
    ws["gguf_file"].write_bytes(b"corrupted-gguf-payload")
    with pytest.raises(ValueError, match="artifact digest|artifact size"):
        verify_manifest(FORGE_RECEIPT, receipt_path, artifacts_root=ws["work"], require_version_tag=True)
    ws["gguf_file"].write_bytes(orig_gguf)

    # 2. Tampered SHA256SUMS.
    orig_sums = sums_path.read_text()
    sums_path.write_text(orig_sums.replace(orig_sums[:4], "ffff", 1))
    with pytest.raises(ValueError, match="SHA256SUMS mismatch"):
        verify_manifest(FORGE_RECEIPT, receipt_path, checksums_path=sums_path, require_version_tag=True)
    sums_path.write_text(orig_sums)

    # 3. Tampered VERSION_TAG file.
    orig_tag = tag_path.read_text()
    tag_path.write_text("gen8.3-12b-dense-ckpt-000000000000\n")
    with pytest.raises(ValueError, match="VERSION_TAG mismatch"):
        verify_manifest(FORGE_RECEIPT, receipt_path, version_tag_path=tag_path, require_version_tag=True)
    tag_path.write_text(orig_tag)

    # 4. Tampered version_tag in receipt.json.
    data = json.loads(receipt_path.read_text())
    data["version_tag"] = "gen8.3-12b-dense-ckpt-000000000000"
    bad_receipt = ws["evidence"] / "bad-receipt.json"
    bad_receipt.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="version_tag mismatch"):
        verify_manifest(FORGE_RECEIPT, bad_receipt, require_version_tag=True)

    # 5. Path traversal entry in receipt.json.
    traversal = json.loads(receipt_path.read_text())
    traversal["quants"]["gguf"]["files"][0]["path"] = "../escape.gguf"
    bad_path_receipt = ws["evidence"] / "bad-path-receipt.json"
    bad_path_receipt.write_text(json.dumps(traversal))
    with pytest.raises(ValueError, match="unsafe artifact path"):
        verify_manifest(FORGE_RECEIPT, bad_path_receipt, require_version_tag=True)


def test_archived_mac_studio_quant_receipt_matches_forge_checkpoint():
    verified = verify_manifest(FORGE_RECEIPT, ARCHIVED_QUANT_RECEIPT)
    assert verified["forge_job_id"] == "dh-3de9aac8acc644fb844ba32e0d0ad1f8"
    assert len(verified["quants"]["mlx"]["files"]) == 9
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
    assert proc.stdout.strip() == "gen8.3-12b-dense-ckpt-63df10abd2b7"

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
            "7b923e60af99239b876f33c192b736623ab573cf",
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

    syntax = subprocess.run(["bash", "-n", str(QUANT_CI_SCRIPT)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr
    script_text = QUANT_CI_SCRIPT.read_text()
    assert "gen83_12b_dense_manifest.py" in script_text
    assert "--model-name \"SelfForge-${version_tag}\"" in script_text

