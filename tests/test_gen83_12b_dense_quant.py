"""Fail-closed checks for the Gen-8.3 quant build inputs (no model downloads)."""

import hashlib
import json
from pathlib import Path

import pytest

from scripts.gen83_12b_dense_merge import verify_inputs

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def inputs(tmp_path):
    receipt = json.loads((ROOT / "data/receipts/gen83_12b_dense_forge_receipt.json").read_text())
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
