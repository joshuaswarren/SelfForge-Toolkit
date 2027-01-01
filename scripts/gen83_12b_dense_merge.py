#!/usr/bin/env python3
"""Verify the Gen-8.3 12B checkpoint and fuse its LoRA into the pinned BF16 base."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_forge_receipt(receipt: dict) -> str:
    """Validate a Gen-8.3 12B-Dense Forge receipt and return its adapter SHA-256."""
    if (
        receipt.get("schema") != "selfforge-gen83-12b-dense-forge-run/1"
        or receipt.get("family") != "12B-Dense"
        or receipt.get("generation") != "8.3"
        or receipt.get("forge_job", {}).get("state") != "succeeded"
    ):
        raise ValueError("expected a successful Gen-8.3 12B-Dense Forge receipt")
    checkpoint = receipt.get("checkpoint", {})
    files_sha = checkpoint.get("files_sha256", {})
    adapter_sha = checkpoint.get("adapter_model_safetensors_sha256")
    if not isinstance(adapter_sha, str) or not SHA256_RE.fullmatch(adapter_sha):
        raise ValueError("invalid adapter_model_safetensors_sha256 in Forge receipt")
    if files_sha.get("adapter/adapter_model.safetensors") != adapter_sha:
        raise ValueError("inconsistent adapter hashes in Forge receipt")
    return adapter_sha


def verify_inputs(receipt: dict, base: Path, adapter: Path) -> None:
    verify_forge_receipt(receipt)
    if sha256(base / "config.json") != receipt["base_model"]["config_sha256"]:
        raise ValueError("base config differs from the pinned snapshot")
    checkpoint = receipt["checkpoint"]
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        expected = checkpoint["files_sha256"][f"adapter/{name}"]
        if sha256(adapter / name) != expected:
            raise ValueError(f"checkpoint hash mismatch: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("receipt", "base", "adapter", "output"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text())
    verify_inputs(receipt, args.base, args.adapter)
    args.output.mkdir(exist_ok=False)

    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import Gemma4UnifiedForConditionalGeneration

    torch.set_num_threads(4)
    model = Gemma4UnifiedForConditionalGeneration.from_pretrained(
        args.base, dtype=torch.bfloat16, local_files_only=True,
    )
    peft_model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True)
    expected = load_file(args.adapter / "adapter_model.safetensors")
    loaded = get_peft_model_state_dict(peft_model)
    if expected.keys() != loaded.keys() or not all(
        torch.equal(tensor, loaded[name]) for name, tensor in expected.items()
    ):
        raise ValueError("adapter tensors did not load exactly into the base")
    print(f"Verified {len(loaded)} loaded adapter tensors", flush=True)
    del expected, loaded
    merged = peft_model.merge_and_unload(safe_merge=True)
    merged.save_pretrained(args.output, max_shard_size="4GB")
    # Preserve the exact base tokenizer, chat template and processor files.
    for name in (
        "chat_template.jinja", "processor_config.json", "tokenizer.json", "tokenizer_config.json",
    ):
        shutil.copyfile(args.base / name, args.output / name)
    print(f"Fused checkpoint saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
