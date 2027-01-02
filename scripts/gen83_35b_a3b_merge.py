#!/usr/bin/env python3
"""Verify the Gen-8.3 35B-A3B checkpoint and fuse its LoRA into the pinned BF16 base.

The 35B snapshot is 105.84 GiB - too big to hold twice in the Mac Studio's
128 GiB of unified memory - so the fuse streams shard by shard: mmap each base
shard read-only, add the PEFT LoRA delta to the touched projections, and write
the output shard before opening the next one. The per-tensor math replicates
PEFT 0.22.0 ``merge_and_unload(safe_merge=True)`` for vanilla Linear LoRA
exactly (``W += (B @ A) * (alpha / r)``, delta cast to the weight dtype before
the add, finiteness checked on the copy) and
``tests/test_gen83_35b_a3b_quant.py`` proves that bit-exact against a real PEFT
merge on a synthetic qwen4_moe fixture.
"""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

ADAPTER_PREFIX = "base_model.model."
ADAPTER_INPUTS = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
)


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_forge_receipt(receipt: dict) -> str:
    """Validate a Gen-8.3 35B-A3B Forge receipt and return its adapter SHA-256."""
    if not isinstance(receipt, dict):
        raise ValueError("expected a successful Gen-8.3 35B-A3B Forge receipt")
    forge_job = receipt.get("forge_job")
    if (
        receipt.get("schema") != "selfforge-gen83-35b-a3b-forge-run/1"
        or receipt.get("family") != "35B-A3B"
        or receipt.get("generation") != "8.3"
        or not isinstance(forge_job, dict)
        or forge_job.get("state") != "succeeded"
    ):
        raise ValueError("expected a successful Gen-8.3 35B-A3B Forge receipt")
    forge_job_id = receipt.get("forge_job_id")
    if not isinstance(forge_job_id, str) or not forge_job_id.strip():
        raise ValueError("invalid forge_job_id in Forge receipt")
    if not isinstance(receipt.get("base_model"), dict):
        raise ValueError("invalid base_model in Forge receipt")
    checkpoint = receipt.get("checkpoint")
    if not isinstance(checkpoint, dict):
        raise ValueError("invalid checkpoint in Forge receipt")
    files_sha = checkpoint.get("files_sha256")
    if not isinstance(files_sha, dict):
        raise ValueError("invalid files_sha256 in Forge receipt")
    adapter_sha = checkpoint.get("adapter_model_safetensors_sha256")
    if not isinstance(adapter_sha, str) or not SHA256_RE.fullmatch(adapter_sha):
        raise ValueError("invalid adapter_model_safetensors_sha256 in Forge receipt")
    if files_sha.get("adapter/adapter_model.safetensors") != adapter_sha:
        raise ValueError("inconsistent adapter hashes in Forge receipt")
    return adapter_sha


def verify_checkpoint_files(receipt: dict, adapter: Path) -> None:
    """Verify every adapter file used to build the fused checkpoint."""
    verify_forge_receipt(receipt)
    files_sha = receipt["checkpoint"]["files_sha256"]
    for name in ADAPTER_INPUTS:
        expected = files_sha.get(f"adapter/{name}")
        if not isinstance(expected, str) or not SHA256_RE.fullmatch(expected):
            raise ValueError(f"missing or invalid checkpoint digest: {name}")
        if sha256(adapter / name) != expected:
            raise ValueError(f"checkpoint hash mismatch: {name}")


def verify_inputs(receipt: dict, base: Path, adapter: Path) -> None:
    verify_checkpoint_files(receipt, adapter)
    if sha256(base / "config.json") != receipt["base_model"].get("config_sha256"):
        raise ValueError("base config differs from the pinned snapshot")


def load_adapter(adapter: Path) -> tuple[dict, dict]:
    """The LoRA tensors grouped by base module path, plus the adapter config.

    Every tensor must be a vanilla ``lora_A``/``lora_B`` pair stored in float32
    (the checkpoint's own dtype); anything else is a variant this fuse does not
    implement and fails closed before any weight is touched.
    """
    import torch
    from safetensors.torch import load_file

    config = json.loads((adapter / "adapter_config.json").read_text())
    if config.get("peft_type") != "LORA" or config.get("use_dora") or config.get("use_rslora"):
        raise ValueError("expected a plain LoRA adapter (no DoRA, no rank-stabilised scaling)")
    if config.get("modules_to_save") or config.get("lora_bias"):
        raise ValueError("adapter variants beyond vanilla LoRA are not fused by this script")
    raw = load_file(adapter / "adapter_model.safetensors")
    modules: dict[str, dict[str, "torch.Tensor"]] = {}
    pattern = re.compile(config["target_modules"])
    for key, tensor in raw.items():
        if not key.startswith(ADAPTER_PREFIX) or not key.endswith(".weight"):
            raise ValueError(f"unexpected adapter tensor: {key}")
        stem = key[len(ADAPTER_PREFIX) : -len(".weight")]
        module, _, side = stem.rpartition(".")
        if side not in ("lora_A", "lora_B"):
            raise ValueError(f"unexpected adapter tensor: {key}")
        if not pattern.fullmatch(module):
            raise ValueError(f"adapter tensor {key} outside the declared target_modules")
        if tensor.dtype != torch.float32:
            raise ValueError(f"adapter tensor {key} must be float32, got {tensor.dtype}")
        modules.setdefault(module, {})["lora_A" if side == "lora_A" else "lora_B"] = tensor
    for module, sides in modules.items():
        if set(sides) != {"lora_A", "lora_B"}:
            raise ValueError(f"incomplete LoRA pair for {module}")
    return modules, config


def target_modules_in_base(modules: dict, index_path: Path) -> None:
    """Fail closed when a target module has no weight in the pinned base."""
    weight_map = json.loads(index_path.read_text())["weight_map"]
    for module in modules:
        key = f"{module}.weight"
        if key not in weight_map:
            raise ValueError(f"target module missing from the base index: {key}")


def merge_streaming(modules: dict, config: dict, base: Path, output: Path) -> int:
    """Stream every base shard into the fused output, applying the LoRA delta.

    Returns the number of modules actually fused. The output keeps the base's
    exact shard layout, so the fused ``model.safetensors.index.json`` is the
    base's own mapping unchanged.
    """
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    scaling = config["lora_alpha"] / config["r"]
    index = json.loads((base / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = index["weight_map"]
    shards: dict[str, list[str]] = {}
    for name, shard in weight_map.items():
        shards.setdefault(shard, []).append(name)

    fused_modules: set[str] = set()
    output.mkdir(exist_ok=False)
    for shard_name, names in shards.items():
        out_tensors = {}
        with safe_open(base / shard_name, framework="pt") as handle:
            for name in names:
                tensor = handle.get_tensor(name)
                module = name[: -len(".weight")]
                pair = modules.get(module)
                if pair is None:
                    out_tensors[name] = tensor
                    continue
                a, b = pair["lora_A"], pair["lora_B"]
                if tuple(tensor.shape) != (b.shape[0], a.shape[1]) or b.shape[1] != a.shape[0]:
                    raise ValueError(f"LoRA shapes do not fit {name}: {tuple(tensor.shape)}")
                delta = b @ a
                delta = delta.mul_(scaling)
                merged = tensor + delta.to(tensor.dtype)
                if not torch.isfinite(merged).all():
                    raise ValueError(f"NaNs detected in the merged weights of {name}")
                out_tensors[name] = merged
                fused_modules.add(module)
        save_file(out_tensors, output / shard_name, metadata={"format": "pt"})
        del out_tensors
    missing = set(modules) - fused_modules
    if missing:
        raise ValueError(f"adapter modules not found in any base shard: {sorted(missing)[:4]}")
    shutil.copyfile(base / "model.safetensors.index.json", output / "model.safetensors.index.json")
    return len(fused_modules)


def _without_remote_code(path: Path) -> dict | None:
    """Drop any ``auto_map`` (trust_remote_code) hook from a copied config.

    The base repo's processor_config.json points AutoProcessor at
    ``processing_qwen4.py``; the trainer never used that route (the compat
    tokenizer ships with the adapter), and the fused checkpoint must load with
    the stock stack only. Returns None when there is nothing to strip.
    """
    data = json.loads(path.read_text())
    removed = {key: data.pop("auto_map") for key in ("auto_map",) if "auto_map" in data}
    for section in ("processor_config", "preprocessor_config", "video_preprocessor_config",
                    "text_config", "vision_config"):
        if isinstance(data.get(section), dict) and "auto_map" in data[section]:
            data[section].pop("auto_map")
            removed[section] = True
    return data if removed else None


def copy_support_files(base: Path, adapter: Path, output: Path) -> None:
    """Config and processor files from the pinned base; tokenizer trio from the
    adapter (what the training run actually tokenized with)."""
    from_base = ["config.json", "generation_config.json", "preprocessor_config.json",
                 "processor_config.json", "video_preprocessor_config.json"]
    from_adapter = ADAPTER_INPUTS[2:]
    for name in from_base:
        if (base / name).is_file():
            stripped = _without_remote_code(base / name)
            if stripped is None:
                shutil.copyfile(base / name, output / name)
            else:
                (output / name).write_text(json.dumps(stripped, indent=2) + "\n")
    for name in from_adapter:
        if not (adapter / name).is_file():
            raise ValueError(f"adapter is missing {name}")
        shutil.copyfile(adapter / name, output / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("receipt", "base", "adapter", "output"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text())
    verify_inputs(receipt, args.base, args.adapter)
    modules, config = load_adapter(args.adapter)
    target_modules_in_base(modules, args.base / "model.safetensors.index.json")
    print(f"Verified {len(modules)} target modules against the pinned base", flush=True)
    fused = merge_streaming(modules, config, args.base, args.output)
    copy_support_files(args.base, args.adapter, args.output)
    print(f"Fused {fused} LoRA modules; checkpoint saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
