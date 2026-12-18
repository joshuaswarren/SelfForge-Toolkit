#!/usr/bin/env python3
"""Merge a PEFT LoRA adapter into its base on CPU (no GPU needed).

    python3 merge_adapter.py --adapter run/adapter \
        --base /path/to/base-heretic --out run/merged
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from int_tensors import cast_floats_only, restore_integer_tensors

# Non-weight support files a merged dir needs for serving: processor and
# tokenizer configs, chat templates, remote code. Applied identically to
# HF-repo ids (snapshot_download allow_patterns) and local dirs (walk
# filter) — w71 review: a local base checkout also holds .bin/.gguf
# shards, .git, .cache that must NOT be copied.
SUPPORT_PATTERNS = ["*.json", "*.py", "*.jinja", "*.model", "*.txt",
                    "tokenizer-compat/*"]
SUPPORT_SKIP = {"config.json", "generation_config.json",
                "model.safetensors.index.json",
                "pytorch_model.bin.index.json"}
SUPPORT_SKIP_DIRS = {".git", ".cache"}


def _is_support(rel: Path) -> bool:
    if rel.name in SUPPORT_SKIP or rel.name.endswith(".safetensors"):
        return False
    if any(part in SUPPORT_SKIP_DIRS for part in rel.parts):
        return False
    return any(fnmatch.fnmatch(rel.as_posix(), pat)
               for pat in SUPPORT_PATTERNS)


def copy_base_support_files(base: str, out: Path) -> int:
    """Copy non-weight support files from `base` (HF repo id or local
    dir) into `out`, never overwriting files already present."""
    base_path = Path(base)
    if base_path.is_dir():
        src = base_path
    else:
        from huggingface_hub import snapshot_download
        src = Path(snapshot_download(str(base),
                                     allow_patterns=SUPPORT_PATTERNS))
    copied = 0
    for f in src.rglob("*"):
        if not f.is_file():
            continue
        rel = f.relative_to(src)
        if not _is_support(rel):
            continue
        dest = out / rel
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dest)
        copied += 1
    return copied


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--base", default=None,
                    help="base model dir; default reads adapter_config.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    cfg = json.loads(
        Path(args.adapter, "adapter_config.json").read_text())
    base = args.base or cfg["base_model_name_or_path"]

    # No dtype= on load: a blanket cast rounds integer buffers (PLE hash
    # primes) to bf16 — Joshua #12673. Stored dtypes load as-is.
    model = AutoModelForImageTextToText.from_pretrained(
        base, device_map="cpu", low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, args.adapter)
    merged = model.merge_and_unload()

    # Normalize float weights to bf16 without ever touching ints.
    cast_floats_only(merged, torch.bfloat16)
    fixed = restore_integer_tensors(merged, base)
    if fixed:
        print(f"restored {fixed} integer tensors bit-exact")

    out = Path(args.out)
    merged.save_pretrained(out)
    try:
        AutoTokenizer.from_pretrained(base).save_pretrained(out)
    except (ValueError, OSError):
        # root config needs remote code (Qwen4Tokenizer auto_map);
        # the stock TokenizersBackend config lives in tokenizer-compat/
        AutoTokenizer.from_pretrained(base, subfolder="tokenizer-compat").save_pretrained(out)

    # A merged dir must be self-contained for serving: save_pretrained only
    # writes weights + config/generation/index, and the tokenizer call only
    # writes tokenizer files. The image/video processor configs and remote
    # code stay behind — vllm then dies building the processor (run5's postrun
    # hit exactly this: no preprocessor_config.json). Copy every non-weight
    # support file from base; never overwrite what was just written.
    try:
        copied = copy_base_support_files(str(base), out)
        if copied:
            print(f"copied {copied} base support files into merged")
    except Exception as e:
        print(f"warn: base support-file copy failed ({e}) — merged dir may "
              "be missing processor configs")
    print(f"merged -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
