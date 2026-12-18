#!/usr/bin/env python3
"""Merge a PEFT LoRA adapter into its base on CPU (no GPU needed).

    python3 merge_adapter.py --adapter run/adapter \
        --base /path/to/base-heretic --out run/merged
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from int_tensors import cast_floats_only, restore_integer_tensors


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
    import shutil
    from huggingface_hub import snapshot_download
    support = ["*.json", "*.py", "*.jinja", "*.model", "*.txt",
               "tokenizer-compat/*"]
    skip = {"config.json", "generation_config.json",
            "model.safetensors.index.json"}
    try:
        base_path = Path(base) if isinstance(base, (str, Path)) else None
        if base_path is not None and base_path.is_dir():
            src = base_path
        else:
            src = Path(snapshot_download(
                base if isinstance(base, str) else str(base),
                allow_patterns=support))
        copied = 0
        for f in src.rglob("*"):
            if not f.is_file() or f.name in skip or f.name.endswith(
                    ".safetensors"):
                continue
            rel = f.relative_to(src)
            dest = out / rel
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)
            copied += 1
        if copied:
            print(f"copied {copied} base support files into merged")
    except Exception as e:
        print(f"warn: base support-file copy failed ({e}) — merged dir may "
              "be missing processor configs")
    print(f"merged -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
