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


def remap_adapter_keys(sd, have):
    """Remap adapter checkpoint keys against the injected model's real
    param names. Stage-0's adapter was trained under AutoModelForCausalLM,
    whose tree is model.model.layers.* — while AutoModelForImageTextToText
    (needed for the full composite save + processor files) puts the text
    stack at model.model.language_model.*, and the checkpoint stores
    lora_A.weight where injected params are lora_A.<adapter_name>.weight.
    A plain PeftModel.from_pretrained then reports every trained key as
    "missing"/unexpected and silently merges the base unchanged. Remap by
    lookup over both segments and report leftovers so the
    caller can hard-fail instead of producing a no-op merge. (w7Z 2026-12-18)
    """
    new_sd, unmapped = {}, []
    for k, v in sd.items():
        # CausalLM-trained adapter vs composite-class injection differs in
        # two segments: model.model.X -> model.model.language_model.X, and
        # the checkpoint stores lora_A.weight while injected params are
        # lora_A.<adapter_name>.weight. Try every combination, keyed on
        # what actually exists in the model.
        base = k.replace("base_model.model.model.",
                         "base_model.model.model.language_model.", 1)
        hit = None
        for c in (k, base):
            for cand in (c,
                         c.replace(".lora_A.", ".lora_A.default.")
                          .replace(".lora_B.", ".lora_B.default.")):
                if cand in have:
                    hit = cand
                    break
            if hit:
                break
        if hit:
            new_sd[hit] = v
        else:
            unmapped.append(k)
    return new_sd, unmapped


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
    from peft import PeftConfig, get_peft_model
    from peft.utils.save_and_load import (
        load_peft_weights, set_peft_model_state_dict)
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    cfg = json.loads(
        Path(args.adapter, "adapter_config.json").read_text())
    base = args.base or cfg["base_model_name_or_path"]

    # No dtype= on load: a blanket cast rounds integer buffers (PLE hash
    # primes) to bf16 — Joshua #12673. Stored dtypes load as-is.
    model = AutoModelForImageTextToText.from_pretrained(
        base, device_map="cpu", low_cpu_mem_usage=True)

    # Inject the peft wrapper on the composite class, then load checkpoint
    # weights by key remap — PeftModel.from_pretrained drops every key whose
    # prefix doesn't match the composite tree (CausalLM-trained adapters sit
    # one "model." shallower) and merges the base unchanged, silently.
    peft_cfg = PeftConfig.from_pretrained(args.adapter)
    pm = get_peft_model(model, peft_cfg)
    sd = load_peft_weights(args.adapter)
    have = {n for n, _ in pm.named_parameters()}
    have |= {n for n, _ in pm.named_buffers()}
    new_sd, unmapped = remap_adapter_keys(sd, have)
    print(f"adapter keys: {len(sd)}, mapped: {len(new_sd)}, "
          f"unmapped: {len(unmapped)}")
    if unmapped:
        print("UNMAPPED:", unmapped[:20])
        return 1
    from muse_fro import merge_lora

    set_peft_model_state_dict(pm, new_sd)
    merged = merge_lora(pm)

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
