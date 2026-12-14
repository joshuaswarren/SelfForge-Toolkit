#!/usr/bin/env python3
"""Merge a PEFT LoRA adapter into its base on CPU (no GPU needed).

    python3 merge_adapter.py --adapter run/adapter \
        --base /path/to/base-heretic --out run/merged
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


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

    model = AutoModelForImageTextToText.from_pretrained(
        base, dtype=torch.bfloat16, device_map="cpu",
        low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, args.adapter)
    merged = model.merge_and_unload()

    out = Path(args.out)
    merged.save_pretrained(out)
    AutoTokenizer.from_pretrained(base).save_pretrained(out)
    print(f"merged -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
