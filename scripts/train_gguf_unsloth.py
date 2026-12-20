#!/usr/bin/env python3
"""SelfForge-35B LoRA trained directly on a Qwen4 GGUF — consumer NVIDIA GPUs.

Unsloth keeps the GGUF blocks packed and frozen and trains a LoRA on the
attention and Gated DeltaNet projections only (`--lora-mode attention`
trims that to the rank-32 full-attention recipe of workbook #125).
With offload_layers="auto"
the layers that do not fit in VRAM stream from system RAM, then the SSD.
Unsloth documents UD-Q4_K_XL at 8 GB VRAM + 32 GB RAM; see
docs/gguf-training.md for what is and is not verified here.

This is Unsloth's Qwen4 GGUF recipe
(https://unsloth.ai/docs/models/qwen4/train) wired to the toolkit's corpus
formats. Writes OUT/adapter (PEFT safetensors) and OUT/lora-gguf (Q8_0
llama.cpp adapter, served with `--lora` on the same GGUF it trained on).

Usage:
    python3 train_gguf_unsloth.py \
        --corpus data/run/train.jsonl \
        --out runs/selfforge-35b-gguf \
        --max-steps 30        # smoke run first; drop it for full epochs
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from prepare_corpus import row_to_messages
from train_qlora import load_rows, log

LORA_MODES = ("all", "attention")
# Workbook #125: rank-32 LoRA on the full-attention projections only.
ATTENTION_LORA = (32, 64)
ALL_LORA = (16, 16)


def lora_target_modules(mode: str) -> list[str]:
    """`attention` touches only the full-attention projections — the Gated
    DeltaNet blocks carry in_proj_*/out_proj, never q/k/v/o_proj, so this
    set cannot reach them (workbook #125). `all` is the original
    attention + DeltaNet target set."""
    if mode == "attention":
        return ["q_proj", "k_proj", "v_proj", "o_proj"]
    if mode == "all":
        return ["q_proj", "k_proj", "v_proj", "o_proj",
                "in_proj_qkv", "in_proj_z", "out_proj"]
    raise ValueError(f"unknown --lora-mode {mode}")


def resolve_lora(mode: str, r: int | None, alpha: int | None) -> tuple[list[str], int, int]:
    """The attention mode is the rank-32 recipe outright: unset flags take
    (32, 64); explicit drift is refused, like the other workbook presets."""
    targets = lora_target_modules(mode)
    default_r, default_alpha = ATTENTION_LORA if mode == "attention" else ALL_LORA
    r = default_r if r is None else r
    alpha = default_alpha if alpha is None else alpha
    if mode == "attention" and (r, alpha) != ATTENTION_LORA:
        raise ValueError("--lora-mode attention is the rank-32 recipe: it takes "
                         "--lora-r 32 --lora-alpha 64 (or neither)")
    return targets, r, alpha


def encode_rows(rows: list[dict], tokenizer, max_len: int) -> list[dict]:
    """Token ids per conversation, through the GGUF's own chat template.

    A conversation longer than max_len is dropped whole, never truncated:
    a cut assistant turn is a wrong training target.
    """
    out = []
    for row in rows:
        msgs = row_to_messages(row)
        if not msgs or len(msgs) < 2:
            continue
        ids = tokenizer.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=False,
            return_dict=True, return_tensors="pt")["input_ids"][0].tolist()
        if 0 < len(ids) <= max_len:
            out.append({"input_ids": ids})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/Qwen4-35B-A3B-GGUF",
                    help="HF repo or local dir that holds the GGUF")
    ap.add_argument(
        "--gguf-file",
        default="UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        help="first shard, relative to --model; later shards load with it")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1,
                    help="stop after N optimizer steps (overrides --epochs)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-mode", choices=LORA_MODES, default="all",
                    help="attention: rank-32 LoRA on the full-attention projections only "
                         "(workbook #125); all: attention + DeltaNet (default)")
    ap.add_argument("--lora-r", type=int, default=None)
    ap.add_argument("--lora-alpha", type=int, default=None)
    ap.add_argument("--seed", type=int, default=10815)
    args = ap.parse_args(argv)
    targets, lora_r, lora_alpha = resolve_lora(args.lora_mode, args.lora_r, args.lora_alpha)

    rows = load_rows(Path(args.corpus))
    if not rows:
        log("empty corpus; aborting before the model download")
        return 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log(f"run dir {out}")

    from unsloth import FastLanguageModel  # Unsloth must load before trl
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    model, tok = FastLanguageModel.from_pretrained(
        model_name=args.model,
        gguf_file=args.gguf_file,
        gguf_packed=True,        # keep the GGUF blocks packed, no 16-bit copy
        offload_layers="auto",   # VRAM first, then system RAM, then the SSD
        max_seq_length=args.seq_len,
    )

    data = encode_rows(rows, tok, args.seq_len)
    log(f"{len(data)}/{len(rows)} conversations fit {args.seq_len} tokens")
    if not data:
        log("no usable rows; raise --seq-len or check the corpus")
        return 1

    # Routed experts, vision tower and engram table carry no LoRA in any
    # mode and stay frozen.
    log(f"LoRA mode {args.lora_mode}: r={lora_r} alpha={lora_alpha} on {targets}")
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_r,
        target_modules=targets,
        lora_alpha=lora_alpha,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )
    model.print_trainable_parameters()

    SFTTrainer(
        model=model,
        processing_class=tok,
        train_dataset=Dataset.from_list(data),
        args=SFTConfig(
            output_dir=str(out / "trainer"),
            max_length=args.seq_len,
            packing=False,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            warmup_steps=5,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            optim="adamw_8bit",
            weight_decay=0.001,
            logging_steps=1,
            seed=args.seed,
            report_to="none",
        ),
    ).train()

    # Safetensors first: a failed GGUF conversion must not cost the run.
    adapter_dir = out / "adapter"
    model.save_pretrained(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))
    log(f"adapter saved to {adapter_dir}")

    gguf_dir = out / "lora-gguf"
    model.save_pretrained_gguf(str(gguf_dir), tok, save_method="lora",
                               quantization_method="q8_0")
    log(f"llama.cpp LoRA adapter saved to {gguf_dir}")
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
