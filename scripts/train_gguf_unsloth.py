#!/usr/bin/env python3
"""SelfForge-35B LoRA trained directly on a Qwen4 GGUF — consumer NVIDIA GPUs.

Unsloth keeps the GGUF blocks packed and frozen. The default is the rank-32
full-attention-only LoRA of workbook #125; `--lora-mode all` restores the
legacy attention + Gated DeltaNet recipe.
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
import glob
import json
import math
import re
import sys
from collections.abc import Iterable
from itertools import islice
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gguf_delta_graft import BadInput, check_cache, hf_snapshots, load_release
from lora_target_scope import peft_targets
from prepare_corpus import row_to_messages
from train_qlora import load_rows, log

LORA_MODES = ("all", "attention")
# Workbook #125: rank-32 LoRA on the full-attention projections only.
ATTENTION_LORA = (32, 64)
ALL_LORA = (16, 16)
_CHAT_BATCH_ROWS = 64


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


def _count(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not at least 1")
    return value


def _steps(text: str) -> int:
    # The trainer reads every number below 1 as "no limit", not as "stop".
    return -1 if text == "-1" else _count(text)


def _positive(text: str) -> float:
    value = float(text)
    if not 0 < value < math.inf:  # NaN fails this too
        raise argparse.ArgumentTypeError(f"{text} is not a positive number")
    return value


def _is_message(m) -> bool:
    # A tool call may have no content. Content can also be a list of parts.
    return (isinstance(m, dict) and isinstance(m.get("role"), str)
            and (isinstance(m.get("content"), (str, list))
                 or bool(m.get("tool_calls"))))


def count_conversations(rows: list) -> int:
    """How many rows hold a conversation. A malformed row is a ValueError:
    the chat template would crash on it, but only after the model load."""
    found = 0
    for n, row in enumerate(rows, 1):
        try:
            msgs = row_to_messages(row) or []
            good = all(map(_is_message, msgs))
        except (AttributeError, TypeError):  # not an object, or a field that is null
            good = False
        if not good:
            raise ValueError(f"row {n} is malformed: {json.dumps(row)[:100]}")
        found += len(msgs) >= 2
    return found


def encode_rows(rows: Iterable[dict], tokenizer, max_len: int) -> list[dict]:
    """Token ids per conversation, through the GGUF's own chat template.

    A conversation longer than max_len is dropped whole, never trained
    on as a truncated assistant turn.
    """
    conversations = (msgs for row in rows if (msgs := row_to_messages(row)) and len(msgs) >= 2)
    out = []
    if getattr(tokenizer, "is_fast", False):
        for batch in iter(lambda: list(islice(conversations, _CHAT_BATCH_ROWS)), []):
            # An extra token is enough to detect an oversized conversation.
            # Keep ragged lists: padding or constructing a batch tensor
            # would add work and could change the length filter.
            packed = tokenizer.apply_chat_template(
                batch, tokenize=True, add_generation_prompt=False,
                return_dict=True, padding=False, truncation=True, max_length=max_len + 1,
            )["input_ids"]
            out.extend({"input_ids": ids} for ids in packed if 0 < len(ids) <= max_len)
        return out

    for msgs in conversations:
        ids = tokenizer.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=False,
            return_dict=True, return_tensors="pt")["input_ids"][0].tolist()
        if 0 < len(ids) <= max_len:
            out.append({"input_ids": ids})
    return out


def absent_shards(model: str, gguf_file: str) -> list[str]:
    """The files of `gguf_file` that the local dir `model` does not have. The
    load downloads what a hub cache lacks, but nothing fills a local dir."""
    first = Path(model) / gguf_file
    split = re.fullmatch(r"(.+-)\d{5}-of-(\d{5})\.gguf", first.name)
    names = [first.name] if not split else [
        f"{split[1]}{n:05}-of-{split[2]}.gguf"
        for n in range(1, int(split[2]) + 1)]
    return [name for name in names if not (first.parent / name).is_file()]


def cached_shards(model: str, gguf_file: str) -> list[Path]:
    """The shards of `gguf_file` on this disk: in the local dir `model`, or in
    the hub cache at the revision it last resolved `main` to."""
    root = Path(model)
    if not root.is_dir():
        snapshots = hf_snapshots(model)
        ref = snapshots.parent / "refs" / "main"
        if not ref.is_file():
            return []
        root = snapshots / ref.read_text().strip()
    first = root / gguf_file
    split = re.fullmatch(r"(.+-)\d{5}(-of-\d{5}\.gguf)", first.name)
    if not split:
        return [first] if first.is_file() else []
    return sorted(first.parent.glob(
        glob.escape(split[1]) + "[0-9]" * 5 + glob.escape(split[2])))


def cache_is_current(model: str, gguf_file: str) -> bool:
    """False when a cached shard is not the file published on 2026-12-07 or
    unchanged by it (WB #338). Hashes every shard; uses no network."""
    release = load_release()
    known = Path(gguf_file).name in {Path(f["path"]).name
                                     for f in release["files"]}
    if not known or not (Path(model).is_dir() or model == release["repo"]):
        log(f"cache check: {model} {gguf_file} is not in the table of "
            f"{release['repo']}; not checked")
        return True
    shards = cached_shards(model, gguf_file)
    if not shards:
        log("cache check: no shard on this disk yet")
        return True
    log(f"cache check: hashing {len(shards)} shards, "
        f"{sum(p.stat().st_size for p in shards)} bytes")
    return check_cache(shards, release=release, log=log)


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
    ap.add_argument("--seq-len", type=_count, default=1024)
    ap.add_argument("--epochs", type=_positive, default=1.0)
    ap.add_argument("--max-steps", type=_steps, default=-1,
                    help="stop after N optimizer steps (overrides --epochs); "
                         "-1, the default, is no limit")
    ap.add_argument("--lr", type=_positive, default=2e-4)
    ap.add_argument("--lora-mode", choices=LORA_MODES, default="attention",
                    help="attention: rank-32 full-attention-only LoRA (default, WB #125); "
                         "all: legacy attention + DeltaNet")
    ap.add_argument("--lora-r", type=_count, default=None)
    ap.add_argument("--lora-alpha", type=_count, default=None)
    ap.add_argument("--seed", type=int, default=10815)
    ap.add_argument("--skip-cache-check", action="store_true",
                    help="train without comparing the cached GGUF with the "
                         "published one (docs/wb338-gguf-delta-graft.md)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists() and not out.is_dir():
        ap.error(f"--out {out} is not a directory")
    try:
        targets, lora_r, lora_alpha = resolve_lora(args.lora_mode, args.lora_r, args.lora_alpha)
    except ValueError as e:
        ap.error(str(e))

    # Everything that can be refused without the model is refused before the
    # cache check, which reads 36 GB, and the load.
    try:
        rows = load_rows(Path(args.corpus))
        found = count_conversations(rows)
    except (OSError, ValueError) as e:
        log(f"corpus {args.corpus}: {e}; aborting before the model download")
        return 1
    if not found:
        log("empty corpus; aborting before the model download")
        return 1
    absent = absent_shards(args.model, args.gguf_file) if Path(args.model).is_dir() else []
    if absent:
        log(f"{args.model} does not have {', '.join(absent)}; "
            "aborting before the load")
        return 1
    if not args.skip_cache_check:
        try:
            current = cache_is_current(args.model, args.gguf_file)
        except (BadInput, OSError) as e:
            log(f"cache check failed: {e}")
            return 1
        if not current:
            log("the cached GGUF is not the published one; aborting before "
                "the load (docs/wb338-gguf-delta-graft.md)")
            return 1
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

    # Resolve exact layer paths against the text schedule; a projection
    # suffix alone cannot distinguish a similarly named non-text module.
    if args.lora_mode == "attention":
        targets = peft_targets(model, "attention", "")
    log(f"LoRA mode {args.lora_mode}: r={lora_r} alpha={lora_alpha}")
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
