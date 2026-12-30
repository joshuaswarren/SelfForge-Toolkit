#!/usr/bin/env python3
"""SelfForge NF4 QLoRA SFT. For the production five-domain recipe:
    python scripts/train_qlora.py --model SelfForge-35B --five-domain colab-a100 \\
        --corpus train.jsonl --out run --dry-run

Loads the base in 4-bit NF4 (bitsandbytes), attaches a rank-64 (production: 32)
LoRA to full-attention projections in hybrid models by default (vision,
MTP and recurrent blocks stay frozen), trains on supervised chat rows or
a fresh multi-turn RLVR task stream, and writes a PEFT adapter.

Tested shape: ~11-14 GiB VRAM for seq_len 2048, batch 1, grad-accum 8.

Usage:
    python3 train_qlora.py \
        --model /path/to/base-heretic \
        --corpus /path/to/corpus          # dir of shard-*.jsonl or one .jsonl
        --out /path/to/run
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lora_target_scope import LORA_MODES, peft_targets, target_regex  # noqa: E402

_LEGACY_LORA_TARGETS = (
    r"model\.language_model\..*\."
    r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|"
    r"in_proj_a|in_proj_b|in_proj_qkv|in_proj_z|out_proj)$"
)


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def load_rows(corpus: Path) -> list[dict]:
    if corpus.is_file():
        files = [corpus]
    else:
        files = sorted(corpus.glob("*.jsonl"))
    rows = []
    for f in files:
        with open(f) as fh:
            for n, line in enumerate(fh, 1):
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except ValueError as e:  # its own "line 1" counts within this line
                        raise ValueError(f"{f}: line {n} is not JSON: {e}") from e
    log(f"{len(rows)} rows from {corpus}")
    return rows


def _tool_context(row):
    return {"tools": row["tools"]} if "tools" in row else {}


def to_sft(rows: list[dict], tokenizer, delight: bool = False) -> list[dict]:
    """Render each row to one training text via the model's chat template.

    Accepted row shapes:
      {"messages": [...], "chosen": [...], "rejected": [...]} (contrastive)
      {"messages": [...]}                                  (plain SFT)
      {"prompt": str, "response": str}                     (flat pair)

    With delight=True, contrastive rows emit BOTH candidates carrying an
    `adv` column (+1 chosen / -1 rejected) for the Delightful-Policy-
    Gradient trainer.
    """
    out = []
    for r in rows:
        if "messages" in r:
            msgs = list(r["messages"])
            if delight and "rejected" in r:
                for cand, a in ((r["chosen"], 1.0), (r["rejected"], -1.0)):
                    out.append({"text": tokenizer.apply_chat_template(
                        msgs + list(cand), tokenize=False,
                        add_generation_prompt=False, **_tool_context(r)), "adv": a})
            else:
                out.append({"text": tokenizer.apply_chat_template(
                    msgs + list(r.get("chosen", [])), tokenize=False,
                    add_generation_prompt=False, **_tool_context(r)), "adv": 1.0})
        elif "prompt" in r and "response" in r:
            msgs = [{"role": "user", "content": r["prompt"]},
                    {"role": "assistant", "content": r["response"]}]
            out.append({"text": tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False),
                "adv": 1.0})
    return out


_GEMMA_EMPTY_THOUGHT = "<|channel>thought\n<channel|>"


def answer_only(rows: list[dict], tokenizer, seq_len: int) -> list[dict]:
    """Keep the exact generation context and supervise only the final assistant turn."""
    out = []
    for n, r in enumerate(rows):
        msgs = r["messages"]
        if not msgs or msgs[-1]["role"] != "assistant":
            raise SystemExit(f"row {n}: --answer-only needs a final assistant turn")
        tools = _tool_context(r)
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, **tools)
        prompt = tokenizer.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True, **tools)
        # Gemma 4 emits this block only at generation time. Keep it masked, not in the answer.
        prefix = prompt if text.startswith(prompt) else prompt.removesuffix(_GEMMA_EMPTY_THOUGHT)
        if not text.startswith(prefix) or len(text) == len(prefix):
            raise SystemExit(f"row {n}: cannot isolate --answer-only completion in chat template")

        # Tokenize separately so a boundary merge cannot shorten the prompt. The template owns BOS.
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        completion_ids = tokenizer(text[len(prefix):], add_special_tokens=False)["input_ids"]
        input_ids = prompt_ids + completion_ids
        if len(input_ids) > seq_len:
            raise SystemExit(f"row {n}: {len(input_ids)} tokens, over --seq-len {seq_len}")
        out.append({"input_ids": input_ids, "labels": [-100] * len(prompt_ids) + completion_ids})
    return out


def load_nf4(base, *, revision=None):
    """Use the same checkpoint placement for replay, SFT and evaluation."""
    import torch
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig
    from five_domain_recipe import MODELS

    device_map = {"": 0}
    tables = []
    if base == MODELS["SelfForge-35B"]["model"]:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(base, revision=revision)
        with torch.device("meta"):
            skeleton = AutoModelForImageTextToText.from_config(config, dtype=torch.bfloat16)
        # Qwen4 does the lookup on the table's device. Leave it unmapped (CPU):
        # an explicit CPU offload hook would page all 38 GiB back in on forward.
        keys = skeleton.state_dict().keys()
        tables = [key for key in keys if key.endswith(".ple.ple_embedding.ngram_embedding.weight")]
        if not tables:
            raise ValueError("missing Qwen4 ngram table; refusing all-GPU load")
        device_map = dict.fromkeys(keys - set(tables), 0)

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        base, revision=revision, quantization_config=bnb,
        attn_implementation="sdpa", dtype=torch.bfloat16,
        device_map=device_map)
    if tables:
        for name in tables:
            table = model.get_parameter(name)
            if table.device.type != "cpu":
                raise ValueError(f"expected CPU ngram table: {name}")
            table.requires_grad_(False)
        # Single-device maps don't install dispatch hooks. Prevent Trainer.to(cuda).
        model.hf_device_map = device_map
    return model


def add_post_merge_options(parser):
    parser.add_argument("--champion-adapter", help="prior PEFT directory in the three-class worker payload")
    parser.add_argument("--post-merge", action=argparse.BooleanOptionalAction,
                        help="compare merges at five-domain eval (default: on with --champion-adapter)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--five-domain", metavar="PROFILE",
                    help="colab-a100 or cloudrift-96gb; --model names the SelfForge family")
    ap.add_argument("--dry-run", action="store_true", help="check five-domain corpus and print launch plan")
    add_post_merge_options(ap)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--lora-mode", choices=LORA_MODES, default="auto",
                    help="auto scopes hybrid models to full attention; all selects the legacy policy")
    ap.add_argument("--online-rlvr", action="store_true",
                    help="train on live, verified retries; corpus rows need prompt and answer")
    ap.add_argument("--rlvr-train", nargs="+", metavar="PATH",
                    help="screen --corpus inference pairs (prompt/response) against these training shards before sampling")
    ap.add_argument("--rlvr-steps", type=int, default=32, help="number of fresh rollout groups")
    ap.add_argument("--rlvr-group-size", type=int, default=4, help="episodes per prompt and update")
    ap.add_argument("--rlvr-turns", type=int, default=3, help="maximum assistant turns per episode")
    ap.add_argument("--rlvr-turn-tokens", type=int, default=256, help="generation budget per assistant turn")
    ap.add_argument("--merge", action="store_true",
                    help="also write a merged BF16 checkpoint under OUT/merged")
    ap.add_argument("--seed", type=int, default=10815)
    ap.add_argument("--answer-only", action="store_true",
                    help="loss on the final assistant turn only; refuses a "
                    "row longer than --seq-len")
    # Overfit guard (scripts/sft_overfit_guard.py): Gen-5 run 5 hit 97%
    # token accuracy on a zero-replay corpus and forgot general coding —
    # canary 13/50, OptBench 0/240. --no-overfit-guard restores run-5
    # behavior; the guard is on by default.
    ap.add_argument("--token-acc-cap", type=float, default=0.95,
                    help="early-stop when every log in the last "
                    "--acc-cap-window shows token accuracy >= this")
    ap.add_argument("--acc-cap-window", type=int, default=3)
    ap.add_argument("--replay-drift", type=float, default=0.25,
                    help="early-stop when replay-probe NLL rises more than "
                    "this fraction over its epoch-0 baseline (forgetting "
                    "signature); needs replay-tagged rows in the corpus")
    ap.add_argument("--probe-rows", type=int, default=8)
    ap.add_argument("--no-overfit-guard", action="store_true",
                    help="disable the token-acc cap and replay-drift "
                    "early-stop probes")
    from delight import add_delight_args
    from full_vocab_opd import add_opd_args
    add_delight_args(ap)
    add_opd_args(ap)
    args = ap.parse_args()
    if args.rlvr_train and not args.online_rlvr:
        ap.error("--rlvr-train requires --online-rlvr")
    if not args.five_domain and (args.champion_adapter is not None or args.post_merge is not None):
        ap.error("post-merge evaluation requires --five-domain")
    recipe = rows = None
    plan = {}
    if args.five_domain is not None:
        import five_domain_recipe as recipe
        try:
            rows, plan = recipe.configure(args)
        except (ValueError, OSError) as error:
            print(json.dumps({"refused": str(error)}))
            return 44
        if args.dry_run:
            print(json.dumps(plan))
            return 0
    elif args.dry_run:
        ap.error("--dry-run requires --five-domain")
    if args.opd and not args.opd_teacher_packets:
        ap.error("--opd requires --opd-teacher-packets (pre-transported .sfopd hidden states)")
    if args.answer_only and (args.opd or args.delight_gate):
        ap.error("--answer-only is plain SFT; it does not combine with --opd or --delight-gate")
    if args.online_rlvr:
        if args.answer_only or args.opd or args.delight_gate:
            ap.error("--online-rlvr is a separate training objective from SFT, OPD and DELIGHT")
        from online_rlvr import OnlineRLVRConfig, TracePool, parse_tasks, train_online
        try:
            online_cfg = OnlineRLVRConfig(
                steps=args.rlvr_steps, group_size=args.rlvr_group_size, max_turns=args.rlvr_turns,
                max_new_tokens=args.rlvr_turn_tokens, max_seq_len=args.seq_len, lr=args.lr, seed=args.seed,
            )
            tasks = (TracePool(args.corpus, args.rlvr_train) if args.rlvr_train
                     else parse_tasks(load_rows(Path(args.corpus))))
        except (OSError, ValueError) as error:
            ap.error(str(error))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=recipe is None)
    log(f"run dir {out}")

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    if recipe:
        recipe.check_device(torch.cuda.get_device_properties(0), args.five_domain)

    # Models whose root tokenizer config points at custom code (e.g.
    # Qwen4-35B-A3B's Qwen4Tokenizer auto_map, which needs
    # trust_remote_code) ship a stock TokenizersBackend config under
    # tokenizer-compat/ -- fall back to it rather than executing remote code.
    try:
        tok = AutoTokenizer.from_pretrained(args.model)
    except (ValueError, OSError):
        tok = AutoTokenizer.from_pretrained(args.model, subfolder="tokenizer-compat")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = load_nf4(args.model)
    model.config.use_cache = False

    if recipe or args.online_rlvr:
        torch.manual_seed(args.seed)  # Trainer seeds too late for LoRA initialization.
    if recipe:
        plan["targets"] = recipe.targets(model, plan["family"])
        targets = target_regex(plan["targets"])
    else:
        targets = peft_targets(model, args.lora_mode, _LEGACY_LORA_TARGETS)
    lora = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha,
        lora_dropout=0.0 if args.online_rlvr else plan.get("lora_dropout", 0.05),
        target_modules=targets,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    if recipe:
        recipe.verify_trainables(model, plan["targets"])
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    if args.online_rlvr:
        report = train_online(model, tok, tasks, online_cfg)
        if "trace_audit" in report:
            log(json.dumps(report["trace_audit"]))
        (out / "rlvr_receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        return _save_outputs(args, out, model, tok)

    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    if rows is None:
        rows = load_rows(Path(args.corpus))
    teacher_head = None

    from transformers import TrainerCallback
    from sft_overfit_guard import acc_value, is_replay

    callbacks = []

    if not args.no_overfit_guard and args.token_acc_cap:
        window = args.acc_cap_window

        class _AccCap(TrainerCallback):
            """Stop when token accuracy saturates — the memorization
            signature that preceded Gen-5's catastrophic forgetting."""

            def __init__(self):
                self.tail = []

            def on_log(self, args_, state, control, logs=None, **kw):
                acc = acc_value(logs or {})
                if acc is None:
                    return
                self.tail = (self.tail + [acc])[-window:]
                if len(self.tail) == window and min(self.tail) >= args.token_acc_cap:
                    log(f"early-stop: token accuracy >= {args.token_acc_cap} "
                        f"for {window} consecutive logs (last {acc:.3f})")
                    control.should_training_stop = True
                    control.should_save = True

        callbacks.append(_AccCap())

    probe_enc = []
    if not args.no_overfit_guard:
        replay_rows = [r for r in rows if is_replay(r)]
        if replay_rows:
            for r in replay_rows[:args.probe_rows]:
                text = tok.apply_chat_template(
                    r["messages"], tokenize=False, add_generation_prompt=False, **_tool_context(r))
                probe_enc.append(
                    tok(text, return_tensors="pt", truncation=True,
                        max_length=args.seq_len, add_special_tokens=False))
        else:
            log("overfit-guard: no replay rows in corpus — "
                "replay-drift probe disabled (the check-corpus gate is "
                "the fix; rerun prepare_corpus with replay data)")

    if probe_enc:
        drift_tol = args.replay_drift

        class _ReplayDrift(TrainerCallback):
            """Canary early-stop: NLL on held-aside replay rows. If the
            adapter is forgetting general-domain text, replay NLL climbs
            while train loss still falls — stop before it collapses."""

            def __init__(self):
                self.baseline = None

            def on_epoch_end(self, args_, state, control, model=None, **kw):
                dev = next(model.parameters()).device
                was_training = model.training
                model.eval()
                total = 0.0
                with torch.no_grad():
                    for e in probe_enc:
                        ids = e["input_ids"].to(dev)
                        total += model(input_ids=ids, labels=ids).loss.item()
                if was_training:
                    model.train()
                nll = total / len(probe_enc)
                if self.baseline is None:
                    self.baseline = nll
                    log(f"replay-probe baseline NLL {nll:.3f}")
                    return
                drift = nll / self.baseline - 1.0
                log(f"replay-probe NLL {nll:.3f} (drift {drift:+.1%})")
                if drift > drift_tol:
                    log(f"early-stop: replay drift {drift:+.1%} exceeds "
                        f"{drift_tol:.0%} — forgetting detected")
                    control.should_training_stop = True
                    control.should_save = True

        callbacks.append(_ReplayDrift())
    if args.delight_gate or args.opd:
        # Contrastive rows become paired rollouts: chosen adv=+1,
        # rejected adv=-1. When --opd is enabled with --opd-teacher-packets,
        # pair tokenized rows with lazy .sfopd packets (keeping bf16 compact).
        rendered = to_sft(rows, tok, delight=args.delight_gate)
        feats = []
        for r in rendered:
            enc = tok(r["text"], truncation=True, max_length=args.seq_len)
            feats.append({
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
                "labels": list(enc["input_ids"]),
                "adv": r["adv"],
            })

        if args.opd:
            from full_vocab_opd import (
                OPDPacketDataset,
                load_frozen_teacher_head,
            )

            teacher_head_ref = None
            if args.opd_teacher_head:
                w_t, b_t, teacher_head_ref = load_frozen_teacher_head(
                    Path(args.opd_teacher_head)
                )
                teacher_head = (w_t, b_t)
            pkt_path = Path(args.opd_teacher_packets)
            packet_files = (
                [pkt_path] if pkt_path.is_file() else sorted(pkt_path.glob("*.sfopd"))
            )
            data = OPDPacketDataset(
                feats, packet_files, expected_head_ref=teacher_head_ref
            )
        else:
            data = Dataset.from_list(feats)
    elif args.answer_only:
        data = Dataset.from_list(answer_only(rows, tok, args.seq_len))
    else:
        data = Dataset.from_list(to_sft(rows, tok))
    if not len(data):
        log("no usable rows; aborting")
        return 1

    cfg = SFTConfig(
        output_dir=str(out / "trainer"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        lr_scheduler_type="cosine",
        warmup_steps=37,
        logging_steps=10,
        logging_nan_inf_filter=False,  # Preserve non-finite steps for the pre-export loss gate.
        save_strategy="epoch",
        bf16=True,
        max_length=args.seq_len,
        packing=False,
        report_to=[],
        seed=args.seed,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
    )
    if args.opd:
        from delight import config_from_args
        from full_vocab_opd import (
            OPDPadCollator,
            extract_lm_head,
            full_vocab_opd_trainer_cls,
            opd_config_from_args,
        )
        cfg.remove_unused_columns = False
        if teacher_head is None:
            w_base, b_base = extract_lm_head(model)
            teacher_head = (
                w_base.detach().clone(),
                b_base.detach().clone() if b_base is not None else None,
            )
        opd_cfg = opd_config_from_args(args)
        dg_cfg = config_from_args(args) if args.delight_gate else None
        FullVocabOPDTrainer = full_vocab_opd_trainer_cls()
        trainer = FullVocabOPDTrainer(
            opd=opd_cfg,
            teacher_lm_head=teacher_head,
            delight=dg_cfg,
            model=model,
            args=cfg,
            train_dataset=data,
            data_collator=OPDPadCollator(tok.pad_token_id),
            processing_class=tok,
            callbacks=callbacks,
        )
        log(
            f"full-vocab OPD ON: div={opd_cfg.divergence} C={opd_cfg.token_chunk_size} "
            f"B={opd_cfg.vocab_tile_size} tile_proj={opd_cfg.tile_projection} "
            f"delight_gate={args.delight_gate}"
        )
    elif args.delight_gate:
        from delight import (PadCollator, config_from_args,
                             delight_trainer_cls)
        cfg.remove_unused_columns = False   # `adv` must reach the collator
        DelightTrainer = delight_trainer_cls()
        trainer = DelightTrainer(
            delight=config_from_args(args),
            model=model, args=cfg, train_dataset=data,
            data_collator=PadCollator(tok.pad_token_id),
            processing_class=tok, callbacks=callbacks)
        log(f"delight gate ON: eta={args.delight_eta} "
            f"filter={args.delight_filter}")
    else:
        trainer = SFTTrainer(model=model, args=cfg, train_dataset=data,
                             processing_class=tok, callbacks=callbacks)
    result = trainer.train()
    if recipe:
        recipe.verify_trainables(model, plan["targets"])
        plan.update(recipe.verify_run(trainer, result.training_loss))
    status = _save_outputs(args, out, model, tok)
    if plan:
        (out / "train_receipt.json").write_text(json.dumps(plan, indent=2) + "\n")
    return status


def _save_outputs(args, out, model, tok):
    adapter_dir = out / "adapter"
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)
    log(f"adapter saved to {adapter_dir}")

    if args.merge:
        import torch

        log("merging adapter into BF16 weights (uses host RAM, not VRAM)")
        from muse_fro import is_muse_30b, merge_lora

        if is_muse_30b(model.config):
            from peft import PeftModel
            from transformers import AutoModelForImageTextToText

            # The NF4 storage cannot hold the projected matrix. Merge on its original dense CPU base.
            dense = AutoModelForImageTextToText.from_pretrained(args.model, device_map="cpu", dtype="auto")
            model = PeftModel.from_pretrained(dense, adapter_dir)
        merged = merge_lora(model)
        # The bf16 dtype cast on load also rounded any integer buffers
        # (PLE hash primes) — restore them bit-exact from the source.
        from int_tensors import cast_floats_only, restore_integer_tensors
        cast_floats_only(merged, torch.bfloat16)
        fixed = restore_integer_tensors(merged, Path(args.model))
        if fixed:
            log(f"restored {fixed} integer tensors bit-exact")
        merged_dir = out / "merged"
        merged.save_pretrained(merged_dir)
        tok.save_pretrained(merged_dir)
        log(f"merged checkpoint saved to {merged_dir}")

    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
