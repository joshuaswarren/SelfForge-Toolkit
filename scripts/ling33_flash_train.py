#!/usr/bin/env python3
"""Text LoRA-NPO for a local, materialized BF16 Ling-3.3-flash checkpoint.

Inputs are disjoint JSONL examples {id, prompt_ids, completion_ids}; include
any desired end-of-turn token in completion_ids. No model/processor downloads.
Use operator-reviewed upstream model code and a CUDA-only Accelerate device
map (JSON). This is not the public FP8 inference checkpoint: prepare and audit
an offline BF16 export first. Artifacts contain the LoRA only. Evaluate the
actual deployment precision before promotion; don't merge into public FP8.

Also exports a DSpARK distillation loss for the native draft runtime (three
MoE/SWA layers with Markov-conditioned logits and a confidence head). This
module does not pass the namespaced bundle to Transformers as a standalone LM.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from ling33_flash_recipe import CSA, PRESET, lora_plan, read_json, target_text


def validate_training_base(config):
    target_text(config)
    if config.get("quantization_config") or config.get("dtype", config.get("torch_dtype")) != "bfloat16":
        raise ValueError("use the local audited BF16 training export, not the FP8 serving snapshot")


def attach_lora(model, config, hp):
    from peft import LoraConfig, get_peft_model

    validate_training_base(config)
    plan = lora_plan(config, hp)
    for name in plan["target_paths"]:
        module = model.get_submodule(name)
        if not isinstance(module, torch.nn.Linear) or module.weight.dtype != torch.bfloat16:
            raise ValueError(f"{name} is not a materialized BF16 projection")
    model.requires_grad_(False)
    policy = get_peft_model(model, LoraConfig(**plan["peft"]))
    expected = {f"base_model.model.{name}.lora_{side}.default.weight"
                for name in plan["target_paths"] for side in ("A", "B")}
    if {name for name, p in policy.named_parameters() if p.requires_grad} != expected:
        raise ValueError("LoRA did not attach to exactly the profiled KDA and CSA projections")
    return policy


def npo_loss(policy_logp, frozen_logp, *, beta):
    """Sequence-sum NPO, arXiv:2404.05868; lower is worse for the forget span."""
    difference = policy_logp.float() - frozen_logp.detach().float()
    return -(2.0 / beta) * F.logsigmoid(-beta * difference).mean()


def completion_logp(policy, row):
    """One causal forward: only the completion predictions hit the large LM head."""
    prompt, completion = row["prompt_ids"], row["completion_ids"]
    device = policy.get_input_embeddings().weight.device
    ids = torch.tensor([prompt + completion[:-1]], dtype=torch.long, device=device)
    result = policy(input_ids=ids, use_cache=False, logits_to_keep=len(completion))
    logits = result.logits[0].float()
    gold = torch.tensor(completion, dtype=torch.long, device=logits.device)
    return -F.cross_entropy(logits, gold, reduction="sum")


def train_step(policy, forget, retain, *, beta, retain_weight):
    # The fixed shared trunk is the reference; do not allocate a second 560B model.
    with torch.no_grad(), policy.disable_adapter():
        policy.eval()
        try:
            reference = completion_logp(policy, forget)
        finally:
            policy.train()
    forgotten = completion_logp(policy, forget)
    retained = completion_logp(policy, retain)
    return npo_loss(forgotten, reference, beta=beta) - retain_weight * retained / len(retain["completion_ids"])


def draft_teacher_features(hidden_states):
    """HF output_hidden_states has embeddings first, then layer outputs."""
    if len(hidden_states) != 73:
        raise ValueError("DSpARK teacher must return embedding plus 72 layer states")
    return tuple(hidden_states[i + 1].detach() for i in CSA[-3:])


def draft_loss(draft_logits, teacher_logits, target_ids, live, confidence_logits, *,
               ce_weight=0.1, prefix_weight=0.9, confidence_weight=0.1):
    """Train native draft outputs on [batch, block, proposed slot, vocab].

    TV overlap at T=1 estimates per-slot acceptance; only an unbroken prefix
    of proposals can be accepted. Confidence learns detached overlap, not
    the target token itself. `live` is a prefix mask, never includes a bonus
    slot. This is a Toolkit objective, not the publisher's exact training loss.
    """
    if (draft_logits.ndim != 4 or teacher_logits.shape != draft_logits.shape
            or not 1 <= draft_logits.shape[-2] <= 5 or target_ids.shape != draft_logits.shape[:-1]
            or confidence_logits.shape != target_ids.shape or live.shape != target_ids.shape):
        raise ValueError("DSpARK expects aligned proposal blocks of up to five slots")
    mask = live.bool()
    if not mask.any() or (mask[..., 1:] & ~mask[..., :-1]).any():
        raise ValueError("DSpARK uses a nonempty contiguous prefix mask")
    # Work only on live rows; padding logits or token IDs cannot affect the loss.
    draft = draft_logits[mask].float()
    teacher = teacher_logits.detach()[mask].float()
    overlap = torch.minimum(draft.softmax(-1), teacher.softmax(-1)).sum(-1)
    dense = torch.ones_like(live, dtype=overlap.dtype).masked_scatter(mask, overlap)
    expected = dense.cumprod(-1)[mask].mean()
    ce = F.cross_entropy(draft, target_ids[mask])
    confidence = F.binary_cross_entropy_with_logits(confidence_logits[mask].float(), overlap.detach().clamp(0, 1))
    return ce_weight * ce - prefix_weight * expected + confidence_weight * confidence


def read_examples(path, *, max_tokens, vocab):
    with Path(path).open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("need nonempty training data with unique row IDs")
    for row in rows:
        p, c = row["prompt_ids"], row["completion_ids"]
        if not p or not c or len(p) + len(c) > max_tokens or any(not 0 <= i < vocab for i in p + c):
            raise ValueError(f"{row['id']}: missing or out-of-budget/vocabulary prompt and completion")
    return rows


def train(policy, forget, retain, hp):
    overlap = {row["id"] for row in forget} & {row["id"] for row in retain}
    duplicates = {tuple(row["prompt_ids"] + row["completion_ids"]) for row in forget} & {
        tuple(row["prompt_ids"] + row["completion_ids"]) for row in retain
    }
    if not forget or not retain or overlap or duplicates:
        raise ValueError("NPO requires nonempty disjoint forget and retain examples")
    rng = random.Random(hp["seed"])
    forget, retain = list(forget), list(retain)
    rng.shuffle(forget)
    rng.shuffle(retain)
    params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=hp["lr"])
    batch = hp["grad_accum"]
    losses = []
    policy.train()
    for start in range(0, len(forget), batch):
        group = forget[start:start + batch]
        optimizer.zero_grad(set_to_none=True)
        for i, example in enumerate(group, start):
            loss = train_step(policy, example, retain[i % len(retain)], beta=hp["beta"],
                              retain_weight=hp["retain_weight"])
            (loss / len(group)).backward()
            losses.append(float(loss.detach()))
        optimizer.step()
    return {"forget_examples": len(forget), "retain_pool": len(retain), "optimizer_steps": (len(forget) + batch - 1) // batch,
            "mean_loss": sum(losses) / len(losses)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("checkpoint", "device-map", "forget", "retain", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--preset", type=Path, default=PRESET)
    parser.add_argument("--trust-reviewed-local-code", action="store_true", required=True)
    args = parser.parse_args(argv)
    try:
        hp = read_json(args.preset)["lora_npo"]
        config = read_json(args.checkpoint / "config.json")
        validate_training_base(config)
        placement = read_json(args.device_map)
        if not isinstance(placement, dict) or not placement or any(
            not ((type(device) is int and device >= 0) or
                 (isinstance(device, str) and device.startswith("cuda:"))) for device in placement.values()
        ):
            raise ValueError("supply an explicit CUDA-only device-map JSON; no CPU/disk inference offload training")
        corpus = dict(max_tokens=hp["max_tokens"], vocab=config["text_config"]["vocab_size"])
        forget, retain = (read_examples(path, **corpus) for path in (args.forget, args.retain))
        if args.out.exists():
            raise ValueError("output directory already exists")
        torch.manual_seed(hp["seed"])
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(args.checkpoint, local_files_only=True,
                                                      trust_remote_code=True, dtype=torch.bfloat16,
                                                      device_map=placement)
        policy = attach_lora(model, config, hp)
        policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        report = train(policy, forget, retain, hp)
        args.out.mkdir(parents=True)
        policy.save_pretrained(args.out / "adapter", safe_serialization=True)
        receipt = {"schema": "selfforge-ling33-npo/1", "config": lora_plan(config, hp), "training": report}
        (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
