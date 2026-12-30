"""Swift-style verified reasoning compression, separate from Gen-7 GRPO.

Use fresh samples from one prompt. Split at the end of reasoning, keeping
that delimiter in answer_ids. verify(task, answer_ids) grades the decoded
answer independently of any reward fields on the sampled rollout.

    policy = attach_qwen4(base_model)
    trainer = SwiftTrainer(policy)
    # Task: task_id, split='train', prompt_ids. Samples: task_id, thinking_ids, answer_ids.
    receipt = trainer.step(task, samples, verify)
    policy.save_pretrained(out)

This is a local adaptation of https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B
and adaptive entropy-sparing (arXiv:2611.11901), not a length reward.
"""
from __future__ import annotations

import math
import re

import torch
from torch.nn import functional as F

from gen7_qwen4 import targets


def _ids(row, key):
    ids = row.get(key)
    if not isinstance(ids, list) or (not ids and key != "thinking_ids") or any(
        type(token) is not int or token < 0 for token in ids
    ):
        raise ValueError(f"invalid {key}")
    return ids


def _restarts(ids, prefix):
    """First token of each non-overlapping repeated four-gram in the suffix."""
    first = {}
    starts = []
    for i in range(len(ids) - 3):
        previous = first.setdefault(tuple(ids[i:i + 4]), i)
        if i >= prefix and previous + 4 <= i:
            starts.append(i)
            prefix = i + 4
    return starts


def verified_group(task, rollouts, verify):
    """Only successful siblings can set the protected prefix or receive updates."""
    if task.get("split") != "train" or not isinstance(task.get("task_id"), str) or not task["task_id"]:
        raise ValueError("expected a training task with a task_id")
    _ids(task, "prompt_ids")
    passed = []
    for row in rollouts:
        if row.get("task_id") != task["task_id"] or row.get("truncated", False) is not False:
            raise ValueError("expected complete rollouts for the same task")
        _ids(row, "thinking_ids")
        ok = verify(task, _ids(row, "answer_ids"))
        if type(ok) is not bool:
            raise ValueError("verifier must return a boolean")
        if ok:
            passed.append(row)
    prefix = min((len(r["thinking_ids"]) for r in passed), default=0)
    return [(r, _restarts(r["thinking_ids"], prefix)) for r in passed]


@torch.no_grad()
def loop_mask(restart_logits: torch.Tensor) -> torch.Tensor:
    """Penalize uncertain restarts only (at least one bit of predictive entropy)."""
    entropy = torch.special.entr(restart_logits.float().softmax(-1)).sum(-1)
    if not torch.isfinite(entropy).all():
        raise ValueError("expected finite restart entropy")
    return entropy >= math.log(2)


def attach_qwen4(model, rank=32):
    """Opt in to routed and shared expert LoRA without training routers or vision."""
    from peft import LoraConfig, get_peft_model

    config = model.config.to_dict()
    modules = list(targets(config))
    root = "model.language_model" if "text_config" in config else "model"
    experts = []
    for i, kind in enumerate(config.get("text_config", config)["layer_types"]):
        layer = f"{root}.layers.{i}"
        if kind == "linear_attention":
            modules.append(f"{layer}.linear_attn.out_proj")
        modules.extend(f"{layer}.mlp.shared_expert.{p}_proj" for p in ("gate", "up", "down"))
        # HF stores routed weights as 3-D parameters, not nn.Linear children.
        experts.extend(f"{layer}.mlp.experts.{p}_proj" for p in ("gate_up", "down"))
    for name in experts:
        model.get_parameter(name)
    return get_peft_model(model, LoraConfig(
        r=rank, lora_alpha=2 * rank, bias="none", task_type="CAUSAL_LM",
        target_modules="|".join(map(re.escape, modules)), target_parameters=experts,
    ))


def backward(logits, parent, labels, n_restarts, mlp, attention, *, anchor, group_size):
    """Rows are restart candidates, then answer tokens, all at causal t-1 positions."""
    if (logits.ndim != 2 or logits.shape != parent.shape or labels.shape != logits.shape[:1]
            or not 0 <= n_restarts < len(labels)):
        raise ValueError("misaligned restart and answer logits")
    logits = logits.float()
    answer = F.cross_entropy(logits[n_restarts:], labels[n_restarts:])
    kl = F.kl_div(logits.log_softmax(-1), parent.detach().float().log_softmax(-1),
                  log_target=True, reduction="batchmean")
    mask = loop_mask(logits[:n_restarts])
    selected = logits[:n_restarts][mask]
    indices = labels[:n_restarts][mask, None]
    # -log(1 - p(sampled token)), without cancellation when p rounds to one.
    rest = selected.scatter(1, indices, -torch.inf)
    penalty = (selected.logsumexp(-1) - rest.logsumexp(-1)).sum() / max(len(selected), 1)
    if not torch.isfinite(answer + penalty + kl):
        raise ValueError("non-finite Swift loss")
    # Restrict gradient destinations, not graph traversal: both paths share logits.
    ((answer + penalty) / group_size).backward(inputs=mlp, retain_graph=True)
    ((answer + anchor * kl) / group_size).backward(inputs=attention)
    return mask, kl.detach().item()


def _groups(policy):
    mlp, attention = [], []
    for name, param in policy.named_parameters():
        if not param.requires_grad:
            continue
        match = re.fullmatch(
            r"base_model\.model\.model\.(?:language_model\.)?layers\.\d+\."
            r"(self_attn\.[qkvo]_proj|linear_attn\.out_proj|mlp\.experts(?:\.base_layer)?|"
            r"mlp\.(?:shared_expert\.)?(?:gate|up|down)_proj)\.lora_[AB]\.default\.weight", name)
        if not match:
            raise ValueError(f"unexpected trainable parameter: {name}")
        (mlp if match[1].startswith("mlp.") else attention).append(param)
    if not mlp or not attention:
        raise ValueError("need both MLP and attention adapters")
    return mlp, attention


class SwiftTrainer:
    """One update per verified group, with an adapter-disabled, frozen parent."""

    def __init__(self, policy, *, mlp_lr=2e-5, attention_lr=5e-6, anchor=1.0):
        if not (0 < attention_lr < mlp_lr < math.inf and 0 < anchor < math.inf):
            raise ValueError("need positive ordered learning rates and a positive KL weight")
        self.policy = policy
        self.anchor = anchor
        self.mlp, self.attention = _groups(policy)
        self.optimizer = torch.optim.AdamW([
            {"params": self.mlp, "lr": mlp_lr},
            {"params": self.attention, "lr": attention_lr},
        ], weight_decay=0.)

    def step(self, task, rollouts, verify):
        group = verified_group(task, rollouts, verify)
        if not group:
            return {"updated": False, "loop_positions": []}
        self.optimizer.zero_grad(set_to_none=True)
        positions, kls = [], []
        was_training = self.policy.training
        self.policy.eval()  # no dropout drift between parent and policy
        try:
            for row, starts in group:
                mask, kl = self._replay(task["prompt_ids"], row, starts, len(group))
                positions.append([i for i, keep in zip(starts, mask.tolist(), strict=True) if keep])
                kls.append(kl)
        finally:
            self.policy.train(was_training)
        for params in (self.mlp, self.attention):
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        self.optimizer.step()
        return {"updated": True, "loop_positions": positions, "base_kl": sum(kls) / len(kls)}

    def _replay(self, prompt, row, starts, group_size):
        thought, answer = row["thinking_ids"], row["answer_ids"]
        embedding = self.policy.get_input_embeddings().weight
        tokens = prompt + thought + answer
        if max(tokens) >= embedding.shape[0]:
            raise ValueError("rollout token outside the policy vocabulary")
        ids = torch.tensor(tokens, device=embedding.device)
        offsets = starts + list(range(len(thought), len(thought) + len(answer)))
        targets = torch.tensor(offsets, device=embedding.device) + len(prompt)
        # Avoid materializing a long reasoning trace times the entire vocabulary.
        inputs = dict(input_ids=ids[None, :-1], logits_to_keep=targets - 1, use_cache=False)
        with torch.no_grad(), self.policy.disable_adapter():
            parent = self.policy(**inputs).logits[0]
        logits = self.policy(**inputs).logits[0]
        return backward(logits, parent, ids[targets], len(starts), self.mlp, self.attention,
                        anchor=self.anchor, group_size=group_size)
