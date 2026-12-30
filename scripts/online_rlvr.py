"""Text-only, multi-turn online RLVR for the QLoRA policy.

Sample with the current policy, verify exact answers, and make one
on-policy group-relative update. Never execute or interpret completions.
"""

from __future__ import annotations

import inspect
import random
from copy import copy
from dataclasses import dataclass

import torch
from torch.nn import functional as F

if __package__:
    from . import clean_trace_loader as traces
else:
    import clean_trace_loader as traces

RETRY_FEEDBACK = "Incorrect. Try again."


@dataclass(frozen=True)
class OnlineRLVRConfig:
    steps: int = 32
    group_size: int = 4
    max_turns: int = 3
    max_new_tokens: int = 256
    max_seq_len: int = 2048
    lr: float = 1e-4
    seed: int = 10815

    def __post_init__(self):
        if self.group_size < 2 or min(self.steps, self.max_turns, self.max_new_tokens) < 1:
            raise ValueError("RLVR requires at least two rollouts per group and positive step/turn budgets")
        if self.max_seq_len < 2:
            raise ValueError("RLVR context must fit both a prompt and a completion token")


@dataclass(frozen=True)
class Task:
    prompt: str
    answer: str


def parse_tasks(rows) -> list[Task]:
    tasks = []
    for line, row in enumerate(rows, 1):
        if not isinstance(row, dict) or any(
            not isinstance(row.get(k), str) or not row[k].strip() for k in ("prompt", "answer")
        ):
            raise ValueError(f"RLVR row {line} requires nonempty text 'prompt' and 'answer' fields")
        tasks.append(Task(row["prompt"], row["answer"].strip()))
    if not tasks:
        raise ValueError("RLVR corpus contains no tasks")
    return tasks


class TracePool:
    """Only screened inference pairs can become rollout tasks; responses stay verifier-side."""

    def __init__(self, corpus: str, train_paths: list[str]):
        self.train = traces.train_hashes(train_paths)
        self.rows = []
        report = traces.screen({"inference": [corpus]}, self.train, clean=self.rows)
        if not self.rows:
            raise traces.Refused("no clean, screened traces available for rollouts")
        if any(not row["prompt"].strip() or not row["response"].strip() for row in self.rows):
            raise traces.Refused("rollouts require nonempty prompts and responses")
        source = report["kinds"]["inference"]
        self.audit = {"read": report["read"], "eligible": len(self.rows), "overlapping": report["overlapping"],
                      "unscreened": source["unscreened"], "files": source["files"], "train": report["train"]}

    def __len__(self) -> int:
        return len(self.rows)

    def draw(self, index: int) -> tuple[Task, bool]:
        """Recheck the actual draw, including its id and metadata, before any sibling sees it."""
        row = self.rows[index]
        checked = traces.check([(index + 1, row)], "rollout", "inference", self.train)
        return Task(row["prompt"], row["response"].strip()), bool(checked.overlaps or checked.unscreened)


@dataclass(frozen=True)
class Turn:
    # Exact ids used for sampling: do not re-encode history for replay.
    ids: torch.Tensor
    prompt_len: int

    @property
    def tokens(self) -> int:
        return self.ids.size(-1) - self.prompt_len


@dataclass(frozen=True)
class Episode:
    turns: tuple[Turn, ...]
    verified: bool


def _render(tokenizer, messages, device):
    batch = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                         return_dict=True, return_tensors="pt")
    return batch["input_ids"].to(device)


@torch.no_grad()
def rollout(model, tokenizer, task: Task, config: OnlineRLVRConfig, policy_config, device) -> Episode:
    messages = [{"role": "user", "content": task.prompt}]
    turns = []
    for _ in range(config.max_turns):
        prompt = _render(tokenizer, messages, device)
        n = prompt.size(-1)
        budget = min(config.max_new_tokens, config.max_seq_len - n)
        if budget <= 0:
            if not turns:
                raise ValueError("RLVR task prompt has no completion space under --seq-len")
            break
        turn_config = copy(policy_config)
        turn_config.max_new_tokens = budget
        ids = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                             generation_config=turn_config)
        turn = Turn(ids.detach(), n)
        turns.append(turn)
        answer = tokenizer.decode(ids[0, n:].tolist(), skip_special_tokens=True)
        if answer.strip() == task.answer:
            return Episode(tuple(turns), True)
        messages.extend(({"role": "assistant", "content": answer},
                         {"role": "user", "content": RETRY_FEEDBACK}))
    return Episode(tuple(turns), False)


def group_advantages(episodes: list[Episode]) -> list[float]:
    count = sum(e.verified for e in episodes)
    if count == 0 or count == len(episodes):
        return [0.0] * len(episodes)
    p = count / len(episodes)
    return [(int(e.verified) - p) / (p * (1 - p)) ** 0.5 for e in episodes]


def _takes_logits_to_keep(model) -> bool:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return "logits_to_keep" in inspect.signature(base.forward).parameters


def _completion_logprobs(model, ids: torch.Tensor, prompt_len: int, *, logits_to_keep: bool) -> torch.Tensor:
    # The prompt's last position predicts the first sampled token. The final
    # position is unused. Modern HF heads can project just those positions.
    kwargs = {}
    if logits_to_keep:
        kwargs["logits_to_keep"] = torch.arange(prompt_len - 1, ids.size(-1) - 1,
                                               device=ids.device)
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                   use_cache=False, **kwargs).logits
    if not logits_to_keep:
        logits = logits[:, prompt_len - 1:-1]
    labels = ids[:, prompt_len:]
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    return -F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="none").reshape_as(labels)


def turn_logprobs(model, turn: Turn, *, logits_to_keep: bool) -> torch.Tensor:
    return _completion_logprobs(model, turn.ids, turn.prompt_len, logits_to_keep=logits_to_keep).flatten()


def _replay_batches(weighted_turns: list[tuple[Turn, float]], config: OnlineRLVRConfig):
    # Group exact shapes: no padding, prompt relabeling, or changes to the
    # context each sampled token sees. Keep devices and index dtypes separate.
    buckets = {}
    for turn, weight in weighted_turns:
        key = (turn.ids.device, turn.ids.dtype, turn.ids.size(-1), turn.prompt_len)
        buckets.setdefault(key, []).append((turn, weight))
    for (_, _, width, prompt_len), bucket in buckets.items():
        # Stay within the token budget of one maximum-size turn, both for
        # model inputs and for the LM head when it projects only completions.
        size = max(1, min(config.max_seq_len // max(width, 1),
                          config.max_new_tokens // max(width - prompt_len, 1)))
        for start in range(0, len(bucket), size):
            yield bucket[start:start + size]


def update_group(model, optimizer, episodes: list[Episode], *, logits_to_keep: bool,
                 replay_config: OnlineRLVRConfig | None = None) -> float | None:
    advantages = group_advantages(episodes)
    if not any(advantages):
        return None
    optimizer.zero_grad(set_to_none=True)
    weighted_turns = [(turn, -advantage / len(episodes))
                      for episode, advantage in zip(episodes, advantages, strict=True)
                      for turn in episode.turns]
    # Online replay is in eval mode. Keep scalar replay for callers that
    # have no budgets or rely on train-mode randomness.
    batches = (_replay_batches(weighted_turns, replay_config)
               if replay_config is not None and not model.training
               else ([item] for item in weighted_turns))
    total_loss = 0.0
    for batch in batches:
        turn, weight = batch[0]
        if len(batch) == 1:
            loss = weight * turn_logprobs(model, turn, logits_to_keep=logits_to_keep).sum()
            loss.backward()
            total_loss += loss.detach().item()
            continue
        ids = torch.cat([t.ids for t, _ in batch])
        scores = _completion_logprobs(model, ids, turn.prompt_len, logits_to_keep=logits_to_keep).sum(dim=-1)
        losses = scores * scores.new_tensor([w for _, w in batch])
        losses.sum().backward()
        total_loss += sum(losses.detach().tolist())
    optimizer.step()
    return total_loss


def _sampling_config(model, tokenizer):
    from transformers import GenerationConfig

    current = model.generation_config
    # A fresh config prevents checkpoint-default top-k/p, temperature,
    # penalties, forced tokens or constraints from mismatching replay's
    # unwarped log-softmax. Preserve only special-token identities.
    eos = current.eos_token_id if current.eos_token_id is not None else tokenizer.eos_token_id
    return GenerationConfig(do_sample=True, top_k=0, top_p=1.0, temperature=1.0, use_cache=True,
                            eos_token_id=eos, pad_token_id=tokenizer.pad_token_id,
                            bos_token_id=current.bos_token_id)


def train_online(model, tokenizer, tasks: list[Task] | TracePool, config: OnlineRLVRConfig) -> dict:
    violations = 0
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=config.lr, weight_decay=0)
    sampler = random.Random(config.seed)
    torch.manual_seed(config.seed)
    device = model.get_input_embeddings().weight.device
    short_logits = _takes_logits_to_keep(model)
    policy = _sampling_config(model, tokenizer)
    history = []
    # HF fills missing generation options from the model's own config even
    # when a config is explicitly supplied. Replace that fallback during
    # training so inherited constraints cannot alter the sampled policy.
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    base_config = base.generation_config
    model_config = model.generation_config
    overrides_base = base is not model
    # Sampling and replay must both use the inference distribution (no dropout).
    was_training = model.training
    model.eval()
    try:
        model.generation_config = policy
        if overrides_base:
            base.generation_config = policy
        for step in range(config.steps):
            task_index = sampler.randrange(len(tasks))
            if isinstance(tasks, TracePool):
                task, rejected = tasks.draw(task_index)
                violations += rejected
                if violations:
                    raise traces.Refused(f"rollout group {step + 1}: contamination_violations={violations}")
            else:
                task = tasks[task_index]
            episodes = [rollout(model, tokenizer, task, config, policy, device)
                        for _ in range(config.group_size)]
            loss = update_group(model, optimizer, episodes, logits_to_keep=short_logits, replay_config=config)
            history.append({"step": step + 1, "task_index": task_index, "loss": loss,
                            "verified": [e.verified for e in episodes],
                            "turns": [len(e.turns) for e in episodes],
                            "sampled_tokens": sum(t.tokens for e in episodes for t in e.turns)})
    finally:
        model.generation_config = model_config
        if overrides_base:
            base.generation_config = base_config
        model.train(was_training)
    report = {"schema": "online-rlvr/1", "optimizer_steps": sum(h["loss"] is not None for h in history),
              "groups": history}
    if isinstance(tasks, TracePool):
        report["trace_audit"] = {**tasks.audit, "rollouts": sum(len(h["verified"]) for h in history),
                                 "contamination_violations": violations}
    return report
