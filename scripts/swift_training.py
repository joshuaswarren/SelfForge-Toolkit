"""Swift-style verified reasoning compression, separate from Gen-7 GRPO.

Use fresh samples from one prompt. Split at the end of reasoning, keeping
that delimiter in answer_ids. verify(task, answer_ids) grades the decoded
answer independently of any reward fields on the sampled rollout.
"""
from __future__ import annotations

import math

import torch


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
    if task.get("split") != "train":
        raise ValueError("expected a training task")
    _ids(task, "prompt_ids")
    passed = []
    for row in rollouts:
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
