#!/usr/bin/env python3
"""Gated Experiential Reinforcement Learning (ERL, arXiv:2602.13949)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Callable, Sequence

import torch
import torch.nn.functional as F

SCHEMA = "gated-erl/1"
DEFAULT_PASS_THRESHOLD = 1.0


class GatedErlError(ValueError):
    pass


ReflectFn = Callable[[str, str, str], tuple[str, str]]


@dataclass(frozen=True)
class ErlExperience:
    x: str
    y1: str
    stderr: str
    delta: str
    y2: str
    r1: float
    r2: float
    schema: str = SCHEMA

    def to_dict(self) -> dict:
        return asdict(self)


def should_trigger_reflection(
    r_first: float,
    *,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
) -> bool:
    return float(r_first) < float(pass_threshold)


def distill_internalization_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = -100,
) -> torch.Tensor:
    if logits.dim() != 2 or labels.dim() != 1 or logits.shape[0] != labels.shape[0]:
        raise GatedErlError("distill needs matching logits [T,V] and labels [T]")
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        ignore_index=ignore_index,
    )


def labels_distill_xy2(
    prompt_ids: Sequence[int],
    y2_ids: Sequence[int],
    *,
    ignore_index: int = -100,
) -> list[int]:
    seq = list(prompt_ids) + list(y2_ids)
    labels = [ignore_index] * len(seq)
    start = max(0, len(prompt_ids) - 1)
    for i in range(start, len(seq) - 1):
        labels[i] = seq[i + 1]
    return labels


def run_gated_experience(
    x: str,
    y1: str,
    r1: float,
    *,
    stderr: str,
    reward_y2: Callable[[str], float],
    reflect: ReflectFn,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
) -> tuple[ErlExperience | None, dict]:
    meta = {"reflection_triggered": False, "r1": float(r1)}
    if not should_trigger_reflection(r1, pass_threshold=pass_threshold):
        meta["gated"] = "passing_first_attempt"
        return None, meta
    delta, y2 = reflect(x, y1, stderr)
    r2 = float(reward_y2(y2))
    meta["reflection_triggered"] = True
    meta["r2"] = r2
    rec = ErlExperience(
        x=x,
        y1=y1,
        stderr=stderr,
        delta=delta,
        y2=y2,
        r1=float(r1),
        r2=r2,
    )
    return rec, meta


def experience_jsonl_line(rec: ErlExperience) -> str:
    return json.dumps(rec.to_dict(), ensure_ascii=False)
