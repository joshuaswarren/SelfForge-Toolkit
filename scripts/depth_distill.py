#!/usr/bin/env python3
"""Depth distillation: a looped model at full depth teaches itself at less depth.

From NVIDIA's Dory2.0 release (WB #322). A student samples an answer at loop
count k, a teacher at k' > k scores every token, and

    delta_t = log p_k'(y_t) - log p_k(y_t)

is that token's advantage. No gradient reaches the teacher, and no verifier or
second model is needed.

Two teacher schedules:

* ``top`` - every student learns from the frozen deepest model, k' = K.
* ``ladder`` - what NVIDIA trained: k' = k + 1. Teachers below K use the
  current weights; only the K teacher is frozen.

Two losses:

* ``sampled`` - the published policy-gradient step, through ``mopd.mopd_loss``
  (which clips the advantage at +-5; NVIDIA's post mentions no clip).
* ``reverse_kl`` / ``forward_kl`` / ``jsd`` - the exact full-vocabulary
  divergence from ``full_vocab_opd``. The teacher is on the same device, so its
  whole distribution is already there. ``reverse_kl`` has the same expected
  gradient per token as ``sampled`` without the sampling noise.

``FrozenTop`` copies only the trainable weights. For a LoRA run that is the
adapter; for full fine-tuning it is a second copy of the model.

Train one loop count per step so only one graph is alive:

    ids, labels = sample(model, hidden_fn, prompts, k, 512, eos_id=eos)
    loss, stats = depth_distill_loss(model, frozen, ids, labels, k, audit=audit)
"""
from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mopd  # noqa: E402 - same scripts/ dir
from full_vocab_opd import (  # noqa: E402
    VALID_DIVERGENCES,
    OPDConfig,
    blockwise_opd_loss,
    blockwise_target_logp,
    extract_lm_head,
)

SCHEDULES = ("top", "ladder")

# (input_ids, loops) -> last hidden states [B, T, d], before the LM head.
HiddenFn = Callable[[torch.Tensor, int], torch.Tensor]


def teacher_of(loops: int, max_loops: int, schedule: str) -> tuple[int, bool]:
    """(teacher loop count, whether that teacher is the frozen one)."""
    if schedule not in SCHEDULES:
        raise ValueError(f"schedule must be one of {SCHEDULES}, got {schedule!r}")
    if not 1 <= loops < max_loops:
        raise ValueError(f"student loops must be in 1..{max_loops - 1}, got {loops}")
    teacher = max_loops if schedule == "top" else loops + 1
    return teacher, teacher == max_loops


@contextmanager
def _inference(model: nn.Module) -> Iterator[None]:
    """Eval mode without gradients, then every submodule's own mode back."""
    training = [m for m in model.modules() if m.training]
    model.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        for module in training:
            module.training = True


class FrozenTop:
    """The model at full depth with its starting weights.

    A teacher pass swaps the saved trainable tensors in and puts the live ones
    back, so frozen base weights exist once.

    shortcut: swaps ``param.data`` in one process, use a separate teacher copy
    when FSDP or DeepSpeed shards the parameters.
    """

    def __init__(self, model: nn.Module, hidden_fn: HiddenFn, max_loops: int,
                 probe_ids: torch.Tensor) -> None:
        if max_loops < 2:
            raise ValueError(f"max_loops must be >= 2, got {max_loops}")
        self.model, self.hidden_fn, self.max_loops = model, hidden_fn, max_loops
        self._saved = {p: p.detach().clone() for p in model.parameters() if p.requires_grad}
        if not self._saved:
            raise ValueError("model has no trainable parameters")
        # Catches a changed base weight, which the teacher would share.
        self._guard = mopd.FrozenTeacherGuard([self.hidden], probe_ids)

    @property
    def extra_elements(self) -> int:
        """Weights held for the teacher on top of the model itself."""
        return sum(saved.numel() for saved in self._saved.values())

    def hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        live = {p: p.data for p in self._saved}
        try:
            for param, saved in self._saved.items():
                param.data = saved
            with _inference(self.model):
                return self.hidden_fn(input_ids, self.max_loops)
        finally:
            for param, data in live.items():
                param.data = data

    def head(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        weight, bias = extract_lm_head(self.model)
        return (self._saved.get(weight, weight).detach(),
                None if bias is None else self._saved.get(bias, bias).detach())

    def verify(self) -> None:
        """Raise ``mopd.TeacherDriftError`` if the teacher no longer reproduces its probe."""
        self._guard.verify()


def depth_distill_loss(
    model: nn.Module,
    frozen: FrozenTop,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    loops: int,
    *,
    audit: mopd.TeacherAudit,
    schedule: str = "top",
    divergence: str = "sampled",
    config: OPDConfig = OPDConfig(),
    clip: float = mopd.ADV_CLIP,
) -> tuple[torch.Tensor, dict]:
    """Loss for one student loop count, plus what the teacher was.

    ``input_ids`` must have been sampled from this model at ``loops``; that is
    what makes it on-policy. ``labels`` is -100 on prompt and padding.
    ``audit`` is the reward-hack verdict on the full-depth model: distilling a
    model into itself also spreads whatever it learned to exploit.
    """
    teacher_loops, is_frozen = teacher_of(loops, frozen.max_loops, schedule)
    if divergence != "sampled" and divergence not in VALID_DIVERGENCES:
        raise ValueError(f"divergence must be 'sampled' or one of {VALID_DIVERGENCES}")
    mopd.require_clean_audits([audit], 1)
    mask = labels[:, 1:] != -100
    if not mask.any():
        raise ValueError("no completion tokens to train on")

    if is_frozen:
        teacher_hidden, teacher_head = frozen.hidden(input_ids), frozen.head()
    else:
        with _inference(model):
            teacher_hidden = frozen.hidden_fn(input_ids, teacher_loops)
        weight, bias = extract_lm_head(model)
        teacher_head = weight.detach(), None if bias is None else bias.detach()

    student_hidden = frozen.hidden_fn(input_ids, loops)
    student_head = extract_lm_head(model)
    stats = {"loops": loops, "teacher_loops": teacher_loops, "teacher_frozen": is_frozen,
             "tokens": int(mask.sum())}
    if divergence != "sampled":
        loss = blockwise_opd_loss(
            student_hidden[:, :-1], teacher_hidden[:, :-1], student_head[0], teacher_head[0],
            student_bias=student_head[1], teacher_bias=teacher_head[1],
            config=replace(config, divergence=divergence), mask=mask)
        return loss, stats

    student = blockwise_target_logp(student_hidden, labels, *student_head, config=config)
    with torch.no_grad():
        teacher = blockwise_target_logp(teacher_hidden, labels, *teacher_head, config=config)
    stats["mean_advantage"] = float((teacher - student.detach())[mask].mean())
    return mopd.mopd_loss(student, teacher.unsqueeze(0), [audit], mask=mask, clip=clip), stats


def sample(model: nn.Module, hidden_fn: HiddenFn, prompt: torch.Tensor, loops: int,
           max_new_tokens: int, *, eos_id: int | None = None,
           generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample completions at ``loops``; returns (input_ids, labels).

    shortcut: reruns the whole prefix for every token, use the trainer's cached
    generation at the same loop count for real runs.
    """
    ids, done = prompt, torch.zeros(len(prompt), dtype=torch.bool, device=prompt.device)
    labels = torch.full_like(prompt, -100)
    with _inference(model):
        weight, bias = extract_lm_head(model)
        for _ in range(max_new_tokens):
            logits = nn.functional.linear(hidden_fn(ids, loops)[:, -1], weight, bias)
            token = torch.multinomial(logits.float().softmax(-1), 1, generator=generator)[:, 0]
            if eos_id is not None:
                token = torch.where(done, eos_id, token)
            ids = torch.cat([ids, token[:, None]], 1)
            labels = torch.cat([labels, torch.where(done, -100, token)[:, None]], 1)
            if eos_id is not None:
                done = done | (token == eos_id)
                if done.all():
                    break
    return ids, labels
