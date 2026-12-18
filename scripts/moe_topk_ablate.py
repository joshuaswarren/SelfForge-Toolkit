"""Inference-time ``top_k`` bump ablation (train at k=3, evaluate at k=4).

The #1 PreTrainBench entry (GPT-6.3 Astra, Seed 3) trained its MoE at
``top_k=3`` and raised it to 4 at inference for a benchmark lift. This is a
helper to test that knob on our own models without a retrain; it asserts
nothing about the lift, which belongs to that run.

* ``override_top_k``: a context manager that sets every ``top_k`` /
  ``num_experts_per_tok`` attribute on a model's modules and restores them on
  exit, including after an exception. It fails closed when the model exposes
  no such field (a silent no-op would report "k=4 changed nothing") and when
  the requested k exceeds a ``num_experts`` the module declares.
* ``topk_ablation``: evaluate the trained k and each candidate k with a
  caller-supplied ``eval_fn(k) -> {domain: held-out BPB}`` and recommend a k
  only if it beats the trained k strictly on every domain (the same gate as
  ``moe_soup.beats_all``). Among clean passes it takes the lowest macro BPB;
  with none, it keeps the trained k.
* ``ablate_model_top_k``: ``topk_ablation`` wired to ``override_top_k``.

Honest scope: the bump is free in parameters and memory, not in compute. Routed
FFN work scales with k (``relative_routed_flops`` reports k / trained_k), so a
decode-bound deployment pays for the lift in latency. The routing weights are
whatever the model's router produces at the new k (many routers renormalise the
selected gates, some do not); this helper does not change that. Models that
keep ``num_experts_per_tok`` only in a config object, not on a module, need the
config edited by the caller.
"""
from __future__ import annotations

import contextlib
import statistics
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass

import torch

from moe_soup import beats_all

TOP_K_FIELDS = ("top_k", "num_experts_per_tok")
EXPERT_COUNT_FIELDS = ("num_experts", "n_experts", "n_routed_experts")


def _int_field(module: torch.nn.Module, name: str) -> int | None:
    v = getattr(module, name, None)
    return v if isinstance(v, int) and not isinstance(v, bool) else None


@contextlib.contextmanager
def override_top_k(model: torch.nn.Module, k: int) -> Generator[int]:
    """Set ``top_k`` to ``k`` on every module that has one; yields how many fields changed."""
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError(f"top_k must be an int >= 1, got {k!r}")
    targets = [(m, f, _int_field(m, f)) for m in model.modules() for f in TOP_K_FIELDS]
    targets = [(m, f, old) for m, f, old in targets if old is not None]
    if not targets:
        raise ValueError(f"model has no top_k / num_experts_per_tok field to override ({', '.join(TOP_K_FIELDS)})")
    for m, _, _ in targets:
        for name in EXPERT_COUNT_FIELDS:
            n = _int_field(m, name)
            if n is not None and k > n:
                raise ValueError(f"top_k {k} exceeds num_experts {n} ({name} on {type(m).__name__})")
    for m, f, _ in targets:
        setattr(m, f, k)
    try:
        yield len(targets)
    finally:
        for m, f, old in targets:
            setattr(m, f, old)


@dataclass(frozen=True)
class TopKAblation:
    trained_k: int
    recommended_k: int
    rows: dict[int, dict]


def topk_ablation(eval_fn: Callable[[int], Mapping[str, float]], trained_k: int,
                  candidate_ks: Sequence[int], min_margin: float = 0.0) -> TopKAblation:
    """Score ``trained_k`` then each candidate and recommend by the held-out gate."""
    cands = list(candidate_ks)
    if not cands:
        raise ValueError("need at least one candidate k")
    if len(set(cands)) != len(cands) or trained_k in cands:
        raise ValueError("candidate ks must be distinct and differ from trained_k")
    if trained_k < 1 or any(c < 1 for c in cands):
        raise ValueError("every k must be >= 1")
    base = dict(eval_fn(trained_k))
    rows: dict[int, dict] = {trained_k: {"bpb": base, "relative_routed_flops": 1.0, "report": None}}
    passing = []
    for c in cands:
        bpb = dict(eval_fn(c))
        report = beats_all(bpb, {"trained_k": base}, min_margin)
        rows[c] = {"bpb": bpb, "relative_routed_flops": c / trained_k, "report": report}
        if report["ok"]:
            passing.append((statistics.fmean(bpb.values()), c))
    recommended = min(passing)[1] if passing else trained_k
    return TopKAblation(trained_k=trained_k, recommended_k=recommended, rows=rows)


def ablate_model_top_k(model: torch.nn.Module, eval_model: Callable[[torch.nn.Module], Mapping[str, float]],
                       trained_k: int, candidate_ks: Sequence[int],
                       min_margin: float = 0.0) -> TopKAblation:
    """``topk_ablation`` that sets k on ``model`` for each eval and restores it after."""
    def eval_fn(k: int) -> Mapping[str, float]:
        with override_top_k(model, k):
            return eval_model(model)

    return topk_ablation(eval_fn, trained_k, candidate_ks, min_margin)
