#!/usr/bin/env python3
"""Routing Entropy (COLM 2026, https://openreview.net/forum?id=0PSN3BBnyZ).

Use an *existing* full-sequence scoring pass, not a second model call. The
mask marks generated, non-padding positions (token t, not LM logit t-1):

    with capture_routing_entropy(model, response_mask) as scores:
        outputs = model(**batch)
    for candidate, score in zip(candidates, scores, strict=True):
        candidate['trace'] = {'text': candidate['text'], 'H_route': score}

Offline CBS carries `trace` through to cbs-mine-kept.jsonl. Filter AFTER
mining so neither the candidate pool nor the maj@16 comparison changes:

    python scripts/routing_entropy.py cbs-mine-kept.jsonl --max-entropy 1.7 > train.jsonl

Omit --max-entropy to just annotate. Lower is more concentrated, not proof
of correctness; calibrate the cutoff in nats per model on held-out traces.
Instead of a compact H_route, a row (or its trace) may contain router_logits
[layers, tokens, experts], optional generated_start and attention_mask.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

import torch


def _tail(mask: torch.Tensor) -> torch.Tensor:
    """Last five valid indices per row, with -1 for short responses."""
    if mask.ndim != 2 or not mask.numel() or not ((mask == 0) | (mask == 1)).all():
        raise ValueError("expected a binary [batch, tokens] response mask")
    if not mask.any(dim=1).all():
        raise ValueError("each response needs at least one generated token")
    t = mask.size(1)
    positions = torch.where(mask.bool(), torch.arange(t, device=mask.device), -1)
    return positions.topk(min(t, 5)).values


def _row_entropy(logits: torch.Tensor, tail: torch.Tensor) -> torch.Tensor:
    # Only materialize the selected tokens. Softmax over ALL experts before
    # top-k, not the renormalized dispatch weights. entr(0) = 0 even in fp16.
    rows = torch.arange(logits.size(0), device=logits.device)[:, None]
    selected = logits[rows, tail.clamp_min(0)].float()
    selected.masked_fill_(~torch.isfinite(selected), torch.nan)
    entropy = torch.special.entr(selected.softmax(-1)).sum(-1)
    return entropy.masked_fill(tail < 0, 0).sum(-1) / (tail >= 0).sum(-1)


@torch.no_grad()
def routing_entropy(router_logits, *, generated_start: int = 0, attention_mask=None) -> float:
    """H_route in nats for one trace, averaging the deepest half of MoE layers."""
    x = torch.as_tensor(router_logits)
    if x.ndim != 3 or not x.numel() or x.size(-1) < 2 or x.dtype == torch.bool or x.is_complex():
        raise ValueError("expected router_logits [layers, tokens, experts]")
    if type(generated_start) is not int or not 0 <= generated_start < x.size(1):
        raise ValueError("generated_start must point inside the trace")
    if attention_mask is None:
        mask = torch.ones(x.size(1), dtype=torch.bool, device=x.device)
    else:
        mask = torch.as_tensor(attention_mask, device=x.device)
        if mask.shape != (x.size(1),):
            raise ValueError("attention_mask must have shape [tokens]")
    tail = _tail(mask[None, generated_start:])
    score = _row_entropy(x[x.size(0) // 2 :, generated_start:], tail).mean().item()
    if not math.isfinite(score):
        raise ValueError("non-finite router logits")
    return score


@contextmanager
def capture_routing_entropy(model: torch.nn.Module, response_mask: torch.Tensor) -> Iterator[list[float]]:
    """Fill scores on exit from one batched forward. Never replay a router.

    Supports linear gates and (logits, weights, indices) routers. Require
    one invocation per selected layer; cached decoding is not a full pass.
    """
    gates = [m for name, m in model.named_modules() if name.split(".")[-2:] == ["mlp", "gate"]]
    if not gates:
        raise ValueError("no mlp.gate modules found")
    gates = gates[len(gates) // 2 :]
    tail = _tail(response_mask)
    layers = {}
    scores = []

    @torch.no_grad()
    def observe(module, inputs, output):
        if module in layers:
            raise ValueError("expected one full-sequence call per mlp.gate")
        if isinstance(output, tuple) and len(output) == 3:
            # Reject (weights, indices, aux_loss) instead of silently treating
            # the dispatched weights as a full pre-top-k distribution.
            output, weights, indices = output
            if not (
                isinstance(weights, torch.Tensor)
                and weights.is_floating_point()
                and isinstance(indices, torch.Tensor)
                and indices.dtype in (torch.int32, torch.int64)
                and weights.shape == indices.shape
            ):
                raise ValueError("expected mlp.gate (logits, weights, indices)")
        if not isinstance(output, torch.Tensor) or not output.is_floating_point():
            raise ValueError("mlp.gate must expose full router logits")
        if output.ndim == 2 and output.size(0) == response_mask.numel():
            output = output.reshape(*response_mask.shape, -1)
        if output.shape[:-1] != response_mask.shape or output.size(-1) < 2:
            raise ValueError("mlp.gate logits must match the response mask")
        if getattr(module, "num_experts", output.size(-1)) != output.size(-1):
            raise ValueError("mlp.gate must expose logits for all experts")
        layers[module] = _row_entropy(output, tail.to(output.device))

    handles = []
    try:
        for gate in gates:
            handles.append(gate.register_forward_hook(observe))
        yield scores
        if len(layers) != len(gates):
            raise ValueError("missing mlp.gate outputs")
        values = torch.stack([v.to(tail.device) for v in layers.values()]).mean(0)
        if not values.isfinite().all():
            raise ValueError("non-finite router logits")
        scores.extend(values.tolist())
    finally:
        for handle in handles:
            handle.remove()


def filter_traces(rows: Iterable[dict], max_entropy: float | None = None) -> Iterator[dict]:
    """Annotate rows in order, never reinstating a rejected CBS pick."""
    if max_entropy is not None and (not math.isfinite(max_entropy) or max_entropy < 0):
        raise ValueError("max_entropy must be finite and nonnegative")
    for row in rows:
        if row.get("kept", True) is not True:
            continue
        source = row if "router_logits" in row or "H_route" in row else row.get("trace")
        if not isinstance(source, dict):
            raise ValueError("trace needs router_logits or H_route")
        score = source.get("H_route")
        if "router_logits" in source:
            score = routing_entropy(
                source["router_logits"],
                generated_start=source.get("generated_start", 0),
                attention_mask=source.get("attention_mask"),
            )
        if type(score) not in (float, int) or not math.isfinite(score) or score < 0:
            raise ValueError("H_route must be a finite, nonnegative number")
        if max_entropy is None or score <= max_entropy:
            yield {**row, "H_route": score}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Score or post-filter synthetic traces by H_route")
    parser.add_argument("input", type=Path, help="trace JSONL (including CBS kept rows)")
    parser.add_argument("--max-entropy", type=float, help="inclusive upper bound in nats")
    args = parser.parse_args(argv)
    with args.input.open() as stream:
        rows = (json.loads(line) for line in stream if line.strip())
        for row in filter_traces(rows, args.max_entropy):
            print(json.dumps(row, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
