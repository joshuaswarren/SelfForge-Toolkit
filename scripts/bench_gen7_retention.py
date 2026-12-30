#!/usr/bin/env python3
"""Compare OFTv2 and LoRA on a frozen classifier with equal parameter budgets.

PEFT-Arena protocol (arXiv:2605.28819): fit only on target train examples;
score target adaptation and general retention on separate held-out examples.
The CLI uses a synthetic teacher. Use run_benchmark with local features and
an existing classifier for measured tasks. No model downloads.
"""
import argparse
import json
import math

import torch
from torch import nn
from torch.nn import functional as F


class _FrozenLinear(nn.Module):
    def __init__(self, base: nn.Linear):
        super().__init__()
        self.register_buffer("weight", base.weight.detach())
        self.register_buffer("bias", None if base.bias is None else base.bias.detach())


class OFTv2Linear(_FrozenLinear):
    """Input-side OFTv2 (arXiv:2506.19847), exact Cayley option of Apache-2.0 PEFT."""

    def __init__(self, base: nn.Linear, block_size: int):
        super().__init__(base)
        if block_size < 2 or base.in_features % block_size:
            raise ValueError("block_size must be at least 2 and divide the input width")
        self.register_buffer("tri", torch.triu_indices(block_size, block_size, 1, device=self.weight.device))
        self.register_buffer("eye", torch.eye(block_size, device=self.weight.device, dtype=self.weight.dtype))
        self.skew_params = nn.Parameter(self.weight.new_zeros(base.in_features // block_size, self.tri.size(1)))

    def rotation(self):
        q = self.weight.new_zeros(len(self.skew_params), *self.eye.shape)
        q[:, self.tri[0], self.tri[1]] = self.skew_params
        q = q - q.mT
        return torch.linalg.solve(self.eye + q, self.eye - q)

    def forward(self, x):
        blocks = x.unflatten(-1, (len(self.skew_params), len(self.eye)))
        rotated = torch.einsum("...bi,bij->...bj", blocks, self.rotation())
        return F.linear(rotated.flatten(-2), self.weight, self.bias)


class LoRALinear(_FrozenLinear):
    """LoRA with alpha = rank. Only B starts at zero, so B gets a gradient."""

    def __init__(self, base: nn.Linear, rank: int, seed: int):
        super().__init__(base)
        gen = torch.Generator(device=self.weight.device).manual_seed(seed)
        self.a = nn.Parameter(self.weight.new_empty(rank, base.in_features))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5), generator=gen)
        self.b = nn.Parameter(self.weight.new_zeros(base.out_features, rank))

    def forward(self, x):
        return F.linear(x, self.weight, self.bias) + F.linear(F.linear(x, self.a), self.b)


@torch.no_grad()
def _evaluate(model, general, target):
    scores = {}
    for name, (x, y) in (("general", general), ("target", target)):
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        if not torch.isfinite(loss):
            raise ValueError(f"empty or nonfinite {name} evaluation")
        correct = logits.argmax(-1) == y
        scores[f"{name}_accuracy"] = correct.float().mean().item()
        scores[f"{name}_loss"] = loss.item()
        if name == "general":
            general_correct = correct
    return scores, general_correct


def run_benchmark(base: nn.Linear, target_train, general_eval, target_eval, *,
                  block_size=9, steps=40, lr=0.01, seed=7) -> dict:
    """Each split is (features[N, in], class_ids[N]); supply disjoint, fixed tensors."""
    if steps < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("positive steps and finite positive lr required")
    oft = OFTv2Linear(base, block_size)
    rank, remainder = divmod(oft.skew_params.numel(), base.in_features + base.out_features)
    if remainder or rank > min(base.in_features, base.out_features):
        raise ValueError("choose a block_size that matches a whole LoRA rank budget")
    baseline, known = _evaluate(base, general_eval, target_eval)
    if not known.any():
        raise ValueError("no correct general examples to retain")
    methods = {}
    x, y = target_train
    for name, model in (("oftv2", oft), ("lora", LoRALinear(base, rank, seed))):
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            if not torch.isfinite(loss):
                raise ValueError(f"empty or nonfinite {name} training batch")
            loss.backward()
            optimizer.step()
        metrics, correct = _evaluate(model, general_eval, target_eval)
        metrics.update(trainable_params=sum(p.numel() for p in model.parameters()),
                       retention=correct[known].float().mean().item(),
                       forgetting=baseline["general_accuracy"] - metrics["general_accuracy"],
                       plasticity=metrics["target_accuracy"] - baseline["target_accuracy"])
        if name == "oftv2":
            r = oft.rotation().detach()
            metrics["orthogonality_error"] = (r.mT @ r - oft.eye).abs().max().item()
        methods[name] = metrics
    return {"schema": "gen7-retention/1", "seed": seed, "steps": steps, "lr": lr,
            "block_size": block_size, "rank": rank, "base": baseline, "methods": methods,
            "counts": {"train": len(y), "general": len(known), "target": len(target_eval[1])}}


def synthetic_benchmark(seed: int, steps: int, lr: float) -> dict:
    """The frozen teacher defines the old task. A second teacher shares part of its signal."""
    gen = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        base = nn.Linear(36, 36, bias=False)
    base.requires_grad_(False)
    base.weight.normal_(generator=gen).div_(6)
    target = 0.8 * base.weight + 0.6 * torch.randn(36, 36, generator=gen) / 6

    def split(teacher):
        features = torch.randn(1024, 36, generator=gen)
        return features, F.linear(features, teacher).argmax(-1)

    result = run_benchmark(base, split(target), split(base.weight), split(target), seed=seed, steps=steps, lr=lr)
    return {"data": "synthetic", **result}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--lr", type=float, default=0.01)
    args = parser.parse_args(argv)
    print(json.dumps(synthetic_benchmark(**vars(args)), indent=2, allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
