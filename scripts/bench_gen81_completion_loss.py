#!/usr/bin/env python3
"""Matched ABBA of the Gen-8.1 completion criterion on precomputed logits."""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

import torch

import gen81_train


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("gen81_train_before", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def same_bytes(a, b):
    return (a.shape == b.shape and a.dtype == b.dtype
            and torch.equal(a.detach().contiguous().view(-1).view(torch.uint8),
                            b.detach().contiguous().view(-1).view(torch.uint8)))


def abba(a, b, sync, rounds):
    calls, samples = (a, b), [[], []]
    for call in calls:
        call()
    sync()
    for _ in range(rounds):
        for side in (0, 1, 1, 0):
            start = perf_counter_ns()
            calls[side]()
            sync()
            samples[side].append((perf_counter_ns() - start) / 1e6)
    before, after = map(statistics.median, samples)
    return {"before_ms": before, "after_ms": after, "speedup": before / after,
            "before_samples_ms": samples[0], "after_samples_ms": samples[1]}


def saved_vocab_bytes(train_loss, model, example, vocab):
    """Distinct FP32 vocabulary matrices saved by autograd, not process RSS."""
    saved = {}

    def record(tensor):
        if tensor.ndim == 3 and tensor.shape[-1] == vocab and tensor.dtype == torch.float32:
            storage = tensor.untyped_storage()
            saved[storage.data_ptr()] = storage.nbytes()
        return tensor.detach()

    with torch.autograd.graph.saved_tensors_hooks(record, lambda tensor: tensor):
        train_loss(model, example)
    return sum(saved.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Base SHA's gen81_train.py")
    parser.add_argument("--prompt", type=int, default=1472)
    parser.add_argument("--completion", type=int, default=64)
    parser.add_argument("--vocab", type=int, default=65536)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    if args.prompt < 0 or min(args.completion, args.rounds, args.vocab, args.threads) < 1:
        parser.error("lengths (except prompt), vocabulary, rounds and threads must be positive")
    if args.prompt + args.completion < 2:
        parser.error("at least two tokens are needed to score the successor token")

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    sync = torch.cuda.synchronize if device.type == "cuda" else lambda: None
    rng = torch.Generator(device=device).manual_seed(9481)
    seq = args.prompt + args.completion
    logits = torch.randn((1, seq, args.vocab), dtype=torch.bfloat16,
                         device=device, generator=rng).requires_grad_(True)
    ids = torch.randint(args.vocab, (1, seq), device=device, generator=rng)
    example = {"tensors": {"ids": ids, "start": args.prompt, "count": args.completion},
               "weight": 0.375, "contrast_coeff": -0.125}

    def model(input_ids):
        return SimpleNamespace(logits=logits)

    base = load_baseline(args.baseline)
    (loss_a, score_a), (loss_b, score_b) = (m.make_loss_fns(device) for m in (base, gen81_train))

    def scoring(score):
        with torch.no_grad():
            return score(model, example)

    def training(loss):
        value, count = loss(model, example)
        grad, = torch.autograd.grad(value, logits)
        return value.detach(), count, grad

    a, n_a = scoring(score_a)
    b, n_b = scoring(score_b)
    assert n_a == n_b and same_bytes(a, b), "supervised log-probabilities differ"
    a, n_a, ga = training(loss_a)
    b, n_b, gb = training(loss_b)
    assert n_a == n_b and same_bytes(a, b) and same_bytes(ga, gb), "loss or logits gradient differs"
    del ga, gb

    print(json.dumps({
        "scope": "criterion on precomputed BF16 logits; excludes model forward and optimizer",
        "device": str(device), "torch": torch.__version__, "torch_threads": args.threads,
        "prompt_tokens": args.prompt, "completion_tokens": args.completion, "vocab": args.vocab,
        "order": "ABBA", "rounds": args.rounds, "bit_exact": True,
        "saved_fp32_vocab_bytes": {"before": saved_vocab_bytes(loss_a, model, example, args.vocab),
                                   "after": saved_vocab_bytes(loss_b, model, example, args.vocab)},
        "listwise_scoring_no_grad": abba(lambda: scoring(score_a), lambda: scoring(score_b), sync, args.rounds),
        "weighted_loss_plus_logits_backward": abba(lambda: training(loss_a), lambda: training(loss_b),
                                                    sync, args.rounds),
    }, indent=2))


if __name__ == "__main__":
    main()
