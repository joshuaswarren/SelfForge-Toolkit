#!/usr/bin/env python3
"""Matched ABBA of LoRA-NPO loss and logits backward on padded rollouts."""

import argparse
import importlib.util
import json
import math
import platform
import statistics
import struct
import sys
from pathlib import Path
from time import perf_counter_ns

import torch

import npo_rlvr


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("npo_rlvr_before", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def same_bits(a, b):
    return (a.shape == b.shape and a.dtype == b.dtype
            and torch.equal(a.detach().reshape(-1).view(torch.uint8),
                            b.detach().reshape(-1).view(torch.uint8)))


def abba(before, after, sync, rounds):
    calls, samples = (before, after), [[], []]
    for call in calls:
        call()
    sync()
    for _ in range(rounds):
        for i in (0, 1, 1, 0):
            start = perf_counter_ns()
            calls[i]()
            sync()
            samples[i].append((perf_counter_ns() - start) / 1e6)
    a, b = map(statistics.median, samples)
    return {"before_ms": a, "after_ms": b, "speedup": a / b,
            "before_samples_ms": samples[0], "after_samples_ms": samples[1]}


def saved_vocab_bytes(call, vocab):
    """Count distinct full-vocab FP64 buffers retained for backward."""
    storages = {}

    def pack(tensor):
        if tensor.ndim >= 2 and tensor.shape[-1] == vocab and tensor.dtype == torch.float64:
            storage = tensor.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
        return tensor.detach()

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        call()
    return sum(storages.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True, help="Base SHA's npo_rlvr.py")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--sequence", type=int, default=512)
    ap.add_argument("--active", type=int, default=48, help="Supervised tokens per sequence")
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--head", type=int, default=128)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = ap.parse_args()
    if (not 1 <= args.active <= args.sequence or not 1 <= args.head < args.vocab
            or min(args.batch, args.threads, args.rounds) < 1):
        ap.error("positive sizes required; active <= sequence and head < vocab")

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    sync = torch.cuda.synchronize if device.type == "cuda" else lambda: None
    rng = torch.Generator(device=device).manual_seed(4591)
    shape = (args.batch, args.sequence)
    policy = torch.randn((*shape, args.vocab), device=device, generator=rng,
                         dtype=torch.bfloat16).requires_grad_(True)
    anchor = torch.randn((*shape, args.vocab), device=device, generator=rng, dtype=torch.bfloat16)
    starts = torch.randint(args.vocab, (*shape, 1), device=device, generator=rng)
    ids = (starts + torch.arange(args.head, device=device)) % args.vocab
    # The sampled action is in the head. Scatter active positions across
    # the sequence, rather than assuming there is one completion suffix.
    labels = ids[..., 0]
    mask = torch.zeros(shape, device=device, dtype=torch.bool)
    for b in range(args.batch):
        mask[b, torch.randperm(args.sequence, generator=rng, device=device)[:args.active]] = True
    sampler = torch.full(ids.shape, -math.log(2 * args.head), device=device, dtype=torch.float64)
    advantages = torch.randn(shape, device=device, generator=rng, dtype=torch.float64)
    base = load_baseline(args.baseline)

    def objective(module):
        return module.npo_loss_from_logits(policy, anchor, labels, ids, sampler, advantages, mask)

    def train(module):
        loss, metrics = objective(module)
        grad, = torch.autograd.grad(loss, policy)
        return loss.detach(), grad, metrics

    a, ga, ma = train(base)
    b, gb, mb = train(npo_rlvr)
    assert same_bits(a, b) and same_bits(ga, gb), "LoRA-NPO loss or gradient differs"
    assert ma.keys() == mb.keys() and all(struct.pack("<d", ma[k]) == struct.pack("<d", mb[k]) for k in ma)
    del ga, gb

    print(json.dumps({
        "scope": "LoRA-NPO loss on precomputed BF16 logits; no model forward or optimizer",
        "device": str(device), "platform": platform.platform(), "torch": torch.__version__,
        "torch_threads": args.threads, "batch": args.batch, "sequence": args.sequence,
        "active_per_sequence": args.active, "vocab": args.vocab, "head": args.head,
        "order": "ABBA", "rounds": args.rounds, "bit_exact": True,
        "saved_fp64_vocab_bytes": {"before": saved_vocab_bytes(lambda: objective(base), args.vocab),
                                   "after": saved_vocab_bytes(lambda: objective(npo_rlvr), args.vocab)},
        "loss_and_logits_backward": abba(lambda: train(base), lambda: train(npo_rlvr), sync, args.rounds),
    }, indent=2))


if __name__ == "__main__":
    main()
