#!/usr/bin/env python3
"""Matched CPU ABBA for frozen-backbone KVQSA routing-head training."""

import argparse
import importlib.util
import json
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns

import torch

import kvqsa_distill


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("kvqsa_before", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Base SHA's kvqsa_distill.py")
    parser.add_argument("--tokens", type=int, default=4097)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(15733)
    modules = (load_baseline(args.baseline), kvqsa_distill)
    heads = [m.QSARoutingHead(m.KVQSAConfig(d_model=args.d_model)) for m in modules]
    heads[1].load_state_dict(heads[0].state_dict())
    for head in heads:
        head.set_step(150)
    x = torch.randn(args.tokens, args.d_model)
    r = heads[0].cfg.block_size
    n_blocks = (len(x) + r - 1) // r
    logits = torch.randn(len(x), n_blocks)
    logits.masked_fill_(~kvqsa_distill.causal_block_mask(len(x), n_blocks, r), float("-inf"))
    p = logits.softmax(dim=1)
    del logits

    def run(arm):
        head = heads[arm]
        head.zero_grad(set_to_none=True)
        loss = modules[arm].layer_kl_loss(head, x, p)
        loss.backward()
        return loss.detach()

    a, b = run(0), run(1)
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    for before, after in zip(heads[0].parameters(), heads[1].parameters(), strict=True):
        torch.testing.assert_close(before.grad, after.grad, rtol=1e-4, atol=1e-6)
    samples = ([], [])
    for _ in range(args.rounds):
        for arm in (0, 1, 1, 0):
            start = perf_counter_ns()
            run(arm)
            samples[arm].append((perf_counter_ns() - start) / 1e6)
    before_ms, after_ms = map(statistics.median, samples)
    print(json.dumps({
        "scope": "CPU routing-head KL forward + backward; no backbone, AdamW, or I/O",
        "tokens": args.tokens, "d_model": args.d_model, "blocks": n_blocks,
        "threads": args.threads, "torch": torch.__version__, "order": "ABBA", "rounds": args.rounds,
        "abs_loss_diff": float((a - b).abs()), "before_ms": before_ms, "after_ms": after_ms,
        "speedup": before_ms / after_ms, "samples_ms": samples,
    }))


if __name__ == "__main__":
    main()
