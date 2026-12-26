#!/usr/bin/env python3
"""Matched ABBA for the online RLVR replay/optimizer step, not generation.

Pass an unmodified worktree as --baseline and run from the candidate checkout.
Uses an actual Transformers causal LM with PEFT LoRA on CPU; no downloads.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import platform
import statistics
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM

if __package__:
    from . import online_rlvr as candidate
else:
    import online_rlvr as candidate


def _load_baseline(root):
    spec = importlib.util.spec_from_file_location("baseline_online_rlvr", root / "scripts" / "online_rlvr.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve postponed annotations here
    spec.loader.exec_module(module)
    return module


def _fixture(widths, vocab_size):
    generator = torch.Generator().manual_seed(18128)

    def tokens(n):
        return torch.randint(3, vocab_size, (1, n), generator=generator)

    prompt, feedback = tokens(40), tokens(12)
    episodes = []
    for e, lengths in enumerate(widths):
        turns = []
        history = prompt
        for n in lengths:
            # Include exact previous sampled actions in the retry context.
            ids = torch.cat((history, tokens(n - 1), torch.tensor([[2]])), dim=-1)
            turns.append(candidate.Turn(ids, history.size(-1)))
            history = torch.cat((ids, feedback), dim=-1)
        episodes.append(candidate.Episode(tuple(turns), e < 2))
    return episodes


def _run(update, model, episodes, steps, kwargs):
    # Both arms restart from the same adapter weights and optimizer state.
    model = copy.deepcopy(model)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0)
    start = time.perf_counter()
    losses = [update(model, optimizer, episodes, logits_to_keep=True, **kwargs) for _ in range(steps)]
    elapsed = time.perf_counter() - start
    return elapsed * 1000 / steps, (torch.tensor(losses), [p.detach() for p in params], [p.grad for p in params])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="path to the exact PR-base worktree")
    parser.add_argument("--blocks", type=int, choices=range(1, 51), default=8)
    parser.add_argument("--steps", type=int, choices=range(1, 21), default=4, help="optimizer updates per arm")
    args = parser.parse_args(argv)
    baseline = _load_baseline(args.baseline)
    torch.set_num_threads(1)
    torch.manual_seed(18128)
    config = LlamaConfig(vocab_size=8192, hidden_size=128, intermediate_size=352, num_hidden_layers=4,
                         num_attention_heads=4, num_key_value_heads=2, eos_token_id=2)
    model = get_peft_model(LlamaForCausalLM(config), LoraConfig(
        r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM",
    )).eval()
    settings = candidate.OnlineRLVRConfig()
    workloads = {
        "Equal shapes": ((16,), (16, 20, 24), (16, 20, 24), (16, 20, 24)),
        "Mixed shapes": ((12,), (16, 20, 24), (16, 20, 25), (19, 21, 26)),
        "Unique shapes (control)": ((12,), (15, 20, 24), (16, 21, 25), (19, 22, 26)),
    }
    arms = ((baseline.update_group, {}), (candidate.update_group, {"replay_config": settings}))
    print(f"Python {platform.python_version()}, PyTorch {torch.__version__}; 1 CPU thread, "
          f"{args.blocks} ABBA blocks, {args.steps} updates/arm")
    print("| Workload | A ms/update | B ms/update | Paired speedup | Block speedups |")
    print("| --- | ---: | ---: | ---: | --- |")
    for name, widths in workloads.items():
        episodes = _fixture(widths, config.vocab_size)

        def run(arm):
            fn, kwargs = arms[arm]
            return _run(fn, model, episodes, args.steps, kwargs)

        # Warm both paths, then validate every timed arm against the same
        # baseline loss, final adapter weights and last-step gradients.
        _, expected = run(0)
        run(1)
        a, b, speedups = [], [], []
        for _ in range(args.blocks):
            block = ([], [])
            for arm in (0, 1, 1, 0):
                elapsed, result = run(arm)
                torch.testing.assert_close(result, expected, rtol=2e-4, atol=2e-6)
                block[arm].append(elapsed)
            a.append(statistics.mean(block[0]))
            b.append(statistics.mean(block[1]))
            speedups.append(a[-1] / b[-1])
        print(f"| {name} | {statistics.median(a):.3f} | {statistics.median(b):.3f} | "
              f"{statistics.median(speedups):.3f}x | {', '.join(f'{r:.3f}x' for r in speedups)} |", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
