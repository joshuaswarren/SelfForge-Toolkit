#!/usr/bin/env python3
"""Matched ABBA benchmark for single-pass online KL and shared-head full-vocab OPD."""

import argparse
import importlib.util
import json
import platform
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import full_vocab_opd


def load_baseline(path: Path):
    spec = importlib.util.spec_from_file_location("full_vocab_opd_before", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def abba(before, after, sync, rounds: int) -> dict:
    calls, samples = (before, after), [[], []]
    for call in calls:
        call()
    sync()
    for _ in range(rounds):
        for idx in (0, 1, 1, 0):
            start = perf_counter_ns()
            calls[idx]()
            sync()
            samples[idx].append((perf_counter_ns() - start) / 1e6)
    b_med, a_med = map(statistics.median, samples)
    return {
        "before_ms": b_med,
        "after_ms": a_med,
        "speedup": b_med / a_med,
        "before_samples_ms": samples[0],
        "after_samples_ms": samples[1],
    }


def run_case(base_mod, new_mod, *, h_s0, h_t0, w_s, w_t, divergence, tile_projection,
             token_chunk, vocab_tile, sync, rounds):
    cfg_base = base_mod.OPDConfig(
        divergence=divergence,
        token_chunk_size=token_chunk,
        vocab_tile_size=vocab_tile,
        tile_projection=tile_projection,
    )
    cfg_new = new_mod.OPDConfig(
        divergence=divergence,
        token_chunk_size=token_chunk,
        vocab_tile_size=vocab_tile,
        tile_projection=tile_projection,
    )

    def fwd_bwd(mod, cfg):
        h_s = h_s0.detach().clone().requires_grad_(True)
        loss = mod.blockwise_opd_loss(h_s, h_t0, w_s, w_t, config=cfg)
        grad, = torch.autograd.grad(loss, h_s)
        return loss.detach(), grad

    def fwd_only(mod, cfg):
        with torch.no_grad():
            return mod.blockwise_opd_loss(h_s0, h_t0, w_s, w_t, config=cfg)

    la, ga = fwd_bwd(base_mod, cfg_base)
    lb, gb = fwd_bwd(new_mod, cfg_new)
    loss_diff = abs(la.item() - lb.item())
    grad_diff = (ga - gb).abs().max().item()
    assert loss_diff < 1e-5, f"loss parity failed: {loss_diff}"
    assert grad_diff < 1e-5, f"grad parity failed: {grad_diff}"
    del ga, gb

    return {
        "loss_max_abs_diff": loss_diff,
        "grad_max_abs_diff": grad_diff,
        "forward_only": abba(
            lambda: fwd_only(base_mod, cfg_base),
            lambda: fwd_only(new_mod, cfg_new),
            sync,
            rounds,
        ),
        "forward_and_backward": abba(
            lambda: fwd_bwd(base_mod, cfg_base),
            lambda: fwd_bwd(new_mod, cfg_new),
            sync,
            rounds,
        ),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True, help="Base SHA full_vocab_opd.py")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--vocab", type=int, default=65536)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--token-chunk", type=int, default=16)
    ap.add_argument("--vocab-tile", type=int, default=8192)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    sync = torch.cuda.synchronize if device.type == "cuda" else lambda: None
    rng = torch.Generator(device=device).manual_seed(20261226)

    h_s0 = torch.randn((args.tokens, args.hidden), device=device, generator=rng, dtype=torch.float32) * 0.3
    h_t0 = torch.randn((args.tokens, args.hidden), device=device, generator=rng, dtype=torch.float32) * 0.3
    w_s = torch.randn((args.vocab, args.hidden), device=device, generator=rng, dtype=torch.float32) * 0.2
    w_t = torch.randn((args.vocab, args.hidden), device=device, generator=rng, dtype=torch.float32) * 0.2

    base = load_baseline(args.baseline)
    results = {
        "scope": "Full-vocab blockwise OPD forward and backward on LM-head projections",
        "device": str(device),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_threads": args.threads,
        "tokens": args.tokens,
        "vocab": args.vocab,
        "hidden": args.hidden,
        "token_chunk": args.token_chunk,
        "vocab_tile": args.vocab_tile,
        "order": "ABBA",
        "rounds": args.rounds,
        "cases": {
            "reverse_kl_tiled_shared_head": run_case(
                base, full_vocab_opd,
                h_s0=h_s0, h_t0=h_t0, w_s=w_s, w_t=w_s,
                divergence="reverse_kl", tile_projection=True,
                token_chunk=args.token_chunk, vocab_tile=args.vocab_tile,
                sync=sync, rounds=args.rounds,
            ),
            "reverse_kl_tiled_distinct_head": run_case(
                base, full_vocab_opd,
                h_s0=h_s0, h_t0=h_t0, w_s=w_s, w_t=w_t,
                divergence="reverse_kl", tile_projection=True,
                token_chunk=args.token_chunk, vocab_tile=args.vocab_tile,
                sync=sync, rounds=args.rounds,
            ),
            "forward_kl_tiled_shared_head": run_case(
                base, full_vocab_opd,
                h_s0=h_s0, h_t0=h_t0, w_s=w_s, w_t=w_s,
                divergence="forward_kl", tile_projection=True,
                token_chunk=args.token_chunk, vocab_tile=args.vocab_tile,
                sync=sync, rounds=args.rounds,
            ),
            "reverse_kl_chunked_shared_head": run_case(
                base, full_vocab_opd,
                h_s0=h_s0, h_t0=h_t0, w_s=w_s, w_t=w_s,
                divergence="reverse_kl", tile_projection=False,
                token_chunk=args.token_chunk, vocab_tile=args.vocab_tile,
                sync=sync, rounds=args.rounds,
            ),
        },
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
