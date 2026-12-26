#!/usr/bin/env python3
"""Matched ABBA benchmark for vectorized bit-exact QSA ordered backward."""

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
import qsa_ordered_bwd as qb_new


def load_baseline(path: Path):
    spec = importlib.util.spec_from_file_location("qsa_ordered_bwd_before", path)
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


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return bool((a.contiguous().view(torch.int32) == b.contiguous().view(torch.int32)).all())


def _make_inputs(t_len: int, heads: int, kv_heads: int, head_dim: int,
                 n_blocks: int, k_blocks: int, seed: int, device: torch.device):
    g = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn(t_len, heads, head_dim, generator=g, device=device)
    k = torch.randn(t_len, kv_heads, head_dim, generator=g, device=device)
    v = torch.randn(t_len, kv_heads, head_dim, generator=g, device=device)
    dout = torch.randn(t_len, heads, head_dim, generator=g, device=device)
    block_size = -(-t_len // n_blocks)
    scores = torch.randn(t_len, n_blocks, generator=g, device=device)
    unseen = (
        torch.arange(t_len, device=device)[:, None] // block_size
        < torch.arange(n_blocks, device=device)[None, :]
    )
    scores = scores.masked_fill(unseen, float("-inf"))
    blocks = qb_new.select_blocks(scores, k_blocks)
    return q, k, v, blocks, dout


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True,
                    help="Base SHA scripts/qsa_ordered_bwd.py")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--n-blocks", type=int, default=64)
    ap.add_argument("--k-blocks", type=int, default=16)
    ap.add_argument("--routing-tokens", type=int, default=2048)
    ap.add_argument("--routing-blocks", type=int, default=512)
    ap.add_argument("--routing-k", type=int, default=64)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    sync = torch.cuda.synchronize if device.type == "cuda" else lambda: None
    qb_base = load_baseline(args.baseline)

    q, k, v, blocks, dout = _make_inputs(
        args.tokens, args.heads, args.kv_heads, args.head_dim,
        args.n_blocks, args.k_blocks, seed=20261226, device=device,
    )

    # Prepare shared exact backward inputs (p, ds) to verify 0-ULP bit-exact
    # parity for fixed_order_dk_dv directly.
    out_b, p_b, k_sel_b, v_sel_b = qb_base.qsa_attention_forward(q, k, v, blocks, args.n_blocks)
    out_n, p_n, k_sel_n, v_sel_n = qb_new.qsa_attention_forward(q, k, v, blocks, args.n_blocks)
    fwd_out_diff = (out_b - out_n).abs().max().item()
    fwd_p_diff = (p_b - p_n).abs().max().item()
    assert fwd_out_diff < 1e-5, f"forward out parity failed: {fwd_out_diff}"
    assert fwd_p_diff < 1e-5, f"forward p parity failed: {fwd_p_diff}"
    assert torch.equal(k_sel_b, k_sel_n) and torch.equal(v_sel_b, v_sel_n)

    group = args.heads // args.kv_heads
    dout5 = dout.reshape(args.tokens, args.kv_heads, group, args.head_dim)
    dp = torch.einsum("tvhd,tkrvd->tkrvh", dout5, v_sel_b)
    ds = (
        p_b.reshape(args.tokens, args.k_blocks, p_b.shape[2], args.kv_heads, group)
        * (dp - (dout5 * out_b.reshape_as(dout5)).sum(dim=-1)[:, None, None, :, :])
    ).reshape(args.tokens, args.k_blocks, p_b.shape[2], args.heads)

    dk_b, dv_b = qb_base.fixed_order_dk_dv(
        q, dout, p_b, ds, blocks, args.n_blocks, kv_heads=args.kv_heads)
    dk_n, dv_n = qb_new.fixed_order_dk_dv(
        q, dout, p_b, ds, blocks, args.n_blocks, kv_heads=args.kv_heads)
    assert _bits_equal(dk_b, dk_n), "fixed_order_dk_dv dK is not bit-identical to baseline"
    assert _bits_equal(dv_b, dv_n), "fixed_order_dk_dv dV is not bit-identical to baseline"

    dq_b, bwd_dk_b, bwd_dv_b = qb_base.qsa_attention_backward(
        q, k, v, blocks, args.n_blocks, dout)
    dq_n, bwd_dk_n, bwd_dv_n = qb_new.qsa_attention_backward(
        q, k, v, blocks, args.n_blocks, dout)
    bwd_dq_diff = (dq_b - dq_n).abs().max().item()
    bwd_dk_diff = (bwd_dk_b - bwd_dk_n).abs().max().item()
    bwd_dv_diff = (bwd_dv_b - bwd_dv_n).abs().max().item()
    assert bwd_dq_diff < 1e-5, f"backward dQ parity failed: {bwd_dq_diff}"
    assert bwd_dk_diff < 1e-4, f"backward dK parity failed: {bwd_dk_diff}"
    assert bwd_dv_diff < 1e-4, f"backward dV parity failed: {bwd_dv_diff}"

    # Larger routing-table benchmark for inverse_routing (Gen-8 window scale).
    g_r = torch.Generator(device=device).manual_seed(20261227)
    r_block_size = -(-args.routing_tokens // args.routing_blocks)
    r_scores = torch.randn(args.routing_tokens, args.routing_blocks, generator=g_r, device=device)
    r_unseen = (
        torch.arange(args.routing_tokens, device=device)[:, None] // r_block_size
        < torch.arange(args.routing_blocks, device=device)[None, :]
    )
    r_blocks = qb_new.select_blocks(r_scores.masked_fill(r_unseen, float("-inf")), args.routing_k)
    ir_b = qb_base.inverse_routing(r_blocks, args.routing_blocks)
    ir_n = qb_new.inverse_routing(r_blocks, args.routing_blocks)
    assert all(torch.equal(a, b) for a, b in zip(ir_b, ir_n)), "inverse_routing parity failed"

    results = {
        "scope": "Deterministic key-tile-major QSA backward, inverse_routing, and block-sparse attention",
        "device": str(device),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_threads": args.threads,
        "order": "ABBA",
        "rounds": args.rounds,
        "attention_shape": {
            "tokens": args.tokens,
            "heads": args.heads,
            "kv_heads": args.kv_heads,
            "head_dim": args.head_dim,
            "n_blocks": args.n_blocks,
            "k_blocks": args.k_blocks,
        },
        "routing_shape": {
            "tokens": args.routing_tokens,
            "n_blocks": args.routing_blocks,
            "k_blocks": args.routing_k,
        },
        "parity": {
            "fixed_order_dk_dv_bit_exact": True,
            "inverse_routing_bit_exact": True,
            "forward_out_max_abs_diff": fwd_out_diff,
            "forward_p_max_abs_diff": fwd_p_diff,
            "backward_dq_max_abs_diff": bwd_dq_diff,
            "backward_dk_max_abs_diff": bwd_dk_diff,
            "backward_dv_max_abs_diff": bwd_dv_diff,
        },
        "cases": {
            "fixed_order_dk_dv": abba(
                lambda: qb_base.fixed_order_dk_dv(
                    q, dout, p_b, ds, blocks, args.n_blocks, kv_heads=args.kv_heads),
                lambda: qb_new.fixed_order_dk_dv(
                    q, dout, p_b, ds, blocks, args.n_blocks, kv_heads=args.kv_heads),
                sync,
                args.rounds,
            ),
            "qsa_attention_backward": abba(
                lambda: qb_base.qsa_attention_backward(q, k, v, blocks, args.n_blocks, dout),
                lambda: qb_new.qsa_attention_backward(q, k, v, blocks, args.n_blocks, dout),
                sync,
                args.rounds,
            ),
            "qsa_attention_forward": abba(
                lambda: qb_base.qsa_attention_forward(q, k, v, blocks, args.n_blocks),
                lambda: qb_new.qsa_attention_forward(q, k, v, blocks, args.n_blocks),
                sync,
                args.rounds,
            ),
            "inverse_routing": abba(
                lambda: qb_base.inverse_routing(r_blocks, args.routing_blocks),
                lambda: qb_new.inverse_routing(r_blocks, args.routing_blocks),
                sync,
                args.rounds,
            ),
        },
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
