#!/usr/bin/env python3
"""Matched CPU benchmark for Wave C Baidu OmegaLoop (arXiv:2612.35519).

Measures three matched comparisons on a deterministic MoE OmegaLoop backbone
whose attention-only MTP drafter stays strictly within the 0.70% param budget:

  1. Stratified Stochastic Loop Training vs Fixed-Depth (CLR-loop2, CLR-loop4)
     at identical total core-pass budget (Paper Table 2, §5.2.1).
  2. Uniform Pass-1 KV vs LoopMax Mixed-Depth KV (final-loop prefix + pass-1
     chained draft block) on the same 0.70% stop-grad MTP drafter across
     target depths k* in {2, 3, 4} (Paper §3.1, §3.3).
  3. Lossless Aggressive Speculative Decoding (ASD) vs Autoregressive decode
     with paired ABBA timing and 100% token-exact parity (Paper Table 6, Eq. 8).
"""
from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import omegaloop_components as ol


def make_structured_dataset(
    n_seqs: int,
    seq_len: int,
    *,
    vocab_size: int = 20,
    seed: int = 0,
) -> torch.Tensor:
    """Deterministic key-conditioned cyclic sequences with uniform token marginals.

    Each sequence starts with [mode_tok, start] and evolves by a mode-specific
    step pattern over content tokens 0..15 (zero dominant delimiter token, so
    both backbone and 0.70% MTP drafter must predict full multi-token chains).
    """
    g = torch.Generator().manual_seed(seed)
    mod = vocab_size - 4  # 0..15 content; 16..19 mode selectors
    step_patterns = (
        (1, 1, 1, 1),
        (2, 2, 2, 2),
        (1, 2, 1, 2),
        (3, 1, 3, 1),
    )
    rows = []
    for _ in range(n_seqs):
        mode = int(torch.randint(0, 4, (1,), generator=g).item())
        cur = int(torch.randint(0, mod, (1,), generator=g).item())
        pat = step_patterns[mode]
        seq = [mod + mode, cur]
        idx = 0
        while len(seq) < seq_len:
            cur = (cur + pat[idx % len(pat)]) % mod
            seq.append(cur)
            idx += 1
        rows.append(seq[:seq_len])
    return torch.tensor(rows, dtype=torch.long)


@torch.no_grad()
def eval_nll_by_depth(
    backbone: ol.OmegaLoopBackbone,
    val_tokens: torch.Tensor,
    depths: tuple[int, ...] = (1, 2, 3, 4),
) -> dict[int, float]:
    inputs = val_tokens[:, :-1]
    targets = val_tokens[:, 1:]
    out: dict[int, float] = {}
    for k in depths:
        logits = backbone.forward(inputs, n_loops=k)
        out[k] = float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)))
    return out


def _train_fixed_depth(
    backbone: ol.OmegaLoopBackbone,
    train_tokens: torch.Tensor,
    *,
    k_fix: int,
    batch_size: int,
    steps: int,
    lr: float,
    seed: int,
) -> int:
    opt = torch.optim.AdamW(backbone.parameters(), lr=lr)
    n_total = train_tokens.shape[0]
    g = torch.Generator().manual_seed(seed)
    total_passes = 0
    for _ in range(steps):
        idx = torch.randint(0, n_total, (batch_size,), generator=g)
        batch = train_tokens.index_select(0, idx)
        opt.zero_grad(set_to_none=True)
        logits = backbone.forward(batch[:, :-1], n_loops=k_fix)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1))
        loss.backward()
        opt.step()
        total_passes += batch_size * k_fix
    return total_passes


def _train_stratified(
    backbone: ol.OmegaLoopBackbone,
    train_tokens: torch.Tensor,
    options: ol.OmegaLoopOptions,
    *,
    steps: int,
    lr: float,
    seed: int,
) -> int:
    opt = torch.optim.AdamW(backbone.parameters(), lr=lr)
    n_total = train_tokens.shape[0]
    g = torch.Generator().manual_seed(seed)
    total_passes = 0
    for step in range(steps):
        idx = torch.randint(0, n_total, (options.loop_batch_size,), generator=g)
        batch = train_tokens.index_select(0, idx)
        res = ol.stratified_loop_step(
            backbone,
            batch,
            options,
            drafter=None,
            backbone_optimizer=opt,
            step_seed=seed + step,
        )
        total_passes += res.total_core_passes
    return total_passes


def _attach_and_train_drafter(
    backbone: ol.OmegaLoopBackbone,
    train_tokens: torch.Tensor,
    options: ol.OmegaLoopOptions,
    *,
    teacher_depth: int | None,
    steps: int,
    lr: float,
    seed: int,
    anchors_per_seq: int = 4,
) -> ol.OmegaLoopMTPDrafter:
    """Train a 0.70% stop-grad MTP drafter on frozen backbone weights."""
    drafter = ol.OmegaLoopMTPDrafter(backbone, options, enforce_param_budget=True)
    d_opt = torch.optim.AdamW(drafter.parameters(), lr=lr)
    n_total = train_tokens.shape[0]
    g = torch.Generator().manual_seed(seed)
    block_size = options.mtp_block_size
    in_len = train_tokens.shape[1] - 1

    saved_grad = [p.requires_grad for p in backbone.parameters()]
    for p in backbone.parameters():
        p.requires_grad_(False)
    try:
        for step in range(steps):
            idx = torch.randint(0, n_total, (options.loop_batch_size,), generator=g)
            batch = train_tokens.index_select(0, idx)
            if teacher_depth is None:
                ol.stratified_loop_step(
                    backbone,
                    batch,
                    options,
                    drafter=drafter,
                    backbone_optimizer=None,
                    drafter_optimizer=d_opt,
                    step_seed=seed + step,
                    anchors_per_seq=anchors_per_seq,
                    backward=True,
                )
            else:
                d_opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    out = backbone.forward_with_cache(
                        batch[:, :-1], n_loops=teacher_depth, capture_first_pass_kv=True
                    )
                    fp_kv = out.cache.first_pass_view(1)
                    teacher_probs = F.softmax(out.logits, dim=-1)
                loss_acc = torch.zeros((), dtype=torch.float32)
                anchors = [
                    4 + ((step * 3 + j * 5) % (in_len - block_size - 4))
                    for j in range(anchors_per_seq)
                ]
                for t in anchors:
                    draft_logits = drafter.forward_block(
                        batch[:, t], fp_kv.slice_prefix(t), anchor_pos=t
                    )
                    loss_t, _ = ol.omegaloop_mtp_loss(
                        draft_logits,
                        batch[:, t + 1 : t + 1 + block_size],
                        teacher_probs[:, t : t + block_size, :],
                        lam=options.mtp_lambda,
                        decay=options.mtp_weight_decay,
                    )
                    loss_acc = loss_acc + loss_t / len(anchors)
                loss_acc.backward()
                d_opt.step()
    finally:
        for p, req in zip(backbone.parameters(), saved_grad):
            p.requires_grad_(req)
    return drafter


@torch.no_grad()
def eval_pass1_vs_mixed_kv(
    backbone: ol.OmegaLoopBackbone,
    drafter: ol.OmegaLoopMTPDrafter,
    val_tokens: torch.Tensor,
    depths: tuple[int, ...] = (2, 3, 4),
    anchor_positions: tuple[int, ...] = (10, 14, 18),
) -> dict[int, dict[str, float]]:
    """Compare uniform Pass-1 KV against LoopMax mixed-depth KV (paper §3.1).

    For each anchor t, LoopMax holds final-loop (pass-k*) KV on the committed
    prefix [0..t-4) concatenated with pass-1 shallow KV on the chained draft
    block [t-4..t), whereas OmegaLoop keeps uniform Pass-1 KV across [0..t).
    """
    m = drafter.block_size
    inputs = val_tokens[:, :-1]
    targets = val_tokens[:, 1:]
    results: dict[int, dict[str, float]] = {}

    for k in depths:
        out = backbone.forward_with_cache(inputs, n_loops=k, capture_first_pass_kv=True)
        full_fp = out.cache.first_pass_view(1)
        agree_p1 = 0.0
        agree_mix = 0.0
        l1_p1 = 0.0
        l1_mix = 0.0
        for t in anchor_positions:
            split = t - 4
            teacher_probs = F.softmax(out.logits[:, t : t + m, :].detach(), dim=-1)
            teacher_ids = teacher_probs.argmax(dim=-1)
            tgt_block = targets[:, t : t + m]

            fp_kv = full_fp.slice_prefix(t)
            logits_p1 = drafter.forward_block(inputs[:, t], fp_kv, anchor_pos=t)
            _, st_p1 = ol.omegaloop_mtp_loss(logits_p1, tgt_block, teacher_probs)
            agree_p1 += float((logits_p1.argmax(dim=-1) == teacher_ids).float().mean())
            l1_p1 += st_p1["l1_mean"]

            # LoopMax mixed context: pass-k* KV for committed [0..split) + pass-1 KV for [split..t)
            mixed_core = [
                (
                    torch.cat([dk[:, :, :split, :], pk[:, :, split:t, :]], dim=2).detach(),
                    torch.cat([dv[:, :, :split, :], pv[:, :, split:t, :]], dim=2).detach(),
                )
                for (dk, dv), (pk, pv) in zip(out.cache.core[k - 1], out.cache.core[0])
            ]
            mixed_coda = [
                (
                    torch.cat([dk[:, :, :split, :], pk[:, :, split:t, :]], dim=2).detach(),
                    torch.cat([dv[:, :, :split, :], pv[:, :, split:t, :]], dim=2).detach(),
                )
                for (dk, dv), (pk, pv) in zip(out.cache.coda_target, out.cache.coda_first_pass)
            ]
            mixed_kv = ol.FirstPassKVCache(
                prelude=fp_kv.prelude, core=mixed_core, coda=mixed_coda, kv_pass_index=1
            )
            logits_mix = drafter.forward_block(inputs[:, t], mixed_kv, anchor_pos=t)
            _, st_mix = ol.omegaloop_mtp_loss(logits_mix, tgt_block, teacher_probs)
            agree_mix += float((logits_mix.argmax(dim=-1) == teacher_ids).float().mean())
            l1_mix += st_mix["l1_mean"]

        n = len(anchor_positions)
        results[k] = {
            "pass1_agree": agree_p1 / n,
            "mixed_kv_agree": agree_mix / n,
            "pass1_l1": l1_p1 / n,
            "mixed_kv_l1": l1_mix / n,
        }
    return results


@torch.no_grad()
def bench_asd_abba(
    backbone: ol.OmegaLoopBackbone,
    drafter: ol.OmegaLoopMTPDrafter,
    prompts: torch.Tensor,
    *,
    target_depth: int,
    max_new_tokens: int,
    shallow_depth: int = 1,
    accept_threshold: int = 3,
    max_draft_blocks: int = 4,
    abba_rounds: int = 3,
) -> dict[str, Any]:
    """Paired ABBA benchmark verifying 100% exact token parity before timing."""
    ar_refs = []
    asd_meta = []
    for i in range(prompts.shape[0]):
        p = prompts[i : i + 1]
        ar = ol.autoregressive_decode(backbone, p, max_new_tokens=max_new_tokens, target_depth=target_depth)
        asd = ol.aggressive_speculative_decode(
            backbone,
            drafter,
            p,
            max_new_tokens=max_new_tokens,
            target_depth=target_depth,
            shallow_depth=shallow_depth,
            accept_threshold=accept_threshold,
            max_draft_blocks=max_draft_blocks,
        )
        assert torch.equal(asd.generated, ar.generated), f"ASD parity mismatch on prompt {i}"
        ar_refs.append(ar)
        asd_meta.append(asd)

    def run_ar() -> None:
        for i in range(prompts.shape[0]):
            r = ol.autoregressive_decode(
                backbone, prompts[i : i + 1], max_new_tokens=max_new_tokens, target_depth=target_depth
            )
            assert torch.equal(r.generated, ar_refs[i].generated)

    def run_asd() -> None:
        for i in range(prompts.shape[0]):
            r = ol.aggressive_speculative_decode(
                backbone,
                drafter,
                prompts[i : i + 1],
                max_new_tokens=max_new_tokens,
                target_depth=target_depth,
                shallow_depth=shallow_depth,
                accept_threshold=accept_threshold,
                max_draft_blocks=max_draft_blocks,
            )
            assert torch.equal(r.generated, ar_refs[i].generated)

    ar_times: list[float] = []
    asd_times: list[float] = []
    ratios: list[float] = []
    for _ in range(abba_rounds):
        quartet = []
        for arm in ("ar", "asd", "asd", "ar"):
            t0 = time.perf_counter()
            run_ar() if arm == "ar" else run_asd()
            dt = time.perf_counter() - t0
            quartet.append(dt)
            (ar_times if arm == "ar" else asd_times).append(dt)
        ratios.append((quartet[0] + quartet[3]) / (quartet[1] + quartet[2]))

    ar_passes = sum(r.target_core_passes for r in ar_refs)
    asd_passes = sum(r.target_core_passes for r in asd_meta)
    total_rounds = sum(r.rounds for r in asd_meta)
    total_tokens = prompts.shape[0] * (max_new_tokens - 1)
    return {
        "target_depth": target_depth,
        "exact_match": True,
        "prompts": prompts.shape[0],
        "max_new_tokens": max_new_tokens,
        "mean_accepted_per_round": round(total_tokens / max(total_rounds, 1), 3),
        "ar_core_passes": ar_passes,
        "asd_core_passes": asd_passes,
        "core_pass_ratio": round(ar_passes / max(asd_passes, 1), 3),
        "ar_median_ms": round(statistics.median(ar_times) * 1000.0, 2),
        "asd_median_ms": round(statistics.median(asd_times) * 1000.0, 2),
        "paired_speedup": round(statistics.median(ratios), 3),
    }


def run_benchmark(
    *,
    steps: int = 80,
    drafter_steps: int = 60,
    abba_rounds: int = 3,
    seed: int = 18128,
) -> dict[str, Any]:
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    cfg = ol.OmegaLoopConfig(
        vocab_size=20,
        hidden_size=32,
        num_heads=2,
        num_kv_heads=1,
        head_dim=6,
        ffn_hidden_size=76,
        prelude_layers=1,
        core_layers=3,
        coda_layers=1,
        max_loops=4,
        num_experts=24,
        experts_per_tok=2,
    )
    opts = ol.OmegaLoopOptions(
        mtp_block_size=6,
        loop_batch_size=16,
        loop_k_fix=2,
        loop_depth_counts=(7, 4, 3, 2),
    )

    train_tokens = make_structured_dataset(256, 32, vocab_size=cfg.vocab_size, seed=seed)
    val_tokens = make_structured_dataset(64, 32, vocab_size=cfg.vocab_size, seed=seed + 1)

    base_model = ol.OmegaLoopBackbone(cfg)
    m_loop2 = copy.deepcopy(base_model)
    m_loop4 = copy.deepcopy(base_model)
    m_omega = copy.deepcopy(base_model)

    # Exact matched core-pass compute budget across all three training regimes.
    passes_loop2 = _train_fixed_depth(
        m_loop2, train_tokens, k_fix=2, batch_size=16, steps=steps, lr=5e-3, seed=seed + 10
    )
    passes_loop4 = _train_fixed_depth(
        m_loop4, train_tokens, k_fix=4, batch_size=16, steps=steps // 2, lr=5e-3, seed=seed + 10
    )
    passes_omega = _train_stratified(
        m_omega, train_tokens, opts, steps=steps, lr=5e-3, seed=seed + 10
    )
    assert passes_loop2 == passes_loop4 == passes_omega

    nll_table = {
        "CLR-loop2": {"core_passes": passes_loop2, "nll": eval_nll_by_depth(m_loop2, val_tokens)},
        "CLR-loop4": {"core_passes": passes_loop4, "nll": eval_nll_by_depth(m_loop4, val_tokens)},
        "OmegaLoop": {"core_passes": passes_omega, "nll": eval_nll_by_depth(m_omega, val_tokens)},
    }
    for row in nll_table.values():
        vals = list(row["nll"].values())
        row["nll_range"] = round(max(vals) - min(vals), 4)

    # Attach 0.70% stop-grad MTP drafters to OmegaLoop, CLR-loop4, and CLR-loop2.
    d_omega = _attach_and_train_drafter(
        m_omega, train_tokens, opts, teacher_depth=None, steps=drafter_steps, lr=6e-3, seed=seed + 20
    )
    d_loop4 = _attach_and_train_drafter(
        m_loop4, train_tokens, opts, teacher_depth=4, steps=drafter_steps, lr=6e-3, seed=seed + 20
    )
    d_loop2 = _attach_and_train_drafter(
        m_loop2, train_tokens, opts, teacher_depth=2, steps=drafter_steps, lr=6e-3, seed=seed + 20
    )

    kv_ablation = eval_pass1_vs_mixed_kv(m_omega, d_omega, val_tokens, depths=(2, 3, 4))

    prompts = val_tokens[:4, :10]
    asd_results = {
        "CLR-loop2+ASD(k*=2)": bench_asd_abba(
            m_loop2, d_loop2, prompts, target_depth=2, max_new_tokens=20, abba_rounds=abba_rounds
        ),
        "CLR-loop4+ASD(k*=4)": bench_asd_abba(
            m_loop4, d_loop4, prompts, target_depth=4, max_new_tokens=20, abba_rounds=abba_rounds
        ),
        "OmegaLoop+ASD(k*=2)": bench_asd_abba(
            m_omega, d_omega, prompts, target_depth=2, max_new_tokens=20, abba_rounds=abba_rounds
        ),
        "OmegaLoop+ASD(k*=3)": bench_asd_abba(
            m_omega, d_omega, prompts, target_depth=3, max_new_tokens=20, abba_rounds=abba_rounds
        ),
        "OmegaLoop+ASD(k*=4)": bench_asd_abba(
            m_omega, d_omega, prompts, target_depth=4, max_new_tokens=20, abba_rounds=abba_rounds
        ),
    }

    return {
        "seed": seed,
        "torch": torch.__version__,
        "backbone_params": m_omega.param_count(),
        "drafter_trainable_params": d_omega.trainable_param_count(),
        "drafter_param_fraction": round(d_omega.param_fraction(), 6),
        "matched_training_core_passes": passes_omega,
        "nll_by_depth": nll_table,
        "pass1_vs_mixed_kv": kv_ablation,
        "asd_abba": asd_results,
    }


def _print_markdown(report: dict[str, Any]) -> None:
    print(
        f"PyTorch {report['torch']} | backbone={report['backbone_params']:,} params | "
        f"drafter={report['drafter_trainable_params']:,} params "
        f"({report['drafter_param_fraction']:.4%} <= 0.70%) | "
        f"matched training core passes={report['matched_training_core_passes']:,}\n"
    )
    print("### 1. Validation NLL across loop depths (matched core-pass budget)\n")
    print("| Variant | Core passes | k=1 | k=2 | k=3 | k=4 | Range (max-min) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, row in report["nll_by_depth"].items():
        n = row["nll"]
        print(
            f"| {name} | {row['core_passes']} | {n[1]:.4f} | {n[2]:.4f} | "
            f"{n[3]:.4f} | {n[4]:.4f} | {row['nll_range']:.4f} |"
        )

    print("\n### 2. Uniform Pass-1 KV vs LoopMax Mixed-Depth KV (same 0.70% drafter)\n")
    print("| Target depth k* | Pass-1 KV agree | Mixed-KV agree | Pass-1 L1 | Mixed-KV L1 |")
    print("| ---: | ---: | ---: | ---: | ---: |")
    for k, row in report["pass1_vs_mixed_kv"].items():
        print(
            f"| {k} | {row['pass1_agree']:.3f} | {row['mixed_kv_agree']:.3f} | "
            f"{row['pass1_l1']:.4f} | {row['mixed_kv_l1']:.4f} |"
        )

    print("\n### 3. Lossless ASD vs Autoregressive decode (paired ABBA, 100% token parity)\n")
    print("| Variant | Exact | Mean tau | AR passes | ASD passes | Pass ratio | AR ms | ASD ms | Paired speedup |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, row in report["asd_abba"].items():
        print(
            f"| {name} | {row['exact_match']} | {row['mean_accepted_per_round']:.2f} | "
            f"{row['ar_core_passes']} | {row['asd_core_passes']} | {row['core_pass_ratio']:.2f}x | "
            f"{row['ar_median_ms']:.2f} | {row['asd_median_ms']:.2f} | {row['paired_speedup']:.2f}x |"
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--drafter-steps", type=int, default=60)
    ap.add_argument("--abba-rounds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=18128)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    report = run_benchmark(
        steps=args.steps,
        drafter_steps=args.drafter_steps,
        abba_rounds=args.abba_rounds,
        seed=args.seed,
    )
    _print_markdown(report)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
