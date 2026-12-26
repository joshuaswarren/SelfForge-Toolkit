#!/usr/bin/env python3
"""Reproducible offline A/B evaluation: Delightful Policy Gradient vs Standard PG.

Compares `scripts/delight.py` (Osband, arXiv:2603.14608) against both
unscaled Standard Policy Gradient (`pg_loss`, w = 1.0) and scale-matched
Standard PG (`dg_pg_loss` at the hedonic limit eta = 1e6, w = 0.5) on
real recorded SelfForge OptBench-v4 rollout logs.

Design (zero synthetic shortcuts, zero held-out leakage):
  1. Scores every real rollout with `speedup_coverage_reward.score_recorded_row`.
  2. Builds a Python-code vocabulary strictly from the training split.
  3. Warm-starts a real PyTorch causal Transformer (`TinyCodeLM`) via SFT
     on the training rollouts so initial per-rollout log-probabilities
     `per_example_logp(logits, labels)` reflect real code-token surprisal.
  4. Clones identical initial weights theta_0 into three matched RL arms
     across multiple seeds (same task groups, batch order, optimizer, LR):
       - standard_pg      : -mean(U * log pi)
       - standard_pg_half : -mean(0.5 * U * log pi)  (eta = 1e6 control)
       - delight_pg       : -mean(sigmoid(U * (-log pi) / eta) * U * log pi)
  5. Measures exact autograd parameter-gradient variance, L2 norm, and
     scale-invariant Gradient SNR + cosine alignment across RL steps, plus
     strictly held-out offline policy metrics (Win@1, pairwise Win>Loss
     accuracy, Dragstrip expected reward, winner NLL, and log-prob drift).

    python3 scripts/eval_dpg_ab.py \
        --train-jsonl evalg32_v4_all.jsonl g33-eval-all.jsonl g331-eval-all.jsonl \
        --eval-jsonl g34-eval-all.jsonl \
        --seeds 0 1 2 3 4 --out-json dpg_ab_temporal.json

    python3 scripts/eval_dpg_ab.py \
        --jsonl evalg32_v4_all.jsonl g33-eval-all.jsonl g331-eval-all.jsonl g34-eval-all.jsonl \
        --split-by-task --eval-frac 0.25 \
        --seeds 0 1 2 3 4 --out-json dpg_ab_task_disjoint.json
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
import statistics
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from delight import (
    DelightConfig,
    delight_diagnostics,
    dg_pg_loss,
    group_advantages,
    per_example_logp,
    pg_loss,
)
from rl_fixes import fixed_cross_entropy, maxrl_advantages
from speedup_coverage_reward import score_recorded_row

PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3
CODE_TOK_RE = re.compile(r"[A-Za-z_]\w*|\d+(?:\.\d+)?|\n|[^\s\w]")


def tokenize_code(text: str) -> list[str]:
    return CODE_TOK_RE.findall(text or "")


@dataclass
class EncodedRollout:
    group_key: str
    task_id: str
    family: str
    outcome: str
    correct: bool
    speedup: float | None
    reward: float
    input_ids: list[int]
    labels: list[int]
    source: str


class CodeVocab:
    """Training-split-only vocabulary for Python kernel rollouts."""

    def __init__(self, tok2id: dict[str, int]):
        self.tok2id = tok2id

    @classmethod
    def fit(cls, rows: list[dict], max_vocab: int = 1024) -> "CodeVocab":
        tok2id = {"<pad>": PAD_ID, "<unk>": UNK_ID,
                  "<bos>": BOS_ID, "<eos>": EOS_ID}
        counts: Counter[str] = Counter()
        for r in rows:
            counts[f"__fam__{r.get('family', 'unknown')}"] += 100
            for tok in tokenize_code(r.get("source") or ""):
                counts[tok] += 1
        for tok, _ in counts.most_common(max_vocab - len(tok2id)):
            if tok not in tok2id:
                tok2id[tok] = len(tok2id)
        return cls(tok2id)

    def __len__(self) -> int:
        return len(self.tok2id)

    def encode(self, family: str, source: str,
               max_len: int = 256) -> tuple[list[int], list[int]]:
        fam_id = self.tok2id.get(f"__fam__{family}", UNK_ID)
        prefix = [BOS_ID, fam_id]
        body = [self.tok2id.get(t, UNK_ID) for t in tokenize_code(source)]
        body = body[: max_len - len(prefix) - 1]
        ids = prefix + body + [EOS_ID]
        # Mask prompt prefix tokens (-100) so log-prob & loss score the
        # generated kernel completion only.
        labels = [-100] * len(prefix) + body + [EOS_ID]
        return ids, labels


class TinyCodeLM(nn.Module):
    """Real causal Transformer LM over kernel code tokens."""

    def __init__(self, vocab_size: int, max_len: int = 256,
                 d_model: int = 96, nhead: int = 4,
                 num_layers: int = 2, dim_ff: int = 256):
        super().__init__()
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.pos_emb = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seqlen = input_ids.shape
        pos = torch.arange(seqlen, device=input_ids.device).unsqueeze(0)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        causal = nn.Transformer.generate_square_subsequent_mask(
            seqlen, device=input_ids.device)
        x = self.blocks(x, mask=causal, is_causal=True)
        return self.head(self.ln_f(x))


def collate(items: list[EncodedRollout],
            device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    maxlen = max(len(x.input_ids) for x in items)
    ids = [x.input_ids + [PAD_ID] * (maxlen - len(x.input_ids)) for x in items]
    lbl = [x.labels + [-100] * (maxlen - len(x.labels)) for x in items]
    return (torch.tensor(ids, dtype=torch.long, device=device),
            torch.tensor(lbl, dtype=torch.long, device=device))


def load_jsonl_rows(paths: list[Path]) -> list[dict]:
    rows = []
    for p in paths:
        tag = p.stem
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            r["_file"] = tag
            rows.append(r)
    return rows


def encode_rows(rows: list[dict], vocab: CodeVocab,
                max_len: int = 256) -> list[EncodedRollout]:
    out = []
    for r in rows:
        src = r.get("source") or ""
        if not src.strip():
            continue
        grade = score_recorded_row(r)
        ids, labels = vocab.encode(r.get("family", "unknown"), src, max_len)
        out.append(EncodedRollout(
            group_key=f"{r.get('_file', 'run')}::{r['task_id']}",
            task_id=r["task_id"],
            family=r.get("family", "unknown"),
            outcome=str(r.get("outcome", "fail")),
            correct=grade.correct,
            speedup=grade.speedup,
            reward=grade.reward,
            input_ids=ids,
            labels=labels,
            source=src,
        ))
    return out


def group_rollouts(items: list[EncodedRollout]) -> list[list[EncodedRollout]]:
    by_g: dict[str, list[EncodedRollout]] = {}
    for x in items:
        by_g.setdefault(x.group_key, []).append(x)
    return [by_g[k] for k in sorted(by_g)]


def split_by_task(rows: list[dict],
                  eval_frac: float = 0.25) -> tuple[list[dict], list[dict]]:
    """Deterministic task-disjoint split: zero task_id overlap."""
    tasks = sorted({r["task_id"] for r in rows})
    n_eval = max(1, int(round(len(tasks) * eval_frac)))
    # Spread eval tasks evenly across sorted task list (covers families evenly)
    step = len(tasks) / n_eval
    eval_idx = {int(i * step) for i in range(n_eval)}
    eval_tasks = {tasks[i] for i in eval_idx}
    train_rows = [r for r in rows if r["task_id"] not in eval_tasks]
    eval_rows = [r for r in rows if r["task_id"] in eval_tasks]
    return train_rows, eval_rows


def pretrain_sft(model: TinyCodeLM, train_items: list[EncodedRollout],
                 epochs: int, batch_size: int, lr: float,
                 seed: int, device: torch.device) -> float:
    """Warm-start pi_0 on training kernel rollouts (standard causal LM CE)."""
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()
    last_loss = 0.0
    for _ in range(epochs):
        order = list(train_items)
        rng.shuffle(order)
        total, n_batches = 0.0, 0
        for i in range(0, len(order), batch_size):
            batch = order[i: i + batch_size]
            ids, lbl = collate(batch, device)
            logits = model(ids)
            loss = fixed_cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                lbl[:, 1:].reshape(-1),
            )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.item())
            n_batches += 1
        last_loss = total / max(1, n_batches)
    return last_loss


@torch.no_grad()
def score_rollouts(model: TinyCodeLM, items: list[EncodedRollout],
                   device: torch.device,
                   batch_size: int = 32) -> list[float]:
    model.eval()
    out: list[float] = []
    for i in range(0, len(items), batch_size):
        batch = items[i: i + batch_size]
        ids, lbl = collate(batch, device)
        lp = per_example_logp(model(ids), lbl)
        out.extend(float(v) for v in lp.cpu().tolist())
    return out


def evaluate_heldout(model: TinyCodeLM, eval_items: list[EncodedRollout],
                     base_logps: list[float],
                     device: torch.device) -> dict:
    """Evaluate policy log-probabilities strictly on held-out rollouts."""
    logps = score_rollouts(model, eval_items, device)
    # The repo invariant is "a NaN or inf anywhere fails closed" (see the
    # moe_soup gate), and an eval scorer is where a diverged fp8/bf16 step
    # actually produces one. A NaN policy logp would win the argmax (NaN
    # comparisons are False, so the real candidates after it never beat it),
    # exp(nan - nan) poisons the Boltzmann rewards, and every downstream
    # metric would compare False - the A/B verdict would silently flip.
    for it, lp in zip(eval_items, logps):
        if not math.isfinite(lp):
            raise ValueError(f"non-finite policy logp {lp!r} for task "
                             f"{it.task_id!r}; the policy diverged on held-out rollouts")
    for it, lp in zip(eval_items, base_logps):
        if not math.isfinite(lp):
            raise ValueError(f"non-finite baseline logp {lp!r} for task "
                             f"{it.task_id!r}; the baseline scoring diverged")
    lp_map = {id(it): lp for it, lp in zip(eval_items, logps)}
    base_map = {id(it): lp for it, lp in zip(eval_items, base_logps)}
    groups = group_rollouts(eval_items)

    mixed_groups = 0
    win_at_1 = 0
    selected_rewards = []
    softmax_rewards = []
    pair_correct = 0
    pair_total = 0
    margins = []
    winner_nlls = []
    drifts = [abs(lp_map[id(it)] - base_map[id(it)]) for it in eval_items]

    for g in groups:
        g_lps = [lp_map[id(x)] for x in g]
        best_idx = max(range(len(g)), key=lambda i: g_lps[i])
        selected_rewards.append(g[best_idx].reward)
        # Softmax Boltzmann expected reward over the group's real candidates
        m = max(g_lps)
        exps = [math.exp(v - m) for v in g_lps]
        z = sum(exps)
        softmax_rewards.append(sum((e / z) * x.reward for e, x in zip(exps, g)))

        wins = [x for x in g if x.outcome == "win"]
        fails = [x for x in g if x.outcome != "win"]
        for w in wins:
            winner_nlls.append(-lp_map[id(w)])
        if wins and fails:
            mixed_groups += 1
            if g[best_idx].outcome == "win":
                win_at_1 += 1
            for w in wins:
                for f in fails:
                    diff = lp_map[id(w)] - lp_map[id(f)]
                    margins.append(diff)
                    pair_total += 1
                    if diff > 0:
                        pair_correct += 1

    return {
        "eval_rollouts": len(eval_items),
        "eval_groups": len(groups),
        "eval_mixed_groups": mixed_groups,
        "win_at_1": win_at_1 / mixed_groups if mixed_groups else 0.0,
        "selected_reward_mean": statistics.mean(selected_rewards) if selected_rewards else 0.0,
        "softmax_expected_reward": statistics.mean(softmax_rewards) if softmax_rewards else 0.0,
        "pairwise_win_acc": pair_correct / pair_total if pair_total else 0.0,
        "pairwise_total": pair_total,
        "logp_margin": statistics.mean(margins) if margins else 0.0,
        "winner_nll": statistics.mean(winner_nlls) if winner_nlls else 0.0,
        "mean_abs_logp_drift": statistics.mean(drifts) if drifts else 0.0,
    }


def _flat_grad(model: nn.Module) -> torch.Tensor:
    parts = [p.grad.detach().float().reshape(-1)
             for p in model.parameters() if p.grad is not None]
    return torch.cat(parts)


def fixed_theta0_grad_stats(
    model: TinyCodeLM,
    active_groups: list[tuple[list[EncodedRollout], torch.Tensor]],
    arm: str,
    dg_cfg: DelightConfig,
    device: torch.device,
) -> dict:
    """Exact per-group parameter gradient SNR & variance at identical theta_0
    before any optimizer step (isolates gradient quality from trajectory drift)."""
    if not active_groups:
        return {"fixed_grad_norm_mean": 0.0, "fixed_grad_variance": 0.0,
                "fixed_grad_snr": 0.0}
    model.eval()
    gvecs = []
    for g, adv in active_groups:
        ids, lbl = collate(g, device)
        model.zero_grad()
        logp = per_example_logp(model(ids), lbl)
        loss = (pg_loss(logp, adv) if arm == "standard_pg"
                else dg_pg_loss(logp, adv, dg_cfg))
        loss.backward()
        gvecs.append(_flat_grad(model).cpu())
    G = torch.stack(gvecs, dim=0)
    gm = G.mean(dim=0)
    c = G - gm
    var = float((c * c).sum(dim=1).mean().item())
    snr = float((gm * gm).sum().item()) / var if var > 0 else 0.0
    return {
        "fixed_grad_norm_mean": float(G.norm(dim=1).mean().item()),
        "fixed_grad_variance": var,
        "fixed_grad_snr": snr,
    }


def run_rl_arm(
    base_state: dict,
    model_kwargs: dict,
    train_groups: list[list[EncodedRollout]],
    arm: str,
    eta: float,
    rl_epochs: int,
    rl_lr: float,
    seed: int,
    device: torch.device,
    adv_norm: str = "grpo",
) -> tuple[TinyCodeLM, dict]:
    """Run one matched RL arm from identical base_state and measure exact
    fixed-theta_0 and trajectory parameter-gradient SNR, variance, cosine
    alignment, and gate stats."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = TinyCodeLM(**model_kwargs).to(device)
    model.load_state_dict(copy.deepcopy(base_state))
    opt = torch.optim.AdamW(model.parameters(), lr=rl_lr, weight_decay=0.0)
    dg_cfg = DelightConfig(eta=eta if arm == "delight_pg" else 1e6)

    # Filter out strictly zero-variance groups (identical under all arms)
    active_groups: list[tuple[list[EncodedRollout], torch.Tensor]] = []
    zero_var_groups = 0
    for g in train_groups:
        if len(g) < 2:
            zero_var_groups += 1
            continue
        rewards = [x.reward for x in g]
        adv, flat = (maxrl_advantages(rewards) if adv_norm == "maxrl"
                     else group_advantages(rewards))
        if bool(flat.item()):
            zero_var_groups += 1
            continue
        active_groups.append((g, adv.to(device)))

    fixed_stats = fixed_theta0_grad_stats(
        model, active_groups, arm, dg_cfg, device)

    grad_vecs: list[torch.Tensor] = []
    grad_norms: list[float] = []
    diag_rows: list[dict] = []

    model.train()
    for _ in range(rl_epochs):
        order = list(active_groups)
        rng.shuffle(order)
        for g, adv in order:
            ids, lbl = collate(g, device)
            logp = per_example_logp(model(ids), lbl)
            if arm == "standard_pg":
                loss = pg_loss(logp, adv)
            else:
                loss = dg_pg_loss(logp, adv, dg_cfg)
            opt.zero_grad()
            loss.backward()
            gvec = _flat_grad(model).cpu()
            grad_vecs.append(gvec)
            grad_norms.append(float(gvec.norm().item()))
            if arm != "standard_pg":
                diag_rows.append(delight_diagnostics(logp, adv, dg_cfg))
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    # Exact parameter-gradient SNR and variance across RL steps
    if grad_vecs:
        G = torch.stack(grad_vecs, dim=0)  # [T, P]
        g_mean = G.mean(dim=0)
        centered = G - g_mean
        grad_var = float((centered * centered).sum(dim=1).mean().item())
        mean_norm_sq = float((g_mean * g_mean).sum().item())
        grad_snr = mean_norm_sq / grad_var if grad_var > 0 else 0.0
        g_mean_norm = float(g_mean.norm().item())
        cosines = [
            float(torch.dot(gv, g_mean).item()
                  / (max(float(gv.norm().item()) * g_mean_norm, 1e-12)))
            for gv in grad_vecs
        ]
        cos_align = statistics.mean(cosines)
    else:
        grad_var = grad_snr = cos_align = 0.0

    opt_stats = {
        "steps": len(grad_vecs),
        "active_groups": len(active_groups),
        "zero_var_groups_skipped": zero_var_groups,
        **fixed_stats,
        "grad_norm_mean": statistics.mean(grad_norms) if grad_norms else 0.0,
        "grad_norm_std": statistics.pstdev(grad_norms) if len(grad_norms) > 1 else 0.0,
        "grad_variance": grad_var,
        "grad_snr": grad_snr,
        "grad_cosine_alignment": cos_align,
    }
    if diag_rows:
        pos_ws = [d["w_pos_mean"] for d in diag_rows if d["w_pos_mean"] is not None]
        neg_ws = [d["w_neg_mean"] for d in diag_rows if d["w_neg_mean"] is not None]
        opt_stats["gate"] = {
            "w_mean": statistics.mean(d["w_mean"] for d in diag_rows),
            "w_pos_mean": statistics.mean(pos_ws) if pos_ws else None,
            "w_neg_mean": statistics.mean(neg_ws) if neg_ws else None,
            "pos_grad_mass_share": statistics.mean(d["pos_grad_mass_share"] for d in diag_rows),
            "neg_grad_mass_share": statistics.mean(d["neg_grad_mass_share"] for d in diag_rows),
            "ess_ratio": statistics.mean(d["ess_ratio"] for d in diag_rows),
        }
    return model, opt_stats


def aggregate_seeds(per_seed: list[dict], arm: str) -> dict:
    if not per_seed:
        raise ValueError(f"aggregate needs at least one seed, got none for arm {arm!r}")
    keys = [
        ("opt", "fixed_grad_norm_mean"),
        ("opt", "fixed_grad_variance"),
        ("opt", "fixed_grad_snr"),
        ("opt", "grad_norm_mean"),
        ("opt", "grad_variance"),
        ("opt", "grad_snr"),
        ("opt", "grad_cosine_alignment"),
        ("eval", "win_at_1"),
        ("eval", "selected_reward_mean"),
        ("eval", "softmax_expected_reward"),
        ("eval", "pairwise_win_acc"),
        ("eval", "logp_margin"),
        ("eval", "winner_nll"),
        ("eval", "mean_abs_logp_drift"),
    ]
    out: dict[str, dict] = {}
    for sec, k in keys:
        vals = [s[arm][sec][k] for s in per_seed]
        # a dead gradient stream scores snr inf/nan, and statistics.mean
        # carried that straight into the A/B report (verifiers_infra's rule:
        # a non-finite score is refused, not scored)
        bad = [(i, v) for i, v in enumerate(vals)
               if isinstance(v, (int, float)) and not isinstance(v, bool)
               and not math.isfinite(v)]
        if bad:
            i, v = bad[0]
            raise ValueError(
                f"seed {i}: {arm}.{sec}.{k} is not finite ({v!r}); "
                "the seed's run blew up and its metrics are not evidence")
        out[k] = {
            "mean": statistics.mean(vals),
            "std": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
        }
    if "gate" in per_seed[0][arm]["opt"]:
        gkeys = ("w_mean", "w_pos_mean", "w_neg_mean",
                 "pos_grad_mass_share", "neg_grad_mass_share", "ess_ratio")
        gate: dict[str, float | None] = {}
        for gk in gkeys:
            # w_pos_mean/w_neg_mean are None for a seed whose gate never saw
            # a positive/negative advantage; an all-None metric used to mean
            # statistics.mean([]) — a StatisticsError crash after every seed
            # had trained. Missing-in-every-seed aggregates to None.
            vals = [(i, s[arm]["opt"]["gate"][gk]) for i, s in enumerate(per_seed)
                    if s[arm]["opt"]["gate"][gk] is not None]
            bad = [(i, v) for i, v in vals
                   if isinstance(v, (int, float)) and not isinstance(v, bool)
                   and not math.isfinite(v)]
            if bad:
                i, v = bad[0]
                raise ValueError(
                    f"seed {i}: {arm}.opt.gate.{gk} is not finite ({v!r}); "
                    "the seed's run blew up and its metrics are not evidence")
            gate[gk] = statistics.mean(v for _, v in vals) if vals else None
        out["gate"] = gate
    return out


def paired_record(per_seed: list[dict], arm_a: str, arm_b: str,
                  section: str, metric: str, higher_better: bool = True) -> dict:
    wins = ties = losses = 0
    deltas = []
    for i, s in enumerate(per_seed):
        va = s[arm_a][section][metric]
        vb = s[arm_b][section][metric]
        d = va - vb
        # inf - inf (and a nan metric) is nan, which both comparisons count
        # as a LOSS: a measurement failure was silently scored as the arm
        # losing. Refuse it by name instead (verifiers_infra's rule).
        if not math.isfinite(d):
            raise ValueError(
                f"seed {i}: {arm_a}.{section}.{metric} vs {arm_b} is not "
                f"finite ({va!r} - {vb!r}); the delta is not evidence")
        deltas.append(d)
        if abs(d) < 1e-12:
            ties += 1
        elif (d > 0) == higher_better:
            wins += 1
        else:
            losses += 1
    return {
        "wins": wins, "ties": ties, "losses": losses,
        "mean_delta": statistics.mean(deltas),
    }


def run_ab_experiment(
    train_rows: list[dict],
    eval_rows: list[dict],
    seeds: list[int] = (0, 1, 2, 3, 4),
    eta: float = 1.0,
    sft_epochs: int = 8,
    rl_epochs: int = 3,
    sft_lr: float = 3e-3,
    rl_lr: float = 5e-4,
    max_len: int = 256,
    device_name: str = "cpu",
    cpu_threads: int = 1,
    adv_norm: str = "grpo",
) -> dict:
    if device_name == "cpu" and cpu_threads > 0:
        torch.set_num_threads(min(cpu_threads, os.cpu_count() or 1))
    device = torch.device(device_name)
    vocab = CodeVocab.fit(train_rows, max_vocab=1024)
    train_items = encode_rows(train_rows, vocab, max_len=max_len)
    eval_items = encode_rows(eval_rows, vocab, max_len=max_len)
    train_groups = group_rollouts(train_items)

    model_kwargs = {"vocab_size": len(vocab), "max_len": max_len,
                    "d_model": 96, "nhead": 4, "num_layers": 2, "dim_ff": 256}
    per_seed = []
    for seed in seeds:
        torch.manual_seed(seed)
        base_model = TinyCodeLM(**model_kwargs).to(device)
        sft_loss = pretrain_sft(base_model, train_items, epochs=sft_epochs,
                                batch_size=32, lr=sft_lr, seed=seed,
                                device=device)
        base_state = copy.deepcopy(base_model.state_dict())
        base_logps = score_rollouts(base_model, eval_items, device)
        base_eval = evaluate_heldout(base_model, eval_items, base_logps, device)

        seed_rec: dict = {"seed": seed, "sft_loss": sft_loss,
                          "base_sft": {"eval": base_eval}}
        for arm in ("standard_pg", "standard_pg_half", "delight_pg"):
            m, opt_stats = run_rl_arm(
                base_state, model_kwargs, train_groups, arm=arm, eta=eta,
                rl_epochs=rl_epochs, rl_lr=rl_lr, seed=seed, device=device,
                adv_norm=adv_norm,
            )
            ev = evaluate_heldout(m, eval_items, base_logps, device)
            seed_rec[arm] = {"opt": opt_stats, "eval": ev}
        per_seed.append(seed_rec)

    summary = {
        "config": {
            "seeds": list(seeds), "eta": eta, "sft_epochs": sft_epochs,
            "rl_epochs": rl_epochs, "sft_lr": sft_lr, "rl_lr": rl_lr,
            "max_len": max_len, "vocab_size": len(vocab),
            "train_rollouts": len(train_items),
            "train_groups": len(train_groups),
            "eval_rollouts": len(eval_items),
            "device": device_name,
            "adv_norm": adv_norm,
        },
        "base_sft": {
            k: {
                "mean": statistics.mean(s["base_sft"]["eval"][k] for s in per_seed),
                "std": statistics.pstdev(s["base_sft"]["eval"][k] for s in per_seed) if len(per_seed) > 1 else 0.0,
            }
            for k in ("win_at_1", "selected_reward_mean",
                      "softmax_expected_reward", "pairwise_win_acc",
                      "logp_margin", "winner_nll")
        },
        "arms": {
            arm: aggregate_seeds(per_seed, arm)
            for arm in ("standard_pg", "standard_pg_half", "delight_pg")
        },
        "paired_delight_vs_standard_pg": {
            "fixed_grad_snr": paired_record(per_seed, "delight_pg", "standard_pg", "opt", "fixed_grad_snr", True),
            "fixed_grad_variance_lower": paired_record(per_seed, "delight_pg", "standard_pg", "opt", "fixed_grad_variance", False),
            "grad_snr": paired_record(per_seed, "delight_pg", "standard_pg", "opt", "grad_snr", True),
            "grad_variance_lower": paired_record(per_seed, "delight_pg", "standard_pg", "opt", "grad_variance", False),
            "grad_cosine_alignment": paired_record(per_seed, "delight_pg", "standard_pg", "opt", "grad_cosine_alignment", True),
            "win_at_1": paired_record(per_seed, "delight_pg", "standard_pg", "eval", "win_at_1", True),
            "softmax_expected_reward": paired_record(per_seed, "delight_pg", "standard_pg", "eval", "softmax_expected_reward", True),
            "pairwise_win_acc": paired_record(per_seed, "delight_pg", "standard_pg", "eval", "pairwise_win_acc", True),
            "winner_nll_lower": paired_record(per_seed, "delight_pg", "standard_pg", "eval", "winner_nll", False),
            "drift_lower": paired_record(per_seed, "delight_pg", "standard_pg", "eval", "mean_abs_logp_drift", False),
        },
        "paired_delight_vs_standard_pg_half": {
            "fixed_grad_snr": paired_record(per_seed, "delight_pg", "standard_pg_half", "opt", "fixed_grad_snr", True),
            "fixed_grad_variance_lower": paired_record(per_seed, "delight_pg", "standard_pg_half", "opt", "fixed_grad_variance", False),
            "grad_snr": paired_record(per_seed, "delight_pg", "standard_pg_half", "opt", "grad_snr", True),
            "grad_variance_lower": paired_record(per_seed, "delight_pg", "standard_pg_half", "opt", "grad_variance", False),
            "grad_cosine_alignment": paired_record(per_seed, "delight_pg", "standard_pg_half", "opt", "grad_cosine_alignment", True),
            "win_at_1": paired_record(per_seed, "delight_pg", "standard_pg_half", "eval", "win_at_1", True),
            "softmax_expected_reward": paired_record(per_seed, "delight_pg", "standard_pg_half", "eval", "softmax_expected_reward", True),
            "pairwise_win_acc": paired_record(per_seed, "delight_pg", "standard_pg_half", "eval", "pairwise_win_acc", True),
            "winner_nll_lower": paired_record(per_seed, "delight_pg", "standard_pg_half", "eval", "winner_nll", False),
            "drift_lower": paired_record(per_seed, "delight_pg", "standard_pg_half", "eval", "mean_abs_logp_drift", False),
        },
        "per_seed": per_seed,
    }
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Real offline A/B: Delightful PG (delight.py) vs Standard PG")
    ap.add_argument("--train-jsonl", nargs="+", type=Path)
    ap.add_argument("--eval-jsonl", nargs="+", type=Path)
    ap.add_argument("--jsonl", nargs="+", type=Path,
                    help="combined JSONLs to split deterministically by task")
    ap.add_argument("--split-by-task", action="store_true")
    ap.add_argument("--eval-frac", type=float, default=0.25)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--eta", type=float, default=1.0)
    ap.add_argument("--sft-epochs", type=int, default=8)
    ap.add_argument("--rl-epochs", type=int, default=3)
    ap.add_argument("--sft-lr", type=float, default=3e-3)
    ap.add_argument("--rl-lr", type=float, default=5e-4)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out-json", type=Path)
    ap.add_argument("--adv-norm", choices=["grpo", "maxrl"], default="grpo",
                    help="group advantage normalization: GRPO std "
                         "(default) or MaxRL mean-reward (arXiv:2602.02710)")
    a = ap.parse_args(argv)

    if a.split_by_task:
        if not a.jsonl:
            ap.error("--split-by-task requires --jsonl")
        train_rows, eval_rows = split_by_task(load_jsonl_rows(a.jsonl),
                                              a.eval_frac)
    else:
        if not a.train_jsonl or not a.eval_jsonl:
            ap.error("specify --train-jsonl and --eval-jsonl, or --jsonl --split-by-task")
        train_rows = load_jsonl_rows(a.train_jsonl)
        eval_rows = load_jsonl_rows(a.eval_jsonl)

    res = run_ab_experiment(
        train_rows, eval_rows, seeds=a.seeds, eta=a.eta,
        sft_epochs=a.sft_epochs, rl_epochs=a.rl_epochs,
        sft_lr=a.sft_lr, rl_lr=a.rl_lr, max_len=a.max_len,
        device_name=a.device, cpu_threads=a.threads, adv_norm=a.adv_norm,
    )
    if a.out_json:
        a.out_json.write_text(json.dumps(res, indent=2))
    compact = {k: v for k, v in res.items() if k != "per_seed"}
    print(json.dumps(compact, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
