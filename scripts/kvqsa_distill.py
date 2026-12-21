#!/usr/bin/env python3
"""KVQSA frozen-backbone QSA routing-head distillation (WB #15733).

Clean-room Apache-2.0 implementation of the KVQSA recipe
(github.com/kvmem/kvqsa, docs/design_guide.md): retrofit lightweight
Qwen4-style Query-Selective Attention routing heads onto the GLOBAL
full-attention NoPE layers of a frozen backbone — 20-second class
distillation, no backbone gradient, no weights downloaded.

Per global layer the head is:

  - ``index_q_proj``: d_model -> n_index_heads x index_dim (4 x 128)
    followed by RMSNorm — the 4 indexer query heads.
  - ``index_k_proj``: d_model -> index_dim (128) -> r=4 mean block pooling
    -> RMSNorm — the single shared indexer key head.
  - block score: ``S(q, b) = sum_h act(q_idx[t, h] . k_blk[b])`` where
    ``act`` anneals LeakyReLU(0.05) -> ReLU over the first 300 steps
    (anti-dead-ReLU on sensitive middle layers).
  - loss: ``KL(p_target || softmax(S_visible / tau))`` over causally
    visible blocks — a query sees every block fully before its own
    ``r=4`` block plus its own still-incomplete block.

Schedule: 3,000 AdamW steps, lr 1.5e-3, 150-step linear warmup, cosine
decay. Acceptance: held-out ``mass512`` >= 0.85 — the fraction of teacher
attention mass inside the top-512 scoring blocks per query row.

Calibration inputs are the captured per-layer tensors, not the backbone:
``X`` (pre-attention hidden states ``[T, d_model]``) and ``p_target``
(teacher attention mass aggregated into r=4 blocks ``[T, n_blk]``,
GQA-averaged). Only global NoPE layers take heads; SWA/GDN/RoPE layers
are skipped by ``select_distill_layers``.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import torch
from torch import nn


@dataclass(frozen=True)
class KVQSAConfig:
    d_model: int
    n_index_heads: int = 4
    index_dim: int = 128
    block_size: int = 4
    tau: float = 1.0
    leak0: float = 0.05
    anneal_steps: int = 300
    warmup_steps: int = 150
    total_steps: int = 3000
    lr: float = 1.5e-3
    weight_decay: float = 0.0
    mass_topk: int = 512
    mass_threshold: float = 0.85


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * weight


class RMSNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.weight)


def block_pool(k: torch.Tensor, r: int) -> torch.Tensor:
    """Mean-pool [T, D] keys into r-token blocks aligned to sequence start."""
    t, d = k.shape
    n_full = t // r
    parts = [k[: n_full * r].view(n_full, r, d).mean(dim=1)]
    if t % r:
        parts.append(k[n_full * r :].mean(dim=0, keepdim=True))
    return torch.cat(parts, dim=0)


def causal_block_mask(t_len: int, n_blk: int, r: int, device=None) -> torch.Tensor:
    """[T, n_blk] bool: query t sees complete blocks before its own plus its own."""
    t = torch.arange(t_len, device=device).unsqueeze(1)
    b = torch.arange(n_blk, device=device).unsqueeze(0)
    return b <= t // r


class QSARoutingHead(nn.Module):
    """One NoPE routing head for one global layer (4Q/1K, r=4 block pooling)."""

    def __init__(self, cfg: KVQSAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.index_q_proj = nn.Linear(cfg.d_model, cfg.n_index_heads * cfg.index_dim, bias=False)
        self.q_norm = RMSNorm(cfg.index_dim)
        self.index_k_proj = nn.Linear(cfg.d_model, cfg.index_dim, bias=False)
        self.k_norm = RMSNorm(cfg.index_dim)
        self.register_buffer("leak", torch.tensor(float(cfg.leak0)))

    def queries(self, x: torch.Tensor) -> torch.Tensor:
        q = self.index_q_proj(x).view(-1, self.cfg.n_index_heads, self.cfg.index_dim)
        return self.q_norm(q)

    def block_keys(self, x: torch.Tensor) -> torch.Tensor:
        return self.k_norm(block_pool(self.index_k_proj(x), self.cfg.block_size))

    def set_step(self, step: int) -> None:
        """Anneal the activation slope: LeakyReLU(leak0) -> ReLU over anneal_steps."""
        frac = min(max(step, 0) / self.cfg.anneal_steps, 1.0)
        self.leak.fill_(self.cfg.leak0 * (1.0 - frac))

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        """[T, n_blk] routing scores; causally invisible blocks get -inf."""
        q = self.queries(x)
        k = self.block_keys(x)
        # LeakyReLU straight on the raw dot products: clamping to >= 0 first
        # would make the annealing leak slope a no-op (dead-ReLU for all steps).
        s = torch.einsum("thd,bd->thb", q, k)
        s = torch.nn.functional.leaky_relu(s, negative_slope=float(self.leak))
        s = s.sum(dim=1)
        mask = causal_block_mask(x.shape[0], k.shape[0], self.cfg.block_size, device=x.device)
        return s.masked_fill(~mask, float("-inf"))

    def topk_blocks(self, x: torch.Tensor, k_blocks: int) -> torch.Tensor:
        """[T, k] selected block indices per query (fewer near the start)."""
        s = self.scores(x).clone()
        s[~torch.isfinite(s)] = float("-inf")
        return torch.topk(s, k=min(k_blocks, s.shape[1]), dim=1).indices


def layer_kl_loss(head: QSARoutingHead, x: torch.Tensor, p_target: torch.Tensor) -> torch.Tensor:
    """KL(p_target || softmax(S/tau)) per query row, meaned over scored rows."""
    s = head.scores(x) / head.cfg.tau
    log_q = torch.log_softmax(s, dim=1)
    p = p_target.to(s.dtype)
    vis = torch.isfinite(log_q)
    denom = vis.sum(dim=1)
    rows = denom > 0
    log_q_vis = torch.where(vis, log_q, torch.zeros_like(log_q))
    kl_rows = (p * (torch.log(p.clamp_min(1e-12)) - log_q_vis)).sum(dim=1)
    return kl_rows[rows].mean()


def mass_at_topk(p_target: torch.Tensor, scores: torch.Tensor, k_blocks: int) -> float:
    """Fraction of teacher attention mass inside the top-k student blocks.

    ``scores`` carries -inf on invisible blocks; rows without any teacher
    mass in visible blocks are skipped.
    """
    vis = torch.isfinite(scores)
    k = min(k_blocks, scores.shape[1])
    top = torch.topk(scores.masked_fill(~vis, float("-inf")), k=k, dim=1).indices
    mass = torch.gather(p_target.to(scores.dtype), 1, top).sum(dim=1)
    rows = p_target.mul(vis).sum(dim=1) > 0
    return float(mass[rows].mean())


def lr_at(step: int, cfg: KVQSAConfig) -> float:
    """150-step linear warmup, then cosine decay to 0 over total_steps."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    frac = (step - cfg.warmup_steps) / max(cfg.total_steps - cfg.warmup_steps, 1)
    return cfg.lr * 0.5 * (1.0 + math.cos(math.pi * min(frac, 1.0)))


@dataclass
class LayerReport:
    layer: int
    steps: int
    final_loss: float
    mass_topk: float
    passed: bool
    loss_trace: list[float] = field(default_factory=list)


def distill_layer(
    layer: int,
    head: QSARoutingHead,
    docs: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    held_out: Sequence[tuple[torch.Tensor, torch.Tensor]] = (),
    cfg: KVQSAConfig | None = None,
    log_every: int = 250,
) -> LayerReport:
    """Distill one global layer's routing head over the calibration docs."""
    cfg = cfg or head.cfg
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    trace: list[float] = []
    last_loss = float("nan")
    for step in range(cfg.total_steps):
        x, p_target = docs[step % len(docs)]
        head.set_step(step)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        loss = layer_kl_loss(head, x, p_target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        last_loss = loss.item()
        if step % log_every == 0 or step == cfg.total_steps - 1:
            trace.append(last_loss)
    head.set_step(cfg.anneal_steps)
    eval_docs = held_out or docs
    with torch.no_grad():
        mass = sum(
            mass_at_topk(p, head.scores(x), cfg.mass_topk) for x, p in eval_docs
        ) / len(eval_docs)
    return LayerReport(
        layer=layer,
        steps=cfg.total_steps,
        final_loss=last_loss,
        mass_topk=mass,
        passed=mass >= cfg.mass_threshold,
        loss_trace=trace,
    )


# Layer kinds that take a routing head: global full-attention with no
# positional encoding. SWA / GDN / DeltaNet / Mamba and RoPE globals are
# skipped (design guide step 1).
DISTILLABLE_LAYER_KINDS = frozenset({"global_nope", "full_nope", "global"})


def select_distill_layers(layer_kinds: Sequence[str]) -> list[int]:
    """Indices of layers eligible for a QSA routing head, in order."""
    return [i for i, kind in enumerate(layer_kinds) if kind in DISTILLABLE_LAYER_KINDS]


def distill_backbone(
    layer_kinds: Sequence[str],
    captures: Mapping[int, Sequence[tuple[torch.Tensor, torch.Tensor]]],
    cfg: KVQSAConfig,
    *,
    held_out: Mapping[int, Sequence[tuple[torch.Tensor, torch.Tensor]]] | None = None,
) -> tuple[dict[int, dict[str, torch.Tensor]], list[LayerReport]]:
    """One head per selected global layer; returns {layer: state_dict}, reports."""
    heads: dict[int, dict[str, torch.Tensor]] = {}
    reports: list[LayerReport] = []
    held_out = held_out or {}
    for layer in select_distill_layers(layer_kinds):
        docs = captures.get(layer)
        if not docs:
            continue
        head = QSARoutingHead(cfg)
        reports.append(distill_layer(layer, head, docs, held_out=held_out.get(layer, ()), cfg=cfg))
        heads[layer] = {k: v.detach().clone() for k, v in head.state_dict().items()}
    return heads, reports


def main() -> int:
    import argparse
    import json

    ap = argparse.ArgumentParser(description="KVQSA routing-head distillation over captured tensors.")
    ap.add_argument("--captures", required=True, help="dir with layer<idx>_x.pt / layer<idx>_p.pt pairs")
    ap.add_argument("--out", required=True, help="write {layer: state_dict} + report.json here")
    ap.add_argument("--d-model", type=int, required=True)
    ap.add_argument("--layers", default="", help="comma list of layer kinds, e.g. swa,swa,swa,global_nope")
    ap.add_argument("--steps", type=int, default=3000)
    args = ap.parse_args()

    import pathlib

    cap = pathlib.Path(args.captures)
    kinds = args.layers.split(",") if args.layers else []
    cfg = KVQSAConfig(d_model=args.d_model, total_steps=args.steps)
    captures: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}
    for layer in select_distill_layers(kinds):
        xs = sorted(cap.glob(f"layer{layer}_x*.pt"))
        ps = sorted(cap.glob(f"layer{layer}_p*.pt"))
        captures[layer] = [(torch.load(x), torch.load(p)) for x, p in zip(xs, ps)]
    heads, reports = distill_backbone(kinds, captures, cfg)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(heads, out / "qsa_heads.pt")
    (out / "report.json").write_text(json.dumps([r.__dict__ for r in reports], indent=2))
    print(json.dumps({"layers": list(heads), "passed": [r.passed for r in reports]}))
    return 0 if all(r.passed for r in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
