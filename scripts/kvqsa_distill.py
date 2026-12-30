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

The second half of the file is the KV bridge (Halo winner transfer #5):
a shallow speculator draft that attends over verifier tap-layer KV reads
it through a rank-capped linear bridge instead of raw layer-skip reuse.
Verifier and draft trunk stay frozen; only the bridge trains, against a
``KVBridgeDoc`` of captured tensors plus a caller-supplied frozen draft
forward. The loss is forward KL on the bridged draft distribution plus
MSE over unit-normalized K and V rows (``normalized_mse``).
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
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


_SCORE_TILE_ROWS = 512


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
        r = self.cfg.block_size
        leak = float(self.leak)
        n_blocks = k.size(0)
        query_blocks = torch.arange(q.size(0), device=q.device) // r
        key_blocks = torch.arange(n_blocks, device=k.device)
        tiles = []
        for i, queries in enumerate(q.split(_SCORE_TILE_ROWS, dim=0)):
            start = i * _SCORE_TILE_ROWS
            end = start + queries.size(0)
            # Skip key blocks that are invisible to every query in this tile.
            visible_prefix = (end + r - 1) // r
            dots = queries @ k[:visible_prefix].T
            # Apply the annealed slope to each head before reducing the heads.
            scores = torch.nn.functional.leaky_relu(dots, negative_slope=leak).sum(dim=1)
            mask = key_blocks[:visible_prefix] > query_blocks[start:end, None]
            scores = scores.masked_fill(mask, float("-inf"))
            if visible_prefix < n_blocks:
                scores = torch.nn.functional.pad(scores, (0, n_blocks - visible_prefix), value=float("-inf"))
            tiles.append(scores)
        return tiles[0] if len(tiles) == 1 else torch.cat(tiles, dim=0)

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


# --- KV bridge (Halo winner transfer #5) --------------------------------
#
# A shallow draft (3-5 layers) that reuses a deep verifier's KV cache by
# raw layer index collapses: the drafter's trained query geometry does not
# match layer-36 K/V. The bridge is a rank-capped linear map per
# (draft layer, verifier tap layer) pair; distillation trains only the
# bridge while the verifier and draft trunks stay frozen.


@dataclass(frozen=True)
class KVBridgeConfig:
    d_in: int
    d_out: int
    rank: int = 64
    tau: float = 1.0
    kl_weight: float = 1.0
    kv_mse_weight: float = 1.0
    warmup_steps: int = 150
    total_steps: int = 3000
    lr: float = 1.5e-3
    weight_decay: float = 0.0
    cos_threshold: float = 0.9
    eps: float = 1e-8


class KVBridge(nn.Module):
    """One rank-capped map, verifier KV width -> draft KV width.

    ``up @ down`` caps the effective map at ``cfg.rank``; the bottleneck
    keeps the bridge on shared cross-layer geometry instead of memorising
    one deep layer's KV quirks.
    """

    def __init__(self, cfg: KVBridgeConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.down = nn.Linear(cfg.d_in, cfg.rank, bias=False)
        self.up = nn.Linear(cfg.rank, cfg.d_out, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))

    def effective_matrix(self) -> torch.Tensor:
        return self.up.weight @ self.down.weight

    def effective_rank(self) -> int:
        return int(torch.linalg.matrix_rank(self.effective_matrix()))


class LayerKVBridge(nn.Module):
    """K and V bridges for one (draft layer <- verifier tap layer) pair."""

    def __init__(self, cfg: KVBridgeConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.k = KVBridge(cfg)
        self.v = KVBridge(cfg)

    def forward(self, k_ver: torch.Tensor, v_ver: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.k(k_ver), self.v(v_ver)


def normalized_mse(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """MSE over unit-normalized rows: direction must match, scale is free.

    Verifier and draft KV live at different magnitudes; matching unit rows
    keeps the loss on the geometry the bridge actually has to learn.
    """
    if pred.shape != target.shape:
        raise ValueError(f"normalized_mse shape mismatch: {tuple(pred.shape)} vs {tuple(target.shape)}")
    p = pred / pred.norm(dim=-1, keepdim=True).clamp_min(eps)
    t = target / target.norm(dim=-1, keepdim=True).clamp_min(eps)
    return torch.nn.functional.mse_loss(p, t)


def row_cosine_mean(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> float:
    """Mean per-row cosine similarity, the bridge acceptance metric."""
    if pred.shape != target.shape:
        raise ValueError(f"row_cosine_mean shape mismatch: {tuple(pred.shape)} vs {tuple(target.shape)}")
    p = pred / pred.norm(dim=-1, keepdim=True).clamp_min(eps)
    t = target / target.norm(dim=-1, keepdim=True).clamp_min(eps)
    return float((p * t).sum(dim=-1).mean())


def forward_kl_loss(
    p_target: torch.Tensor,
    logits: torch.Tensor,
    tau: float = 1.0,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """KL(p_target || softmax(logits/tau)) per row, meaned over (masked) rows."""
    log_q = torch.log_softmax(logits / tau, dim=-1)
    p = p_target.to(log_q.dtype)
    kl = (p * (torch.log(p.clamp_min(1e-12)) - log_q)).sum(dim=-1)
    if mask is None:
        return kl.mean()
    m = mask.to(kl.dtype)
    return (kl * m).sum() / m.sum().clamp_min(1)


@dataclass(frozen=True)
class KVBridgeDoc:
    """Frozen captured tensors for one calibration sequence.

    ``k_ver``/``v_ver`` come from the verifier tap layer; ``k_draft``/
    ``v_draft`` are the drafter's own KV for the same rows (the bridge
    target); ``p_target`` is the teacher distribution per position;
    ``draft_input`` is whatever the frozen ``draft_forward`` consumes.
    """

    k_ver: torch.Tensor
    v_ver: torch.Tensor
    k_draft: torch.Tensor
    v_draft: torch.Tensor
    p_target: torch.Tensor
    draft_input: torch.Tensor


BridgeForward = Callable[[torch.Tensor, torch.Tensor, KVBridgeDoc], torch.Tensor]


def kv_bridge_loss(
    k_hat: torch.Tensor,
    v_hat: torch.Tensor,
    doc: KVBridgeDoc,
    draft_logits: torch.Tensor,
    cfg: KVBridgeConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Forward KL on the bridged draft distribution + normalized KV MSE."""
    kl = forward_kl_loss(doc.p_target, draft_logits, cfg.tau)
    mse = normalized_mse(k_hat, doc.k_draft, cfg.eps) + normalized_mse(
        v_hat, doc.v_draft, cfg.eps
    )
    total = cfg.kl_weight * kl + cfg.kv_mse_weight * mse
    stats = {
        "kl": float(kl.detach()),
        "kv_mse": float(mse.detach()),
        "loss": float(total.detach()),
    }
    return total, stats


@dataclass
class BridgeReport:
    draft_layer: int
    tap_layer: int
    steps: int
    final_loss: float
    cos_k: float
    cos_v: float
    kl: float
    passed: bool
    loss_trace: list[float] = field(default_factory=list)


def distill_kv_bridge(
    draft_layer: int,
    tap_layer: int,
    bridge: LayerKVBridge,
    docs: Sequence[KVBridgeDoc],
    *,
    draft_forward: BridgeForward,
    held_out: Sequence[KVBridgeDoc] = (),
    cfg: KVBridgeConfig | None = None,
    log_every: int = 250,
) -> BridgeReport:
    """Distill one bridge; only bridge parameters take an optimizer step.

    ``draft_forward(k_hat, v_hat, doc) -> [T, vocab] logits`` wraps the
    frozen drafter: gradient flows through the bridged KV into the bridge,
    never into trunk weights (the optimizer sees only bridge parameters).
    """
    cfg = cfg or bridge.cfg
    opt = torch.optim.AdamW(bridge.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    trace: list[float] = []
    last_loss = float("nan")
    for step in range(cfg.total_steps):
        doc = docs[step % len(docs)]
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        k_hat, v_hat = bridge(doc.k_ver, doc.v_ver)
        logits = draft_forward(k_hat, v_hat, doc)
        loss, _ = kv_bridge_loss(k_hat, v_hat, doc, logits, cfg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        last_loss = loss.item()
        if step % log_every == 0 or step == cfg.total_steps - 1:
            trace.append(last_loss)
    eval_docs = held_out or docs
    cos_k = cos_v = kl = 0.0
    with torch.no_grad():
        for doc in eval_docs:
            k_hat, v_hat = bridge(doc.k_ver, doc.v_ver)
            cos_k += row_cosine_mean(k_hat, doc.k_draft, cfg.eps)
            cos_v += row_cosine_mean(v_hat, doc.v_draft, cfg.eps)
            kl += float(forward_kl_loss(doc.p_target, draft_forward(k_hat, v_hat, doc), cfg.tau))
    n = len(eval_docs)
    cos_k, cos_v, kl = cos_k / n, cos_v / n, kl / n
    return BridgeReport(
        draft_layer=draft_layer,
        tap_layer=tap_layer,
        steps=cfg.total_steps,
        final_loss=last_loss,
        cos_k=cos_k,
        cos_v=cos_v,
        kl=kl,
        passed=min(cos_k, cos_v) >= cfg.cos_threshold,
        loss_trace=trace,
    )


def distill_kv_bridges(
    pairs: Sequence[tuple[int, int]],
    captures: Mapping[tuple[int, int], Sequence[KVBridgeDoc]],
    cfg: KVBridgeConfig,
    *,
    draft_forwards: Mapping[tuple[int, int], BridgeForward] | BridgeForward,
    held_out: Mapping[tuple[int, int], Sequence[KVBridgeDoc]] | None = None,
) -> tuple[dict[tuple[int, int], dict[str, torch.Tensor]], list[BridgeReport]]:
    """One bridge per (draft_layer, tap_layer) pair; {pair: state_dict}, reports."""
    heads: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
    reports: list[BridgeReport] = []
    held_out = held_out or {}
    for pair in pairs:
        docs = captures.get(pair)
        if not docs:
            continue
        fwd = draft_forwards[pair] if isinstance(draft_forwards, Mapping) else draft_forwards
        bridge = LayerKVBridge(cfg)
        reports.append(
            distill_kv_bridge(
                pair[0], pair[1], bridge, docs,
                draft_forward=fwd,
                held_out=held_out.get(pair, ()),
                cfg=cfg,
            )
        )
        heads[pair] = {k: v.detach().clone() for k, v in bridge.state_dict().items()}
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
