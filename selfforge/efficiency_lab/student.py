"""The lab's student: a weight-tied looped block with marginal-NLL halting over a
frozen head carrying two LoRA deltas - a *slow* one that ordinary SFT trains and
a *fast* one the nightly consolidator writes into the slow store.

Toy-sized on purpose (vocab 32, d_model 16): it is the CPU stand-in that lets the
harness, its guards and its report be exercised end to end in tests and in
``--simulate``. A real run injects any student with the same four methods
(``train_step``, ``probe_nll``, ``snapshot`` / ``restore``, and - for the
fast-weight arm - ``consolidate``); the arms never touch internals beyond that.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRA(nn.Module):
    """Additive low-rank delta ``B @ A`` on a frozen weight; ``B`` starts at zero."""

    def __init__(self, d_in: int, d_out: int, rank: int, gen: torch.Generator):
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.A = nn.Parameter(torch.randn(rank, d_in, generator=gen) / math.sqrt(d_in))
        self.B = nn.Parameter(torch.zeros(d_out, rank))

    @property
    def rank(self) -> int:
        return self.A.shape[0]

    def delta(self) -> torch.Tensor:
        return self.B @ self.A

    @torch.no_grad()
    def absorb(self, other: "LoRA") -> None:
        """Fold ``other`` into this delta exactly (rank grows by ``other.rank``)."""
        self.A = nn.Parameter(torch.cat([self.A, other.A], 0))
        self.B = nn.Parameter(torch.cat([self.B, other.B], 1))

    @torch.no_grad()
    def truncate(self, rank: int) -> None:
        """Keep the top-``rank`` singular directions of the delta (least-squares best)."""
        if self.rank <= rank:
            return
        u, s, vh = torch.linalg.svd(self.delta(), full_matrices=False)
        keep = min(rank, s.shape[0])
        self.A = nn.Parameter(vh[:keep])
        self.B = nn.Parameter(u[:, :keep] @ torch.diag(s[:keep]))

    @torch.no_grad()
    def reinit(self, gen: torch.Generator) -> None:
        d_in, d_out = self.A.shape[1], self.B.shape[0]
        rank = self.rank
        self.A = nn.Parameter(torch.randn(rank, d_in, generator=gen) / math.sqrt(d_in))
        self.B = nn.Parameter(torch.zeros(d_out, rank))


class Block(nn.Module):
    """Pre-norm causal self-attention + MLP (the LT2 block shape)."""

    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.ln1 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.ln2 = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=_causal(x.shape[1], x.device), need_weights=False)
        x = x + a
        return x + self.mlp(self.ln2(x))


def _causal(t: int, device) -> torch.Tensor:
    m = torch.full((t, t), float("-inf"), device=device)
    return torch.triu(m, diagonal=1)


@dataclass
class Snapshot:
    """A restorable point in a student's life (state tensors + LoRA ranks)."""

    state: dict[str, torch.Tensor]
    rank_slow: int
    rank_fast: int


@dataclass
class ForwardOut:
    logits: torch.Tensor                 # [B, T, V]
    loops: torch.Tensor                  # [B] loops actually run per sequence
    marginal: list[float]                # mean NLL gain of loop l over loop l-1


class ToyStudent(nn.Module):
    """Embedding -> weight-tied looped block -> head ``W0 + slow.delta() + fast.delta()``."""

    def __init__(self, vocab: int = 32, d_model: int = 16, n_heads: int = 2, max_loops: int = 1,
                 rank_slow: int = 4, rank_fast: int = 2, seed: int = 0):
        super().__init__()
        if max_loops < 1:
            raise ValueError("max_loops must be >= 1")
        gen = torch.Generator().manual_seed(seed)
        self.vocab, self.max_loops = vocab, max_loops
        self.embed = nn.Embedding(vocab, d_model)
        self.block = Block(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.register_buffer("W0", torch.randn(vocab, d_model, generator=gen) / math.sqrt(d_model))
        self.slow = LoRA(d_model, vocab, rank_slow, gen)
        self.fast = LoRA(d_model, vocab, rank_fast, gen)
        self.halt_eps: float | None = None      # marginal-NLL halting threshold (None = fixed depth)
        self._seed, self._consolidations = seed, 0

    # -- parameter groups -------------------------------------------------
    def base_params(self) -> list[nn.Parameter]:
        return [*self.embed.parameters(), *self.block.parameters(), *self.norm.parameters()]

    def trainable(self, part: str) -> list[nn.Parameter]:
        """``'sft'``: base + slow. ``'fast'``: base + fast (the slow store is frozen)."""
        if part == "sft":
            return self.base_params() + list(self.slow.parameters())
        if part == "fast":
            return self.base_params() + list(self.fast.parameters())
        raise ValueError(f"unknown trainable part {part!r}")

    # -- forward with halting ---------------------------------------------
    def forward(self, tokens: torch.Tensor) -> ForwardOut:
        """Loop the weight-tied block; with ``halt_eps`` a sequence stops adopting
        further loops once the marginal NLL gain of a loop falls below ``halt_eps``
        (its logits stay those of its last adopted loop). Without ``halt_eps`` every
        sequence runs ``max_loops`` (fixed depth)."""
        x = self.embed(tokens)
        b = tokens.shape[0]
        active = torch.ones(b, dtype=torch.bool, device=tokens.device)   # still adopting loops
        logits = torch.zeros(b, tokens.shape[1], self.vocab, device=tokens.device)
        loops = torch.zeros(b, dtype=torch.long, device=tokens.device)
        marginal: list[float] = []
        prev_nll = None
        for ell in range(1, self.max_loops + 1):
            x = x + self.block(self.norm(x))
            step_logits = self.norm(x) @ (self.W0 + self.slow.delta() + self.fast.delta()).T
            nll = _seq_nll(step_logits, tokens)                     # [B]
            if ell == 1:
                adopt = torch.ones_like(active)
            else:
                adopt = active
                marginal.append(float((prev_nll - nll)[active].mean().detach()))
            logits = torch.where(adopt[:, None, None], step_logits, logits)
            loops = torch.where(adopt, torch.full_like(loops, ell), loops)
            if ell >= 2 and self.halt_eps is not None:
                active = active & ((prev_nll - nll) >= self.halt_eps)
            prev_nll = nll if prev_nll is None else torch.where(adopt, nll, prev_nll)
            if not bool(active.any()):
                break
        self.last_loops, self.last_marginal = loops.detach(), list(marginal)
        return ForwardOut(logits=logits, loops=loops, marginal=marginal)

    def nll(self, tokens: torch.Tensor) -> torch.Tensor:
        """Mean next-token NLL of a [B, T] batch (scalar tensor)."""
        return _seq_nll(self(tokens).logits, tokens).mean()

    # -- one optimizer step -----------------------------------------------
    def train_step(self, tokens: torch.Tensor, weights: torch.Tensor, opt: torch.optim.Optimizer,
                   part: str = "sft") -> float:
        """Weighted cross-entropy step; returns the loss before the update."""
        weights = weights.to(tokens.device)
        out = self(tokens)
        per = _seq_nll(out.logits, tokens)                          # [B]
        loss = (per * weights).sum() / weights.sum().clamp(min=1e-6)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return float(loss.detach())

    # -- fast-weight bookkeeping --------------------------------------------
    @torch.no_grad()
    def consolidate(self, truncate_rank: int | None = None) -> None:
        """Fold the fast delta into the slow store and reset the fast weights."""
        self.slow.absorb(self.fast)
        if truncate_rank is not None:
            self.slow.truncate(truncate_rank)
        self._consolidations += 1
        self.fast.reinit(torch.Generator().manual_seed(self._seed + 7919 * self._consolidations))

    def snapshot(self) -> "Snapshot":
        """Full state including the LoRA ranks (a consolidation changes them)."""
        return Snapshot({k: v.detach().clone() for k, v in self.state_dict().items()}, self.slow.rank, self.fast.rank)

    @torch.no_grad()
    def restore(self, snap: "Snapshot") -> None:
        # a folded night grew the slow store: put the shapes back before loading
        for lora, rank in ((self.slow, snap.rank_slow), (self.fast, snap.rank_fast)):
            if lora.rank != rank:
                d_in, d_out = lora.A.shape[1], lora.B.shape[0]
                lora.A = nn.Parameter(torch.zeros(rank, d_in))
                lora.B = nn.Parameter(torch.zeros(d_out, rank))
        self.load_state_dict(snap.state, strict=True)


def _seq_nll(logits: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """Per-sequence mean next-token NLL (position t predicts token t+1)."""
    if tokens.shape[1] < 2:
        return torch.zeros(tokens.shape[0], device=tokens.device)
    lg = logits[:, :-1].reshape(-1, logits.shape[-1])
    tg = tokens[:, 1:].reshape(-1)
    per_tok = F.cross_entropy(lg, tg, reduction="none").view(tokens.shape[0], -1)
    return per_tok.mean(-1)
