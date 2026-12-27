#!/usr/bin/env python3
"""Baidu OmegaLoop training and decoding components (WB #374, arXiv:2612.35519).

Implements the three OmegaLoop mechanisms paired with ``dflash2_speculator_recipe``:

  1. Cross-Loop Residual (CLR) looped backbone with per-pass KV caches and
     uniform first-pass KV context (Section 2.3, Section 3.1-3.2).
  2. Single-loop attention-only stop-gradient MTP drafter sharing frozen
     backbone norms, FFN/MoE, embeddings, and readout, adding only attention
     projections + M-1 learned mask embeddings (<= 0.70% of backbone params)
     with asymmetric next-token draft alignment (Section 3.2-3.3, Eq. 7, 9).
  3. FLOPs-aligned stratified stochastic loop training (Section 2.4, Eq. 5-6)
     and two-stage lossless Aggressive Speculative Decoding (Section 3.2, Eq. 8).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Paper defaults & validation helpers (re-exported by dflash2_speculator_recipe)
# ---------------------------------------------------------------------------
FIRST_PASS_KV_INDEX = 0  # the drafter reads only pass-1 KV entries
DEFAULT_MTP_BLOCK_SIZE = 8  # M draft tokens per block
DEFAULT_MTP_LAMBDA = 0.1  # CE vs L1 distribution-matching mix
DEFAULT_MTP_WEIGHT_DECAY = 7.0  # w_j = exp(-(j-1)/7)
DEFAULT_DRAFTER_PARAM_FRACTION = 0.007  # attention-only head: 0.70% of backbone
DEFAULT_LOOP_BATCH_SIZE = 64
DEFAULT_LOOP_K_FIX = 2
DEFAULT_LOOP_DEPTH_COUNTS: tuple[int, ...] = (28, 16, 12, 8)
DEFAULT_ASD_SHALLOW_DEPTH = 1
DEFAULT_ASD_ACCEPT_THRESHOLD = 4
DEFAULT_ASD_MAX_BLOCKS = 4

OMEGALOOP_DRAFTER_ATTN_MODULES: tuple[str, ...] = (
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
)


def mtp_position_weights(
    block_size: int = DEFAULT_MTP_BLOCK_SIZE,
    *,
    decay: float = DEFAULT_MTP_WEIGHT_DECAY,
) -> list[float]:
    """Per-draft-position weights w_j = exp(-(j-1)/decay): the first rejection
    invalidates the suffix, so earlier positions weigh more."""
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
        raise ValueError(f"mtp block_size must be an integer >= 1, got {block_size!r}")
    if (
        isinstance(decay, bool)
        or not isinstance(decay, (int, float))
        or not math.isfinite(decay)
        or decay <= 0
    ):
        raise ValueError(f"mtp weight decay must be finite and positive, got {decay!r}")
    return [math.exp(-j / decay) for j in range(block_size)]


def omegaloop_mtp_loss(
    draft_logits: torch.Tensor,
    target_ids: torch.Tensor,
    teacher_probs: torch.Tensor,
    *,
    lam: float = DEFAULT_MTP_LAMBDA,
    decay: float = DEFAULT_MTP_WEIGHT_DECAY,
) -> tuple[torch.Tensor, dict[str, float]]:
    """OmegaLoop MTP loss: per-position w_j[lambda * CE + (1 - lambda) * ||p - q||_1].

    ``draft_logits`` [batch, M, vocab]: the drafter's distribution per draft
    position. ``teacher_probs`` [batch, M, vocab]: the backbone's exit
    distribution at its loop depth — it MUST arrive detached: stop-gradient
    means MTP gradients never update backbone parameters. ``target_ids``
    [batch, M] are the ground-truth next tokens.
    """
    if draft_logits.ndim != 3:
        raise ValueError("draft_logits must be [batch, mtp_block, vocab]")
    if teacher_probs.shape != draft_logits.shape:
        raise ValueError("teacher_probs and draft_logits must share shape")
    b, m, vocab = draft_logits.shape
    if target_ids.shape != (b, m):
        raise ValueError(f"target_ids must be [batch, mtp_block] = {(b, m)}")
    if b < 1 or m < 1 or vocab < 1:
        raise ValueError(
            f"draft_logits dimensions [batch, mtp_block, vocab] must all be >= 1, got {(b, m, vocab)}"
        )
    if teacher_probs.requires_grad:
        raise ValueError(
            "teacher_probs carries grad: detach it first — stop-gradient forbids "
            "MTP gradients from reaching the backbone"
        )
    if (
        isinstance(lam, bool)
        or not isinstance(lam, (int, float))
        or not math.isfinite(lam)
        or not 0 <= lam <= 1
    ):
        raise ValueError(f"mtp lambda must lie in [0, 1], got {lam!r}")
    if not draft_logits.is_floating_point():
        raise ValueError("draft_logits must be a floating-point tensor")
    if not teacher_probs.is_floating_point():
        raise ValueError("teacher_probs must be a floating-point tensor")
    if target_ids.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError(f"target_ids must be an integer tensor, got dtype {target_ids.dtype}")
    target_idx = target_ids.to(torch.int64)
    lo = int(target_idx.min().item())
    hi = int(target_idx.max().item())
    if lo < 0 or hi >= vocab:
        raise ValueError(
            f"target_ids must lie in [0, {vocab}), got range [{lo}, {hi}]"
        )
    log_q = F.log_softmax(draft_logits, dim=-1)
    q = log_q.exp()
    ce = -log_q.gather(-1, target_idx.unsqueeze(-1)).squeeze(-1)
    l1 = (teacher_probs.to(q.dtype) - q).abs().sum(dim=-1)
    weights = draft_logits.new_tensor(mtp_position_weights(m, decay=decay))
    per_pos = lam * ce + (1.0 - lam) * l1
    loss = (per_pos * weights).sum() / (weights.sum() * b)
    stats = {
        "loss": float(loss.detach()),
        "ce_mean": float((ce * weights).sum().detach() / (weights.sum() * b)),
        "l1_mean": float((l1 * weights).sum().detach() / (weights.sum() * b)),
        "weight_sum": float(weights.sum()),
    }
    return loss, stats


def validate_loop_depth_counts(
    depth_counts: Sequence[int],
    batch_size: int,
    k_fix: int,
) -> tuple[int, ...]:
    """FLOPs-aligned stratified depth counts: positive ints summing to the
    batch, with sum(k * n_k) = B * k_fix so core passes match the baseline."""
    counts = tuple(depth_counts)
    if not counts or any(
        isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in counts
    ):
        raise ValueError(f"loop depth counts must be positive integers, got {counts!r}")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"loop batch_size must be an integer >= 1, got {batch_size!r}")
    if isinstance(k_fix, bool) or not isinstance(k_fix, int) or k_fix < 1:
        raise ValueError(f"loop k_fix must be an integer >= 1, got {k_fix!r}")
    if sum(counts) != batch_size:
        raise ValueError(
            f"loop depth counts sum to {sum(counts)}, batch is {batch_size}: "
            "every sequence needs a depth assignment"
        )
    passes = sum((k + 1) * n for k, n in enumerate(counts))
    if passes != batch_size * k_fix:
        raise ValueError(
            f"loop depth counts spend {passes} core passes, baseline spends "
            f"{batch_size * k_fix}: allocation is not FLOPs-aligned"
        )
    return counts


def loop_depth_assignments(
    depth_counts: Sequence[int],
    batch_size: int,
    k_fix: int,
    *,
    seed: int | None = None,
) -> list[int]:
    """One depth per sequence, shuffled across the batch each step (paper §2.4)."""
    counts = validate_loop_depth_counts(depth_counts, batch_size, k_fix)
    depths = [d for d, n in enumerate(counts, start=1) for _ in range(n)]
    random.Random(seed).shuffle(depths)
    return depths


def mtp_drafter_param_budget(
    backbone_params: int,
    *,
    fraction: float = DEFAULT_DRAFTER_PARAM_FRACTION,
) -> int:
    """Trainable-parameter ceiling for the attention-only MTP head."""
    if isinstance(backbone_params, bool) or not isinstance(backbone_params, int) \
            or backbone_params < 1:
        raise ValueError(f"backbone_params must be an integer >= 1, got {backbone_params!r}")
    if not math.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError(f"drafter param fraction must lie in (0, 1), got {fraction!r}")
    return int(backbone_params * fraction)


def check_drafter_param_budget(
    trainable_params: int,
    backbone_params: int,
    *,
    fraction: float = DEFAULT_DRAFTER_PARAM_FRACTION,
) -> None:
    """Refuse a drafter heavier than the paper's 0.70% attention-only head."""
    budget = mtp_drafter_param_budget(backbone_params, fraction=fraction)
    if not (isinstance(trainable_params, int) and trainable_params >= 0):
        raise ValueError(f"trainable_params must be an integer >= 0, got {trainable_params!r}")
    if trainable_params > budget:
        raise ValueError(
            f"drafter trains {trainable_params} params, above the {fraction:.2%} "
            f"attention-only budget of {budget} on a {backbone_params}-param backbone"
        )


def assert_first_pass_kv(kv_pass_index: int) -> int:
    """The drafter reads only the backbone's first-pass KV cache — deeper or
    mixed contexts tie it to one target depth (LoopMax's mismatch)."""
    if kv_pass_index != 1:
        raise ValueError(
            f"uniform first-pass KV context requires kv_pass_index 1, got {kv_pass_index!r}"
        )
    return FIRST_PASS_KV_INDEX


def omegaloop_drafter_tensor_names(
    prelude_layers: int = 1,
    core_layers: int = 8,
    coda_layers: int = 2,
    *,
    prefix: str = "omegaloop_drafter",
) -> list[str]:
    """Checkpoint tensor names for the attention-only OmegaLoop MTP drafter."""
    total_layers = prelude_layers + core_layers + coda_layers
    names = [
        f"{prefix}.{i}.{mod}"
        for i in range(total_layers)
        for mod in OMEGALOOP_DRAFTER_ATTN_MODULES
    ]
    names.append(f"{prefix}.mask_embeddings")
    return names


@dataclass
class OmegaLoopOptions:
    """Knobs a recipe card carries when OmegaLoop MTP training is on."""

    mtp_block_size: int = DEFAULT_MTP_BLOCK_SIZE
    mtp_lambda: float = DEFAULT_MTP_LAMBDA
    mtp_weight_decay: float = DEFAULT_MTP_WEIGHT_DECAY
    kv_context_pass: int = 1
    stop_gradient: bool = True
    drafter_param_fraction: float = DEFAULT_DRAFTER_PARAM_FRACTION
    loop_batch_size: int = DEFAULT_LOOP_BATCH_SIZE
    loop_k_fix: int = DEFAULT_LOOP_K_FIX
    loop_depth_counts: tuple[int, ...] = DEFAULT_LOOP_DEPTH_COUNTS

    def validate(self) -> None:
        for name in ("mtp_lambda", "mtp_weight_decay", "drafter_param_fraction"):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ValueError(f"omegaloop {name} must be finite, got {value!r}")
        if not 0 <= self.mtp_lambda <= 1:
            raise ValueError("omegaloop mtp_lambda must lie in [0, 1]")
        if self.mtp_weight_decay <= 0:
            raise ValueError("omegaloop mtp_weight_decay must be positive")
        if not 0 < self.drafter_param_fraction < 1:
            raise ValueError("omegaloop drafter_param_fraction must lie in (0, 1)")
        if isinstance(self.mtp_block_size, bool) or not isinstance(self.mtp_block_size, int) \
                or self.mtp_block_size < 1:
            raise ValueError(f"omegaloop mtp_block_size must be an integer >= 1, got {self.mtp_block_size!r}")
        if not isinstance(self.stop_gradient, bool) or not self.stop_gradient:
            raise ValueError(
                "omegaloop requires stop_gradient: the backbone is frozen against MTP loss"
            )
        assert_first_pass_kv(self.kv_context_pass)
        validate_loop_depth_counts(
            self.loop_depth_counts, self.loop_batch_size, self.loop_k_fix
        )

    def to_yaml_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "drafter": {
                "arch": "single-loop attention-only MTP head",
                "shares_backbone": True,
                "trainable_modules": ["attention_projections", "mask_embeddings"],
                "mask_embeddings": self.mtp_block_size - 1,
                "param_fraction": self.drafter_param_fraction,
                "kv_context": "first-pass",
                "stop_gradient": True,
            },
            "loss": {
                "lambda": self.mtp_lambda,
                "position_weight": "exp(-(j-1)/decay)",
                "decay": self.mtp_weight_decay,
            },
            "stochastic_loop_training": {
                "batch_size": self.loop_batch_size,
                "k_fix": self.loop_k_fix,
                "depth_counts": list(self.loop_depth_counts),
                "shuffle": "per-step",
            },
        }

    def cli_argv(self) -> list[str]:
        self.validate()
        return [
            "--omegaloop-mtp-block-size", str(self.mtp_block_size),
            "--omegaloop-mtp-lambda", str(self.mtp_lambda),
            "--omegaloop-mtp-decay", str(self.mtp_weight_decay),
            "--omegaloop-kv-context-pass", str(self.kv_context_pass),
            "--omegaloop-drafter-param-fraction", str(self.drafter_param_fraction),
            "--omegaloop-loop-batch-size", str(self.loop_batch_size),
            "--omegaloop-loop-k-fix", str(self.loop_k_fix),
            "--omegaloop-loop-depth-counts",
            *[str(n) for n in self.loop_depth_counts],
        ]


# ---------------------------------------------------------------------------
# RoPE, masks, and detached-weight building blocks
# ---------------------------------------------------------------------------


def _rope_cos_sin(
    seq_len: int,
    head_dim: int,
    pos_offset: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(pos_offset, pos_offset + seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, n_kv, t, d = x.shape
    return x[:, :, None, :, :].expand(b, n_kv, n_rep, t, d).reshape(b, n_kv * n_rep, t, d)


def _causal_attention_mask(
    q_len: int,
    kv_len: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    prefix_len = kv_len - q_len
    return torch.triu(
        torch.full((q_len, kv_len), float("-inf"), device=device, dtype=dtype),
        diagonal=prefix_len + 1,
    )


def omegaloop_draft_attention_mask(
    prefix_len: int,
    block_size: int,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Asymmetric next-token draft alignment mask (paper §3.2, Eq. 7).

    Anchor (row 0) attends only to prefix x_{<t} and itself; mask tokens
    (rows 1..M-1) attend to prefix x_{<t}, anchor, and all mask positions.
    """
    mask = torch.zeros((block_size, prefix_len + block_size), device=device, dtype=dtype)
    if block_size > 1:
        mask[0, prefix_len + 1 :] = float("-inf")
    return mask


class RMSNorm(nn.Module):
    """Bias-free RMSNorm with shared learned gain (paper §2.3)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor, *, detach_weights: bool = False) -> torch.Tensor:
        w = self.weight.detach() if detach_weights else self.weight
        norm = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype)
        return norm * w


class SwiGLUFFN(nn.Module):
    def __init__(self, hidden_size: int, ffn_hidden_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, ffn_hidden_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, ffn_hidden_size, bias=False)
        self.down_proj = nn.Linear(ffn_hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor, *, detach_weights: bool = False) -> torch.Tensor:
        wg = self.gate_proj.weight.detach() if detach_weights else self.gate_proj.weight
        wu = self.up_proj.weight.detach() if detach_weights else self.up_proj.weight
        wd = self.down_proj.weight.detach() if detach_weights else self.down_proj.weight
        return F.linear(F.silu(F.linear(x, wg)) * F.linear(x, wu), wd)


class SparseMoEFFN(nn.Module):
    """Top-k sparse MoE SwiGLU FFN matching OmegaLM's high total/active param ratio."""

    def __init__(
        self,
        hidden_size: int,
        expert_ffn_dim: int,
        num_experts: int,
        experts_per_tok: int = 2,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.experts_per_tok = experts_per_tok
        self.router = nn.Linear(hidden_size, num_experts, bias=False)
        self.w_gate = nn.Parameter(torch.empty(num_experts, expert_ffn_dim, hidden_size))
        self.w_up = nn.Parameter(torch.empty(num_experts, expert_ffn_dim, hidden_size))
        self.w_down = nn.Parameter(torch.empty(num_experts, hidden_size, expert_ffn_dim))
        in_std = 1.0 / math.sqrt(hidden_size)
        out_std = 1.0 / math.sqrt(expert_ffn_dim)
        nn.init.normal_(self.w_gate, std=in_std)
        nn.init.normal_(self.w_up, std=in_std)
        nn.init.normal_(self.w_down, std=out_std)

    def forward(self, x: torch.Tensor, *, detach_weights: bool = False) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1, orig_shape[-1])
        router_w = self.router.weight.detach() if detach_weights else self.router.weight
        wg = self.w_gate.detach() if detach_weights else self.w_gate
        wu = self.w_up.detach() if detach_weights else self.w_up
        wd = self.w_down.detach() if detach_weights else self.w_down

        router_logits = F.linear(x_flat, router_w)
        top_vals, top_idx = torch.topk(router_logits, self.experts_per_tok, dim=-1)
        weights = F.softmax(top_vals, dim=-1, dtype=torch.float32).to(x.dtype)

        if x_flat.shape[0] <= 16:
            x_col = x_flat[:, None, :, None]
            gate = torch.matmul(wg[top_idx], x_col).squeeze(-1)
            up = torch.matmul(wu[top_idx], x_col).squeeze(-1)
            hid = (F.silu(gate) * up).unsqueeze(-1)
            expert_out = torch.matmul(wd[top_idx], hid).squeeze(-1)
            out = (expert_out * weights.unsqueeze(-1)).sum(dim=1)
            return out.reshape(orig_shape)

        out = torch.zeros_like(x_flat)
        for e in torch.unique(top_idx).tolist():
            tok_idx, slot_idx = torch.where(top_idx == e)
            xe = x_flat.index_select(0, tok_idx)
            he = F.silu(F.linear(xe, wg[e])) * F.linear(xe, wu[e])
            ye = F.linear(he, wd[e]) * weights[tok_idx, slot_idx].unsqueeze(-1)
            out.index_add_(0, tok_idx, ye)
        return out.reshape(orig_shape)


class AttentionProjections(nn.Module):
    """Multi-head / GQA RoPE self-attention with explicit KV cache support."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.n_rep = num_heads // num_kv_heads
        self.rope_theta = rope_theta
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)

    def copy_weights_from(self, other: AttentionProjections) -> None:
        with torch.no_grad():
            self.q_proj.weight.copy_(other.q_proj.weight)
            self.k_proj.weight.copy_(other.k_proj.weight)
            self.v_proj.weight.copy_(other.v_proj.weight)
            self.o_proj.weight.copy_(other.o_proj.weight)

    def forward(
        self,
        h: torch.Tensor,
        *,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        pos_offset: int = 0,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        b, t, _ = h.shape
        q = self.q_proj(h).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = _rope_cos_sin(
            t, self.head_dim, pos_offset, device=h.device, dtype=h.dtype, theta=self.rope_theta
        )
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)

        k_exp = _repeat_kv(k, self.n_rep)
        v_exp = _repeat_kv(v, self.n_rep)
        kv_len = k_exp.shape[2]
        mask = (
            attn_mask
            if attn_mask is not None
            else _causal_attention_mask(t, kv_len, device=h.device, dtype=h.dtype)
        )
        scores = torch.matmul(q, k_exp.transpose(-2, -1)) * (self.head_dim ** -0.5)
        scores = scores + mask
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(h.dtype)
        out = torch.matmul(probs, v_exp).transpose(1, 2).contiguous().view(b, t, -1)
        return self.o_proj(out), (k, v)


# ---------------------------------------------------------------------------
# Per-pass KV caches & uniform first-pass KV view
# ---------------------------------------------------------------------------


@dataclass
class FirstPassKVCache:
    """Uniform first-pass KV context consumed by the OmegaLoop MTP drafter."""

    prelude: list[tuple[torch.Tensor, torch.Tensor]]
    core: list[tuple[torch.Tensor, torch.Tensor]]
    coda: list[tuple[torch.Tensor, torch.Tensor]]
    kv_pass_index: int = 1

    def __post_init__(self) -> None:
        assert_first_pass_kv(self.kv_pass_index)

    @property
    def seq_len(self) -> int:
        if self.prelude:
            return self.prelude[0][0].shape[2]
        if self.core:
            return self.core[0][0].shape[2]
        return self.coda[0][0].shape[2] if self.coda else 0

    def detach(self) -> FirstPassKVCache:
        return FirstPassKVCache(
            prelude=[(k.detach(), v.detach()) for k, v in self.prelude],
            core=[(k.detach(), v.detach()) for k, v in self.core],
            coda=[(k.detach(), v.detach()) for k, v in self.coda],
            kv_pass_index=self.kv_pass_index,
        )

    def slice_prefix(self, end_pos: int) -> FirstPassKVCache:
        return FirstPassKVCache(
            prelude=[(k[:, :, :end_pos, :].detach(), v[:, :, :end_pos, :].detach()) for k, v in self.prelude],
            core=[(k[:, :, :end_pos, :].detach(), v[:, :, :end_pos, :].detach()) for k, v in self.core],
            coda=[(k[:, :, :end_pos, :].detach(), v[:, :, :end_pos, :].detach()) for k, v in self.coda],
            kv_pass_index=self.kv_pass_index,
        )


@dataclass
class PerPassKVCache:
    """Independent per-loop KV caches for OmegaLoop (paper §2.2 & §3.2)."""

    prelude: list[tuple[torch.Tensor, torch.Tensor]]
    core: dict[int, list[tuple[torch.Tensor, torch.Tensor]]]
    coda_first_pass: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    coda_shallow: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    coda_target: list[tuple[torch.Tensor, torch.Tensor]] | None = None

    @property
    def seq_len(self) -> int:
        return self.prelude[0][0].shape[2] if self.prelude else 0

    def first_pass_view(self, kv_pass_index: int = 1) -> FirstPassKVCache:
        pass_idx = assert_first_pass_kv(kv_pass_index)
        if pass_idx not in self.core:
            raise ValueError("first-pass core KV cache has not been populated")
        if self.coda_first_pass is None:
            raise ValueError("first-pass coda KV cache has not been populated")
        return FirstPassKVCache(
            prelude=[(k.detach(), v.detach()) for k, v in self.prelude],
            core=[(k.detach(), v.detach()) for k, v in self.core[pass_idx]],
            coda=[(k.detach(), v.detach()) for k, v in self.coda_first_pass],
            kv_pass_index=1,
        )

    def _trim_list(
        self, pairs: list[tuple[torch.Tensor, torch.Tensor]], seq_len: int
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [(k[:, :, :seq_len, :], v[:, :, :seq_len, :]) for k, v in pairs]

    def truncate(self, seq_len: int) -> None:
        self.prelude = self._trim_list(self.prelude, seq_len)
        for p in list(self.core):
            self.core[p] = self._trim_list(self.core[p], seq_len)
        if self.coda_first_pass is not None:
            self.coda_first_pass = self._trim_list(self.coda_first_pass, seq_len)
        if self.coda_shallow is not None:
            self.coda_shallow = self._trim_list(self.coda_shallow, seq_len)
        if self.coda_target is not None:
            self.coda_target = self._trim_list(self.coda_target, seq_len)

    def truncate_shallow(self, seq_len: int, shallow_depth: int) -> None:
        """Drop rejected draft tails from shallow passes without touching deep caches."""
        self.prelude = self._trim_list(self.prelude, seq_len)
        for p in range(shallow_depth):
            if p in self.core:
                self.core[p] = self._trim_list(self.core[p], seq_len)
        if self.coda_first_pass is not None:
            self.coda_first_pass = self._trim_list(self.coda_first_pass, seq_len)
        if self.coda_shallow is not None:
            self.coda_shallow = self._trim_list(self.coda_shallow, seq_len)


# ---------------------------------------------------------------------------
# Cross-Loop Residual (CLR) backbone
# ---------------------------------------------------------------------------


@dataclass
class OmegaLoopConfig:
    """Architecture specification for an OmegaLoop CLR backbone."""

    vocab_size: int = 256
    hidden_size: int = 64
    num_heads: int = 2
    num_kv_heads: int = 1
    head_dim: int = 8
    ffn_hidden_size: int = 128
    prelude_layers: int = 1
    core_layers: int = 2
    coda_layers: int = 1
    max_loops: int = 4
    num_experts: int = 24
    experts_per_tok: int = 2
    tie_word_embeddings: bool = True
    rope_theta: float = 10000.0

    def __post_init__(self) -> None:
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {self.head_dim}")
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        if self.experts_per_tok > self.num_experts:
            raise ValueError("experts_per_tok cannot exceed num_experts")


class OmegaLoopLayer(nn.Module):
    """Pre-norm Transformer block with detached-weight drafter execution path."""

    def __init__(self, cfg: OmegaLoopConfig) -> None:
        super().__init__()
        self.input_norm = RMSNorm(cfg.hidden_size)
        self.attn = AttentionProjections(
            cfg.hidden_size,
            cfg.num_heads,
            cfg.num_kv_heads,
            cfg.head_dim,
            rope_theta=cfg.rope_theta,
        )
        self.post_attn_norm = RMSNorm(cfg.hidden_size)
        if cfg.num_experts > 1:
            self.ffn: nn.Module = SparseMoEFFN(
                cfg.hidden_size, cfg.ffn_hidden_size, cfg.num_experts, cfg.experts_per_tok
            )
        else:
            self.ffn = SwiGLUFFN(cfg.hidden_size, cfg.ffn_hidden_size)

    def forward(
        self,
        x: torch.Tensor,
        *,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        pos_offset: int = 0,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attn_out, kv = self.attn(
            self.input_norm(x), past_kv=past_kv, pos_offset=pos_offset, attn_mask=attn_mask
        )
        x = x + attn_out
        x = x + self.ffn(self.post_attn_norm(x))
        return x, kv

    def forward_with_drafter_attn(
        self,
        x: torch.Tensor,
        drafter_attn: AttentionProjections,
        *,
        prefix_kv: tuple[torch.Tensor, torch.Tensor],
        pos_offset: int,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run shared norms + FFN with detached weights; only drafter_attn carries grad."""
        h = self.input_norm(x, detach_weights=True)
        attn_out, _ = drafter_attn(
            h, past_kv=prefix_kv, pos_offset=pos_offset, attn_mask=attn_mask
        )
        x = x + attn_out
        x = x + self.ffn(self.post_attn_norm(x, detach_weights=True), detach_weights=True)
        return x


@dataclass
class BackboneForwardOutput:
    logits: torch.Tensor
    state: torch.Tensor
    first_pass_state: torch.Tensor
    cache: PerPassKVCache


class OmegaLoopBackbone(nn.Module):
    """Looped Transformer with Cross-Loop Residual updates (paper §2.2-2.3, Eq. 1-4)."""

    def __init__(self, cfg: OmegaLoopConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.prelude = nn.ModuleList([OmegaLoopLayer(cfg) for _ in range(cfg.prelude_layers)])
        self.core = nn.ModuleList([OmegaLoopLayer(cfg) for _ in range(cfg.core_layers)])
        self.clr_norm = RMSNorm(cfg.hidden_size)
        self.coda = nn.ModuleList([OmegaLoopLayer(cfg) for _ in range(cfg.coda_layers)])
        self.final_norm = RMSNorm(cfg.hidden_size)
        self.lm_head = (
            None
            if cfg.tie_word_embeddings
            else nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        )
        self._init_weights()

    def _init_weights(self) -> None:
        cfg = self.cfg
        emb_std = min(0.05, 1.0 / math.sqrt(cfg.hidden_size))
        nn.init.normal_(self.embed_tokens.weight, std=emb_std)
        if self.lm_head is not None:
            nn.init.normal_(self.lm_head.weight, std=emb_std)
        depth_scale = math.sqrt(
            2.0 * (cfg.prelude_layers + cfg.core_layers * cfg.max_loops + cfg.coda_layers)
        )
        for layer in (*self.prelude, *self.core, *self.coda):
            nn.init.normal_(
                layer.attn.o_proj.weight,
                std=1.0 / (math.sqrt(layer.attn.o_proj.in_features) * depth_scale),
            )
            if isinstance(layer.ffn, SparseMoEFFN):
                nn.init.normal_(
                    layer.ffn.w_down,
                    std=1.0 / (math.sqrt(cfg.ffn_hidden_size) * depth_scale),
                )
            elif isinstance(layer.ffn, SwiGLUFFN):
                nn.init.normal_(
                    layer.ffn.down_proj.weight,
                    std=1.0 / (math.sqrt(cfg.ffn_hidden_size) * depth_scale),
                )

    def readout_weight(self) -> torch.Tensor:
        return self.embed_tokens.weight if self.lm_head is None else self.lm_head.weight

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def effective_depth(self, n_loops: int) -> int:
        return self.cfg.prelude_layers + n_loops * self.cfg.core_layers + self.cfg.coda_layers

    def run_prelude(
        self,
        input_ids: torch.Tensor,
        *,
        past_prelude_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        x = self.embed_tokens(input_ids)
        new_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i, layer in enumerate(self.prelude):
            past = None if past_prelude_kv is None else past_prelude_kv[i]
            x, kv_i = layer(x, past_kv=past, pos_offset=pos_offset)
            new_kv.append(kv_i)
        return x, new_kv

    def run_core_pass(
        self,
        state: torch.Tensor,
        *,
        past_core_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Single CLR pass (Eq. 3): s^(k) = s^(k-1) + F_theta(N(s^(k-1)))."""
        r = self.clr_norm(state)
        new_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i, layer in enumerate(self.core):
            past = None if past_core_kv is None else past_core_kv[i]
            r, kv_i = layer(r, past_kv=past, pos_offset=pos_offset)
            new_kv.append(kv_i)
        return state + r, new_kv

    def run_readout(
        self,
        state: torch.Tensor,
        *,
        past_coda_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        x = state
        new_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i, layer in enumerate(self.coda):
            past = None if past_coda_kv is None else past_coda_kv[i]
            x, kv_i = layer(x, past_kv=past, pos_offset=pos_offset)
            new_kv.append(kv_i)
        logits = F.linear(self.final_norm(x), self.readout_weight())
        return logits, new_kv

    def forward_with_cache(
        self,
        input_ids: torch.Tensor,
        *,
        n_loops: int | None = None,
        cache: PerPassKVCache | None = None,
        pos_offset: int = 0,
        capture_first_pass_kv: bool = False,
        shallow_depth: int | None = None,
    ) -> BackboneForwardOutput:
        loops = self.cfg.max_loops if n_loops is None else n_loops
        if loops < 1:
            raise ValueError(f"n_loops must be >= 1, got {loops}")
        past_pre = None if cache is None else cache.prelude
        s, pre_kv = self.run_prelude(input_ids, past_prelude_kv=past_pre, pos_offset=pos_offset)

        core_kv: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = (
            {} if cache is None else dict(cache.core)
        )
        s_first: torch.Tensor | None = None
        s_shallow: torch.Tensor | None = None
        for pass_idx in range(loops):
            past_c = None if cache is None else cache.core.get(pass_idx)
            s, c_kv = self.run_core_pass(s, past_core_kv=past_c, pos_offset=pos_offset)
            core_kv[pass_idx] = c_kv
            if pass_idx == FIRST_PASS_KV_INDEX:
                s_first = s
            if shallow_depth is not None and pass_idx == shallow_depth - 1:
                s_shallow = s

        assert s_first is not None
        past_coda_t = None if cache is None else cache.coda_target
        logits, coda_target_kv = self.run_readout(s, past_coda_kv=past_coda_t, pos_offset=pos_offset)

        coda_fp_kv = None if cache is None else cache.coda_first_pass
        if capture_first_pass_kv:
            if loops == 1:
                coda_fp_kv = coda_target_kv
            else:
                past_fp = None if cache is None else cache.coda_first_pass
                with torch.no_grad():
                    _, coda_fp_kv = self.run_readout(
                        s_first.detach(), past_coda_kv=past_fp, pos_offset=pos_offset
                    )

        coda_sh_kv = None if cache is None else cache.coda_shallow
        if shallow_depth is not None and 1 < shallow_depth < loops and s_shallow is not None:
            past_sh = None if cache is None else cache.coda_shallow
            with torch.no_grad():
                _, coda_sh_kv = self.run_readout(
                    s_shallow.detach(), past_coda_kv=past_sh, pos_offset=pos_offset
                )

        new_cache = PerPassKVCache(
            prelude=pre_kv,
            core=core_kv,
            coda_first_pass=coda_fp_kv,
            coda_shallow=coda_sh_kv,
            coda_target=coda_target_kv,
        )
        return BackboneForwardOutput(
            logits=logits, state=s, first_pass_state=s_first, cache=new_cache
        )

    def forward(self, input_ids: torch.Tensor, *, n_loops: int | None = None) -> torch.Tensor:
        return self.forward_with_cache(input_ids, n_loops=n_loops).logits

    def forward_shallow(
        self,
        input_ids: torch.Tensor,
        *,
        cache: PerPassKVCache,
        shallow_depth: int,
        pos_offset: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """ASD stage 1: prelude + passes 1..d, updating shallow & pass-1 KV caches."""
        s, pre_kv = self.run_prelude(
            input_ids, past_prelude_kv=cache.prelude, pos_offset=pos_offset
        )
        cache.prelude = pre_kv
        s_first: torch.Tensor | None = None
        for pass_idx in range(shallow_depth):
            s, c_kv = self.run_core_pass(
                s, past_core_kv=cache.core[pass_idx], pos_offset=pos_offset
            )
            cache.core[pass_idx] = c_kv
            if pass_idx == FIRST_PASS_KV_INDEX:
                s_first = s
        assert s_first is not None
        if shallow_depth == 1:
            shallow_logits, fp_kv = self.run_readout(
                s_first, past_coda_kv=cache.coda_first_pass, pos_offset=pos_offset
            )
            cache.coda_first_pass = fp_kv
        else:
            with torch.no_grad():
                _, fp_kv = self.run_readout(
                    s_first.detach(), past_coda_kv=cache.coda_first_pass, pos_offset=pos_offset
                )
            cache.coda_first_pass = fp_kv
            shallow_logits, sh_kv = self.run_readout(
                s, past_coda_kv=cache.coda_shallow, pos_offset=pos_offset
            )
            cache.coda_shallow = sh_kv
        return s, shallow_logits

    def forward_resume_deep(
        self,
        state_d: torch.Tensor,
        *,
        cache: PerPassKVCache,
        from_depth: int,
        target_depth: int,
        pos_offset: int,
    ) -> torch.Tensor:
        """ASD stage 2: resume from saved s^(d) for passes d+1..k_star + readout."""
        s = state_d
        for pass_idx in range(from_depth, target_depth):
            s, c_kv = self.run_core_pass(
                s, past_core_kv=cache.core[pass_idx], pos_offset=pos_offset
            )
            cache.core[pass_idx] = c_kv
        logits, target_kv = self.run_readout(
            s, past_coda_kv=cache.coda_target, pos_offset=pos_offset
        )
        cache.coda_target = target_kv
        return logits


# ---------------------------------------------------------------------------
# Single-loop attention-only stop-gradient MTP drafter (paper §3.2-3.3)
# ---------------------------------------------------------------------------


class OmegaLoopMTPDrafter(nn.Module):
    """Single-loop attention-only MTP head on uniform first-pass KV.

    Shares the backbone's embeddings, RMSNorms, FFN/MoE, and readout with
    strictly detached weights; trains ONLY its own attention projections and
    M-1 learned mask embeddings (<= 0.70% of backbone parameters).
    """

    def __init__(
        self,
        backbone: OmegaLoopBackbone,
        options: OmegaLoopOptions | None = None,
        *,
        enforce_param_budget: bool = True,
        init_from_backbone: bool = True,
    ) -> None:
        super().__init__()
        self.options = options or OmegaLoopOptions()
        self.options.validate()
        # Keep the backbone out of nn.Module._modules so drafter.parameters()
        # contains exclusively the drafter's trainable attention + mask weights.
        self._backbone_ref = (backbone,)

        cfg = backbone.cfg
        self.block_size = self.options.mtp_block_size
        self.mask_embeddings = nn.Parameter(
            torch.randn(max(self.block_size - 1, 0), cfg.hidden_size) * 0.02
        )
        self.prelude_attn = nn.ModuleList(
            [
                AttentionProjections(
                    cfg.hidden_size, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim,
                    rope_theta=cfg.rope_theta,
                )
                for _ in range(cfg.prelude_layers)
            ]
        )
        self.core_attn = nn.ModuleList(
            [
                AttentionProjections(
                    cfg.hidden_size, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim,
                    rope_theta=cfg.rope_theta,
                )
                for _ in range(cfg.core_layers)
            ]
        )
        self.coda_attn = nn.ModuleList(
            [
                AttentionProjections(
                    cfg.hidden_size, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim,
                    rope_theta=cfg.rope_theta,
                )
                for _ in range(cfg.coda_layers)
            ]
        )
        if init_from_backbone:
            for d_attn, b_layer in zip(self.prelude_attn, backbone.prelude):
                d_attn.copy_weights_from(b_layer.attn)
            for d_attn, b_layer in zip(self.core_attn, backbone.core):
                d_attn.copy_weights_from(b_layer.attn)
            for d_attn, b_layer in zip(self.coda_attn, backbone.coda):
                d_attn.copy_weights_from(b_layer.attn)

        if enforce_param_budget:
            check_drafter_param_budget(
                self.trainable_param_count(),
                backbone.param_count(),
                fraction=self.options.drafter_param_fraction,
            )

    @property
    def backbone(self) -> OmegaLoopBackbone:
        return self._backbone_ref[0]

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def param_fraction(self) -> float:
        return self.trainable_param_count() / self.backbone.param_count()

    def forward_block(
        self,
        anchor_token_ids: torch.Tensor,
        first_pass_kv: FirstPassKVCache,
        *,
        anchor_pos: int | None = None,
    ) -> torch.Tensor:
        """Predict M next tokens in one single-loop pass from [Emb(x_t), m_1..m_{M-1}]."""
        assert_first_pass_kv(first_pass_kv.kv_pass_index)
        kv = first_pass_kv.detach()
        backbone = self.backbone

        anchors = anchor_token_ids.reshape(-1, 1)
        b = anchors.shape[0]
        anchor_emb = F.embedding(anchors, backbone.embed_tokens.weight.detach())
        if self.block_size > 1:
            masks = self.mask_embeddings.unsqueeze(0).expand(b, -1, -1).to(anchor_emb.dtype)
            x = torch.cat([anchor_emb, masks], dim=1)
        else:
            x = anchor_emb

        prefix_len = kv.seq_len
        pos_offset = prefix_len if anchor_pos is None else anchor_pos
        mask = omegaloop_draft_attention_mask(
            prefix_len, self.block_size, device=x.device, dtype=x.dtype
        )

        for i, (layer, d_attn) in enumerate(zip(backbone.prelude, self.prelude_attn)):
            x = layer.forward_with_drafter_attn(
                x, d_attn, prefix_kv=kv.prelude[i], pos_offset=pos_offset, attn_mask=mask
            )

        r = backbone.clr_norm(x, detach_weights=True)
        for i, (layer, d_attn) in enumerate(zip(backbone.core, self.core_attn)):
            r = layer.forward_with_drafter_attn(
                r, d_attn, prefix_kv=kv.core[i], pos_offset=pos_offset, attn_mask=mask
            )
        x = x + r

        for i, (layer, d_attn) in enumerate(zip(backbone.coda, self.coda_attn)):
            x = layer.forward_with_drafter_attn(
                x, d_attn, prefix_kv=kv.coda[i], pos_offset=pos_offset, attn_mask=mask
            )

        h = backbone.final_norm(x, detach_weights=True)
        return F.linear(h, backbone.readout_weight().detach())


# ---------------------------------------------------------------------------
# FLOPs-aligned stratified stochastic loop training (paper §2.4 & §3.3)
# ---------------------------------------------------------------------------


@dataclass
class StratifiedStepResult:
    backbone_loss: float
    mtp_loss: float | None
    per_depth_loss: dict[int, float]
    depth_assignments: list[int]
    total_core_passes: int
    expected_core_passes: int
    drafter_ce_mean: float | None = None
    drafter_l1_mean: float | None = None
    backbone_loss_tensor: torch.Tensor | None = None
    mtp_loss_tensor: torch.Tensor | None = None


def stratified_loop_step(
    backbone: OmegaLoopBackbone,
    tokens: torch.Tensor,
    options: OmegaLoopOptions,
    *,
    drafter: OmegaLoopMTPDrafter | None = None,
    backbone_optimizer: torch.optim.Optimizer | None = None,
    drafter_optimizer: torch.optim.Optimizer | None = None,
    step_seed: int = 0,
    anchors_per_seq: int = 4,
    min_drafter_depth: int = 2,
    backward: bool = True,
) -> StratifiedStepResult:
    """One FLOPs-aligned stratified stochastic loop training step (Eq. 5, 6, 9).

    Every batch executes exactly B * k_fix core passes across stratified depths
    1..K. When ``drafter`` is attached, multi-loop sequences (k_i >= min_drafter_depth)
    train the drafter on detached Pass-1 KV and detached exit distributions so
    zero MTP gradients reach the backbone.
    """
    options.validate()
    b, seq_len = tokens.shape
    if b != options.loop_batch_size:
        raise ValueError(f"batch size {b} does not match options.loop_batch_size {options.loop_batch_size}")
    inputs = tokens[:, :-1]
    targets = tokens[:, 1:]
    in_len = inputs.shape[1]
    block_size = options.mtp_block_size

    depths = loop_depth_assignments(
        options.loop_depth_counts, options.loop_batch_size, options.loop_k_fix, seed=step_seed
    )
    if backbone_optimizer is not None:
        backbone_optimizer.zero_grad(set_to_none=True)
    if drafter_optimizer is not None:
        drafter_optimizer.zero_grad(set_to_none=True)

    device = tokens.device
    backbone_loss_t = torch.zeros((), device=device, dtype=torch.float32)
    mtp_loss_acc = torch.zeros((), device=device, dtype=torch.float32)
    mtp_weight_total = 0
    ce_weighted = 0.0
    l1_weighted = 0.0
    per_depth_loss: dict[int, float] = {}
    total_core_passes = 0

    for k in sorted(set(depths)):
        idx = [i for i, d in enumerate(depths) if d == k]
        n_k = len(idx)
        idx_t = torch.tensor(idx, device=device, dtype=torch.long)
        need_drafter = drafter is not None and k >= min_drafter_depth

        out = backbone.forward_with_cache(
            inputs.index_select(0, idx_t),
            n_loops=k,
            capture_first_pass_kv=need_drafter,
        )
        vocab = out.logits.shape[-1]
        ce_k = F.cross_entropy(
            out.logits.reshape(-1, vocab), targets.index_select(0, idx_t).reshape(-1)
        )
        backbone_loss_t = backbone_loss_t + ce_k * (n_k / b)
        per_depth_loss[k] = float(ce_k.detach())
        total_core_passes += k * n_k

        if need_drafter and drafter is not None:
            max_anchor = in_len - block_size
            if max_anchor < 1:
                raise ValueError(
                    f"sequence length {seq_len} too short for mtp_block_size {block_size}"
                )
            rng = random.Random(step_seed * 1009 + k)
            candidates = list(range(1, max_anchor + 1))
            chosen = rng.sample(candidates, min(anchors_per_seq, len(candidates)))
            first_pass_kv = out.cache.first_pass_view(options.kv_context_pass)
            teacher_probs = F.softmax(out.logits.detach(), dim=-1)
            grp_inputs = inputs.index_select(0, idx_t)
            grp_targets = targets.index_select(0, idx_t)

            for t in chosen:
                draft_logits = drafter.forward_block(
                    grp_inputs[:, t], first_pass_kv.slice_prefix(t), anchor_pos=t
                )
                loss_t, stats_t = omegaloop_mtp_loss(
                    draft_logits,
                    grp_targets[:, t : t + block_size],
                    teacher_probs[:, t : t + block_size, :],
                    lam=options.mtp_lambda,
                    decay=options.mtp_weight_decay,
                )
                mtp_loss_acc = mtp_loss_acc + loss_t * n_k
                mtp_weight_total += n_k
                ce_weighted += stats_t["ce_mean"] * n_k
                l1_weighted += stats_t["l1_mean"] * n_k

    mtp_loss_t: torch.Tensor | None = None
    if mtp_weight_total > 0:
        mtp_loss_t = mtp_loss_acc / mtp_weight_total

    if backward:
        if backbone_loss_t.requires_grad:
            backbone_loss_t.backward()
        if mtp_loss_t is not None and mtp_loss_t.requires_grad:
            mtp_loss_t.backward()
        if backbone_optimizer is not None:
            backbone_optimizer.step()
        if drafter_optimizer is not None and mtp_loss_t is not None:
            drafter_optimizer.step()

    return StratifiedStepResult(
        backbone_loss=float(backbone_loss_t.detach()),
        mtp_loss=None if mtp_loss_t is None else float(mtp_loss_t.detach()),
        per_depth_loss=per_depth_loss,
        depth_assignments=depths,
        total_core_passes=total_core_passes,
        expected_core_passes=options.loop_batch_size * options.loop_k_fix,
        drafter_ce_mean=None if mtp_weight_total == 0 else ce_weighted / mtp_weight_total,
        drafter_l1_mean=None if mtp_weight_total == 0 else l1_weighted / mtp_weight_total,
        backbone_loss_tensor=None if backward else backbone_loss_t,
        mtp_loss_tensor=None if backward else mtp_loss_t,
    )


# ---------------------------------------------------------------------------
# Lossless Aggressive Speculative Decoding (paper §3.2, Fig. 7, Eq. 8)
# ---------------------------------------------------------------------------


@dataclass
class DecodeResult:
    tokens: torch.Tensor
    generated: torch.Tensor
    target_core_passes: int


@dataclass
class ASDDecodeResult(DecodeResult):
    rounds: int
    total_blocks_drafted: int
    mean_accepted_per_round: float
    naive_verify_passes: int
    drafter_passes: int


@torch.no_grad()
def autoregressive_decode(
    backbone: OmegaLoopBackbone,
    prompt_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    target_depth: int,
) -> DecodeResult:
    """Exact greedy autoregressive decode at loop depth ``target_depth``."""
    if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1:
        raise ValueError("prompt_ids must have shape [1, prompt_len]")
    if max_new_tokens == 0:
        empty = prompt_ids.new_empty((1, 0))
        return DecodeResult(tokens=prompt_ids.clone(), generated=empty, target_core_passes=0)

    out = backbone.forward_with_cache(prompt_ids, n_loops=target_depth)
    cache = out.cache
    next_tok = out.logits[:, -1:, :].argmax(dim=-1)
    generated = [next_tok]
    pos = prompt_ids.shape[1]
    core_passes = target_depth

    for _ in range(max_new_tokens - 1):
        out = backbone.forward_with_cache(
            next_tok, n_loops=target_depth, cache=cache, pos_offset=pos
        )
        cache = out.cache
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        generated.append(next_tok)
        pos += 1
        core_passes += target_depth

    gen_t = torch.cat(generated, dim=1)
    return DecodeResult(
        tokens=torch.cat([prompt_ids, gen_t], dim=1),
        generated=gen_t,
        target_core_passes=core_passes,
    )


@torch.no_grad()
def aggressive_speculative_decode(
    backbone: OmegaLoopBackbone,
    drafter: OmegaLoopMTPDrafter,
    prompt_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    target_depth: int,
    shallow_depth: int = DEFAULT_ASD_SHALLOW_DEPTH,
    accept_threshold: int = DEFAULT_ASD_ACCEPT_THRESHOLD,
    max_draft_blocks: int = DEFAULT_ASD_MAX_BLOCKS,
) -> ASDDecodeResult:
    """Two-stage lossless Aggressive Speculative Decoding (paper §3.2, Eq. 8).

    Stage 1 drafts up to ``max_draft_blocks`` blocks reading uniform Pass-1 KV
    and gates chaining via a shallow check at depth ``shallow_depth``.
    Stage 2 resumes saved pre-coda states s^(d) for passes d+1..k_star once
    jointly and performs exact greedy verification.
    """
    if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1:
        raise ValueError("prompt_ids must have shape [1, prompt_len]")
    if not (1 <= shallow_depth < target_depth):
        raise ValueError(
            f"ASD requires 1 <= shallow_depth < target_depth, got d={shallow_depth}, k*={target_depth}"
        )
    if max_draft_blocks < 1:
        raise ValueError(f"max_draft_blocks must be >= 1, got {max_draft_blocks}")
    if max_new_tokens == 0:
        empty = prompt_ids.new_empty((1, 0))
        return ASDDecodeResult(
            tokens=prompt_ids.clone(),
            generated=empty,
            target_core_passes=0,
            rounds=0,
            total_blocks_drafted=0,
            mean_accepted_per_round=0.0,
            naive_verify_passes=0,
            drafter_passes=0,
        )

    out = backbone.forward_with_cache(
        prompt_ids,
        n_loops=target_depth,
        capture_first_pass_kv=True,
        shallow_depth=shallow_depth,
    )
    cache = out.cache
    anchor = out.logits[:, -1, :].argmax(dim=-1)  # [1]
    generated: list[int] = [int(anchor.item())]
    committed_len = prompt_ids.shape[1]

    rounds = 0
    total_blocks = 0
    target_core_passes = target_depth
    naive_verify_passes = target_depth
    drafter_passes = 0
    total_committed_in_rounds = 0

    while len(generated) < max_new_tokens:
        rounds += 1
        cur_anchor = anchor
        cur_pos = committed_len
        saved_states: list[torch.Tensor] = []
        chain_tokens: list[int] = [int(cur_anchor.item())]
        blocks_this_round = 0

        for b_idx in range(max_draft_blocks):
            blocks_this_round += 1
            drafter_passes += 1
            first_pass_kv = cache.first_pass_view(drafter.options.kv_context_pass).slice_prefix(cur_pos)
            draft_logits = drafter.forward_block(cur_anchor, first_pass_kv, anchor_pos=cur_pos)
            draft_ids = draft_logits[0].argmax(dim=-1)  # [M]

            block_ids = torch.cat([cur_anchor, draft_ids], dim=0).unsqueeze(0)  # [1, M+1]
            s_d, shallow_logits = backbone.forward_shallow(
                block_ids, cache=cache, shallow_depth=shallow_depth, pos_offset=cur_pos
            )
            shallow_preds = shallow_logits[0].argmax(dim=-1)  # [M+1]

            c = 0
            while c < drafter.block_size and int(shallow_preds[c].item()) == int(draft_ids[c].item()):
                c += 1

            if c >= accept_threshold and b_idx + 1 < max_draft_blocks:
                saved_states.append(s_d[:, : c + 1, :])
                chain_tokens.extend(int(t) for t in draft_ids[:c].tolist())
                cache.truncate_shallow(cur_pos + c + 1, shallow_depth)
                provisional = shallow_preds[c : c + 1]
                chain_tokens.append(int(provisional.item()))
                cur_pos += c + 1
                cur_anchor = provisional
            else:
                saved_states.append(s_d)
                chain_tokens.extend(int(t) for t in draft_ids.tolist())
                break

        total_blocks += blocks_this_round
        # Eq. (8): n * d shallow core passes + (k_star - d) joint deep passes
        target_core_passes += blocks_this_round * shallow_depth + (target_depth - shallow_depth)
        naive_verify_passes += blocks_this_round * target_depth

        s_concat = torch.cat(saved_states, dim=1)
        deep_logits = backbone.forward_resume_deep(
            s_concat,
            cache=cache,
            from_depth=shallow_depth,
            target_depth=target_depth,
            pos_offset=committed_len,
        )
        target_preds = deep_logits[0].argmax(dim=-1)  # [L_chain]

        accepted = 0
        max_drafts_in_chain = len(chain_tokens) - 1
        while (
            accepted < max_drafts_in_chain
            and int(target_preds[accepted].item()) == chain_tokens[accepted + 1]
        ):
            accepted += 1

        new_anchor = target_preds[accepted : accepted + 1]
        round_tokens = chain_tokens[1 : accepted + 1] + [int(new_anchor.item())]
        remaining = max_new_tokens - len(generated)
        if len(round_tokens) > remaining:
            round_tokens = round_tokens[:remaining]
        generated.extend(round_tokens)
        total_committed_in_rounds += accepted + 1

        committed_len += accepted + 1
        cache.truncate(committed_len)
        anchor = new_anchor

    gen_t = torch.tensor([generated], device=prompt_ids.device, dtype=prompt_ids.dtype)
    return ASDDecodeResult(
        tokens=torch.cat([prompt_ids, gen_t], dim=1),
        generated=gen_t,
        target_core_passes=target_core_passes,
        rounds=rounds,
        total_blocks_drafted=total_blocks,
        mean_accepted_per_round=total_committed_in_rounds / max(rounds, 1),
        naive_verify_passes=naive_verify_passes,
        drafter_passes=drafter_passes,
    )


def demo_omegaloop(options: OmegaLoopOptions | None = None) -> dict[str, Any]:
    """CPU smoke: 0.70% stop-grad MTP drafter + stratified loop step + lossless ASD."""
    torch.manual_seed(0)
    opts = options or OmegaLoopOptions()
    # Scale the canonical (28, 16, 12, 8) -> (7, 4, 3, 2) for a fast B=16 CPU step.
    demo_opts = OmegaLoopOptions(
        mtp_block_size=opts.mtp_block_size,
        mtp_lambda=opts.mtp_lambda,
        mtp_weight_decay=opts.mtp_weight_decay,
        kv_context_pass=opts.kv_context_pass,
        stop_gradient=opts.stop_gradient,
        drafter_param_fraction=opts.drafter_param_fraction,
        loop_batch_size=16,
        loop_k_fix=2,
        loop_depth_counts=(7, 4, 3, 2),
    )
    cfg = OmegaLoopConfig(
        vocab_size=64,
        hidden_size=64,
        num_heads=2,
        num_kv_heads=1,
        head_dim=8,
        ffn_hidden_size=128,
        prelude_layers=1,
        core_layers=2,
        coda_layers=1,
        max_loops=4,
        num_experts=24,
        experts_per_tok=2,
    )
    backbone = OmegaLoopBackbone(cfg)
    drafter = OmegaLoopMTPDrafter(backbone, demo_opts, enforce_param_budget=True)
    b_opt = torch.optim.AdamW(backbone.parameters(), lr=1e-3)
    d_opt = torch.optim.AdamW(drafter.parameters(), lr=1e-3)
    tokens = torch.randint(0, cfg.vocab_size, (demo_opts.loop_batch_size, 24))
    step = stratified_loop_step(
        backbone,
        tokens,
        demo_opts,
        drafter=drafter,
        backbone_optimizer=b_opt,
        drafter_optimizer=d_opt,
        step_seed=0,
        anchors_per_seq=2,
    )
    prompt = tokens[:1, :8]
    ar = autoregressive_decode(backbone, prompt, max_new_tokens=10, target_depth=3)
    asd = aggressive_speculative_decode(
        backbone, drafter, prompt, max_new_tokens=10, target_depth=3
    )
    return {
        "backbone_loss": step.backbone_loss,
        "mtp_loss": step.mtp_loss,
        "core_passes": step.total_core_passes,
        "drafter_param_fraction": round(drafter.param_fraction(), 6),
        "asd_exact_match": bool(torch.equal(ar.generated, asd.generated)),
        "asd_target_core_passes": asd.target_core_passes,
        "ar_target_core_passes": ar.target_core_passes,
    }
