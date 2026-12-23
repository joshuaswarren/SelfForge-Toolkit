"""HelixLoop Local Loop Transition Block helpers (arXiv:2612.24497).

Zero-init per-channel cross-loop residual gates for Gen-6 LoopRes / LT2 eval
stacks. The gate adds a learnable correction on the loop exit without shifting
readout at initialization (proj weights/bias start at zero).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import torch.nn as nn

from lt2 import TransformerBlock, causal_mask


class GlmLoopDampGate(nn.Module):
    """GLM-5.4's per-cycle scalar damp gate (HF transformers PR #52355).

    ``out = x + beta * (h - x)`` with ``beta = sigmoid(linear(rms_norm(x)))``.
    ``x`` is the cycle's input, read BEFORE the shared block runs, normalized
    without parameters. At init the weight is zero and the bias is ``-ln(K-1)``,
    so every cycle blends ``1/K`` of its block's output into the stream: two
    cycles start at a 50/50 mix.
    """

    def __init__(self, d_model: int, cycles: int = 2):
        super().__init__()
        if cycles < 2:
            raise ValueError(f"cycles must be >= 2 for -ln(K-1), got {cycles}")
        self.proj = nn.Linear(d_model, 1, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, -math.log(cycles - 1))

    def forward(self, cycle_input: torch.Tensor, loop_out: torch.Tensor) -> torch.Tensor:
        gate_input = F.rms_norm(cycle_input, (cycle_input.shape[-1],))
        beta = torch.sigmoid(self.proj(gate_input))
        return cycle_input + beta * (loop_out - cycle_input)


class LocalLTBResidualGate(nn.Module):
    """Per-channel cross-loop residual gate on the loop exit.

    ``out = loop_out + proj([prev, loop_out]) * (loop_out - prev)``.
    With zero-initialized ``proj``, ``out == loop_out`` (identity correction).
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.proj = nn.Linear(2 * d_model, d_model, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, prev: torch.Tensor, loop_out: torch.Tensor) -> torch.Tensor:
        delta = loop_out - prev
        gate = self.proj(torch.cat([prev, loop_out], dim=-1))
        return loop_out + gate * delta


def apply_local_ltb_residual_gate(
    prev: torch.Tensor,
    loop_out: torch.Tensor,
    gate: LocalLTBResidualGate,
) -> torch.Tensor:
    return gate(prev, loop_out)


def two_bank_view(
    global_kv: tuple[torch.Tensor, torch.Tensor],
    keys: torch.Tensor,
    values: torch.Tensor,
    mask: torch.Tensor,
    window: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GLM-5.4's attention after the first cycle: one softmax over two banks.

    ``global_kv`` is the first cycle's ``(keys, values)``; ``keys`` and ``values``
    are this cycle's. All are ``[batch, heads, K, dim]`` over the same K tokens.
    ``mask`` is additive and ``[..., Q, K]``, for the last Q of those tokens. It
    applies to both banks, so a causal mask stays causal. In this cycle's bank a
    query also sees only the last ``window`` tokens, itself included. A token
    inside the window is attended twice, once per bank.
    """
    queries, rows = mask.shape[-2:]
    if global_kv[0].shape[-2] != rows or keys.shape[-2] != rows:
        raise ValueError(
            f"both banks must hold the mask's {rows} tokens, got "
            f"{global_kv[0].shape[-2]} and {keys.shape[-2]}")
    token = torch.arange(rows, device=mask.device)
    behind = token[rows - queries:, None] - token
    window_mask = mask.masked_fill(behind >= window, torch.finfo(mask.dtype).min)
    return (
        torch.cat((global_kv[0], keys), dim=-2),
        torch.cat((global_kv[1], values), dim=-2),
        torch.cat((mask, window_mask), dim=-1),
    )


def _infer_d_model(block: nn.Module) -> int:
    if isinstance(block, TransformerBlock):
        return block.ln1.normalized_shape[0]
    if hasattr(block, "in_features"):
        return int(block.in_features)
    raise TypeError(f"cannot infer d_model from {type(block)!r}")


class HelixLoopedLayer(nn.Module):
    """Weight-tied recurrence with a Local-LTB gate after each loop block.

    ``damp`` swaps the gate for GLM-5.4's scalar damp gates, one per cycle, each
    starting at a ``1/n_loops`` mix. GLM's layers add their own residual, so use
    ``residual=False`` with it to get ``x + beta * (block(x) - x)``.

    ``window`` turns on GLM-5.4's two-bank KV. The block must then return
    ``(out, (keys, values))``. After the first cycle it also gets that cycle's
    pair as ``global_kv``, and ``window``, for ``two_bank_view``. Nothing is kept
    between calls.
    """

    def __init__(
        self,
        block: nn.Module,
        n_loops: int = 4,
        *,
        residual: bool = True,
        gate: LocalLTBResidualGate | None = None,
        damp: bool = False,
        window: int | None = None,
    ):
        super().__init__()
        if n_loops < 1:
            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
        if gate is not None and damp:
            raise ValueError("give gate or damp, not both")
        if window is not None and window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        self.block = block
        self.n_loops = n_loops
        self.residual = residual
        d_model = _infer_d_model(block)
        self.loop_damp_gates = (
            nn.ModuleList(GlmLoopDampGate(d_model, n_loops) for _ in range(n_loops))
            if damp else None
        )
        if not damp:
            self.gate = gate if gate is not None else LocalLTBResidualGate(d_model)
        self.window = window

    def forward(self, x: torch.Tensor, **kw) -> torch.Tensor:
        for cycle in range(self.n_loops):
            prev = x
            out = self.block(prev, **kw)
            if self.window is not None:
                if not isinstance(out, tuple) or len(out) != 2:
                    raise ValueError(
                        f"{type(self.block).__name__} must return (out, (keys, values)) when window is set"
                    )
                out, kv = out
                if cycle == 0:
                    kw = {**kw, "global_kv": kv, "window": self.window}
            loop_out = prev + out if self.residual else out
            gate = self.gate if self.loop_damp_gates is None else self.loop_damp_gates[cycle]
            x = gate(prev, loop_out)
        return x


class HelixLoopedTransformerHybrid(nn.Module):
    """LT2-style hybrid with HelixLoop gates on the looped core."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_loops: int = 4,
        max_len: int = 512,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        core = TransformerBlock(d_model, n_heads)
        self.looped = HelixLoopedLayer(core, n_loops)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        seq_len = tokens.shape[1]
        x = self.embed(tokens) + self.pos.weight[:seq_len]
        x = self.looped(x, attn_mask=causal_mask(seq_len, tokens.device))
        return self.head(self.norm(x))
