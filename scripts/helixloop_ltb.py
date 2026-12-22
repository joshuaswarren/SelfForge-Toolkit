"""HelixLoop Local Loop Transition Block helpers (arXiv:2612.24497).

Zero-init per-channel cross-loop residual gates for Gen-6 LoopRes / LT2 eval
stacks. The gate adds a learnable correction on the loop exit without shifting
readout at initialization (proj weights/bias start at zero).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from lt2 import BlockStack, TransformerBlock, causal_mask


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


def _infer_d_model(block: nn.Module) -> int:
    if isinstance(block, BlockStack) and len(block.blocks):
        block = block.blocks[0]
    if isinstance(block, TransformerBlock):
        return block.ln1.normalized_shape[0]
    if hasattr(block, "in_features"):
        return int(block.in_features)
    raise TypeError(f"cannot infer d_model from {type(block)!r}")


class HelixLoopedLayer(nn.Module):
    """Weight-tied recurrence with a Local-LTB gate after each loop block."""

    def __init__(
        self,
        block: nn.Module,
        n_loops: int = 4,
        *,
        residual: bool = True,
        gate: LocalLTBResidualGate | None = None,
    ):
        super().__init__()
        if n_loops < 1:
            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
        self.block = block
        self.n_loops = n_loops
        self.residual = residual
        d_model = _infer_d_model(block)
        self.gate = gate or LocalLTBResidualGate(d_model)

    def forward(self, x: torch.Tensor, **kw) -> torch.Tensor:
        for _ in range(self.n_loops):
            prev = x
            loop_out = prev + self.block(prev, **kw) if self.residual else self.block(prev, **kw)
            x = self.gate(prev, loop_out)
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
        prelude_layers: int = 0,
        core_layers: int = 1,
        coda_layers: int = 0,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.prelude = BlockStack(d_model, n_heads, prelude_layers)
        core = (TransformerBlock(d_model, n_heads) if core_layers == 1
                else BlockStack(d_model, n_heads, core_layers))
        self.looped = HelixLoopedLayer(core, n_loops)
        self.coda = BlockStack(d_model, n_heads, coda_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        seq_len = tokens.shape[1]
        x = self.embed(tokens) + self.pos.weight[:seq_len]
        mask = causal_mask(seq_len, tokens.device)
        x = self.prelude(x, attn_mask=mask)
        x = self.looped(x, attn_mask=mask)
        x = self.coda(x, attn_mask=mask)
        return self.head(self.norm(x))
