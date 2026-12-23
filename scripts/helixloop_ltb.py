"""HelixLoop Local Loop Transition Block helpers (arXiv:2612.24497).

Zero-init per-channel cross-loop residual gates for Gen-6 LoopRes / LT2 eval
stacks. The gate adds a learnable correction on the loop exit without shifting
readout at initialization (proj weights/bias start at zero).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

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
        nn.init.constant_(self.proj.bias, -math.log(cycles - 1) if cycles > 1 else 0.0)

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


@dataclass
class LoopBank:
    """A KV bank, ``(keys, values)`` of ``[batch, heads, rows, dim]`` each."""

    keys: torch.Tensor
    values: torch.Tensor


@dataclass
class WindowBank(LoopBank):
    """A KV bank that keeps only its last ``window`` rows."""

    window: int

    def update(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        self.keys = torch.cat((self.keys, keys), dim=2)[..., -self.window:, :]
        self.values = torch.cat((self.values, values), dim=2)[..., -self.window:, :]


def two_bank_view(
    global_kv: LoopBank | None,
    window_kv: WindowBank | None,
    keys: torch.Tensor,
    values: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One softmax over the banks and the current rows (GLM-5.4 two-bank MLA).

    ``global_kv`` holds an earlier cycle's KV for the full sequence; ``window_kv``
    holds this cycle's recent rows, already truncated to its window. Both are
    concatenated in front of the current rows and the mask gains an all-allowed
    block per bank, so ``mask``'s own convention (allowed = 0) carries over.
    GLM-5.4 runs this once per layer: the whole fused row set attends together,
    and a token present in two banks is simply attended twice.
    """
    parts_k, parts_v, parts_m = [], [], []
    for bank in (global_kv, window_kv):
        if bank is None:
            continue
        parts_k.append(bank.keys.to(keys.dtype))
        parts_v.append(bank.values.to(values.dtype))
        rows = bank.keys.shape[2]
        parts_m.append(mask.new_zeros(*mask.shape[:-2], 1, rows))
    if not parts_k:
        return keys, values, mask
    return (
        torch.cat((*parts_k, keys), dim=2),
        torch.cat((*parts_v, values), dim=2),
        torch.cat((*parts_m, mask), dim=-1),
    )


def _infer_d_model(block: nn.Module) -> int:
    if isinstance(block, TransformerBlock):
        return block.ln1.normalized_shape[0]
    if hasattr(block, "in_features"):
        return int(block.in_features)
    raise TypeError(f"cannot infer d_model from {type(block)!r}")


class HelixLoopedLayer(nn.Module):
    """Weight-tied recurrence with a Local-LTB gate after each loop block.

    ``damp_cycles`` swaps the gate for GLM-5.4's scalar damp gate, which starts
    every cycle at a ``1/K`` mix. ``window`` turns on GLM-5.4's two-bank KV: the
    block must then return ``(out, (keys, values))``. The layer turns cycle 0's
    KV into the global bank and seeds its window bank; for later cycles it hands
    the block ``(global, window-or-None)`` as ``loop_prefix_kv``, and the block
    fuses it with ``two_bank_view``, then adds its own KV to that window bank.
    """

    def __init__(
        self,
        block: nn.Module,
        n_loops: int = 4,
        *,
        residual: bool = True,
        gate: LocalLTBResidualGate | None = None,
        damp_cycles: int | None = None,
        window: int | None = None,
    ):
        super().__init__()
        if n_loops < 1:
            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
        if gate is not None and damp_cycles is not None:
            raise ValueError("give gate or damp_cycles, not both")
        self.block = block
        self.n_loops = n_loops
        self.residual = residual
        d_model = _infer_d_model(block)
        self.gate = gate if gate is not None else (
            GlmLoopDampGate(d_model, damp_cycles) if damp_cycles is not None
            else LocalLTBResidualGate(d_model)
        )
        self.window = window
        self.global_banks: list[LoopBank | None] = []
        self.window_banks: list[WindowBank | None] = [None] * n_loops

    def forward(self, x: torch.Tensor, **kw) -> torch.Tensor:
        for cycle in range(self.n_loops):
            prev = x
            if self.window is not None and cycle > 0:
                # The block fuses these itself with two_bank_view, so its own
                # attention-mask convention carries over.
                if self.window_banks[cycle] is None:
                    shape = self.global_banks[0].keys.shape
                    self.window_banks[cycle] = WindowBank(
                        self.global_banks[0].keys.new_empty(*shape[:2], 0, shape[-1]),
                        self.global_banks[0].values.new_empty(*shape[:2], 0, shape[-1]),
                        window=self.window,
                    )
                kw = {**kw, "loop_prefix_kv": (self.global_banks[0], self.window_banks[cycle])}
            out = self.block(prev, **kw)
            kv = None
            if isinstance(out, tuple):
                if len(out) != 2:
                    raise ValueError(f"{type(self.block).__name__} returned {len(out)} values; two-bank looping expects (out, (keys, values))")
                out, kv = out
            loop_out = prev + out if self.residual else out
            if self.window is None:
                x = self.gate(prev, loop_out)
                continue
            if kv is None:
                raise ValueError(
                    f"{type(self.block).__name__} must return (out, (keys, values)) when window is set"
                )
            if cycle == 0:
                self.global_banks.append(LoopBank(*kv))
                self.window_banks[0] = WindowBank(*kv, window=self.window)
                self.window_banks[0].update(*kv)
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
