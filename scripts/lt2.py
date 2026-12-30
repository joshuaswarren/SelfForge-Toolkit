"""LT2: Looped Transformer Hybrid — weight-tied recurrence wrapped in a conventional stem/head.

The same transformer block runs n_loops times over a residual stream; parameters stay
fixed while compute (and effective depth) scales with the loop count. Stem and head are
ordinary non-looped layers, which is the "hybrid". Prototype scaffold for ICLR 2027 #2,
framed on the looped-transformer literature (weight-tied recurrence, cf. Yang et al. 2023).
"""
import torch
import torch.nn as nn


class LoopedLayer(nn.Module):
    """Apply `block` n_loops times with shared weights (optional residual recurrence)."""

    def __init__(self, block: nn.Module, n_loops: int = 4, residual: bool = True):
        super().__init__()
        if n_loops < 1:
            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
        self.block = block
        self.n_loops = n_loops
        self.residual = residual

    def forward(self, x: torch.Tensor, n_loops: int | None = None, **kw) -> torch.Tensor:
        n_loops = self.n_loops if n_loops is None else n_loops
        if n_loops < 1:
            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
        for _ in range(n_loops):
            x = x + self.block(x, **kw) if self.residual else self.block(x, **kw)
        return x


class TransformerBlock(nn.Module):
    """Minimal pre-norm block: causal self-attention + GELU MLP."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int | None = None, dropout: float = 0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        d_ff = d_ff or 4 * d_model
        self.mlp = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + a
        return x + self.mlp(self.ln2(x))


def causal_mask(seq_len: int, device=None) -> torch.Tensor:
    """Upper-triangular additive mask: position i attends to positions j <= i."""
    m = torch.full((seq_len, seq_len), float("-inf"), device=device)
    return torch.triu(m, diagonal=1)


class LoopedTransformerHybrid(nn.Module):
    """Non-looped stem (token + position embed) -> weight-tied looped core -> non-looped head."""

    def __init__(self, vocab_size: int, d_model: int = 128, n_heads: int = 4,
                 n_loops: int = 4, max_len: int = 512):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.looped = LoopedLayer(TransformerBlock(d_model, n_heads), n_loops)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward_hidden(self, tokens: torch.Tensor, n_loops: int | None = None) -> torch.Tensor:
        """Hidden states before the head, at ``n_loops`` passes (default: the model's own)."""
        seq_len = tokens.shape[1]
        x = self.embed(tokens) + self.pos.weight[:seq_len]
        mask = causal_mask(seq_len, tokens.device).to(x.dtype)
        return self.norm(self.looped(x, n_loops, attn_mask=mask))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_hidden(tokens))
