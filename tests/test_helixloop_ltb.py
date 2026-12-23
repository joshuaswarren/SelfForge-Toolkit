"""Tests for scripts/helixloop_ltb.py (HelixLoop Local-LTB gates)."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import helixloop_ltb as hx
import lt2


def test_local_ltb_gate_zero_init_is_identity_correction():
    gate = hx.LocalLTBResidualGate(8)
    prev = torch.randn(2, 5, 8)
    loop_out = prev + 0.5
    out = gate(prev, loop_out)
    assert torch.allclose(out, loop_out)


def test_helix_looped_matches_lt2_at_init():
    torch.manual_seed(0)
    block = lt2.TransformerBlock(d_model=16, n_heads=2)
    helix = hx.HelixLoopedLayer(block, n_loops=3)
    plain = lt2.LoopedLayer(block, n_loops=3)
    x = torch.randn(2, 5, 16)
    mask = lt2.causal_mask(5)
    assert torch.allclose(helix(x, attn_mask=mask), plain(x, attn_mask=mask), atol=1e-6)


def test_helix_gate_gradients_finite():
    torch.manual_seed(1)
    model = hx.HelixLoopedTransformerHybrid(vocab_size=40, d_model=16, n_heads=2, n_loops=2)
    toks = torch.randint(0, 40, (1, 6))
    model(toks).pow(2).mean().backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
