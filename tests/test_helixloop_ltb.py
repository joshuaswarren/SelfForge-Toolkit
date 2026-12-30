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


# ------------------------------------------------------------- GLM-5.4 parts


def test_damp_gate_starts_at_a_one_over_k_mix():
    torch.manual_seed(0)
    x, h = torch.randn(1, 3, 8), torch.randn(1, 3, 8)
    for cycles, share in ((2, 0.5), (4, 0.25)):
        got = hx.GlmLoopDampGate(8, cycles=cycles)(x, h)
        assert torch.allclose(got, x + share * (h - x), atol=1e-6), cycles


def test_damp_gate_needs_two_cycles_for_minus_log_k_minus_1():
    with pytest.raises(ValueError, match="-ln"):
        hx.GlmLoopDampGate(8, cycles=1)
    with pytest.raises(ValueError, match="-ln"):
        hx.GlmLoopDampGate(8, cycles=0)


def test_damp_gate_reads_a_normalized_input_so_scale_is_free():
    torch.manual_seed(0)
    gate = hx.GlmLoopDampGate(8, cycles=2)
    with torch.no_grad():
        gate.proj.weight.copy_(torch.randn(1, 8))
        gate.proj.bias.copy_(torch.tensor([0.3]))
    x, h = torch.randn(2, 4, 8), torch.randn(2, 4, 8)
    # beta comes from rms_norm, so scaling both inputs only scales the output
    assert torch.allclose(gate(x * 1000, h * 1000), 1000 * gate(x, h), atol=1e-3)


def test_damp_gate_cycles_must_be_positive():
    with pytest.raises(ValueError, match="cycles"):
        hx.GlmLoopDampGate(8, cycles=0)


def test_window_loop_demands_kv_from_the_block():
    class _Plain(torch.nn.Module):
        in_features = 8

        def forward(self, x, **kw):
            return x + 1

    with pytest.raises(ValueError, match="keys, values"):
        hx.HelixLoopedLayer(_Plain(), n_loops=2, window=8)(torch.randn(1, 3, 8))


def test_gate_and_damp_are_exclusive():
    with pytest.raises(ValueError, match="not both"):
        hx.HelixLoopedLayer(lt2.TransformerBlock(d_model=8, n_heads=1), damp=True,
                            gate=hx.LocalLTBResidualGate(8))


def test_damped_two_visit_arithmetic():
    torch.manual_seed(1)
    block = torch.nn.Linear(8, 8, bias=False)
    with torch.no_grad():
        block.weight.copy_(torch.eye(8))
        block.bias = torch.nn.Parameter(torch.full((8,), 1.0))
    layer = hx.HelixLoopedLayer(block, n_loops=2, damp=True)
    x = torch.zeros(1, 2, 8)
    # the block adds 1 to its input and the layer adds that to the stream, so
    # each visit raises loop_out by 2: visit 1 blends 0.5 of 1, visit 2 blends
    # 0.5 of (0.5 -> 2.0), ending at 0.5 + 0.75
    assert torch.allclose(layer(x), x + 1.25)
