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


def test_two_bank_view_concatenates_banks_and_allows_them():
    g = hx.LoopBank(torch.zeros(1, 2, 3, 4), torch.zeros(1, 2, 3, 4))
    keys, values = torch.ones(1, 2, 2, 4), torch.ones(1, 2, 2, 4)
    mask = torch.zeros(1, 1, 1, 2)
    k, v, m = hx.two_bank_view(g, None, keys, values, mask)
    assert k.shape == (1, 2, 5, 4) and v.shape == k.shape
    assert m.shape == (1, 1, 1, 5) and m.tolist() == [[[[0] * 3 + [0] * 2]]]
    # the caller's additive convention carries over, banks are always allowed
    mask[..., 1] = float(torch.finfo(mask.dtype).min)
    k, v, m = hx.two_bank_view(g, None, keys, values, mask)
    assert m[..., :3].min() == 0 and m[..., 3:].min() < 0
    assert torch.equal(k[..., 3:, :], keys) and torch.equal(k[..., :3, :], g.keys)


class _RecordingBlock(torch.nn.Module):
    """Returns (out, kv) and keeps every kwarg it saw."""

    def __init__(self):
        super().__init__()
        self.in_features = 8
        self.seen = []
        self.calls = 0

    def forward(self, x, **kw):
        self.calls += 1
        self.seen.append(dict(kw))
        kv = torch.zeros(1, 1, 1, 4)
        return x + 1, (kv.clone().fill_(float(self.calls)), kv.clone())


def test_window_loop_hands_cycle_zero_kv_to_later_cycles():
    block = _RecordingBlock()
    layer = hx.HelixLoopedLayer(block, n_loops=2, window=128)
    layer(torch.randn(1, 4, 8))
    assert "loop_prefix_kv" not in block.seen[0]
    global_kv, window_kv = block.seen[1]["loop_prefix_kv"]
    assert isinstance(global_kv, hx.LoopBank) and isinstance(window_kv, hx.WindowBank)
    assert global_kv.keys.unique().item() == 1  # cycle 0's kv, verbatim
    assert window_kv.keys.shape[2] == 0  # cycle 1's bank starts empty


def test_window_loop_demands_kv_from_the_block():
    class _Plain(torch.nn.Module):
        in_features = 8

        def forward(self, x, **kw):
            return x + 1

    with pytest.raises(ValueError, match="keys, values"):
        hx.HelixLoopedLayer(_Plain(), n_loops=2, window=8)(torch.randn(1, 3, 8))


def test_gate_and_damp_cycles_are_exclusive():
    with pytest.raises(ValueError, match="not both"):
        hx.HelixLoopedLayer(lt2.TransformerBlock(d_model=8, n_heads=1), damp_cycles=2,
                            gate=hx.LocalLTBResidualGate(8))


def test_damped_two_visit_arithmetic():
    torch.manual_seed(1)
    block = torch.nn.Linear(8, 8, bias=False)
    with torch.no_grad():
        block.weight.copy_(torch.eye(8))
        block.bias = torch.nn.Parameter(torch.full((8,), 1.0))
    layer = hx.HelixLoopedLayer(block, n_loops=2, damp_cycles=2)
    x = torch.zeros(1, 2, 8)
    # the block adds 1 to its input and the layer adds that to the stream, so
    # each visit raises loop_out by 2: visit 1 blends 0.5 of 1, visit 2 blends
    # 0.5 of (0.5 -> 2.0), ending at 0.5 + 0.75
    assert torch.allclose(layer(x), x + 1.25)


def test_window_bank_keeps_only_its_last_rows():
    bank = hx.WindowBank(torch.zeros(1, 1, 2, 2), torch.zeros(1, 1, 2, 2), window=3)
    bank.update(torch.ones(1, 1, 4, 2), torch.ones(1, 1, 4, 2))
    assert bank.keys.shape[2] == 3
