"""Tests for scripts/lt2.py (LT2 looped transformer hybrid)."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import lt2  # pyright: ignore[reportMissingImports]

FIXED_PARAM_BUDGET = 1_434_344  # d_model=256, vocab=1000, max_len=512; loops are compute-only


@pytest.mark.parametrize("n_heads", [4, 8])
@pytest.mark.parametrize("n_loops", [1, 4, 16])
def test_benchmark_param_budget_independent_of_loops_and_head_split(n_heads, n_loops):
    model = lt2.LoopedTransformerHybrid(
        vocab_size=1000, d_model=256, n_heads=n_heads, n_loops=n_loops, max_len=512
    )
    assert sum(p.numel() for p in model.parameters()) == FIXED_PARAM_BUDGET


def test_looped_matches_manual_unroll():
    torch.manual_seed(0)
    block = lt2.TransformerBlock(d_model=16, n_heads=2)
    layer = lt2.LoopedLayer(block, n_loops=3)
    x = torch.randn(2, 5, 16)
    y = x
    for _ in range(3):
        y = y + block(y)
    assert torch.allclose(layer(x), y, atol=1e-6)


def test_looped_non_residual_matches_manual_unroll():
    torch.manual_seed(1)
    block = lt2.TransformerBlock(d_model=16, n_heads=2)
    layer = lt2.LoopedLayer(block, n_loops=3, residual=False)
    x = torch.randn(2, 5, 16)
    y = x
    for _ in range(3):
        y = block(y)
    assert torch.allclose(layer(x), y, atol=1e-6)


def test_block_runs_exactly_n_loops():
    block = lt2.TransformerBlock(d_model=8, n_heads=1)
    calls = []
    block.register_forward_hook(lambda _m, _a, _o: calls.append(1))
    lt2.LoopedLayer(block, n_loops=4)(torch.randn(1, 3, 8))
    assert len(calls) == 4


def test_invalid_loop_count_raises():
    with pytest.raises(ValueError):
        lt2.LoopedLayer(lt2.TransformerBlock(8, 1), n_loops=0)


def test_shared_block_gradient_matches_manual_unroll():
    # Weight tying: gradients accumulated across all loop iterations must equal
    # the gradient of the manually unrolled recurrence on the same weights.
    torch.manual_seed(2)
    lin = torch.nn.Linear(8, 8, bias=False)
    layer = lt2.LoopedLayer(lin, n_loops=2)
    x = torch.randn(4, 8)
    layer(x).pow(2).sum().backward()
    assert lin.weight.grad is not None
    layer_grad = lin.weight.grad.clone()

    lin.weight.grad = None
    x1 = x + x @ lin.weight.T
    y = x1 + x1 @ lin.weight.T
    y.pow(2).sum().backward()
    assert lin.weight.grad is not None
    assert torch.allclose(layer_grad, lin.weight.grad, atol=1e-6)


def test_deep_loop_gradients_flow_and_are_finite():
    torch.manual_seed(3)
    model = lt2.LoopedTransformerHybrid(vocab_size=50, d_model=16, n_heads=2, n_loops=5)
    tokens = torch.randint(0, 50, (2, 6))
    logits = model(tokens)
    assert logits.shape == (2, 6, 50)
    logits.pow(2).mean().backward()
    grads = [p.grad for p in model.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


def test_loop_count_changes_output():
    # Guards the degenerate bug of the recurrence silently running once.
    torch.manual_seed(4)
    m1 = lt2.LoopedTransformerHybrid(vocab_size=50, d_model=16, n_heads=2, n_loops=1)
    m8 = lt2.LoopedTransformerHybrid(vocab_size=50, d_model=16, n_heads=2, n_loops=8)
    m8.load_state_dict(m1.state_dict())
    tokens = torch.randint(0, 50, (1, 6))
    assert not torch.allclose(m1(tokens), m8(tokens))


def test_causal_mask_blocks_future_positions():
    torch.manual_seed(6)
    model = lt2.LoopedTransformerHybrid(vocab_size=50, d_model=16, n_heads=2, n_loops=3)
    a = torch.randint(0, 50, (1, 6))
    b = a.clone()
    b[0, 3:] = (b[0, 3:] + 7) % 50
    assert torch.allclose(model(a)[:, :3], model(b)[:, :3], atol=1e-6)


def test_forward_is_deterministic():
    torch.manual_seed(5)
    model = lt2.LoopedTransformerHybrid(vocab_size=50, d_model=16, n_heads=2, n_loops=4)
    tokens = torch.randint(0, 50, (2, 6))
    assert torch.allclose(model(tokens), model(tokens))
