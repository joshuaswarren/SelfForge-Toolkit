"""Tests for scripts/moe_combine.py (stable argsort + scatter + fixed-axis sum)."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import moe_combine as mc

H, E, K = 8, 5, 3


def _experts(dtype):
    # Row-independent experts: output row i depends only on input row i, so a
    # bit change can only come from dispatch/combine, never from a batched matmul.
    return [(lambda h, e=e: (h * (1.0 + 0.25 * e) + 0.125 * e).to(dtype)) for e in range(E)]


def _route(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(n)])
    w = torch.softmax(torch.randn(n, K, generator=g), dim=-1)
    return ids, w


def _inputs(n, dtype, seed=0):
    g = torch.Generator().manual_seed(seed + 100)
    x = (torch.randn(n, H, generator=g) * 3).to(dtype)
    ids, w = _route(n, seed)
    return x, ids, w.to(dtype)


def test_sort_assignments_is_stable_and_groups_by_expert():
    ids = torch.tensor([[2, 0], [0, 2], [1, 0]])
    order, counts = mc.sort_assignments(ids, num_experts=3)
    flat = ids.reshape(-1)
    assert flat[order].tolist() == sorted(flat.tolist())
    # ties keep original (token, slot) order: expert 0 sits at flat 1, 2, 5
    assert order[:3].tolist() == [1, 2, 5]
    assert counts.tolist() == [3, 1, 2]


def test_sort_assignments_matches_a_pure_python_stable_order_on_a_tie_heavy_input():
    # 64+ entries over 5 experts: an unstable sort visibly reorders ties here.
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, E, (40, K), generator=g)
    order, counts = mc.sort_assignments(ids, num_experts=E)
    flat = ids.reshape(-1).tolist()
    expect = sorted(range(len(flat)), key=lambda i: (flat[i], i))
    assert order.tolist() == expect
    assert counts.tolist() == [flat.count(e) for e in range(E)]


def test_forward_matches_a_dense_reference():
    x, ids, w = _inputs(11, torch.float32)
    experts = _experts(torch.float32)
    out = mc.moe_forward(x, ids, w, experts)
    ref = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for j in range(K):
            ref[t] += w[t, j] * experts[int(ids[t, j])](x[t])
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_each_token_gets_the_same_bits_alone_in_chunks_and_in_the_full_batch(dtype):
    x, ids, w = _inputs(37, dtype)
    experts = _experts(dtype)
    full = mc.moe_forward(x, ids, w, experts)
    for n in (2, 3, 5):
        parts = [
            mc.moe_forward(xc, ic, wc, experts)
            for xc, ic, wc in zip(x.tensor_split(n), ids.tensor_split(n), w.tensor_split(n))
        ]
        assert torch.equal(torch.cat(parts), full)
    singles = torch.cat([mc.moe_forward(x[i:i + 1], ids[i:i + 1], w[i:i + 1], experts)
                         for i in range(x.shape[0])])
    assert torch.equal(singles, full)


def test_permuting_the_tokens_permutes_the_output_bitwise():
    x, ids, w = _inputs(29, torch.bfloat16)
    experts = _experts(torch.bfloat16)
    perm = torch.randperm(29, generator=torch.Generator().manual_seed(5))
    base = mc.moe_forward(x, ids, w, experts)
    shuffled = mc.moe_forward(x[perm], ids[perm], w[perm], experts)
    assert torch.equal(shuffled, base[perm])


def test_the_index_add_path_this_replaces_is_order_dependent_and_ours_is_not():
    # index_add_ accumulates in the order it is handed (atomicAdd on CUDA makes
    # that order a race). Hand it the same contributions in two orders: bits move.
    n = 64
    g = torch.Generator().manual_seed(1)
    tok = torch.randint(0, n, (n * K,), generator=g)
    contrib = torch.randn(n * K, H, generator=g) * torch.logspace(-3, 3, n * K).unsqueeze(1)
    base = torch.zeros(n, H).index_add_(0, tok, contrib)
    perm = torch.randperm(n * K, generator=g)
    moved = torch.zeros(n, H).index_add_(0, tok[perm], contrib[perm])
    assert not torch.equal(base, moved)

    x, ids, w = _inputs(n, torch.float32)
    experts = _experts(torch.float32)
    a = mc.moe_forward(x, ids, w, experts)
    flip = torch.arange(K - 1, -1, -1)  # same experts, slots listed in another order
    b = mc.moe_forward(x, ids[:, flip], w[:, flip], experts)
    # the slot order is part of the fixed reduction order (documented), so equal
    # only up to rounding here; token/row order is the invariant checked above.
    assert torch.allclose(a, b, atol=1e-5, rtol=1e-5)


def test_an_expert_that_receives_no_tokens_is_fine():
    x, _, w = _inputs(6, torch.float32)
    ids = torch.zeros(6, K, dtype=torch.long)
    ids[:, 1], ids[:, 2] = 1, 2
    out = mc.moe_forward(x, ids, w, _experts(torch.float32))
    assert out.shape == x.shape and torch.isfinite(out).all()


def test_gradients_flow_to_inputs_and_weights():
    x, ids, w = _inputs(9, torch.float32)
    x.requires_grad_(True)
    w.requires_grad_(True)
    mc.moe_forward(x, ids, w, _experts(torch.float32)).square().sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    assert torch.isfinite(w.grad).all() and w.grad.abs().sum() > 0


def test_validation_fails_closed():
    x, ids, w = _inputs(4, torch.float32)
    experts = _experts(torch.float32)
    bad_ids = ids.clone()
    bad_ids[0, 0] = E
    with pytest.raises(ValueError, match="expert id"):
        mc.moe_forward(x, bad_ids, w, experts)
    bad_ids[0, 0] = -1
    with pytest.raises(ValueError, match="expert id"):
        mc.moe_forward(x, bad_ids, w, experts)
    with pytest.raises(ValueError, match="shape"):
        mc.moe_forward(x, ids, w[:, :2], experts)
    with pytest.raises(ValueError, match="shape"):
        mc.moe_forward(x[:3], ids, w, experts)
    with pytest.raises(ValueError, match="integer"):
        mc.moe_forward(x, ids.float(), w, experts)
    with pytest.raises(ValueError, match="2-D"):
        mc.moe_forward(x.unsqueeze(0), ids, w, experts)
