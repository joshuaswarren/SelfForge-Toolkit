"""Tests for scripts/qsa_ordered_bwd.py: the key-tile-major dK / dV walk.

The Triton kernel is run through Triton's CPU interpreter in a subprocess
(``TRITON_INTERPRET=1`` must be set before triton is imported), so no GPU is
needed; those tests are skipped where triton is not installed. Set
``QSA_ORDERED_BWD_REQUIRE_TRITON=1`` to make a missing triton a failure.
"""
import ast
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

SCRIPTS = Path(__file__).parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import qsa_ordered_bwd as qb  # noqa: E402

HAS_TRITON = importlib.util.find_spec("triton") is not None
REQUIRE_TRITON = os.environ.get("QSA_ORDERED_BWD_REQUIRE_TRITON") == "1"

needs_triton = pytest.mark.skipif(
    not HAS_TRITON and not REQUIRE_TRITON, reason="triton is not installed"
)


def _causal_scores(t_len, n_blocks, seed):
    """[T, n_blocks] routing scores; -inf where a row cannot see a block."""
    block_size = -(-t_len // n_blocks)
    scores = torch.randn(t_len, n_blocks, generator=torch.Generator().manual_seed(seed))
    unseen = torch.arange(t_len)[:, None] // block_size < torch.arange(n_blocks)[None, :]
    return scores.masked_fill(unseen, float("-inf"))


def _case(t_len, heads, head_dim, n_blocks, k_blocks, seed):
    g = torch.Generator().manual_seed(seed)
    q, k, v = (torch.randn(t_len, heads, head_dim, generator=g) for _ in range(3))
    blocks = qb.select_blocks(_causal_scores(t_len, n_blocks, seed), k_blocks)
    dout = torch.randn(t_len, heads, head_dim, generator=g)
    return q, k, v, blocks, dout


def _backward_inputs(shape, seed):
    """(q, dout, p, ds, blocks, n_blocks): what the dK / dV writers take."""
    q, k, v, blocks, dout = _case(*shape, seed=seed)
    n_blocks = shape[3]
    out, p, _, v_sel = qb.qsa_attention_forward(q, k, v, blocks, n_blocks)
    dp = torch.einsum("thd,tkrhd->tkrh", dout, v_sel)
    ds = p * (dp - (dout * out).sum(dim=-1)[:, None, None, :])
    return q, dout, p, ds, blocks, n_blocks


@pytest.mark.parametrize("n_blocks, dtype", [
    (1, torch.uint8), (255, torch.uint8), (256, torch.int16),
    (32767, torch.int16), (32768, torch.int32),
])
def test_block_id_dtype_is_the_smallest_that_fits(n_blocks, dtype):
    assert qb.block_id_dtype(n_blocks) is dtype


def test_block_id_dtype_rejects_no_blocks():
    with pytest.raises(ValueError, match="at least 1"):
        qb.block_id_dtype(0)


def test_select_blocks_relus_in_place_and_never_selects_an_invisible_block():
    t_len, n_blocks, k_blocks = 37, 10, 3
    scores = _causal_scores(t_len, n_blocks, seed=1)
    storage = scores.data_ptr()
    negative = scores[scores.isfinite()] < 0
    assert bool(negative.any()), "the case needs negative scores for the check to bite"

    blocks = qb.select_blocks(scores, k_blocks)

    assert scores.data_ptr() == storage, "the ReLU must not copy the score tensor"
    assert bool((scores[scores.isfinite()] >= 0).all())
    assert blocks.dtype == torch.uint8
    visible = torch.arange(t_len)[:, None] // -(-t_len // n_blocks) >= torch.arange(n_blocks)[None, :]
    real = blocks != n_blocks
    ids = blocks.to(torch.int64).clamp(max=n_blocks - 1)
    assert bool(visible[torch.arange(t_len)[:, None].expand(t_len, k_blocks), ids][real].all())
    # A row that sees fewer blocks than k keeps exactly the blocks it can see.
    assert blocks[0].tolist() == [0, n_blocks, n_blocks]
    assert int(real[0].sum()) == 1


@pytest.mark.parametrize("k_blocks", [0, 11])
def test_select_blocks_rejects_a_k_outside_the_block_count(k_blocks):
    with pytest.raises(ValueError, match="k_blocks"):
        qb.select_blocks(torch.randn(4, 10), k_blocks)


def test_select_blocks_rejects_wrong_shapes():
    with pytest.raises(ValueError, match="2-D"):
        qb.select_blocks(torch.randn(10), 3)
    with pytest.raises(ValueError, match="n_blocks"):
        qb.select_blocks(torch.randn(4, 10), 3, n_blocks=8)


def test_inverse_routing_is_the_inverse_of_the_selection():
    t_len, n_blocks, k_blocks = 64, 8, 4
    _, _, _, blocks, _ = _case(t_len, 4, 16, n_blocks, k_blocks, seed=2)
    rows, slots, counts = qb.inverse_routing(blocks, n_blocks)

    picked = blocks.to(torch.int64) != n_blocks
    assert int(counts.sum()) == int(picked.sum())
    assert rows.shape[1] == int(counts.max()) == slots.shape[1]
    for row, slot in zip(*torch.nonzero(picked, as_tuple=True)):
        block = int(blocks[row, slot])
        assert row.item() in rows[block, : counts[block]].tolist()
        assert slot.item() in slots[block, : counts[block]].tolist()
    for block in range(n_blocks):
        window = rows[block, : counts[block]]
        assert bool((window[1:] > window[:-1]).all()), "contributors must be in row order"
        assert bool((rows[block, counts[block]:] == -1).all())


def test_inverse_routing_refuses_a_window_that_would_truncate():
    blocks = torch.zeros(40, 1, dtype=torch.uint8)  # every row picks block 0
    rows, _, counts = qb.inverse_routing(blocks, 1)
    assert int(counts[0]) == 40 and rows.shape[1] == 40
    with pytest.raises(ValueError, match="max_window"):
        qb.inverse_routing(blocks, 1, max_window=8)


@pytest.mark.parametrize("shape", [(37, 4, 16, 10, 3), (64, 2, 32, 8, 8), (131, 1, 8, 13, 4)])
def test_torch_walk_matches_autograd_within_float32_rounding(shape):
    """dq, dk, dv against autograd on the same forward, which accumulates dK
    and dV in its own order: equal to rounding, never to the bit."""
    q, k, v, blocks, dout = _case(*shape, seed=3)
    n_blocks = shape[3]
    dq, dk, dv = qb.qsa_attention_backward(q, k, v, blocks, n_blocks, dout)

    autograd = [x.clone().requires_grad_(True) for x in (q, k, v)]
    out, *_ = qb.qsa_attention_forward(*autograd, blocks, n_blocks)
    out.backward(dout)
    for name, mine, ref in zip(("dq", "dk", "dv"), (dq, dk, dv), (x.grad for x in autograd)):
        assert torch.allclose(mine, ref, atol=1e-5, rtol=1e-4), name
    # The check bites: one key token's dK dropped is well outside that tolerance.
    ref_dk = autograd[1].grad
    dropped = dk.clone()
    dropped[int(dk.abs().reshape(dk.shape[0], -1).sum(1).argmax())] = 0
    assert not torch.allclose(dropped, ref_dk, atol=1e-5, rtol=1e-4)


def test_torch_walk_skips_a_selected_block_that_holds_no_token():
    """26 tokens over 8 blocks of width 4: block 7 starts at 28, past the last token.
    Under independent (non-causal) routing every row selects all 8 blocks, so the
    walk reaches a block whose destination slice is empty."""
    t_len, heads, head_dim, n_blocks = 26, 2, 8, 8
    g = torch.Generator().manual_seed(7)
    q, k, v = (torch.randn(t_len, heads, head_dim, generator=g) for _ in range(3))
    blocks = qb.select_blocks(torch.randn(t_len, n_blocks, generator=g), n_blocks)
    dout = torch.randn(t_len, heads, head_dim, generator=g)
    assert (torch.sort(blocks, dim=1).values == torch.arange(n_blocks)).all(), "every row must select all 8 blocks"

    dq, dk, dv = qb.qsa_attention_backward(q, k, v, blocks, n_blocks, dout)

    autograd = [x.clone().requires_grad_(True) for x in (q, k, v)]
    out, *_ = qb.qsa_attention_forward(*autograd, blocks, n_blocks)
    out.backward(dout)
    for name, mine, ref in zip(("dq", "dk", "dv"), (dq, dk, dv), (x.grad for x in autograd)):
        assert torch.allclose(mine, ref, atol=1e-5, rtol=1e-4), name


def test_every_row_must_select_a_token():
    q, k, v = (torch.randn(8, 2, 8) for _ in range(3))
    blocks = torch.full((8, 2), 4, dtype=torch.uint8)  # nothing selected anywhere
    with pytest.raises(ValueError, match="at least one token"):
        qb.qsa_attention_forward(q, k, v, blocks, 4)


def test_bad_inputs_are_rejected():
    q, dout, p, ds, blocks, n_blocks = _backward_inputs((37, 4, 16, 10, 3), seed=4)

    with pytest.raises(ValueError, match="float32"):
        qb.fixed_order_dk_dv(q.double(), dout, p, ds, blocks, n_blocks)
    with pytest.raises(ValueError, match=r"\[tokens, heads, head_dim\]"):
        qb.fixed_order_dk_dv(q[0], dout, p, ds, blocks, n_blocks)
    with pytest.raises(ValueError, match="integer dtype"):
        qb.fixed_order_dk_dv(q, dout, p, ds, blocks.float(), n_blocks)
    with pytest.raises(ValueError, match="block ids must be in"):
        qb.fixed_order_dk_dv(q, dout, p, ds, blocks.to(torch.int64) + 1, n_blocks)
    with pytest.raises(ValueError, match=r"p must be \[tokens"):
        qb.fixed_order_dk_dv(q, dout, p[:, :2], ds[:, :2], blocks, n_blocks)
    # head_dim 12 is not a power of two: refused before p and ds are looked at.
    with pytest.raises(ValueError, match="head_dim must be a power of two"):
        qb.fixed_order_dk_dv(q[:, :, :12], dout[:, :, :12], p, ds, blocks, n_blocks)


def test_no_atomic_is_called_anywhere_in_the_module():
    """The point of the change: no atomic in any code path (prose may name it)."""
    tree = ast.parse((SCRIPTS / "qsa_ordered_bwd.py").read_text(encoding="utf-8"))
    atomics = [node.func.attr for node in ast.walk(tree)
               if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
               and node.func.attr.startswith("atomic")]
    assert atomics == []


_TRITON_CHILD = textwrap.dedent("""
    import json, sys
    sys.path.insert(0, {scripts!r})
    import torch
    import qsa_ordered_bwd as qb

    def case(t_len, heads, head_dim, n_blocks, k_blocks, seed):
        g = torch.Generator().manual_seed(seed)
        q, k, v = (torch.randn(t_len, heads, head_dim, generator=g) for _ in range(3))
        block_size = -(-t_len // n_blocks)
        scores = torch.randn(t_len, n_blocks, generator=g)
        scores[torch.arange(t_len)[:, None] // block_size < torch.arange(n_blocks)[None, :]] = float("-inf")
        blocks = qb.select_blocks(scores, k_blocks)
        dout = torch.randn(t_len, heads, head_dim, generator=g)
        return q, k, v, blocks, dout

    def bits(a, b):
        return bool((a.view(torch.int32) == b.view(torch.int32)).all())

    out = []
    for shape in [(29, 4, 16, 8, 3), (61, 2, 32, 8, 4), (64, 4, 8, 8, 8), (5, 1, 16, 4, 2)]:
        t_len, heads, head_dim, n_blocks, k_blocks = shape
        q, k, v, blocks, dout = case(*shape, seed=6)
        dq, dk, dv = qb.qsa_attention_backward(q, k, v, blocks, n_blocks, dout)
        dq2, dk2, dv2 = qb.qsa_attention_backward(q, k, v, blocks, n_blocks, dout, kernel=True)
        dq3, dk3, dv3 = qb.qsa_attention_backward(q, k, v, blocks, n_blocks, dout, kernel=True)
        out.append({{
            "shape": list(shape),
            "kernel_equals_walk": bits(dk2, dk) and bits(dv2, dv) and bits(dq2, dq),
            "rerun_is_bit_identical": bits(dk3, dk2) and bits(dv3, dv2),
        }})

    # The kernel's own order: with p and ds held fixed, listing the same selections
    # in a different slot order must not move one bit of dK or dV.
    q, k, v, blocks, dout = case(61, 2, 32, 8, 4, seed=7)
    n_blocks = 8
    fwd, p, _, v_sel = qb.qsa_attention_forward(q, k, v, blocks, n_blocks)
    dp = torch.einsum("thd,tkrhd->tkrh", dout, v_sel)
    ds = p * (dp - (dout * fwd).sum(dim=-1)[:, None, None, :])
    dk, dv = qb.triton_qsa_dk_dv(q, dout, p, ds, blocks, n_blocks)
    order = torch.randperm(4, generator=torch.Generator().manual_seed(8))
    dk_swapped, dv_swapped = qb.triton_qsa_dk_dv(q, dout, p[:, order], ds[:, order], blocks[:, order], n_blocks)
    print(json.dumps({{"cases": out,
                       "slot_order_free": bits(dk_swapped, dk) and bits(dv_swapped, dv)}}))
""")


@needs_triton
def test_kernel_matches_the_torch_walk_bit_for_bit_in_the_interpreter():
    env = dict(os.environ, TRITON_INTERPRET="1")
    proc = subprocess.run(
        [sys.executable, "-c", _TRITON_CHILD.format(scripts=str(SCRIPTS))],
        capture_output=True, text=True, env=env, timeout=600, check=False)
    assert proc.returncode == 0, proc.stderr[-3000:]
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert [c["shape"] for c in res["cases"]] == [[29, 4, 16, 8, 3], [61, 2, 32, 8, 4],
                                                   [64, 4, 8, 8, 8], [5, 1, 16, 4, 2]]
    assert all(c["kernel_equals_walk"] and c["rerun_is_bit_identical"] for c in res["cases"]), res
    assert res["slot_order_free"] is True


@needs_triton
def test_kernel_refuses_what_the_walk_refuses():
    # Validation runs before any launch, so this needs no GPU and no interpreter.
    q, dout, p, ds, blocks, n_blocks = _backward_inputs((61, 2, 32, 8, 4), seed=9)
    with pytest.raises(ValueError, match="max_window"):
        qb.triton_qsa_dk_dv(q, dout, p, ds, blocks, n_blocks, max_window=1)
    # 37 tokens in 6 blocks is a block size of 7: no power of two, so no kernel.
    q, dout, p, ds, blocks, n_blocks = _backward_inputs((37, 2, 32, 6, 2), seed=10)
    with pytest.raises(ValueError, match="block_size must be a power of two"):
        qb.triton_qsa_dk_dv(q, dout, p, ds, blocks, n_blocks)
