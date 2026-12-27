"""Tests for scripts/qsa_ordered_bwd.py: the key-tile-major dK / dV walk.

The Triton kernel is run through Triton's CPU interpreter in a subprocess
(``TRITON_INTERPRET=1`` must be set before triton is imported), so no GPU is
needed; those tests are skipped where triton is not installed. Set
``QSA_ORDERED_BWD_REQUIRE_TRITON=1`` to make a missing triton a failure.
"""
import ast
import hashlib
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


def _case(t_len, heads, head_dim, n_blocks, k_blocks, seed, kv_heads=None):
    """q is [T, heads, D]; k/v are [T, kv_heads, D] (kv_heads=heads is MHA)."""
    kv_heads = heads if kv_heads is None else kv_heads
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(t_len, heads, head_dim, generator=g)
    k, v = (torch.randn(t_len, kv_heads, head_dim, generator=g) for _ in range(2))
    blocks = qb.select_blocks(_causal_scores(t_len, n_blocks, seed), k_blocks)
    dout = torch.randn(t_len, heads, head_dim, generator=g)
    return q, k, v, blocks, dout


def _backward_inputs(shape, seed, kv_heads=None):
    """(q, dout, p, ds, blocks, n_blocks): what the dK / dV writers take."""
    q, k, v, blocks, dout = _case(*shape, seed=seed, kv_heads=kv_heads)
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


def test_routing_window_is_pinned_at_2048():
    """Gen-8 window: a key tile holds at most one (row, slot) per row of the
    2048-token span that can see it. More is refused, never truncated."""
    assert qb.QSA_ROUTING_WINDOW == 2048
    blocks = torch.zeros(2050, 1, dtype=torch.uint8)  # one tile, 2050 contributors
    with pytest.raises(ValueError, match="max_window=2048"):
        qb.inverse_routing(blocks, 1)
    rows, _, counts = qb.inverse_routing(blocks, 1, max_window=4096)
    assert int(counts[0]) == 2050 and rows.shape[1] == 2050
    rows, _, counts = qb.inverse_routing(blocks[:2048], 1)
    assert int(counts[0]) == 2048 and rows.shape[1] == 2048


def test_bounded_window_is_one_span_and_one_slot_per_row():
    """Counting contributors is not enough: two far-apart rows are only two
    contributors, and so is one row that lists the same tile twice."""
    blocks = torch.full((2049, 1), 1, dtype=torch.uint8)  # sentinel: nothing picked
    blocks[0] = blocks[2048] = 0
    with pytest.raises(ValueError, match="span"):
        qb.inverse_routing(blocks, 1)
    assert int(qb.inverse_routing(blocks[1:], 1)[2][0]) == 1
    blocks[2048], blocks[2047] = 1, 0  # rows 0 and 2047 fit one 2048-row span
    assert int(qb.inverse_routing(blocks, 1)[2][0]) == 2

    with pytest.raises(ValueError, match="more than once"):
        qb.inverse_routing(torch.tensor([[0, 0], [0, 1]]), 2)
    assert qb.inverse_routing(torch.tensor([[2, 2], [0, 1]]), 2)[2].tolist() == [1, 1]
    # Lifting the bound lifts the whole contract.
    assert qb.inverse_routing(torch.tensor([[0, 0], [0, 1]]), 2, None)[2].tolist() == [3, 1]


@pytest.mark.parametrize("bad, match", [
    (torch.tensor([[-1, 0]] * 4), "block ids must be in"),
    (torch.tensor([[3, 0]] * 4), "block ids must be in"),
    (torch.tensor([[0.75, 0.0]] * 4), "integer dtype"),
    (torch.tensor([[0, 1]] * 3), "one row per query"),
    (torch.tensor([[0, 1]]), "one row per query"),  # would broadcast
])
def test_forward_validates_blocks_before_indexing(bad, match):
    q = torch.zeros(4, 1, 1)
    v = torch.arange(4.0).reshape(4, 1, 1)
    with pytest.raises(ValueError, match=match):
        qb.qsa_attention_forward(q, q, v, bad, 2)


@needs_triton
def test_max_window_keeps_its_positional_slot():
    q = torch.zeros(4, 1, 1)
    weights = torch.zeros(4, 1, 4, 1)
    with pytest.raises(ValueError, match="max_window=2"):
        qb.triton_qsa_dk_dv(q, q, weights, weights, torch.zeros(4, 1, dtype=torch.uint8), 1, 2)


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


@pytest.mark.parametrize("shape", [(37, 8, 2, 16, 10, 3), (61, 6, 3, 8, 7, 4), (64, 4, 4, 32, 8, 8)])
def test_gqa_torch_walk_matches_autograd_within_float32_rounding(shape):
    """Grouped-query attention: one writer per (key block, kv head); the
    query heads of a group accumulate into their kv head in a fixed order.
    Shape is (tokens, q_heads, kv_heads, head_dim, n_blocks, k_blocks)."""
    t_len, heads, kv_heads, head_dim, n_blocks, k_blocks = shape
    q, k, v, blocks, dout = _case(t_len, heads, head_dim, n_blocks, k_blocks,
                                  seed=5, kv_heads=kv_heads)
    dq, dk, dv = qb.qsa_attention_backward(q, k, v, blocks, n_blocks, dout)

    assert dq.shape == q.shape and dk.shape == dv.shape == k.shape
    autograd = [x.clone().requires_grad_(True) for x in (q, k, v)]
    out, *_ = qb.qsa_attention_forward(*autograd, blocks, n_blocks)
    out.backward(dout)
    for name, mine, ref in zip(("dq", "dk", "dv"), (dq, dk, dv), (x.grad for x in autograd)):
        assert torch.allclose(mine, ref, atol=1e-5, rtol=1e-4), name


def test_gqa_head_shapes_are_validated():
    q, dout, p, ds, blocks, n_blocks = _backward_inputs((37, 4, 16, 10, 3), seed=12)
    for bad in (0, 3, 8):  # nothing, not a divisor of 4, more heads than q has
        with pytest.raises(ValueError, match="kv_heads"):
            qb.fixed_order_dk_dv(q, dout, p, ds, blocks, n_blocks, kv_heads=bad)
    k = torch.randn(37, 3, 16)  # 3 kv heads cannot group onto 4 query heads
    with pytest.raises(ValueError, match="kv_heads"):
        qb.qsa_attention_forward(q, k, k.clone(), blocks, n_blocks)


def _grad_hash(*tensors):
    digest = hashlib.sha256()
    for t in tensors:
        digest.update(t.detach().cpu().contiguous().view(torch.int32).numpy().tobytes())
    return digest.hexdigest()


@pytest.mark.parametrize("heads,kv_heads", [(4, 4), (8, 2)])
def test_gradient_hashes_are_bit_identical_across_repeated_runs(heads, kv_heads):
    q, k, v, blocks, dout = _case(29, heads, 16, 8, 3, seed=14, kv_heads=kv_heads)
    first = _grad_hash(*qb.qsa_attention_backward(q, k, v, blocks, 8, dout))
    second = _grad_hash(*qb.qsa_attention_backward(q, k, v, blocks, 8, dout))
    assert first == second


def test_slot_permuted_selection_gives_identical_dk_dv_hashes():
    """The writer's own order: with p and ds held fixed, listing the same
    selections in a different slot order must not move one bit of dK or dV."""
    t_len, heads, kv_heads, head_dim, n_blocks, k_blocks = 61, 4, 2, 16, 8, 4
    q, k, v, blocks, dout = _case(t_len, heads, head_dim, n_blocks, k_blocks,
                                  seed=16, kv_heads=kv_heads)
    out, p, _, v_sel = qb.qsa_attention_forward(q, k, v, blocks, n_blocks)
    group = heads // kv_heads
    dout5 = dout.reshape(t_len, kv_heads, group, head_dim)
    p5 = p.reshape(t_len, k_blocks, p.shape[2], kv_heads, group)
    dp = torch.einsum("tvhd,tkrvd->tkrvh", dout5, v_sel)
    ds = (p5 * (dp - (dout5 * out.reshape(t_len, kv_heads, group, head_dim))
                .sum(dim=-1)[:, None, None, :, :])).reshape(t_len, k_blocks, p.shape[2], heads)
    dk, dv = qb.fixed_order_dk_dv(q, dout, p, ds, blocks, n_blocks, kv_heads=kv_heads)
    order = torch.randperm(k_blocks, generator=torch.Generator().manual_seed(8))
    dk2, dv2 = qb.fixed_order_dk_dv(q, dout, p[:, order], ds[:, order], blocks[:, order],
                                    n_blocks, kv_heads=kv_heads)
    assert _grad_hash(dk, dv) == _grad_hash(dk2, dv2)


_HASH_CHILD = textwrap.dedent("""
    import hashlib, sys
    sys.path.insert(0, {scripts!r})
    import torch
    import qsa_ordered_bwd as qb

    g = torch.Generator().manual_seed(15)
    t_len, q_heads, kv_heads, head_dim, n_blocks, k_blocks = 29, 8, 2, 16, 8, 3
    q = torch.randn(t_len, q_heads, head_dim, generator=g)
    k, v = (torch.randn(t_len, kv_heads, head_dim, generator=g) for _ in range(2))
    block_size = -(-t_len // n_blocks)
    scores = torch.randn(t_len, n_blocks, generator=g)
    scores[torch.arange(t_len)[:, None] // block_size < torch.arange(n_blocks)[None, :]] = float("-inf")
    blocks = qb.select_blocks(scores, k_blocks)
    dout = torch.randn(t_len, q_heads, head_dim, generator=g)
    digest = hashlib.sha256()
    for t in qb.qsa_attention_backward(q, k, v, blocks, n_blocks, dout):
        digest.update(t.cpu().view(torch.int32).numpy().tobytes())
    print(digest.hexdigest())
""")


def test_gradient_hashes_repeat_across_processes():
    """Two interpreter runs must produce bit-identical gradient hashes."""
    cmd = [sys.executable, "-c", _HASH_CHILD.format(scripts=str(SCRIPTS))]
    runs = [subprocess.run(cmd, capture_output=True, text=True, timeout=300) for _ in range(2)]
    for proc in runs:
        assert proc.returncode == 0, proc.stderr[-2000:]
    hashes = [proc.stdout.strip() for proc in runs]
    assert hashes[0] == hashes[1] and len(hashes[0]) == 64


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
    import hashlib, json, sys
    sys.path.insert(0, {scripts!r})
    import torch
    import qsa_ordered_bwd as qb

    def case(t_len, heads, head_dim, n_blocks, k_blocks, seed, kv_heads=None):
        kv_heads = heads if kv_heads is None else kv_heads
        g = torch.Generator().manual_seed(seed)
        q = torch.randn(t_len, heads, head_dim, generator=g)
        k, v = (torch.randn(t_len, kv_heads, head_dim, generator=g) for _ in range(2))
        block_size = -(-t_len // n_blocks)
        scores = torch.randn(t_len, n_blocks, generator=g)
        scores[torch.arange(t_len)[:, None] // block_size < torch.arange(n_blocks)[None, :]] = float("-inf")
        blocks = qb.select_blocks(scores, k_blocks)
        dout = torch.randn(t_len, heads, head_dim, generator=g)
        return q, k, v, blocks, dout

    def bits(a, b):
        return bool((a.view(torch.int32) == b.view(torch.int32)).all())

    def digest(*ts):
        h = hashlib.sha256()
        for t in ts:
            h.update(t.cpu().contiguous().view(torch.int32).numpy().tobytes())
        return h.hexdigest()

    out = []
    for shape in [(29, 4, 16, 8, 3, None), (61, 2, 32, 8, 4, None), (64, 4, 8, 8, 8, None),
                  (5, 1, 16, 4, 2, None), (29, 8, 16, 8, 3, 2), (61, 6, 32, 8, 4, 2)]:
        t_len, heads, head_dim, n_blocks, k_blocks, kv_heads = shape
        q, k, v, blocks, dout = case(t_len, heads, head_dim, n_blocks, k_blocks,
                                     seed=6, kv_heads=kv_heads)
        dq, dk, dv = qb.qsa_attention_backward(q, k, v, blocks, n_blocks, dout)
        dq2, dk2, dv2 = qb.qsa_attention_backward(q, k, v, blocks, n_blocks, dout, kernel=True)
        dq3, dk3, dv3 = qb.qsa_attention_backward(q, k, v, blocks, n_blocks, dout, kernel=True)
        out.append({{
            "shape": list(shape),
            "kernel_equals_walk": bits(dk2, dk) and bits(dv2, dv) and bits(dq2, dq),
            "rerun_is_bit_identical": bits(dk3, dk2) and bits(dv3, dv2),
            "hashes": [digest(dq, dk, dv), digest(dq2, dk2, dv2), digest(dq3, dk3, dv3)],
        }})

    # The kernel's own order: with p and ds held fixed, listing the same selections
    # in a different slot order must not move one bit of dK or dV (GQA case).
    q, k, v, blocks, dout = case(61, 4, 32, 8, 4, seed=7, kv_heads=2)
    n_blocks = 8
    kv_heads = 2
    fwd, p, _, v_sel = qb.qsa_attention_forward(q, k, v, blocks, n_blocks)
    group = 4 // kv_heads
    dout5 = dout.reshape(61, kv_heads, group, 32)
    dp = torch.einsum("tvhd,tkrvd->tkrvh", dout5, v_sel)
    ds = (p.reshape(61, 4, p.shape[2], kv_heads, group)
          * (dp - (dout5 * fwd.reshape(61, kv_heads, group, 32)).sum(dim=-1)[:, None, None, :, :])
          ).reshape(61, 4, p.shape[2], 4)
    dk, dv = qb.triton_qsa_dk_dv(q, dout, p, ds, blocks, n_blocks, kv_heads=kv_heads)
    order = torch.randperm(4, generator=torch.Generator().manual_seed(8))
    dk_swapped, dv_swapped = qb.triton_qsa_dk_dv(
        q, dout, p[:, order], ds[:, order], blocks[:, order], n_blocks, kv_heads=kv_heads)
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
    assert [c["shape"] for c in res["cases"]] == [
        [29, 4, 16, 8, 3, None], [61, 2, 32, 8, 4, None], [64, 4, 8, 8, 8, None],
        [5, 1, 16, 4, 2, None], [29, 8, 16, 8, 3, 2], [61, 6, 32, 8, 4, 2]]
    assert all(c["kernel_equals_walk"] and c["rerun_is_bit_identical"] for c in res["cases"]), res
    # walk hash == kernel hash == rerun hash, per case
    assert all(len(set(c["hashes"])) == 1 for c in res["cases"]), res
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


def _scalar_walk_reference(q, dout, p, ds, blocks, n_blocks, kv_heads):
    """Explicit 4-loop scalar walk matching the pre-vectorization reference."""
    import math

    n_tokens, heads, head_dim = q.shape
    group = heads // kv_heads
    block_size = -(-n_tokens // n_blocks)
    window_rows, window_slots, counts = qb.inverse_routing(blocks, n_blocks)
    scaled_q = q * (1.0 / math.sqrt(head_dim))
    dk = q.new_zeros(n_tokens, kv_heads, head_dim)
    dv = q.new_zeros(n_tokens, kv_heads, head_dim)
    for block in range(n_blocks):
        lo, hi = block * block_size, min((block + 1) * block_size, n_tokens)
        if lo >= hi:
            continue
        for kv in range(kv_heads):
            for j in range(int(counts[block])):
                row, slot = int(window_rows[block, j]), int(window_slots[block, j])
                for g in range(group):
                    h = kv * group + g
                    dk[lo:hi, kv] += ds[row, slot, : hi - lo, h, None] * scaled_q[row, h][None, :]
                    dv[lo:hi, kv] += p[row, slot, : hi - lo, h, None] * dout[row, h][None, :]
    return dk, dv


@pytest.mark.parametrize("shape", [
    (37, 4, 4, 16, 10, 3),   # MHA + partial trailing block
    (61, 8, 2, 32, 8, 4),    # GQA 4x + partial trailing block
    (26, 6, 3, 8, 8, 8),     # GQA 2x + trailing empty block (block 7 starts at 28)
    (64, 8, 2, 16, 16, 4),   # exact block multiple with uneven counts
])
def test_vectorized_fixed_order_dk_dv_is_bit_identical_to_scalar_walk(shape):
    t_len, heads, kv_heads, head_dim, n_blocks, k_blocks = shape
    q, k, v, blocks, dout = _case(
        t_len, heads, head_dim, n_blocks, k_blocks, seed=21, kv_heads=kv_heads)
    if t_len == 26:
        # Exercise non-causal selection hitting a trailing empty block.
        g = torch.Generator().manual_seed(22)
        blocks = qb.select_blocks(torch.randn(t_len, n_blocks, generator=g), n_blocks)
    out, p, _, v_sel = qb.qsa_attention_forward(q, k, v, blocks, n_blocks)
    group = heads // kv_heads
    dout5 = dout.reshape(t_len, kv_heads, group, head_dim)
    dp = torch.einsum("tvhd,tkrvd->tkrvh", dout5, v_sel)
    ds = (
        p.reshape(t_len, k_blocks, p.shape[2], kv_heads, group)
        * (dp - (dout5 * out.reshape_as(dout5)).sum(dim=-1)[:, None, None, :, :])
    ).reshape(t_len, k_blocks, p.shape[2], heads)

    dk, dv = qb.fixed_order_dk_dv(q, dout, p, ds, blocks, n_blocks, kv_heads=kv_heads)
    dk_ref, dv_ref = _scalar_walk_reference(q, dout, p, ds, blocks, n_blocks, kv_heads)
    assert bool((dk.view(torch.int32) == dk_ref.view(torch.int32)).all())
    assert bool((dv.view(torch.int32) == dv_ref.view(torch.int32)).all())


def test_fixed_order_dk_dv_handles_all_sentinel_empty_routing():
    q = torch.randn(16, 4, 8)
    dout = torch.randn(16, 4, 8)
    p = torch.randn(16, 2, 4, 4)
    ds = torch.randn(16, 2, 4, 4)
    blocks = torch.full((16, 2), 4, dtype=torch.uint8)
    dk, dv = qb.fixed_order_dk_dv(q, dout, p, ds, blocks, 4, kv_heads=2)
    assert dk.shape == (16, 2, 8) and dv.shape == (16, 2, 8)
    assert bool((dk == 0).all()) and bool((dv == 0).all())


def test_inverse_routing_matches_triple_sort_reference_on_permuted_and_empty_tables():
    def ref_inverse_routing(blocks, n_blocks, max_window=qb.QSA_ROUTING_WINDOW):
        ids = blocks.to(torch.int64)
        n_tokens, n_slots = ids.shape
        picked = ids != n_blocks
        rows = torch.arange(n_tokens, dtype=torch.int64).unsqueeze(1).expand(n_tokens, n_slots)[picked]
        slots = torch.arange(n_slots, dtype=torch.int64).expand(n_tokens, n_slots)[picked]
        order = torch.argsort(slots, stable=True)
        order = order[torch.argsort(rows[order], stable=True)]
        order = order[torch.argsort(ids[picked][order], stable=True)]
        rows, slots, tiles = rows[order], slots[order], ids[picked][order]
        counts = torch.bincount(tiles, minlength=n_blocks).to(torch.int32)
        width = max(int(counts.max()), 1) if counts.numel() else 1
        first = torch.cumsum(counts, dim=0, dtype=torch.int64) - counts.to(torch.int64)
        w_rows = torch.full((n_blocks, width), -1, dtype=torch.int32)
        w_slots = torch.full((n_blocks, width), -1, dtype=torch.int32)
        w_rows[tiles, torch.arange(rows.numel()) - first[tiles]] = rows.to(torch.int32)
        w_slots[tiles, torch.arange(rows.numel()) - first[tiles]] = slots.to(torch.int32)
        return w_rows, w_slots, counts

    _, _, _, blocks, _ = _case(73, 4, 16, 12, 5, seed=33)
    perm = torch.tensor([3, 0, 4, 1, 2])
    for tbl, nb, mw in (
        (blocks, 12, qb.QSA_ROUTING_WINDOW),
        (blocks[:, perm], 12, qb.QSA_ROUTING_WINDOW),   # non-contiguous view
        (torch.full((16, 3), 5, dtype=torch.uint8), 5, qb.QSA_ROUTING_WINDOW),
        (torch.tensor([[0, 0, 1], [1, 0, 0]], dtype=torch.uint8), 2, None),
    ):
        got = qb.inverse_routing(tbl, nb, max_window=mw)
        want = ref_inverse_routing(tbl, nb, max_window=mw)
        for a, b in zip(got, want):
            assert torch.equal(a, b)


def test_backward_stays_differentiable_when_inputs_require_grad():
    """The batched key-tile walk uses out= gathers that autograd rejects; with
    grad tracking on, fixed_order_dk_dv must keep the differentiable path."""
    q = torch.randn(4, 1, 2, dtype=torch.float32, requires_grad=True)
    k = torch.randn(4, 1, 2, dtype=torch.float32, requires_grad=True)
    v = torch.randn(4, 1, 2, dtype=torch.float32, requires_grad=True)
    blocks = torch.zeros((4, 1), dtype=torch.int64)
    dout = torch.ones_like(q)
    dq, dk, dv = qb.qsa_attention_backward(q, k, v, blocks, 1, dout)
    assert dq.requires_grad and dk.requires_grad and dv.requires_grad
    torch.autograd.grad(dk.sum() + dv.sum(), (q, k, v))
