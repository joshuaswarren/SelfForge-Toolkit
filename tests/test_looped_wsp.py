"""Test compiled tensors, generic block parity, and an independent BFS oracle."""
from collections import deque

import numpy as np
import pytest

from scripts import looped_wsp as wsp


def test_snap_margins_and_parallel_clear():
    block = wsp.compile_block(("x", "a", "b", "c"), (), (
        wsp.Snap("a", {"x": 1}, 0), wsp.Snap("b", {"a": 2}, -.5),
    ), clear=("a", "b", "c"))
    x = np.array([[[-.49, 1, 1, -3], [1.49, 0, 0, 3], [.25, 0, 0, 1]]])
    got = wsp.run(block, x, 1)
    np.testing.assert_allclose(got, [[[-.49, 0, 1, 0], [1.49, 1, 0, 0], [.25, .25, 0, 0]]])
    # The second register reads old a, not a updated by an earlier rule.
    np.testing.assert_allclose(wsp.run(block, x, 2)[0, :, 2], [0, 1, 0])
    np.testing.assert_array_equal(wsp.run(block, x, 0), x)
    assert block.w1.shape == (4, 10) and block.w2.shape == (10, 4)


def test_geometric_head_has_paper_score_gap():
    block = wsp.compile_block(("v",), (wsp.Lookup("nbr", (-1, 1), ("v",)),), ())
    head, = block.heads
    r, c = np.indices((3, 4)).reshape(2, -1)
    pos = np.column_stack((np.ones(len(r)), r, c, r**2 + c**2))
    scores = (pos @ head.query) @ (pos @ head.key).T / np.sqrt(3)
    expected = -wsp.LOOKUP_SCALE * ((r[None, :] - (r[:, None] - 1))**2
                                    + (c[None, :] - (c[:, None] + 1))**2)
    # The query-only constant cancels in softmax.
    np.testing.assert_allclose(scores - scores[:, :1], expected - expected[:, :1], atol=1e-11)


@pytest.mark.parametrize("backend", ["dense", "sparse"])
def test_lookup_registers_reset_and_edges_are_zero(backend):
    # Compiled shift register: it moves a single bit left once per loop.
    block = wsp.compile_block(("value",), (wsp.Lookup("east", (0, 1), ("value",)),), (
        wsp.Snap("value", {"east.value": 2}, -.5),
    ), clear=("value",))
    x = np.array([[[0.], [0.], [0.], [1.]]])
    for step, expected in enumerate(([0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0])):
        np.testing.assert_array_equal(wsp.run(block, x, step, backend=backend).ravel(), expected)


def _adjacent(p, board):
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        r, c = p[0] + dr, p[1] + dc
        if 0 <= r < len(board) and 0 <= c < len(board[0]) and board[r][c] != "#":
            yield r, c


def _distance(board, start, end):
    queue = deque([(start, 0)])
    seen = {start}
    while queue:
        p, d = queue.popleft()
        if p == end:
            return d
        for q in _adjacent(p, board):
            if q not in seen:
                seen.add(q)
                queue.append((q, d + 1))
    return None


def _cells(board, char):
    return {(r, c) for r, row in enumerate(board) for c, item in enumerate(row) if item == char}


@pytest.mark.parametrize("board", [
    ("SG",), ("S#G",), ("S  ", " # ", "  G"), ("S#   ", " # # ", "   #G"),
    ("S   ", " ## ", " # G", "    "),
])
def test_maze_parity_shortest_path_and_fixed_point(board):
    x = wsp.maze_embedding(board)
    block = wsp.maze_block()
    loops = 2 * len(board) * len(board[0])
    dense = wsp.run(block, x, loops, backend="dense")
    state = wsp.run(block, x, loops)
    np.testing.assert_array_equal(dense, state)
    result = wsp.maze_readout(state)
    np.testing.assert_array_equal(state, wsp.run(block, x, 2 * loops))
    np.testing.assert_array_equal(state, wsp.run(block, x, 4 * loops, backend="dense"))
    for char in "#SG":
        assert _cells(board, char) == _cells(result, char)
    start, = _cells(board, "S")
    goal, = _cells(board, "G")
    dist = _distance(board, start, goal)
    marked = _cells(result, "o")
    if dist is None:
        assert not marked
    else:
        assert len(marked) == dist - 1
        route = marked | {start, goal}
        pruned = tuple("".join(v if (r, c) in route else "#" for c, v in enumerate(row))
                       for r, row in enumerate(board))
        assert _distance(pruned, start, goal) == dist


def test_maze_tie_order_and_cli(tmp_path, capsys):
    maze = tmp_path / "maze.txt"
    maze.write_text("S \n G\n", encoding="utf-8")
    assert wsp.main([str(maze), "--backend", "dense", "--check-fixed-point"]) == 0
    assert capsys.readouterr().out.splitlines() == ["S ", "oG"]


def test_sparse_allows_grid_above_dense_reference_cap():
    x = np.zeros((1, wsp.DENSE_TOKEN_LIMIT + 1, 1))
    block = wsp.compile_block(("value",), (wsp.Lookup("east", (0, 1), ("value",)),), ())
    with pytest.raises(ValueError, match="dense reference"):
        wsp.run(block, x, 1, backend="dense")
    np.testing.assert_array_equal(wsp.run(block, x, 1), x)


def test_lowered_edge_cases_match_dense_across_stencil_gemm_and_fallback():
    rng = np.random.default_rng(17)

    # 1. Multi-rule (>2 exprs -> GEMM path) with non-unit scales, non-pow2 coeffs,
    #    constant-bias rule, out-of-bounds offset, clear-only field, and mixed clear/accum.
    block_gemm = wsp.compile_block(
        ("a", "b", "c", "gone"),
        (
            wsp.Lookup("far", (3, 0), ("a",)),
            wsp.Lookup("east", (0, 1), ("a", "b")),
            wsp.Lookup("south", (1, 0), ("b",)),
        ),
        (
            wsp.Snap("a", {"east.a": 0.3, "south.b": -1.7, "a": 2.0}, -0.25, scale=0.5),
            wsp.Snap("b", {"east.b": 2.0, "far.a": 2.0}, -0.5, scale=-1.5),
            wsp.Snap("c", {}, 1.25, scale=2.0),  # constant-bias rule (zero terms)
            wsp.Snap("a", {"b": -1.0, "c": 1.0}, 0.1, scale=0.75),
        ),
        clear=("b", "gone"),
    )
    x_small = rng.normal(0.0, 0.8, size=(2, 3, 4))
    np.testing.assert_allclose(
        wsp.run(block_gemm, x_small, 3, backend="sparse"),
        wsp.run(block_gemm, x_small, 3, backend="dense"),
        atol=1e-12,
    )

    # 2. Stencil path (<=2 exprs) with out-of-bounds offset and constant-bias rule.
    block_stencil = wsp.compile_block(
        ("a", "b"),
        (wsp.Lookup("far", (0, -5), ("a",)),),
        (
            wsp.Snap("a", {"far.a": 2.0}, -0.5, scale=1.0),
            wsp.Snap("b", {}, 0.75, scale=-2.0),
        ),
        clear=("a",),
    )
    x_tiny = rng.normal(0.0, 1.0, size=(2, 2, 2))
    np.testing.assert_allclose(
        wsp.run(block_stencil, x_tiny, 2, backend="sparse"),
        wsp.run(block_stencil, x_tiny, 2, backend="dense"),
        atol=1e-12,
    )

    # 3. Hand-constructed non-compiled Block (odd hidden width -> general 2D-slice fallback).
    base = wsp.compile_block(("x", "y"), (wsp.Lookup("e", (0, 1), ("x",)),), (), clear=())
    w1_odd = rng.normal(0.0, 0.2, size=(3, 5))
    b1_odd = rng.normal(0.0, 0.1, size=(5,))
    w2_odd = rng.normal(0.0, 0.2, size=(5, 3))
    custom = wsp.Block(base.fields, base.heads, w1_odd, b1_odd, w2_odd)
    x_custom = rng.normal(0.0, 1.0, size=(3, 4, 2))
    np.testing.assert_allclose(
        wsp.run(custom, x_custom, 4, backend="sparse"),
        wsp.run(custom, x_custom, 4, backend="dense"),
        atol=1e-12,
    )

    # 4. In-place mutation of block.b1 invalidates the cached lowered plan.
    mut = wsp.compile_block(("x",), (), (wsp.Snap("x", {"x": 2.0}, -0.5),), clear=("x",))
    xm = np.array([[[1.0]]])
    assert wsp.run(mut, xm, 1, backend="sparse")[0, 0, 0] == 1.0
    mut.b1[:] = [-10.0, -11.0, 0.0, 0.0]
    assert wsp.run(mut, xm, 1, backend="sparse")[0, 0, 0] == 0.0


def test_lowered_fp64_relu_parity_and_head_source_gather():
    # codex/fable findings: lowered paths must keep the two-ReLU FP64 form so
    # |u| > 2**53 (and non-finite) inputs round exactly like main.
    block = wsp.compile_block(("src", "dst"), (), (
        wsp.Snap("dst", {"src": 2.0 ** 54}, 0.0),
    ))
    x = np.array([[[1.0, 0.0]]])
    expected = wsp.run(block, x, 1, backend="dense")
    assert expected[0, 0, 1] == 0.0
    np.testing.assert_array_equal(wsp.run(block, x, 1, backend="sparse"), expected)
    x_inf = np.array([[[np.inf, 0.0]]])
    # The snap target must match dense; the untouched src field keeps its own
    # value per backend (dense matmul propagates nan through the w2 row).
    assert np.isnan(wsp.run(block, x_inf, 1, backend="sparse")[0, 0, 1])
    assert np.isnan(wsp.run(block, x_inf, 1, backend="dense")[0, 0, 1])

    # Same boundary at nonzero bias: u=2**53 with bias 1 — the second ReLU's
    # argument must be u + (b - 1) (the dense row's own addition); (u + b) - 1
    # yields 1.0 where the dense pair cancels to 0.0.
    block_b1 = wsp.compile_block(("src", "dst"), (), (
        wsp.Snap("dst", {"src": 1.0}, 1.0),
    ))
    x53 = np.array([[[2.0 ** 53, 0.0]]])
    np.testing.assert_array_equal(
        wsp.run(block_b1, x53, 1, backend="sparse"),
        wsp.run(block_b1, x53, 1, backend="dense"),
    )

    # A hand-built head whose source names its own earlier buffer slot must
    # gather all sources before writing (main's order), and a list source must
    # not TypeError on the lowered-plan cache key.
    ref = wsp.compile_block(("a", "b", "c"), (wsp.Lookup("x", (0, 0), ("a", "b")),), ())
    head = wsp.Head((0, 0), ref.heads[0].query, ref.heads[0].key, [0, 1], 1)
    custom = wsp.Block(("a",), (head,), np.array([[0.0], [0.0], [1.0]]),
                       np.array([0.0]), np.array([[1.0, 0.0, 0.0]]))
    x = np.array([[[1.0]]])
    assert wsp.run(custom, x, 1, backend="dense")[0, 0, 0] == 1.0
    np.testing.assert_array_equal(
        wsp.run(custom, x, 1, backend="sparse"),
        wsp.run(custom, x, 1, backend="dense"),
    )
