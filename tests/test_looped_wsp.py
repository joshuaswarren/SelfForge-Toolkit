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
