"""Grid programs and independent, input-level oracles for the LoopedWSP bench."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

if __package__:
    from . import looped_wsp as wsp
else:
    import looped_wsp as wsp

CARDINAL = ((-1, 0), (1, 0), (0, -1), (0, 1))
MOORE = tuple((r, c) for r in (-1, 0, 1) for c in (-1, 0, 1) if (r, c) != (0, 0))


def flood_distances(walls: np.ndarray, sources: np.ndarray) -> np.ndarray:
    """Shortest 4-neighbor distance from any source, or -1 if unreachable."""
    rows, cols = walls.shape
    stride = cols + 2
    # The blocked border makes every neighbor lookup valid without wrapping rows.
    open_cells = np.logical_not(walls)
    unseen = np.pad(open_cells, 1).ravel().tolist()
    distance = [-1] * len(unseen)
    queue = deque(np.flatnonzero(np.pad(sources & open_cells, 1)).tolist())
    for cell in queue:
        distance[cell] = 0
        unseen[cell] = False
    while queue:
        cell = queue.popleft()
        next_distance = distance[cell] + 1
        for neighbor in (cell - stride, cell + stride, cell - 1, cell + 1):
            if unseen[neighbor]:
                distance[neighbor] = next_distance
                unseen[neighbor] = False
                queue.append(neighbor)
    return np.array(distance, dtype=int).reshape(rows + 2, stride)[1:-1, 1:-1].copy()


def life_step(alive: np.ndarray) -> np.ndarray:
    """Synchronous Conway B3/S23 with dead exterior (no wraparound)."""
    rows, cols = alive.shape
    padded = np.zeros((rows + 2, cols + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = alive
    vertical = padded[:-2] + padded[1:-1] + padded[2:]
    # Include the center here: an alive cell survives at totals 3 and 4.
    total = vertical[:, :-2] + vertical[:, 1:-1] + vertical[:, 2:]
    return (total == 3) | (alive & (total == 4))


def _flood_boards(rng: np.random.Generator, size: int) -> np.ndarray:
    walls = rng.random((size, size)) < rng.uniform(.12, .32)
    sources = np.zeros_like(walls)
    r, c = rng.integers(size, size=2)
    walls[r, c] = False
    sources[r, c] = True
    return np.stack((walls, sources), axis=-1)


def _life_boards(rng: np.random.Generator, size: int) -> np.ndarray:
    return (rng.random((size, size, 1)) < rng.uniform(.20, .55))


def _flood_trace(board: np.ndarray, steps: int) -> Iterator[np.ndarray]:
    distance = flood_distances(board[..., 0], board[..., 1])
    for t in range(steps + 1):
        yield (distance >= 0) & (distance <= t)


def _life_trace(board: np.ndarray, steps: int) -> Iterator[np.ndarray]:
    alive = board[..., 0]
    yield alive
    for _ in range(steps):
        alive = life_step(alive)
        yield alive


@dataclass(frozen=True)
class GridTask:
    fields: tuple[str, ...]
    offsets: tuple[tuple[int, int], ...]
    sample: Callable[[np.random.Generator, int], np.ndarray]
    trace: Callable[[np.ndarray, int], Iterator[np.ndarray]]
    rules: Callable[[tuple[str, ...]], tuple[wsp.Snap, ...]]

    def compile(self) -> wsp.Block:
        target = self.fields[-1]
        lookups = tuple(wsp.Lookup(f"nbr{i}", offset, (target,))
                        for i, offset in enumerate(self.offsets))
        rules = self.rules(tuple(f"{lookup.name}.{target}" for lookup in lookups))
        return wsp.compile_block(self.fields, lookups, rules, clear=(target,))


def _flood_rules(neighbors: tuple[str, ...]) -> tuple[wsp.Snap, ...]:
    return (wsp.Snap("reached", {"wall": -10, "reached": 2, **dict.fromkeys(neighbors, 2)}, -.5),)


def _life_rules(neighbors: tuple[str, ...]) -> tuple[wsp.Snap, ...]:
    # 5 <= 2 * neighbors + alive < 8 encodes B3/S23 with two snapped thresholds.
    terms = {"alive": 2, **dict.fromkeys(neighbors, 4)}
    return (wsp.Snap("alive", terms, -8.5), wsp.Snap("alive", terms, -14.5, scale=-1))


TASKS = {
    "flood_fill": GridTask(("wall", "reached"), CARDINAL, _flood_boards, _flood_trace, _flood_rules),
    "game_of_life": GridTask(("alive",), MOORE, _life_boards, _life_trace, _life_rules),
}


def applicability(workload: str) -> tuple[bool, str]:
    """Only registered programs have the rule, wiring and oracle this harness requires."""
    if workload in TASKS:
        return True, "Finite local state, fixed offset reads, an explicit transition rule and an independent oracle."
    if workload == "dense_lm":
        return False, "Dense LLM inference uses learned content-dependent attention, not fixed-offset program reads."
    if workload == "moe_lm":
        return False, "MoE LLM inference uses token-dependent expert routing; no local transition program is supplied."
    return False, "No registered local transition program and independent oracle for this workload."
