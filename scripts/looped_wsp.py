#!/usr/bin/env python3
"""Compile grid-local programs into one tied attention–ReLU residual block.

Based on LoopedWSP (arXiv:2612.41432, §2 and Appendix B): position-only
attention reads fixed offsets; two ReLUs snap affine predicates to bits;
residual updates clear transient registers before the block is reused.
This is an analytic compiler for supplied rules, not a trained model or a
reproduction of the paper's checkpoints. NumPy is the only dependency.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LOOKUP_SCALE = 100.0
DENSE_TOKEN_LIMIT = 1024


@dataclass(frozen=True)
class Lookup:
    """Expose neighboring state fields as read-only ``name.field`` registers."""

    name: str
    offset: tuple[int, int]
    fields: tuple[str, ...]


@dataclass(frozen=True)
class Snap:
    """Add ``scale * (relu(z) - relu(z - 1))`` to a state field.

    ``z`` is the affine expression given by ``terms`` and ``bias``. All
    expressions in one loop read the same pre-update snapshot. For binary
    rules, aim for z <= -0.5 or z >= 1.5 as in the paper.
    """

    target: str
    terms: Mapping[str, float]
    bias: float
    scale: float = 1.0


@dataclass(frozen=True)
class Head:
    offset: tuple[int, int]
    query: np.ndarray
    key: np.ndarray
    source: tuple[int, ...]
    buffer_start: int


@dataclass(frozen=True)
class Block:
    """Row-vector weight convention; immutable position features are separate."""

    fields: tuple[str, ...]
    heads: tuple[Head, ...]
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray


def compile_block(fields: Sequence[str], lookups: Sequence[Lookup], updates: Sequence[Snap], *,
                  clear: Sequence[str] = (), lookup_scale: float = LOOKUP_SCALE) -> Block:
    """Compile local read/write rules, without inspecting any problem inputs.

    ``clear`` subtracts old contents of named state registers before
    applying their new increments (a parallel overwrite, not an extra
    layer). Lookup scratch is always cleared with the same two-ReLU reset.
    """
    fields = tuple(fields)
    if not fields or len(set(fields)) != len(fields) or any(not name or "." in name for name in fields):
        raise ValueError("state fields must be distinct nonempty simple names")
    if not np.isfinite(lookup_scale) or lookup_scale <= 0:
        raise ValueError("lookup_scale must be positive and finite")
    slots = {name: i for i, name in enumerate(fields)}
    state = dict(slots)
    heads = []
    used = set()
    for lookup in lookups:
        if (not lookup.name or "." in lookup.name or lookup.name in used or not lookup.fields
                or len(set(lookup.fields)) != len(lookup.fields)
                or len(lookup.offset) != 2 or any(type(x) is not int for x in lookup.offset)):
            raise ValueError("lookup names must be unique, with distinct fields and an integer row/column offset")
        used.add(lookup.name)
        # [1, r, c, r²+c²] -> Q = [2s(r+dr), 2s(c+dc), -s].
        # K = [r, c, r²+c²]. The omitted score term is constant per query.
        dr, dc = lookup.offset
        q = np.array([[2 * dr, 2 * dc, -1], [2, 0, 0], [0, 2, 0], [0, 0, 0]], dtype=np.float64)
        q *= lookup_scale * np.sqrt(3)
        k = np.eye(4, dtype=np.float64)[:, 1:]
        heads.append(Head(lookup.offset, q, k, tuple(state[f] for f in lookup.fields), len(slots)))
        for field in lookup.fields:
            slots[f"{lookup.name}.{field}"] = len(slots)

    resets = [state[name] for name in dict.fromkeys(clear)] + list(range(len(state), len(slots)))
    width = 2 * (len(updates) + len(resets))
    w1, b1 = np.zeros((len(slots), width)), np.zeros(width)
    w2 = np.zeros((width, len(slots)))
    for i, rule in enumerate(updates):
        j = 2 * i
        for name, coeff in rule.terms.items():
            w1[slots[name], j:j + 2] = coeff
        b1[j:j + 2] = rule.bias, rule.bias - 1
        w2[j:j + 2, state[rule.target]] = rule.scale, -rule.scale
    for i, slot in enumerate(resets, len(updates)):
        j = 2 * i
        w1[slot, j:j + 2] = -1, 1
        w2[j:j + 2, slot] = 1, -1
    return Block(fields, tuple(heads), w1, b1, w2)


def _lookup_plan(block: Block, rows: int, cols: int, backend: str):
    r, c = np.indices((rows, cols)).reshape(2, -1)
    n = len(r)
    if backend == "dense" and n > DENSE_TOKEN_LIMIT:
        raise ValueError(f"dense reference is limited to {DENSE_TOKEN_LIMIT} tokens; use sparse lookup")
    positions = None
    if backend == "dense" and block.heads:
        positions = np.column_stack((np.ones(n), r, c, r * r + c * c))
    plans = []
    for head in block.heads:
        dr, dc = head.offset
        rr, cc = r + dr, c + dc
        valid = (rr >= 0) & (rr < rows) & (cc >= 0) & (cc < cols)
        if positions is None:
            plan = np.where(valid, rr * cols + cc, n)  # a zero-valued sentinel row
        else:
            score = ((positions @ head.query) @ (positions @ head.key).T) / np.sqrt(3)
            score -= score.max(axis=1, keepdims=True)
            weights = np.exp(score)
            weights /= weights.sum(axis=1, keepdims=True)
            weights[~valid] = 0  # outside the board: no neighbor, not nearest border cell
            plan = weights
        plans.append(plan)
    return plans


def run(block: Block, inputs: np.ndarray, loops: int, *, backend: str = "sparse") -> np.ndarray:
    """Embed [rows, cols, fields], repeat the tied block and return state only.

    Dense is an FP64 paper-form softmax reference. Sparse lowers geometric
    lookup to exact offset gathers (no approximation of the ReLU update).
    Use sparse for discrete programs with snapping margins, not as a
    replacement for arbitrary learned attention or bit-exact soft state.
    Both backends define missing neighbors to have zero-valued fields.
    """
    x = np.asarray(inputs, dtype=np.float64)
    if x.ndim != 3 or x.shape[-1] != len(block.fields) or min(x.shape[:2]) < 1:
        raise ValueError("expected nonempty [rows, cols, state fields] input")
    if type(loops) is not int or loops < 0 or backend not in {"dense", "sparse"}:
        raise ValueError("choose nonnegative integer loops and dense or sparse backend")
    rows, cols, d = x.shape
    n = rows * cols
    hidden = np.zeros((n, block.w1.shape[0]))
    hidden[:, :d] = x.reshape(n, d)
    if loops == 0:
        return hidden[:, :d].reshape(x.shape)
    plans = _lookup_plan(block, rows, cols, backend)
    for _ in range(loops):
        for head, plan in zip(block.heads, plans):
            values = hidden[:, head.source]
            if backend == "dense":
                copied = plan @ values
            else:
                copied = np.pad(values, ((0, 1), (0, 0)))[plan]
            start = head.buffer_start
            hidden[:, start:start + len(head.source)] += copied
        hidden += np.maximum(hidden @ block.w1 + block.b1, 0.0) @ block.w2
    return hidden[:, :d].reshape(x.shape)


_DIRECTIONS = (("down", (1, 0)), ("left", (0, -1)), ("right", (0, 1)), ("up", (-1, 0)))
_OPPOSITE = {"down": "up", "up": "down", "left": "right", "right": "left"}
_MAZE_FIELDS = ("wall", "start", "goal", "seen", "path", *(f"go_{name}" for name, _ in _DIRECTIONS))
_ALPHABET = "# SGo"


def maze_block() -> Block:
    """Compile a shortest-path wave, first-arrival pointers and path tracing.

    This demo uses a simpler rule than the paper's modulo-three maze: a
    cell writes its pointer once, at first discovery, to the first already
    seen neighbor in a fixed direction order. Each such pointer drops the
    BFS depth, so a second wave follows exactly one shortest path.
    """
    lookups = []
    rules = []
    earlier = {}
    for name, delta in _DIRECTIONS:
        incoming = f"go_{_OPPOSITE[name]}"
        lookups.append(Lookup(name, delta, ("seen", "path", incoming)))
        seen = f"{name}.seen"
        first = {"wall": -2, "seen": -2, seen: 2, **earlier}
        rules.append(Snap("seen", first, -0.5))
        rules.append(Snap(f"go_{name}", first, -0.5))
        earlier[seen] = -2
        rules.append(Snap("path", {f"{name}.path": 2, f"{name}.{incoming}": 2, "path": -2}, -2.5))
    return compile_block(_MAZE_FIELDS, lookups, rules)


def maze_embedding(lines: Sequence[str]) -> np.ndarray:
    """Tokenize a rectangular '# SG' board; no graph search in the tokenizer."""
    if not lines or not lines[0] or any(len(row) != len(lines[0]) for row in lines):
        raise ValueError("maze must be a nonempty rectangle")
    grid = np.array([list(line) for line in lines])
    if not np.isin(grid, list("# SG")).all() or (grid == "S").sum() != 1 or (grid == "G").sum() != 1:
        raise ValueError("maze needs only '# SG' symbols and exactly one S and G")
    x = np.zeros((*grid.shape, len(_MAZE_FIELDS)))
    x[:, :, :5] = np.stack((grid == "#", grid == "S", grid == "G", grid == "G", grid == "S"), axis=-1)
    return x


def maze_readout(state: np.ndarray) -> tuple[str, ...]:
    """Linear readout plus argmax; path-marked open cells print 'o'."""
    w = np.zeros((len(_MAZE_FIELDS), len(_ALPHABET)))
    w[0, 0], w[1, 2], w[2, 3], w[4, 4] = 3, 3, 3, 2
    labels = (state @ w + np.array([0, 1, 0, 0, 0])).argmax(axis=-1)
    return tuple("".join(_ALPHABET[i] for i in row) for row in labels)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("maze", type=Path, help="text grid with #, spaces, S and G")
    parser.add_argument("--backend", choices=("dense", "sparse"), default="sparse")
    parser.add_argument("--loops", type=int, help="default: twice the number of cells")
    parser.add_argument("--check-fixed-point", action="store_true", help="check readout at R, 2R and 4R")
    args = parser.parse_args(argv)
    try:
        x = maze_embedding(args.maze.read_text(encoding="utf-8").splitlines())
        block = maze_block()
        loops = 2 * x.shape[0] * x.shape[1] if args.loops is None else args.loops
        answer = maze_readout(run(block, x, loops, backend=args.backend))
        if args.check_fixed_point:
            for factor in (2, 4):
                if maze_readout(run(block, x, factor * loops, backend=args.backend)) != answer:
                    parser.error("maze readout does not agree at R, 2R and 4R")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print("\n".join(answer))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
