#!/usr/bin/env python3
"""Offline WB #343 active-DAG RLVR: generate graphs and verify shortest paths.

The 16,384–65,536 prompt-token budget uses the exact, built-in ASCII whitespace
reference tokenizer (one token per non-whitespace field), not a model BPE or
chat-template count. The added context is graph data, not prose padding. For a
training run, measure the rendered prompts with that run's own tokenizer too.

    python scripts/active_dag_rlvr.py generate --tokens 16384 --seed 42 > task.jsonl
    python scripts/active_dag_rlvr.py verify --task task.jsonl --completion answer.json

Only feed `prompt` to the policy. JSONL metadata has no shortest path, distance,
or reachability label. Verification uses the graph rendered in the prompt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path

SCHEMA = "selfforge-active-dag-rlvr/1"
TOKENIZER = "ascii-whitespace/1"
MIN_TOKENS, MAX_TOKENS = 16_384, 65_536
MAX_SEED = (1 << 64) - 1
MAX_PROMPT_CHARS = MAX_TOKENS * 8
MAX_COMPLETION_CHARS = MAX_TOKENS * 2
WIDTH = 8
MODES = ("mixed", "reachable", "unreachable")
_NODE_ID = r"v[0-9]{5}"
NODE = re.compile(rf"{_NODE_ID}\Z")
_ROW_SPACE = r"[ \t\x1f]"
# Unmatched rows produce empty groups so invalid rows keep their line number.
_EDGE_ROWS = re.compile(
    rf"^(?:{_ROW_SPACE}*({_NODE_ID}){_ROW_SPACE}+({_NODE_ID})"
    rf"{_ROW_SPACE}+(?:is{_ROW_SPACE}+)?(on|off){_ROW_SPACE}*|[^\n]*)$",
    re.MULTILINE,
)
HEADER = (
    "Find a shortest path from Start to Goal in this directed acyclic graph.",
    "Rows are FROM TO STATE or FROM TO is STATE. State on means traversable; off means blocked.",
    "Every traversable edge costs one hop. Edges go only from FROM to TO.",
    'Return only a JSON object {"path":["node",...]} including both endpoints, or {"path":null} if unreachable.',
    "Any minimum-hop path is accepted.",
)
_PREFIX_TOKENS = sum(len(line.split()) for line in (*HEADER, "Start: v00000", "Goal: v00001", "Edges:"))


@dataclass(frozen=True)
class Graph:
    start: str
    goal: str
    active: dict[str, tuple[str, ...]]
    edge_count: int
    active_edge_count: int


class _Vertex:
    __slots__ = ("incoming", "targets", "active")

    def __init__(self):
        self.incoming = 0
        self.targets = set()
        self.active = []


def count_tokens(prompt: str) -> int:
    """Count the exact reference tokens before any model-specific templating."""
    if not isinstance(prompt, str) or not prompt.isascii():
        raise ValueError("the reference tokenizer requires an ASCII prompt")
    return len(prompt.split())


def _prefix(start: str, goal: str) -> str:
    return "\n".join((*HEADER, f"Start: {start}", f"Goal: {goal}", "Edges:")) + "\n"


def _input_int(value: int, name: str, lower: int, upper: int) -> None:
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError(f"{name} must be an integer in [{lower}, {upper}]")


def _task_id(prompt: str) -> str:
    return "active-dag-" + hashlib.sha256(prompt.encode("ascii")).hexdigest()


def _layered_edges(rng: random.Random, n_edges: int, reachable: bool):
    """Layer-ordered graph before anonymizing vertex names and shuffling rows.

    Every interior vertex has an active incoming and outgoing route when no
    cut is present. Additional active skips vary distances without permitting
    a shortcut over the entire context. To get a negative example, deactivate
    every edge (including skips) crossing a seeded interior cut.
    """
    layers = (n_edges - (2 * WIDTH + 1)) // (4 * WIDTH) + 1
    goal = 1 + WIDTH * layers
    interior = [tuple(range(1 + i * WIDTH, 1 + (i + 1) * WIDTH)) for i in range(layers)]
    edges = [(0, node, True) for node in interior[0]] + [(node, goal, True) for node in interior[-1]]
    edges.append((0, goal, False))  # ignoring edge state gives an incorrect one-hop solution
    pool = []
    for i, layer in enumerate(interior[:-1]):
        destinations = list(interior[i + 1])
        rng.shuffle(destinations)
        for j, node in enumerate(layer):
            for offset in (0, 1):
                edges.append((node, destinations[(j + offset) % WIDTH], True))
            for offset in (2, 3):
                pool.append((node, destinations[(j + offset) % WIDTH]))
            for jump in (2, 3, 4):
                if i + jump < layers:
                    pool.append((node, rng.choice(interior[i + jump])))
    for src, dst in rng.sample(pool, n_edges - len(edges)):
        edges.append((src, dst, rng.random() < 0.65))

    if not reachable:
        # Node numbers of adjacent layers are contiguous before anonymization.
        split = 1 + WIDTH * rng.randrange(layers // 3, (2 * layers) // 3)
        edges = [(src, dst, enabled and not src < split <= dst) for src, dst, enabled in edges]
    return goal, edges


def generate_task(target_tokens: int = MIN_TOKENS, *, seed: int = 0, mode: str = "mixed") -> dict:
    """Return one exact-budget JSONL-ready task, deterministic for (budget, seed, mode)."""
    _input_int(target_tokens, "target_tokens", MIN_TOKENS, MAX_TOKENS)
    _input_int(seed, "seed", 0, MAX_SEED)
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    rng = random.Random(seed)
    reachable = bool(rng.getrandbits(1)) if mode == "mixed" else mode == "reachable"
    # Edge rows cost 3 reference tokens; use the alternate 4-token grammar
    # for the remainder. Even a non-aligned budget gets no inert filler.
    n_edges, long_rows = divmod(target_tokens - _PREFIX_TOKENS, 3)
    goal, edges = _layered_edges(rng, n_edges, reachable)
    names = [f"v{i:05d}" for i in range(goal + 1)]
    rng.shuffle(names)
    rng.shuffle(edges)
    rendered = []
    for idx, (src, dst, enabled) in enumerate(edges):
        status = "on" if enabled else "off"
        marker = " is" if idx < long_rows else ""
        rendered.append(f"{names[src]} {names[dst]}{marker} {status}")
    prompt = _prefix(names[0], names[goal]) + "\n".join(rendered) + "\n"
    measured = count_tokens(prompt)
    if measured != target_tokens:
        raise RuntimeError(f"rendered {measured} reference tokens, expected {target_tokens}")
    return {"schema": SCHEMA, "id": _task_id(prompt), "seed": seed, "tokenizer": TOKENIZER,
            "prompt_tokens": measured, "target_tokens": target_tokens, "prompt": prompt}


def parse_prompt(prompt: str) -> Graph:
    """Parse the published grammar. Refuse ambiguity, duplicate edges and cycles, even off edges."""
    graph, _ = _parse_prompt(prompt)
    return graph


def _parse_prompt(prompt: str) -> tuple[Graph, int]:
    if not isinstance(prompt, str) or not prompt.isascii() or len(prompt) > MAX_PROMPT_CHARS:
        raise ValueError("invalid or oversized graph prompt")
    lines = prompt.splitlines()
    n = len(HEADER)
    if len(lines) <= n + 3 or tuple(lines[:n]) != HEADER or lines[n + 2] != "Edges:":
        raise ValueError("invalid graph prompt header")
    start = lines[n].removeprefix("Start: ")
    goal = lines[n + 1].removeprefix("Goal: ")
    if (lines[n] == start or lines[n + 1] == goal or not NODE.fullmatch(start)
            or not NODE.fullmatch(goal) or start == goal):
        raise ValueError("invalid graph endpoints")
    vertices: dict[str, _Vertex] = {}
    active_count = 0
    edge_lines = "\n".join(lines[n + 3:])
    rows = _EDGE_ROWS.findall(edge_lines)
    for number, (src, dst, status) in enumerate(rows, n + 4):
        if not src:
            raise ValueError(f"invalid edge at line {number}")
        origin = vertices.get(src)
        if origin is None:
            origin = vertices[src] = _Vertex()
        target = vertices.get(dst)
        if target is None:
            target = vertices[dst] = _Vertex()
        if target in origin.targets:
            raise ValueError(f"duplicate edge at line {number}")
        origin.targets.add(target)
        target.incoming += 1
        if status == "on":
            origin.active.append(dst)
            active_count += 1
    if start not in vertices or goal not in vertices:
        raise ValueError("edge list does not declare both endpoints")
    # Kahn's check includes inactive edges: the input is a DAG, not a general
    # graph whose cyclic edges happened to be disabled for this task.
    frontier = deque(v for v in vertices.values() if v.incoming == 0)
    for _ in vertices:
        if not frontier:
            raise ValueError("edge list is not acyclic")
        for target in frontier.popleft().targets:
            target.incoming -= 1
            if target.incoming == 0:
                frontier.append(target)
    active = {name: tuple(sorted(v.active)) for name, v in vertices.items()}
    # The validated row grammar has three tokens plus any optional "is".
    tokens = _PREFIX_TOKENS + 3 * len(rows) + edge_lines.count("is")
    return Graph(start, goal, active, len(rows), active_count), tokens


def shortest_path(graph: Graph) -> list[str] | None:
    """Return a reproducible minimum-hop witness, or None. O(V + E) BFS."""
    queue = deque([graph.start])
    parents: dict[str, str | None] = {graph.start: None}
    for _ in graph.active:
        if not queue:
            break
        node = queue.popleft()
        if node == graph.goal:
            witness = [node]
            for _ in parents:
                parent = parents[witness[-1]]
                if parent is None:
                    break
                witness.append(parent)
            witness.reverse()
            return witness
        for dst in graph.active[node]:
            if dst not in parents:
                parents[dst] = node
                queue.append(dst)
    return None


def _strict_pairs(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON object key")
    return result


def _no_constant(value):
    raise ValueError(f"invalid JSON constant {value}")


def _json(text):
    return json.loads(text, object_pairs_hook=_strict_pairs, parse_constant=_no_constant)


def validate_task(task: dict) -> Graph:
    """Refuse a stale prompt hash or budget receipt; benchmark lengths are checked independently."""
    if not isinstance(task, dict) or task.get("schema") != SCHEMA or task.get("tokenizer") != TOKENIZER:
        raise ValueError("invalid task schema or reference tokenizer")
    target = task.get("target_tokens")
    _input_int(target, "target_tokens", MIN_TOKENS, MAX_TOKENS)
    prompt = task.get("prompt")
    graph, tokens = _parse_prompt(prompt)
    if tokens != target or type(task.get("prompt_tokens")) is not int or task["prompt_tokens"] != target:
        raise ValueError("task prompt token count does not match its receipt")
    if task.get("id") != _task_id(prompt):
        raise ValueError("task id does not match the prompt")
    return graph


def _verdict(reason: str) -> dict:
    passed = reason == "pass"
    return {"passed": passed, "reward": int(passed), "reason": reason}


def score_path(graph: Graph, completion: str) -> dict:
    """Score only the required JSON witness; accept every valid shortest path."""
    if not isinstance(completion, str) or len(completion) > MAX_COMPLETION_CHARS:
        return _verdict("invalid_completion")
    try:
        answer = _json(completion)
    except (ValueError, RecursionError):
        return _verdict("invalid_completion")
    if not isinstance(answer, dict) or answer.keys() != {"path"}:
        return _verdict("invalid_completion")
    path = answer["path"]
    if path is None:
        return _verdict("pass" if shortest_path(graph) is None else "reachable")
    if (not isinstance(path, list) or not 2 <= len(path) <= len(graph.active)
            or any(not isinstance(node, str) or node not in graph.active for node in path)):
        return _verdict("invalid_path")
    if path[0] != graph.start or path[-1] != graph.goal:
        return _verdict("wrong_endpoints")
    if any(dst not in graph.active[src] for src, dst in zip(path, path[1:])):
        return _verdict("inactive_or_missing_edge")
    shortest = shortest_path(graph)
    return _verdict("pass" if shortest is not None and len(path) == len(shortest) else "not_shortest")


def verify_task(task: dict, completion: str) -> dict:
    """Bad tasks raise (do not become failed rollouts); bad completions score zero."""
    return score_path(validate_task(task), completion)


def _read_bounded(path: Path, max_chars: int) -> str:
    with path.open(encoding="utf-8") as file:
        text = file.read(max_chars + 1)
    if len(text) > max_chars:
        raise ValueError(f"{path}: file exceeds {max_chars} characters")
    return text


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gen = commands.add_parser("generate", help="write generated task JSONL to stdout")
    gen.add_argument("--tokens", type=int, nargs="+", default=[MIN_TOKENS], metavar="N")
    gen.add_argument("--seed", type=int, default=0)
    gen.add_argument("--count", type=int, default=1, help="examples per budget, using successive seeds")
    gen.add_argument("--mode", choices=MODES, default="mixed")
    verify = commands.add_parser("verify", help="score a completion against one generated task")
    verify.add_argument("--task", type=Path, required=True, help="file containing one generated task object")
    verify.add_argument("--completion", type=Path, required=True, help="text file containing the model's JSON answer")
    args = parser.parse_args(argv)
    try:
        if args.command == "generate":
            _input_int(args.count, "count", 1, 100_000)
            _input_int(args.seed, "seed", 0, MAX_SEED - args.count + 1)
            for budget in args.tokens:
                _input_int(budget, "target_tokens", MIN_TOKENS, MAX_TOKENS)
            if len(set(args.tokens)) != len(args.tokens):
                raise ValueError("token budgets must be distinct")
            for budget in args.tokens:
                for offset in range(args.count):
                    row = generate_task(budget, seed=args.seed + offset, mode=args.mode)
                    print(json.dumps(row, sort_keys=True, separators=(",", ":")))
            return 0
        task = _json(_read_bounded(args.task, 2 * MAX_PROMPT_CHARS))
        graph = validate_task(task)
        with args.completion.open(encoding="utf-8") as file:
            completion = file.read(MAX_COMPLETION_CHARS + 1)
        result = score_path(graph, completion)
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
