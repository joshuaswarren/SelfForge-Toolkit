"""WB #283 harness loop-graph telemetry: attempt DAG, error-class transitions,
retry-budget cutoffs.

A harness run becomes a directed acyclic graph of *attempts*: each node is one
execution of one task with an outcome (``ok`` or an error class), and each edge
is a retry - child attempt of the same task, spawned because the parent failed.
The graph answers three questions without any live model in the loop:

  * which task families burn retries (per-task edge counts),
  * which error classes lead to which (the transition matrix),
  * where a retry budget cut the loop off (cutoff nodes and their class).

Everything is deterministic from the recorded attempt sequence: no sampling,
no weights, no wall-clock - the same sequence always yields the same graph,
the same digest, and the same summary, so a receipt can pin a run's loop
behaviour by hash the way ``traces.py`` pins a pool.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SCHEMA = "selfforge-wb283-loopgraph/1"

OK = "ok"
"""Outcome class of a successful attempt."""

DEFAULT_RETRY_BUDGET = 3
"""Retries allowed per task after its first attempt (WB #283 default)."""


@dataclass(frozen=True)
class Attempt:
    """One execution of one task inside a harness loop.

    ``attempt_index`` is 0-based per task: 0 is the first try, 1.. are
    retries. ``error_class`` is ``ok`` on success or a stable short token
    (``timeout``, ``assert``, ``oom``, ...) chosen by the harness that
    recorded the attempt; unknown exceptions map to ``other`` upstream.
    ``duration_ms`` is informational and never affects graph shape.
    """

    task_id: str
    attempt_index: int
    error_class: str  # OK or a harness-chosen short token
    duration_ms: int = 0

    @property
    def ok(self) -> bool:
        return self.error_class == OK


def attempt_from_exc(task_id: str, attempt_index: int, exc: BaseException,
                     duration_ms: int = 0) -> Attempt:
    """Map a caught exception to a stable error class.

    Timeout-shaped exceptions (``TimeoutError`` and asyncio's) become
    ``timeout``; ``AssertionError`` becomes ``assert``; ``MemoryError`` and
    ``torch.cuda.OutOfMemoryError``-shaped names become ``oom``; everything
    else folds into ``other`` so the graph stays bounded even when a harness
    throws something exotic.
    """
    name = type(exc).__name__
    if isinstance(exc, TimeoutError) or name in ("TimeoutError", "AsyncioTimeoutError"):
        cls = "timeout"
    elif isinstance(exc, AssertionError):
        cls = "assert"
    elif isinstance(exc, MemoryError) or "OutOfMemory" in name:
        cls = "oom"
    else:
        cls = "other"
    return Attempt(task_id=task_id, attempt_index=attempt_index,
                   error_class=cls, duration_ms=duration_ms)


@dataclass(frozen=True)
class LoopGraph:
    """The attempt DAG of one harness run, derived from a recorded sequence.

    Nodes are (task_id, attempt_index) pairs; edges connect each failed
    attempt to the next attempt of the same task. Every task contributes at
    most one success node - the first ``ok`` - and the retries after a
    success are recorded but never linked, because a retry after success is
    a harness bug, not a loop edge.
    """

    attempts: tuple[Attempt, ...]
    edges: tuple[tuple[int, int], ...]          # (from, to) indices into attempts
    cutoffs: tuple[int, ...]                    # attempts cut by the retry budget
    retry_budget: int

    # -- derived views -----------------------------------------------------

    def transitions(self) -> dict[tuple[str, str], int]:
        """Error-class transition counts over edges: {(parent class, child class): n}.

        A parent's class is its own error class (parents are failures by
        construction); a child's class is whatever the retry produced, so
        ``("timeout", "ok")`` counts retries that recovered from a timeout.
        """
        out: dict[tuple[str, str], int] = {}
        for a, b in self.edges:
            key = (self.attempts[a].error_class, self.attempts[b].error_class)
            out[key] = out.get(key, 0) + 1
        return dict(sorted(out.items()))

    def task_retries(self) -> dict[str, int]:
        """Retries per task: edges leaving each task's chain."""
        per: dict[str, int] = {}
        for a, _b in self.edges:
            t = self.attempts[a].task_id
            per[t] = per.get(t, 0) + 1
        return dict(sorted(per.items()))

    def _task_ok(self) -> set[str]:
        """Tasks with at least one successful attempt anywhere in their chain."""
        return {a.task_id for a in self.attempts if a.ok}

    def unresolved(self) -> tuple[str, ...]:
        """Task ids cut off by the budget with no successful attempt in the chain."""
        ok_tasks = self._task_ok()
        cut = set(self.cutoffs)
        return tuple(sorted({self.attempts[i].task_id for i in cut
                             if self.attempts[i].task_id not in ok_tasks}))

    def digest(self) -> str:
        """SHA-256 over the canonical JSON of nodes/edges/cutoffs/budget.

        Nodes are serialized in canonical chain order (task, then attempt
        index) and edges as (parent, child) attempt indices into that
        canonical order, so two recordings of the same logical run hash
        identically regardless of interleaving.
        """
        order = sorted(range(len(self.attempts)),
                       key=lambda i: (self.attempts[i].task_id,
                                      self.attempts[i].attempt_index))
        rank = {old: new for new, old in enumerate(order)}
        payload = {
            "schema": SCHEMA,
            "retry_budget": self.retry_budget,
            "nodes": [[self.attempts[i].task_id, self.attempts[i].attempt_index,
                       self.attempts[i].error_class, self.attempts[i].duration_ms]
                      for i in order],
            "edges": sorted([rank[a], rank[b]] for a, b in self.edges),
            "cutoffs": sorted(rank[i] for i in self.cutoffs),
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "retry_budget": self.retry_budget,
            "n_attempts": len(self.attempts),
            "n_edges": len(self.edges),
            "n_cutoffs": len(self.cutoffs),
            "transitions": {f"{a}->{b}": n for (a, b), n in self.transitions().items()},
            "task_retries": self.task_retries(),
            "unresolved": list(self.unresolved()),
            "digest": self.digest(),
        }


def build_loop_graph(attempts: Iterable[Attempt], retry_budget: int = DEFAULT_RETRY_BUDGET,
                     ) -> LoopGraph:
    """Derive the attempt DAG from a recorded attempt sequence.

    Deterministic: the sequence order is the graph order, and the per-task
    chain is reassembled by ``attempt_index`` regardless of interleaving, so
    the same logical run recorded in a different interleaving yields the
    identical graph. Raises on duplicates of the same (task, index) pair -
    a harness that records an attempt twice is lying, and the graph would
    silently double-count its edges.
    """
    seq = tuple(attempts)
    seen: set[tuple[str, int]] = set()
    for a in seq:
        key = (a.task_id, a.attempt_index)
        if key in seen:
            raise ValueError(f"duplicate attempt recorded: task={a.task_id} index={a.attempt_index}")
        seen.add(key)
        if a.attempt_index < 0:
            raise ValueError(f"negative attempt index: task={a.task_id} index={a.attempt_index}")
    if retry_budget <= 0:
        raise ValueError("retry_budget must be positive")

    by_task: dict[str, list[int]] = {}
    for i, a in enumerate(seq):
        by_task.setdefault(a.task_id, []).append(i)

    edges: list[tuple[int, int]] = []
    cutoffs: list[int] = []
    for _task, idxs in sorted(by_task.items()):
        chain = sorted(idxs, key=lambda i: seq[i].attempt_index)
        # Success terminates the chain: post-success attempts stay in the node
        # list as raw observations, but earn no retry edges and no cutoffs -
        # a harness that records them is already past the loop that matters.
        chain = chain[:next((k + 1 for k, i in enumerate(chain) if seq[i].ok),
                            len(chain))]
        for prev, cur in zip(chain, chain[1:]):
            edges.append((prev, cur))
        # The last attempt of a failed chain is a cutoff when it exhausted the
        # budget: first attempt + retry_budget retries means index == budget.
        last = chain[-1]
        if seq[last].attempt_index >= retry_budget and not seq[last].ok:
            cutoffs.append(last)

    return LoopGraph(attempts=seq, edges=tuple(edges), cutoffs=tuple(sorted(cutoffs)),
                     retry_budget=retry_budget)


def run_with_telemetry(tasks: Sequence[str], run_once: Any,
                       retry_budget: int = DEFAULT_RETRY_BUDGET) -> LoopGraph:
    """Drive a harness callable over tasks and record its attempt DAG.

    ``run_once(task_id, attempt_index)`` executes one attempt and either
    returns (success) or raises. Ordinary ``Exception`` subclasses are
    mapped through ``attempt_from_exc`` and retried; a task stops at its
    first success or when the retry budget cuts it off. ``BaseException``
    that is not an ``Exception`` - KeyboardInterrupt, SystemExit - is
    never recorded or retried: it propagates at once, because a user
    interrupt or process exit is not a task failure. The callable must be
    deterministic for the graph to be - that is the harness's contract,
    not this function's.
    """
    recorded: list[Attempt] = []
    for task_id in tasks:
        for k in range(retry_budget + 1):
            try:
                run_once(task_id, k)
            except Exception as exc:  # retryable: recorded, then optionally a cutoff
                recorded.append(attempt_from_exc(task_id, k, exc))
            else:
                recorded.append(Attempt(task_id=task_id, attempt_index=k, error_class=OK))
                break
    return build_loop_graph(recorded, retry_budget=retry_budget)


def summarize(graphs: Mapping[str, LoopGraph]) -> dict[str, Any]:
    """Aggregate per-run graphs into one receipt-friendly summary.

    Keys are run ids; the summary carries total attempts/edges, the merged
    transition matrix (across runs), and the tasks that ended unresolved in
    any run - the failure surface a receipt should name.
    """
    merged: dict[tuple[str, str], int] = {}
    unresolved: set[str] = set()
    n_att = n_edge = n_cut = 0
    for g in graphs.values():
        n_att += len(g.attempts)
        n_edge += len(g.edges)
        n_cut += len(g.cutoffs)
        for k, n in g.transitions().items():
            merged[k] = merged.get(k, 0) + n
        unresolved.update(g.unresolved())
    return {
        "schema": SCHEMA,
        "runs": len(graphs),
        "attempts": n_att,
        "edges": n_edge,
        "cutoffs": n_cut,
        "transitions": {f"{a}->{b}": n for (a, b), n in sorted(merged.items())},
        "unresolved": sorted(unresolved),
    }
