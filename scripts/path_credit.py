#!/usr/bin/env python3
"""Root-to-success path credit over recorded attempt DAGs (Gen-8.1).

A harness run records attempts, not scores. ``selfforge/efficiency_lab/loop_graph.py``
turns them into a retry DAG per task; this module turns any recorded attempt
DAG — retries, branches, judged failures — into per-attempt training weights:

* **Path credit** — the share of successful paths that run through an attempt.
  Paths flow from the rootless attempts (start nodes) through recorded parents
  to the attempts whose ``outcome`` is ``"ok"``. An attempt's credit is the
  total weight of root-to-success paths containing it; the weights used for
  training normalize that share inside its group. Attempts with zero credit —
  judged failures and branches the loop abandoned — train as negatives.

* **Listwise contrast** — one cross-entropy over every candidate of a group:
  a positive's soft target is its path-credit weight, a negative's target is
  zero. That generalizes the pairwise chosen/rejected loss the repo already
  has (``scripts/preference_train.py``) to however many attempts a task
  actually produced.

The log-space recurrence is a clean-room port of the parent-to-child pathway
propagation of PathFlow (DrHB, *PathDAG*, Apache-2.0,
https://github.com/DrHB/PathDAG, written from the paper and its code alone):
parent support accumulates into each child in log space over a topological
order, which keeps deep chains exact where a product of probabilities would
underflow. What is *not* ported: the chemistry (fragment DAGs, collision
energies, neutral-loss heads), the bypass entry term (our recordings have no
orphan starts), and the learned edge score (our edges carry no features, so a
path's weight is the sum of its node scores, zero by default — a plain path
count). The listwise form follows the same-family IsoCL stage of that work
(same formula groups, one listwise softmax); the diagnostic-isomer and
peak-falsification terms have no counterpart here and are left out.

Row shape (JSONL, one attempt per row)::

    {"id": "t7#2", "group": "task-7", "parents": ["t7#1"],
     "outcome": "ok", "score": 0.0}

``id`` is unique; ``group`` names the candidate list this attempt belongs to;
``parents`` are ids of attempts this one builds on (same group); ``outcome``
is ``"ok"``, another harness error-class token (``timeout``, ``assert``, ...),
or ``null`` for an unjudged step; ``score`` is an optional log-space path
weight for the step itself (a process-reward-style per-step log score; the
default 0.0 weights every path equally). Rows may appear in any order; the
topological order is derived, deterministically.

This module imports no torch: the DAG math is plain floats, and the contrast
returns *coefficients* — the caller multiplies them into its own per-candidate
scores, which keeps the gradient exact without holding every candidate's graph.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SCHEMA = "selfforge-gen81-pathcredit/1"
OK = "ok"

_FIELDS = frozenset({"id", "group", "parents", "outcome", "score"})


class Refused(ValueError):
    """The attempt records cannot give credit that means what it says."""


@dataclass(frozen=True)
class Node:
    """One recorded attempt. See the module docstring for the fields."""

    id: str
    group: str
    parents: tuple[str, ...]
    outcome: str | None
    score: float

    @property
    def ok(self) -> bool:
        return self.outcome == OK


@dataclass(frozen=True)
class GroupCredit:
    """Path credit for one group's attempt DAG.

    ``flow`` is the log-space support that reaches each node (the forward
    recurrence), ``credit`` the raw share of successful path weight through
    it, ``weights`` the normalized training weights of the credit-positive
    attempts that are not judged failures, and ``negatives`` the ids that
    train as negatives. ``order`` is the
    topological order the recurrence ran in; ``digest`` pins the group.
    """

    name: str
    nodes: dict[str, Node]
    order: tuple[str, ...]
    flow: dict[str, float]
    credit: dict[str, float]
    weights: dict[str, float]
    negatives: tuple[str, ...]
    digest: str

    def summary(self) -> dict[str, Any]:
        return {
            "group": self.name,
            "nodes": len(self.nodes),
            "positives": len(self.weights),
            "negatives": len(self.negatives),
            "path_weight": self.path_weight(),
            "digest": self.digest,
        }

    def path_weight(self) -> float:
        """Total successful path weight: each path counts once, at its
        successful terminal, so this is what the successes' credits sum to.
        Zero when every winning path's weight underflows float64."""
        return sum(credit for node, credit in self.credit.items() if self.nodes[node].ok)


def _logsumexp(values: Sequence[float]) -> float:
    if not values:
        return -math.inf
    top = max(values)
    if top == -math.inf:
        return -math.inf
    return top + math.log(sum(math.exp(v - top) for v in values))


def _node(row: Mapping[str, Any], where: str) -> Node:
    unknown = set(row) - _FIELDS
    if unknown:
        raise Refused(f"{where}: unknown fields {sorted(unknown)}; allowed {sorted(_FIELDS)}")
    for key in ("id", "group"):
        value = row.get(key)
        if not isinstance(value, str) or not value:
            raise Refused(f"{where}: {key} must be a non-empty string")
    parents = row.get("parents", [])
    if not isinstance(parents, list) or not all(isinstance(p, str) and p for p in parents):
        raise Refused(f"{row.get('id')!r}: parents must be a list of ids")
    if len(set(parents)) != len(parents):
        raise Refused(f"{row['id']!r}: a parent listed twice")
    outcome = row.get("outcome")
    if outcome is not None and not (isinstance(outcome, str) and outcome):
        raise Refused(f"{row['id']!r}: outcome must be \"ok\", an error class, or null")
    score = row.get("score", 0.0)
    if not isinstance(score, (int, float)) or isinstance(score, bool) or not math.isfinite(score):
        raise Refused(f"{row['id']!r}: score must be a finite number")
    if row["id"] in parents:
        raise Refused(f"{row['id']!r}: cannot be its own parent")
    return Node(row["id"], row["group"], tuple(parents), outcome, float(score))


def _topological(nodes: dict[str, Node], where: str) -> tuple[str, ...]:
    """Kahn's algorithm, ties broken by node id, so the order (and everything
    derived from it, the digest included) is a function of the graph alone,
    not of the order the rows arrived in. A cycle is refused: credit over a
    cycle has no fixed point."""
    import heapq

    children: dict[str, list[str]] = {nid: [] for nid in nodes}
    pending = dict.fromkeys(nodes, 0)
    for node in nodes.values():
        for parent in node.parents:
            children[parent].append(node.id)
            pending[node.id] += 1
    ready = [nid for nid in nodes if pending[nid] == 0]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        nid = heapq.heappop(ready)
        order.append(nid)
        for child in children[nid]:
            pending[child] -= 1
            if pending[child] == 0:
                heapq.heappush(ready, child)
    if len(order) != len(nodes):
        stuck = sorted(set(nodes) - set(order))
        raise Refused(f"{where}: the attempt records form a cycle through {stuck[:4]}")
    return tuple(order)


def compile_group(name: str, nodes: Mapping[str, Node],
                  group_of: Mapping[str, str] | None = None) -> GroupCredit:
    """Path credit for one group's nodes, or a refusal that says why not."""
    if not nodes:
        raise Refused(f"group {name!r}: no attempts")
    where = f"group {name!r}"
    for node in nodes.values():
        if node.group != name:
            raise Refused(f"{where}: attempt {node.id!r} claims group {node.group!r}")
        for parent in node.parents:
            if parent not in nodes:
                if group_of is not None and parent in group_of:
                    raise Refused(f"{where}: attempt {node.id!r} crosses groups via {parent!r} "
                                  f"(it lives in group {group_of[parent]!r})")
                raise Refused(f"{where}: attempt {node.id!r} has unknown parent {parent!r}")
            if nodes[parent].group != name:
                raise Refused(f"{where}: attempt {node.id!r} crosses groups via {parent!r}")
    if not any(node.ok for node in nodes.values()):
        raise Refused(f"{where}: no attempt has outcome \"ok\"")
    for node in nodes.values():
        for parent in node.parents:
            if nodes[parent].ok:
                raise Refused(f"{where}: attempt {node.id!r} builds on success {parent!r}; "
                              "a success ends its chain (the loop_graph rule), so a "
                              "recorded attempt after one is a harness bug")

    order = _topological(nodes, where)
    roots = [nid for nid in order if not nodes[nid].parents]
    if not roots:
        raise Refused(f"{where}: no start attempt (every attempt has a parent)")

    # Forward: log-support that reaches each node. Children of many parents
    # sum their parents' flows (log-sum-exp), then add their own step score.
    flow: dict[str, float] = {}
    for nid in order:
        node = nodes[nid]
        if node.parents:
            flow[nid] = node.score + _logsumexp([flow[p] for p in node.parents])
        else:
            flow[nid] = node.score

    # Backward: log-support from each node to any success. Successes are the
    # absorbing terminals; a dead end (judged failure or abandoned branch)
    # contributes nothing.
    children: dict[str, list[str]] = {nid: [] for nid in order}
    for nid in order:
        for parent in nodes[nid].parents:
            children[parent].append(nid)
    to_success: dict[str, float] = {}
    for nid in reversed(order):
        if nodes[nid].ok:
            to_success[nid] = 0.0
        else:
            to_success[nid] = _logsumexp([nodes[c].score + to_success[c] for c in children[nid]])
    # Credit stays in log space until the very end: exp(flow + to_success)
    # underflows around -745, and a thousand-step chain gets there long before
    # a learner would. log_credit is finite exactly when a successful path
    # runs through the node.
    log_credit = {nid: flow[nid] + to_success[nid] for nid in order}
    credit = {nid: math.exp(v) if math.isfinite(v) else 0.0 for nid, v in log_credit.items()}
    # A judged failure never trains as a positive even when its retry succeeded:
    # its completion was bad, whatever it set up. The trainable positives are
    # the successes and the unjudged steps on winning paths, renormalized so a
    # failure on the path does not dilute them. Their weights are proportional
    # to raw credit, so a node on several winning paths trains harder than a
    # node on one. Negatives are the judged failures plus the abandoned
    # branches no successful path touches.
    trainable = [nid for nid in order
                 if math.isfinite(log_credit[nid]) and nodes[nid].outcome in (None, OK)]
    if not trainable:
        raise Refused(f"{where}: no trainable positive (no unjudged or \"ok\" attempt "
                      "on a winning path)")
    anchor = _logsumexp([log_credit[nid] for nid in trainable])
    weights = {nid: math.exp(log_credit[nid] - anchor) for nid in trainable}
    if not 0.999 < sum(weights.values()) < 1.001:
        raise Refused(f"{where}: the weights underflowed to {sum(weights.values()):g}")
    negatives = tuple(nid for nid in order if nodes[nid].outcome not in (None, OK)
                      or not math.isfinite(log_credit[nid]))

    payload = {
        "schema": SCHEMA,
        "group": name,
        "nodes": sorted(([nid, sorted(nodes[nid].parents), nodes[nid].outcome, nodes[nid].score]
                         for nid in nodes)),
        "order": list(order),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return GroupCredit(name, dict(nodes), order, flow, credit, weights, negatives, digest)


def compile_path_credit(rows: Iterable[Mapping[str, Any]]) -> dict[str, GroupCredit]:
    """Validate attempt rows and compile every group's path credit.

    Duplicate ids, unknown or cross-group parents, cycles and groups without
    a reachable ``"ok"`` are refused — credit over such records would be
    made-up numbers that look like training weights.
    """
    nodes: dict[str, Node] = {}
    for index, row in enumerate(rows):
        node = _node(row, f"row {index}")
        if node.id in nodes:
            raise Refused(f"row {index}: attempt {node.id!r} appears twice")
        nodes[node.id] = node
    groups: dict[str, dict[str, Node]] = {}
    for node in nodes.values():
        groups.setdefault(node.group, {})[node.id] = node
    group_of = {nid: node.group for nid, node in nodes.items()}
    return {name: compile_group(name, members, group_of) for name, members in groups.items()}


def listwise_coefficients(scores: Mapping[str, float], group: GroupCredit, tau: float,
                          contrast: float = 1.0) -> dict[str, float]:
    """Contrast coefficients: multiply each into that candidate's score.

    The loss ``sum_v coeff_v * z_v`` over the group's candidates equals
    ``contrast * (-sum_v target_v * log softmax(tau * z)_v)`` — the listwise
    cross-entropy with soft targets (path-credit weights for the
    credit-positive attempts, zero for the negatives) — and gradients flow
    exactly, because each coefficient is a constant. ``z`` is whatever scalar
    the model produced for a candidate; the repo's trainer uses the
    length-normalized completion log-prob.

    Candidates without a score sit out both the softmax and the loss.
    """
    if not math.isfinite(tau) or tau <= 0.0:
        raise Refused(f"tau must be finite and above 0, got {tau}")
    if not math.isfinite(contrast) or contrast < 0.0:
        raise Refused(f"contrast must be finite and at least 0, got {contrast}")
    ids = [nid for nid in group.order if nid in scores]
    if not ids:
        return {}
    values = scores.values()
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
        raise Refused("candidate scores must be finite numbers")
    top = max(tau * scores[nid] for nid in ids)
    normalizer = top + math.log(sum(math.exp(tau * scores[nid] - top) for nid in ids))
    coefficients: dict[str, float] = {}
    for nid in ids:
        target = group.weights.get(nid, 0.0)
        soft = math.exp(tau * scores[nid] - normalizer)
        # The candidate score enters the loss as tau * z (the softmax's own
        # scale), so the coefficient carries that tau: multiplying it into the
        # bare z reproduces d/dz of -contrast * sum(target * log softmax).
        coefficient = contrast * tau * (soft - target)
        if coefficient:
            coefficients[nid] = coefficient
    return coefficients
