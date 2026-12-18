#!/usr/bin/env python3
"""Hydra 1 Flash training primitives (#14082, Perplexity Hydra multi-agent RL).

Torch-only helpers with no checkpoint downloads:

1. MoE routing replay — record chosen experts at sample time, replay masks at train.
2. Top-k score centering (k=32) — Hydra/Marek drift correction via ``rl_fixes``.
3. Turn-level credit redistribution + balanced anti-cheat verifier (Eq. 6).
4. Critical-path latency shaping — group-relative penalty on DAG longest path.

Complements ``scripts/team_rl.py`` (CoMO + baseline Hydra shaping).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import torch

from rl_fixes import score_centering_loss
from team_rl import TEAM_LATENCY, redistribute_marked, shaped_rewards

SCHEMA_MOE = "hydra-moe-routing-replay/1"
HYDRA_SCORE_TOP_K = 32


# ---------------- MoE routing replay ----------------

@dataclass(frozen=True)
class MoERoutingEvent:
    layer: int
    token_index: int
    expert_ids: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "token_index": self.token_index,
            "expert_ids": list(self.expert_ids),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MoERoutingEvent:
        return cls(int(d["layer"]), int(d["token_index"]), tuple(int(x) for x in d["expert_ids"]))


@dataclass
class MoERoutingTape:
    """Ordered routing decisions for replay during the learner pass."""

    events: tuple[MoERoutingEvent, ...]
    schema: str = SCHEMA_MOE

    def to_dict(self) -> dict[str, Any]:
        return {"schema": self.schema, "events": [e.to_dict() for e in self.events]}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MoERoutingTape:
        if d.get("schema") != SCHEMA_MOE:
            raise ValueError(f"schema must be {SCHEMA_MOE!r}")
        return cls(tuple(MoERoutingEvent.from_dict(x) for x in d["events"]))

    @classmethod
    def from_json(cls, raw: str) -> MoERoutingTape:
        return cls.from_dict(json.loads(raw))

    def lookup(self, layer: int, token_index: int) -> MoERoutingEvent | None:
        for e in self.events:
            if e.layer == layer and e.token_index == token_index:
                return e
        return None


def record_moe_routing(
    layer: int,
    token_index: int,
    expert_ids: Iterable[int],
    *,
    top_k: int | None = None,
) -> MoERoutingEvent:
    ids = tuple(int(x) for x in expert_ids)
    if top_k is not None and len(ids) != top_k:
        raise ValueError(f"expected {top_k} experts, got {len(ids)}")
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate expert id in routing record")
    return MoERoutingEvent(layer, token_index, ids)


def replay_expert_mask(
    num_experts: int,
    expert_ids: torch.Tensor | Sequence[int],
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Boolean mask [E] — True only for recorded experts."""
    if num_experts < 1:
        raise ValueError("num_experts must be >= 1")
    ids = torch.as_tensor(expert_ids, dtype=torch.long, device=device)
    if (ids < 0).any() or (ids >= num_experts).any():
        raise ValueError("expert id out of range")
    mask = torch.zeros(num_experts, dtype=torch.bool, device=ids.device)
    mask[ids.unique()] = True
    return mask


def apply_moe_routing_replay(
    router_logits: torch.Tensor,
    expert_ids: torch.Tensor | Sequence[int],
) -> torch.Tensor:
    """Mask router logits to the replayed expert set (-inf elsewhere)."""
    logits = router_logits.float()
    mask = replay_expert_mask(logits.shape[-1], expert_ids, device=logits.device)
    return torch.where(mask, logits, torch.full_like(logits, float("-inf")))


def routing_replay_matches(
    recorded: MoERoutingTape,
    replayed: MoERoutingTape,
) -> bool:
    if len(recorded.events) != len(replayed.events):
        return False
    for a, b in zip(recorded.events, replayed.events):
        if (a.layer, a.token_index, a.expert_ids) != (b.layer, b.token_index, b.expert_ids):
            return False
    return True


# ---------------- Top-k score centering (k=32) ----------------

def hydra_topk_score_centering_loss(
    train_logp: torch.Tensor,
    samp_logp: torch.Tensor,
    topk_ids: torch.Tensor,
    sampled_token: torch.Tensor,
    advantage: torch.Tensor,
    *,
    top_k: int = HYDRA_SCORE_TOP_K,
    eps: float = 1e-6,
) -> torch.Tensor:
    if samp_logp.shape[-1] != top_k or topk_ids.shape[-1] != top_k:
        raise ValueError(f"Hydra score centering expects top_k={top_k}")
    return score_centering_loss(train_logp, samp_logp, topk_ids, sampled_token, advantage, eps=eps)


# ---------------- Turn credit + anti-cheat verifier ----------------

def turn_level_credit_redistribute(
    rollout_advantage: float,
    turn_marks: Sequence[int] | torch.Tensor,
    *,
    strength: float = 0.5,
) -> torch.Tensor:
    """Per-turn advantages after Hydra Eq. 6 redistribution."""
    return redistribute_marked(rollout_advantage, turn_marks, strength=strength)


def balanced_anticheat_verifier(
    turn_marks: Sequence[int],
    *,
    rollout_advantage: float = 1.0,
    strength: float = 0.5,
    repetition: Sequence[bool] | None = None,
    tool_error: Sequence[bool] | None = None,
    language_drift: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Fail-closed checks before applying redistributed turn credit in RL.

    * Flagged cheat signals require a positive mark on that turn.
    * Redistribution conserves total credit and sign.
    * Marked turns cannot keep more credit than unmarked turns gain on average.
    """
    marks = [int(m) for m in turn_marks]
    n = len(marks)
    issues: list[str] = []

    def _check_flags(name: str, flags: Sequence[bool] | None) -> None:
        if flags is None:
            return
        if len(flags) != n:
            issues.append(f"{name} length mismatch")
            return
        for i, hit in enumerate(flags):
            if hit and marks[i] <= 0:
                issues.append(f"{name} at turn {i} without mark")

    _check_flags("repetition", repetition)
    _check_flags("tool_error", tool_error)
    _check_flags("language_drift", language_drift)

    adv = turn_level_credit_redistribute(rollout_advantage, marks, strength=strength)
    total_in = rollout_advantage * n
    total_out = adv.sum().item()
    if abs(total_out - total_in) > 1e-4 * max(1.0, abs(total_in)):
        issues.append("credit not conserved")
    if rollout_advantage > 0 and bool((adv < 0).any()):
        issues.append("positive rollout produced negative turn credit")
    if rollout_advantage < 0 and bool((adv > 0).any()):
        issues.append("negative rollout produced positive turn credit")

    m = torch.tensor(marks, dtype=torch.float32)
    marked = m > 0
    if bool(marked.any()) and bool((~marked).any()):
        unmarked_mean = adv[~marked].mean().item()
        if bool((adv[marked] > unmarked_mean).any()):
            issues.append("marked turn kept excess credit vs unmarked mean")

    return {
        "ok": not issues,
        "issues": issues,
        "turn_advantages": adv.tolist(),
        "strength": strength,
    }


# ---------------- Critical-path latency shaping ----------------

def critical_path_seconds(
    node_duration: dict[str, float],
    edges: Sequence[tuple[str, str]],
    *,
    sink: str | None = None,
) -> float:
    """Longest-path length over a team dependency DAG (seconds)."""
    if not node_duration:
        return 0.0
    preds: dict[str, list[str]] = {k: [] for k in node_duration}
    succs: dict[str, list[str]] = {k: [] for k in node_duration}
    for u, v in edges:
        if u not in node_duration or v not in node_duration:
            raise ValueError(f"unknown node in edge ({u!r}, {v!r})")
        preds[v].append(u)
        succs[u].append(v)
    indeg = {k: len(preds[k]) for k in node_duration}
    dist = {k: float(node_duration[k]) for k in node_duration}
    ready = [k for k, d in indeg.items() if d == 0]
    processed = 0
    while ready:
        u = ready.pop()
        processed += 1
        for v in succs[u]:
            dist[v] = max(dist[v], dist[u] + float(node_duration[v]))
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
    if processed != len(node_duration):
        raise ValueError("dependency graph has a cycle")
    if sink is not None:
        if sink not in dist:
            raise ValueError("sink not in graph")
        return dist[sink]
    return max(dist.values())


def critical_path_latency_shaping(
    rewards: torch.Tensor,
    critical_path_latencies: torch.Tensor,
    *,
    effort: str = "low",
    weight: float | None = None,
) -> torch.Tensor:
    """Group-relative critical-path latency penalty (Hydra team RL extension)."""
    w = TEAM_LATENCY[effort] if weight is None else float(weight)
    return shaped_rewards(rewards, [(w, critical_path_latencies)])
