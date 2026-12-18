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
import math
from dataclasses import dataclass, field
from numbers import Integral
from typing import Any, Iterable, Sequence

import torch

from rl_fixes import score_centering_loss
from team_rl import TEAM_LATENCY, redistribute_marked, shaped_rewards

SCHEMA_MOE = "hydra-moe-routing-replay/1"
HYDRA_SCORE_TOP_K = 32


# ---------------- MoE routing replay ----------------

def _validate_expert_ids(ids: tuple[int, ...]) -> None:
    if any(x < 0 for x in ids):
        raise ValueError("expert id must be non-negative")
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate expert id in routing record")


@dataclass(frozen=True)
class MoERoutingEvent:
    layer: int
    token_index: int
    expert_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        _validate_expert_ids(self.expert_ids)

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
    _by_position: dict[tuple[int, int], MoERoutingEvent] = field(
        default_factory=dict, repr=False, compare=False,
    )

    def __post_init__(self) -> None:
        index: dict[tuple[int, int], MoERoutingEvent] = {}
        for ev in self.events:
            key = (ev.layer, ev.token_index)
            if key in index:
                raise ValueError(f"duplicate routing key {key!r}")
            index[key] = ev
        self._by_position = index

    def to_dict(self) -> dict[str, Any]:
        return {"schema": self.schema, "events": [e.to_dict() for e in self.events]}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MoERoutingTape:
        if d.get("schema") != SCHEMA_MOE:
            raise ValueError(f"schema must be {SCHEMA_MOE!r}")
        events: list[MoERoutingEvent] = []
        seen: set[tuple[int, int]] = set()
        for raw in d["events"]:
            ev = MoERoutingEvent.from_dict(raw)
            key = (ev.layer, ev.token_index)
            if key in seen:
                raise ValueError(f"duplicate routing key {key!r}")
            seen.add(key)
            events.append(ev)
        return cls(tuple(events))

    @classmethod
    def from_json(cls, raw: str) -> MoERoutingTape:
        return cls.from_dict(json.loads(raw))

    def lookup(self, layer: int, token_index: int) -> MoERoutingEvent | None:
        return self._by_position.get((layer, token_index))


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
    _validate_expert_ids(ids)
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
    dtype = router_logits.dtype
    mask = replay_expert_mask(router_logits.shape[-1], expert_ids, device=router_logits.device)
    neg_inf = torch.full((), float("-inf"), device=router_logits.device, dtype=dtype)
    return torch.where(mask, router_logits, neg_inf)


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

BALANCED_REDISTRIBUTION_DOC = (
    "Balanced (Hydra Eq. 6): marked turns surrender credit to unmarked turns; "
    "total rollout credit is conserved and keeps the rollout sign; no marked "
    "turn may finish above the mean credit of unmarked turns."
)


def cheat_signal_issues(
    marks: Sequence[int],
    *,
    repetition: Sequence[bool] | None = None,
    tool_error: Sequence[bool] | None = None,
    language_drift: Sequence[bool] | None = None,
) -> list[str]:
    """Require a positive mark wherever an automated cheat detector fired."""
    issues: list[str] = []
    n = len(marks)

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
    return issues


def verifier_input_issues(
    turn_marks: Sequence[int],
    rollout_advantage: float,
    strength: float,
) -> list[str]:
    """Validate marks and scalar knobs before redistribution or cheat checks."""
    issues: list[str] = []
    if len(turn_marks) < 1:
        issues.append("at least one turn required")
    if not math.isfinite(rollout_advantage):
        issues.append("rollout_advantage must be finite")
    if not math.isfinite(strength) or strength < 0.0 or strength > 1.0:
        issues.append("strength must be finite and in [0, 1]")
    for i, mark in enumerate(turn_marks):
        if isinstance(mark, bool) or not isinstance(mark, Integral):
            issues.append(f"turn mark {i} must be a non-negative integer")
        elif int(mark) < 0:
            issues.append(f"turn mark {i} must be non-negative")
    return issues


def redistribution_consistency_issues(
    turn_advantages: torch.Tensor,
    rollout_advantage: float,
    turn_marks: Sequence[int],
) -> list[str]:
    """Eq. 6 consistency checks on an advantage vector (not cheat detection)."""
    issues: list[str] = []
    n = len(turn_marks)
    if turn_advantages.numel() != n:
        issues.append("turn_advantages length mismatch")
        return issues

    if not torch.isfinite(turn_advantages).all():
        issues.append("non-finite turn advantage")

    total_in = rollout_advantage * n
    total_out = turn_advantages.sum().item()
    if abs(total_out - total_in) > 1e-4 * max(1.0, abs(total_in)):
        issues.append("credit not conserved")

    if rollout_advantage > 0 and bool((turn_advantages < 0).any()):
        issues.append("positive rollout has negative turn credit")
    if rollout_advantage < 0 and bool((turn_advantages > 0).any()):
        issues.append("negative rollout has positive turn credit")

    m = torch.tensor(turn_marks, dtype=torch.float32)
    marked = m > 0
    if bool(marked.any()) and bool((~marked).any()):
        unmarked_mean = turn_advantages[~marked].mean().item()
        if bool((turn_advantages[marked] > unmarked_mean + 1e-6).any()):
            issues.append("unbalanced: marked turn above unmarked mean")

    return issues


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
    """Fail-closed gate before applying redistributed turn credit in RL.

    Combines cheat-signal coverage (detectors reflected in marks) with
    redistribution consistency (see ``BALANCED_REDISTRIBUTION_DOC``).
    """
    input_issues = verifier_input_issues(turn_marks, rollout_advantage, strength)
    if input_issues:
        return {
            "ok": False,
            "issues": input_issues,
            "input_ok": False,
            "cheat_signal_ok": False,
            "redistribution_consistency_ok": False,
            "balanced_definition": BALANCED_REDISTRIBUTION_DOC,
            "turn_advantages": [],
            "strength": strength,
        }

    marks = [int(m) for m in turn_marks]
    cheat_issues = cheat_signal_issues(
        marks,
        repetition=repetition,
        tool_error=tool_error,
        language_drift=language_drift,
    )
    adv = turn_level_credit_redistribute(rollout_advantage, marks, strength=strength)
    consistency_issues = redistribution_consistency_issues(adv, rollout_advantage, marks)
    issues = cheat_issues + consistency_issues

    return {
        "ok": not issues,
        "issues": issues,
        "input_ok": True,
        "cheat_signal_ok": not cheat_issues,
        "redistribution_consistency_ok": not consistency_issues,
        "balanced_definition": BALANCED_REDISTRIBUTION_DOC,
        "turn_advantages": adv.tolist(),
        "strength": strength,
    }


# ---------------- Critical-path latency shaping ----------------

def _guarded_shaped_rewards(
    rewards: torch.Tensor,
    penalties: Sequence[tuple[float, torch.Tensor]],
) -> torch.Tensor:
    """``shaped_rewards`` wrapper that refuses empty or non-finite groups."""
    if rewards.numel() == 0:
        return rewards.clone()
    if not torch.isfinite(rewards).all():
        raise ValueError("rewards must be finite")
    for _weight, values in penalties:
        if values.numel() == 0:
            raise ValueError("penalty values must not be empty")
        if not torch.isfinite(values).all():
            raise ValueError("penalty values must be finite")
    return shaped_rewards(rewards, penalties)


def _validate_node_durations(node_duration: dict[str, float]) -> None:
    for node, duration in node_duration.items():
        value = float(duration)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"invalid duration for node {node!r}")


def critical_path_seconds(
    node_duration: dict[str, float],
    edges: Sequence[tuple[str, str]],
    *,
    sink: str | None = None,
) -> float:
    """Longest-path length over a team dependency DAG (seconds)."""
    if not node_duration:
        return 0.0
    _validate_node_durations(node_duration)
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
    r = torch.as_tensor(rewards, dtype=torch.float32)
    lat = torch.as_tensor(critical_path_latencies, dtype=torch.float32)
    if r.numel() != lat.numel():
        raise ValueError("rewards and critical_path_latencies must match length")
    w = TEAM_LATENCY[effort] if weight is None else float(weight)
    return _guarded_shaped_rewards(r, [(w, lat)])