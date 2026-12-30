"""Gen-7 kernel LoRA hooks (Workbook #193), one problem per GSPO group.

Adapted from Sudhendra/infer-climb 3f61162 (Copyright 2026 infer-climb
contributors, Apache-2.0, see data/apache-2.0.txt). Toolkit changes: strict
preflight, sparse rewards and sequence ratios. PBA: arXiv:2607.20543 §6,
via Sudhendra/pretrain-index eba0034 (CC0-1.0).
"""

from __future__ import annotations

import hashlib
import math
import random
import re
import statistics
from itertools import chain, zip_longest

import torch


class ContaminationFirewall:
    """One registry for held-out and training rows, including within-split duplicates."""

    LICENSES = {"Apache-2.0", "CC0-1.0", "CC-BY-4.0", "MIT", "BSD-2-Clause", "BSD-3-Clause"}

    def __init__(self):
        self.seen = set()

    def check(self, row):
        if not isinstance(row, dict) or not all(
            isinstance(row.get(k), str) and row[k].strip()
            for k in ("task_id", "name", "baseline_code", "license")
        ):
            raise ValueError("required: task_id, name, baseline_code, license")
        if row["license"] not in self.LICENSES:
            raise ValueError(f"unapproved license for {row['task_id']}")
        name = re.sub(r"^\d+_", "", row["name"].strip().casefold())
        name = re.sub(r"[^a-z0-9]+", "_", name).strip("_")
        digest = hashlib.sha256(" ".join(row["baseline_code"].split()).encode()).hexdigest()
        if not name or row.get("baseline_sha256", digest) != digest:
            raise ValueError("invalid name or mismatched normalized baseline_sha256")
        keys = {("task_id", row["task_id"].strip()), ("name", name), ("baseline_sha256", digest)}
        if matches := keys & self.seen:
            raise ValueError(f"duplicate {sorted(matches)}")
        self.seen.update(keys)


def validate(cfg):
    """The ``kernel_gspo`` section of the Gen-7 config."""
    if not isinstance(cfg, dict):
        raise ValueError("kernel_gspo must be a mapping")
    if type(cfg.get("steps")) is not int or not 8 <= cfg["steps"] <= 12:
        raise ValueError("LoRA GSPO requires 8–12 optimizer steps")


def rollout_plan(tasks, heldout, *, steps=10, seed=14189):
    """Preflight before scheduling; each optimizer step sees four bare and four +KB samples."""
    validate({"steps": steps})
    if not tasks or not heldout:
        raise ValueError("require both training and held-out tasks")
    firewall = ContaminationFirewall()
    for row in chain(heldout, tasks):
        firewall.check(row)
    if not all(isinstance(t.get("kb"), str) and t["kb"].strip() for t in tasks):
        raise ValueError("missing training knowledge base context")
    rng = random.Random(seed)
    ids = sorted(t["task_id"] for t in tasks)
    rng.shuffle(ids)
    return [
        {"task_id": ids[i % len(ids)], "arms": rng.sample(["bare", "kb"] * 4, 8)} for i in range(steps)
    ]


def turn_returns(rewards, gamma=0.4):
    """None is a credit boundary, not a zero-reward sample."""
    if not 0 <= gamma <= 1:
        raise ValueError("invalid discount")
    out = list(rewards)
    future = 0.0
    for t in reversed(range(len(out))):
        r = out[t]
        if r is None:
            future = 0.0
            continue
        if not math.isfinite(r):
            raise ValueError("nonfinite reward")
        out[t] = r if r < 0 else r + gamma * future
        future = max(0.0, out[t])
    return out


def turn_advantages(rewards, *, std_floor=0.25, adv_clip=3.0):
    """Normalize across trajectories at the same turn; omit empty/flat groups."""
    if not (0 < std_floor < math.inf and 0 < adv_clip < math.inf):
        raise ValueError("expected finite positive floor and clip")
    adv = {}
    for t, column in enumerate(zip_longest(*map(turn_returns, rewards))):
        valid = {i: v for i, v in enumerate(column) if v is not None}
        if len(valid) < 2 or (std := statistics.pstdev(valid.values())) < 1e-6:
            continue
        mean = statistics.fmean(valid.values())
        for i, v in valid.items():
            raw = (v - mean) / max(std_floor, std)
            adv[i, t] = max(-adv_clip, min(adv_clip, raw))
    return adv


def pass_at_k(n: int, correct: int, k: int) -> float:
    """Unbiased per-problem estimator. Count verified samples only, never infra errors."""
    if not 0 <= correct <= n or not 1 <= k <= n:
        raise ValueError("invalid sample counts")
    total = math.comb(n, k)
    return (total - math.comb(n - correct, k)) / total


def _anchor(base_passes, base_logp, shape):
    if base_passes is None:
        return False
    if not base_passes or not all(type(v) is bool for v in base_passes):
        raise ValueError("expected frozen-base pass flags for this problem")
    anchor = pass_at_k(len(base_passes), sum(base_passes), 1) < 0.10
    if anchor and (base_logp is None or base_logp.shape != shape):
        raise ValueError("PBA needs matching frozen-base log-probs")
    return anchor


def _validate_group(logp, old_logp, mask, rewards, clip):
    if not 0 < clip < 1:
        raise ValueError("clip must be in (0, 1)")
    if (
        logp.ndim != 3
        or logp.shape != mask.shape
        or mask.dtype != torch.bool
        or old_logp.shape != logp.shape
        or len(rewards) != len(logp)
        or any(len(row) > logp.size(1) for row in rewards)
    ):
        raise ValueError("expected matching trajectory, turn and token dimensions")


def _sequence_loss(delta, counts, valid, adv, clip):
    if not adv:
        return None
    active = [idx in adv for idx in valid]
    a = delta.new_tensor([adv[idx] for idx in valid if idx in adv])
    ratio = (-delta.sum(-1) / counts)[active].exp()
    return -torch.minimum(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a).mean()


def gspo_loss(logp, old_logp, mask, rewards, *, base_passes=None, base_logp=None, clip=0.2):
    """[trajectory, turn, token] log-probs for one task. None means skip the optimizer step.

    Optional PBA uses *only* frozen-base outcomes. Below the threshold replace
    sharpening with sampled KL(policy || frozen base), including flat groups.
    """
    _validate_group(logp, old_logp, mask, rewards, clip)
    anchor = _anchor(base_passes, base_logp, logp.shape)
    adv = turn_advantages(rewards)
    valid = [(i, t) for i, row in enumerate(rewards) for t, r in enumerate(row) if r is not None]
    if not valid:
        return None
    indices = tuple(zip(*valid))
    keep = mask[indices]
    counts = keep.sum(-1)
    if (counts == 0).any():
        raise ValueError("scored turn without generated tokens")
    frozen = base_logp if anchor else old_logp
    delta = (frozen.detach()[indices].float() - logp[indices].float()).masked_fill(~keep, 0)
    if anchor:
        loss = ((delta.expm1() - delta).sum(-1) / counts).mean()
    else:
        loss = _sequence_loss(delta, counts, valid, adv, clip)
    if loss is not None and not torch.isfinite(loss):
        raise ValueError("nonfinite loss")
    return loss
