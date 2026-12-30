#!/usr/bin/env python3
"""LoPA drafter recipe: Lookahead Parallel Decoding for SelfForge dLLM drafts.

Clean-room implementation of LoPA (arXiv:2512.16229) packaged as a drafter
training recipe alongside ``litetree_speculator_recipe.py``. LoPA attacks the
Token-Filling-Order problem in diffusion-LLM decoding: confidence-driven
filling only reaches 1–3 tokens per forward pass because the *order* in
which masked positions get committed determines how much future parallelism
the step unlocks.

Algorithm 1, decomposed into pure primitives:

  * ``anchor_fill_set`` — the anchor branch B0 fills every masked position
    whose model confidence clears ``anchor_confidence`` (the Eq.1 fill set).
  * ``spawn_lookahead_branches`` — top-k still-masked positions by
    confidence; each spawns a branch that commits that position.
  * ``branch_parallelism_potential`` — a branch's score: the confidence mass
    its commit unlocks among the positions that remain masked, i.e. the
    expected size of the NEXT step's anchor set. Branch selection arg-maxes
    this (ties break to the lowest branch index — deterministic).
  * ``lopa_step`` — one full step: anchor fill + best-branch commit, returning
    the updated mask. Bounded by ``max_fills_per_step``.

The recipe card (``LoPADrafterRecipe``) freezes the drafter-training knobs —
draft depth, capture, distillation temperature, budget — and validates them,
mirroring ``LiteTreeSpeculatorRecipe``.

Usage:

    python3 scripts/lopa_drafter_recipe.py --emit-json /tmp/lopa.json
    python3 scripts/lopa_drafter_recipe.py --demo-step

Tests: ``pytest tests/test_lopa_drafter_recipe.py``
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field

import torch

SCHEMA = "lopa-drafter-recipe/1"

DEFAULT_BRANCH_BUDGET = 4
DEFAULT_ANCHOR_CONFIDENCE = 0.9
DEFAULT_CONFIDENCE_FLOOR = 0.5
DEFAULT_MAX_FILLS_PER_STEP = 16
DEFAULT_DRAFT_NUM_LAYERS = 2
DEFAULT_DRAFT_HIDDEN = 1024
DEFAULT_DRAFT_PARAM_BUDGET = 250_000_000
DEFAULT_TEMPERATURE = 1.0
DEFAULT_LR = 5e-4
DEFAULT_TRAIN_STEPS = 20_000
DEFAULT_MEMORY_BUDGET_GIB = 17.0


# ---------------------------------------------------------------------------
# LoPA primitives (Algorithm 1, arXiv:2512.16229)
# ---------------------------------------------------------------------------


def _check_confidence(confidence: torch.Tensor, mask: torch.BoolTensor) -> None:
    if confidence.shape != mask.shape:
        raise ValueError(
            f"confidence {tuple(confidence.shape)} and mask {tuple(mask.shape)} must share shape"
        )
    if mask.dtype != torch.bool:
        raise ValueError("mask must be bool — True marks a still-unfilled position")
    if not torch.isfinite(confidence).all():
        raise ValueError("confidence must be finite")
    if (confidence < 0).any() or (confidence > 1).any():
        raise ValueError("confidence must lie in [0, 1]")


def anchor_fill_set(
    confidence: torch.Tensor,
    mask: torch.BoolTensor,
    threshold: float = DEFAULT_ANCHOR_CONFIDENCE,
) -> torch.BoolTensor:
    """Eq.1 anchor fills: masked positions whose confidence clears the threshold."""
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"anchor threshold must lie in [0, 1], got {threshold}")
    _check_confidence(confidence, mask)
    return mask & (confidence >= threshold)


def spawn_lookahead_branches(
    confidence: torch.Tensor,
    mask: torch.BoolTensor,
    anchors: torch.BoolTensor,
    k: int,
) -> torch.Tensor:
    """Top-k unfilled masked positions by confidence → branch commit positions.

    Returns ``[batch, m]`` position indices (m <= k when fewer remain) with
    per-row ordering by descending confidence; batch rows are independent.
    """
    if k < 1:
        raise ValueError(f"branch budget k must be >= 1, got {k}")
    _check_confidence(confidence, mask)
    if anchors.shape != mask.shape or anchors.dtype != torch.bool:
        raise ValueError("anchors must be a bool tensor shaped like mask")
    if (anchors & ~mask).any():
        raise ValueError("anchors may only fill masked positions")
    remaining = mask & ~anchors
    scores = confidence.masked_fill(~remaining, float("-inf"))
    m = min(k, int(remaining.sum(dim=-1).max().item()))
    if m == 0:
        return torch.empty(confidence.shape[0], 0, dtype=torch.long)
    return scores.topk(m, dim=-1).indices


def branch_parallelism_potential(
    confidence: torch.Tensor,
    mask: torch.BoolTensor,
    commits: torch.BoolTensor,
    threshold: float,
) -> torch.Tensor:
    """A branch's future-parallelism score: confidence mass it unlocks.

    Given the mask *after* the branch's commit (``commits`` marked filled),
    the score is the sum of confidences over positions still masked and at
    or above ``threshold`` — a soft count of how large the next anchor set
    would be. Soft rather than hard counting keeps the score differentiable
    for distillation into the drafter's confidence head.
    """
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must lie in [0, 1], got {threshold}")
    _check_confidence(confidence, mask)
    if commits.shape != mask.shape or commits.dtype != torch.bool:
        raise ValueError("commits must be a bool tensor shaped like mask")
    if (commits & ~mask).any():
        raise ValueError("commits may only fill masked positions")
    remaining = mask & ~commits
    eligible = remaining & (confidence >= threshold)
    return (confidence * eligible.float()).sum(dim=-1)


def select_branch(potentials: torch.Tensor) -> int:
    """Argmax over branch scores, ties to the lowest index — deterministic."""
    if potentials.ndim != 1 or potentials.numel() == 0:
        raise ValueError("potentials must be a non-empty 1-D tensor")
    if not torch.isfinite(potentials).all():
        raise ValueError("potentials must be finite")
    return int(potentials.argmax().item())


def lopa_step(
    confidence: torch.Tensor,
    mask: torch.BoolTensor,
    *,
    k: int = DEFAULT_BRANCH_BUDGET,
    anchor_threshold: float = DEFAULT_ANCHOR_CONFIDENCE,
    floor: float = DEFAULT_CONFIDENCE_FLOOR,
    max_fills: int = DEFAULT_MAX_FILLS_PER_STEP,
) -> tuple[torch.BoolTensor, dict[str, int]]:
    """One LoPA decode step. Returns (updated mask, step stats).

    Anchor fills + single best-branch commit per batch row. If nothing
    clears ``floor`` the step fills nothing and reports ``stall`` — the
    caller must then fall back to single-token decoding rather than commit
    low-confidence positions.
    """
    if max_fills < 1:
        raise ValueError(f"max_fills must be >= 1, got {max_fills}")
    anchors = anchor_fill_set(confidence, mask, anchor_threshold)
    fills = anchors.clone()
    committed = 0
    if not anchors.any():
        # No confident anchor: spawn branches so the step still makes progress.
        anchors = anchor_fill_set(confidence, mask, floor)
        fills = anchors.clone()
    commits = spawn_lookahead_branches(confidence, mask, fills, k)
    if commits.shape[1] > 0:
        # Score each candidate branch by what its commit unlocks next.
        best = []
        for b in range(commits.shape[0]):
            row_scores = []
            for pos in commits[b]:
                c = torch.zeros_like(mask[b])
                c[pos] = True
                row_scores.append(
                    branch_parallelism_potential(
                        confidence[b : b + 1], mask[b : b + 1], fills[b : b + 1] | c, floor
                    ).item()
                    + float(confidence[b, pos].item())
                )
            best.append(commits[b, select_branch(torch.tensor(row_scores))])
        for b, pos in enumerate(best):
            if mask[b, pos] and not fills[b, pos]:
                fills[b, pos] = True
                committed += 1
    # Bound the step: keep the highest-confidence fills up to max_fills.
    over = int(fills.sum().item()) - max_fills * fills.shape[0]
    if over > 0:
        ranked = confidence.masked_fill(~fills, float("-inf"))
        keep = ranked.topk(max_fills, dim=-1).indices
        bounded = torch.zeros_like(fills)
        bounded.scatter_(-1, keep, True)
        bounded &= fills
        fills = bounded
    new_mask = mask & ~fills
    stats = {
        "anchor_fills": int(anchors.sum().item()),
        "branch_commits": committed,
        "filled": int((mask & ~new_mask).sum().item()),
        "stall": int(not fills.any()),
    }
    return new_mask, stats


# ---------------------------------------------------------------------------
# Drafter recipe card
# ---------------------------------------------------------------------------


@dataclass
class LoPADrafterRecipe:
    """SelfForge-facing LoPA drafter training card (Workbook #16288)."""

    verifier: str = "joshuaswarren/SelfForge-D2F-Gen8"
    draft_num_layers: int = DEFAULT_DRAFT_NUM_LAYERS
    draft_hidden: int = DEFAULT_DRAFT_HIDDEN
    draft_param_budget: int = DEFAULT_DRAFT_PARAM_BUDGET
    branch_budget: int = DEFAULT_BRANCH_BUDGET
    anchor_confidence: float = DEFAULT_ANCHOR_CONFIDENCE
    confidence_floor: float = DEFAULT_CONFIDENCE_FLOOR
    max_fills_per_step: int = DEFAULT_MAX_FILLS_PER_STEP
    temperature: float = DEFAULT_TEMPERATURE
    distill_objective: str = "forward-kl"  # p_teacher || q_drafter, T-scaled
    train_steps: int = DEFAULT_TRAIN_STEPS
    lr: float = DEFAULT_LR
    memory_budget_gib: float = DEFAULT_MEMORY_BUDGET_GIB
    batch_seqs: int = 32
    seq_len: int = 2048
    seed: int = 42
    extra: dict = field(default_factory=dict)
    schema: str = SCHEMA

    def validate(self) -> None:
        if self.draft_num_layers < 1:
            raise ValueError("draft_num_layers must be >= 1")
        if self.draft_hidden < 1:
            raise ValueError("draft_hidden must be >= 1")
        if self.draft_param_budget < 1:
            raise ValueError("draft_param_budget must be >= 1")
        if self.branch_budget < 1:
            raise ValueError(f"branch_budget must be >= 1, got {self.branch_budget}")
        if not (0.0 <= self.confidence_floor <= self.anchor_confidence <= 1.0):
            raise ValueError(
                f"need 0 <= floor <= anchor <= 1, got floor={self.confidence_floor} "
                f"anchor={self.anchor_confidence}"
            )
        if self.max_fills_per_step < 1:
            raise ValueError("max_fills_per_step must be >= 1")
        if not (0.0 < self.temperature <= 4.0):
            raise ValueError(f"temperature must lie in (0, 4], got {self.temperature}")
        if self.distill_objective not in {"forward-kl", "reverse-kl", "jsd"}:
            raise ValueError(
                f"distill_objective must be forward-kl|reverse-kl|jsd, got {self.distill_objective!r}"
            )
        if self.train_steps < 1 or self.lr <= 0.0:
            raise ValueError("train_steps must be >= 1 and lr > 0")
        if self.memory_budget_gib <= 0.0:
            raise ValueError("memory_budget_gib must be positive")
        if self.batch_seqs < 1 or self.seq_len < 2:
            raise ValueError("batch_seqs >= 1 and seq_len >= 2 required")


def recipe_presets() -> dict[str, LoPADrafterRecipe]:
    return {
        "d2f-gen8-spark": LoPADrafterRecipe(),
        "d2f-gen8-mac": LoPADrafterRecipe(
            draft_num_layers=1,
            draft_param_budget=120_000_000,
            branch_budget=2,
            max_fills_per_step=8,
            memory_budget_gib=8.0,
            batch_seqs=8,
        ),
    }


def build_recipe(preset: str = "d2f-gen8-spark") -> LoPADrafterRecipe:
    presets = recipe_presets()
    if preset not in presets:
        raise ValueError(f"unknown preset {preset!r}; choose from {sorted(presets)}")
    recipe = presets[preset]
    recipe.validate()
    return recipe


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--preset", default="d2f-gen8-spark", choices=sorted(recipe_presets()))
    ap.add_argument("--emit-json", type=str, default=None)
    ap.add_argument("--demo-step", action="store_true")
    args = ap.parse_args()

    recipe = build_recipe(args.preset)
    if args.emit_json:
        from pathlib import Path

        Path(args.emit_json).write_text(json.dumps(asdict(recipe), indent=2) + "\n")
    if args.demo_step:
        torch.manual_seed(0)
        conf = torch.rand(1, 12)
        mask = torch.ones(1, 12, dtype=torch.bool)
        mask[0, :3] = False  # prefix already committed
        new_mask, stats = lopa_step(conf, mask)
        print(json.dumps({"mask_after": new_mask.tolist(), "stats": stats}, indent=2))
    if not args.emit_json and not args.demo_step:
        print(json.dumps(asdict(recipe), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
