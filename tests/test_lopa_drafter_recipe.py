"""Tests for scripts/lopa_drafter_recipe.py: LoPA primitives + recipe card.

Dispatch gates: the recipe config validates (bounds on every knob), and the
Algorithm-1 primitives behave — anchor fills only confident masked
positions, branches spawn from the top-k remainder, and the parallelism
score rewards commits that unlock more future fills.
"""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import lopa_drafter_recipe as lopa


def _conf(vals):
    return torch.tensor([vals], dtype=torch.float32)


def _mask(n, filled=()):
    m = torch.ones(1, n, dtype=torch.bool)
    for i in filled:
        m[0, i] = False
    return m


# ---------------------------------------------------------------------------
# Anchor fill set (Eq. 1)
# ---------------------------------------------------------------------------


def test_anchor_fills_only_confident_masked_positions():
    conf = _conf([0.95, 0.5, 0.99, 0.3])
    mask = _mask(4)
    anchors = lopa.anchor_fill_set(conf, mask, 0.9)
    assert anchors.tolist() == [[True, False, True, False]]


def test_anchor_never_fills_unmasked_position():
    conf = _conf([0.99, 0.99])
    mask = _mask(2, filled=(0,))
    anchors = lopa.anchor_fill_set(conf, mask, 0.5)
    assert anchors.tolist() == [[False, True]]


@pytest.mark.parametrize("bad", [-0.1, 1.1])
def test_anchor_threshold_bounds(bad):
    with pytest.raises(ValueError):
        lopa.anchor_fill_set(_conf([0.5]), _mask(1), bad)


def test_confidence_must_be_unit_interval_and_finite():
    with pytest.raises(ValueError):
        lopa.anchor_fill_set(_conf([1.5]), _mask(1), 0.9)
    with pytest.raises(ValueError):
        lopa.anchor_fill_set(_conf([float("nan")]), _mask(1), 0.9)


# ---------------------------------------------------------------------------
# Lookahead branch spawning
# ---------------------------------------------------------------------------


def test_branches_pick_top_k_remaining_by_confidence():
    conf = _conf([0.95, 0.6, 0.7, 0.4])
    mask = _mask(4)
    anchors = lopa.anchor_fill_set(conf, mask, 0.9)  # pos 0 anchored
    branches = lopa.spawn_lookahead_branches(conf, mask, anchors, 2)
    assert branches.shape == (1, 2)
    assert branches.tolist() == [[2, 1]]  # 0.7 then 0.6, anchors excluded


def test_branches_shrink_when_fewer_than_k_remain():
    conf = _conf([0.6, 0.5])
    mask = _mask(2)
    branches = lopa.spawn_lookahead_branches(conf, mask, torch.zeros_like(mask), 4)
    assert branches.shape == (1, 2)


def test_branches_empty_when_nothing_remains():
    conf = _conf([0.6])
    mask = _mask(1, filled=(0,))
    branches = lopa.spawn_lookahead_branches(conf, mask, torch.zeros_like(mask), 2)
    assert branches.shape == (1, 0)


def test_branch_args_validated():
    conf, mask = _conf([0.5]), _mask(1, filled=(0,))  # pos 0 already unmasked
    with pytest.raises(ValueError):
        lopa.spawn_lookahead_branches(conf, mask, torch.zeros_like(mask), 0)
    anchors_outside = torch.zeros_like(mask)
    anchors_outside[0, 0] = True  # anchors may only fill masked positions
    with pytest.raises(ValueError):
        lopa.spawn_lookahead_branches(conf, mask, anchors_outside, 1)


# ---------------------------------------------------------------------------
# Branch potential + selection
# ---------------------------------------------------------------------------


def test_potential_counts_confidence_mass_above_threshold():
    conf = _conf([0.8, 0.6, 0.3])
    mask = _mask(3)
    commits = torch.zeros_like(mask)
    commits[0, 0] = True
    # Remaining masked & >= 0.5: only pos 1 → score 0.6
    score = lopa.branch_parallelism_potential(conf, mask, commits, 0.5)
    assert score.item() == pytest.approx(0.6)


def test_commits_outside_mask_rejected():
    conf, mask = _conf([0.9]), _mask(1, filled=(0,))
    commits = torch.zeros_like(mask)
    commits[0, 0] = True
    with pytest.raises(ValueError):
        lopa.branch_parallelism_potential(conf, mask, commits, 0.5)


def test_select_branch_argmax_with_lowest_index_tiebreak():
    assert lopa.select_branch(torch.tensor([0.5, 0.9, 0.1])) == 1
    assert lopa.select_branch(torch.tensor([0.9, 0.9, 0.1])) == 0
    with pytest.raises(ValueError):
        lopa.select_branch(torch.tensor([]))
    with pytest.raises(ValueError):
        lopa.select_branch(torch.tensor([float("inf")]))


# ---------------------------------------------------------------------------
# Full step
# ---------------------------------------------------------------------------


def test_step_commits_anchor_and_branch_and_shrinks_mask():
    torch.manual_seed(0)
    conf = _conf([0.95, 0.6, 0.55, 0.99])
    mask = _mask(4)
    new_mask, stats = lopa.lopa_step(conf, mask, k=2)
    assert stats["anchor_fills"] == 2
    assert stats["branch_commits"] == 1
    assert stats["filled"] == 3
    assert int(new_mask.sum()) == 1


def test_step_falls_back_to_best_branch_below_floor():
    conf = _conf([0.1, 0.2])
    mask = _mask(2)
    new_mask, stats = lopa.lopa_step(conf, mask, anchor_threshold=0.9, floor=0.5, k=2)
    # Nothing clears floor → no anchors; the step still commits the single
    # best branch position so decoding keeps moving.
    assert stats["anchor_fills"] == 0
    assert stats["filled"] == 1
    assert stats["stall"] == 0
    assert int(new_mask.sum()) == 1


def test_step_stall_only_when_mask_empty():
    conf = _conf([0.1])
    mask = _mask(1, filled=(0,))
    new_mask, stats = lopa.lopa_step(conf, mask, k=1)
    assert stats["stall"] == 1
    assert stats["filled"] == 0


def test_step_respects_max_fills_bound():
    conf = _conf([0.99, 0.98, 0.97, 0.96])
    mask = _mask(4)
    new_mask, stats = lopa.lopa_step(conf, mask, k=1, max_fills=2)
    assert stats["filled"] == 2
    assert int(new_mask.sum()) == 2


def test_step_is_deterministic():
    torch.manual_seed(7)
    conf = torch.rand(2, 16)
    mask = torch.ones(2, 16, dtype=torch.bool)
    a, _ = lopa.lopa_step(conf, mask, k=3)
    b, _ = lopa.lopa_step(conf, mask, k=3)
    assert torch.equal(a, b)


def test_step_rejects_degenerate_args():
    with pytest.raises(ValueError):
        lopa.lopa_step(_conf([0.9]), _mask(1), max_fills=0)
    with pytest.raises(ValueError):
        lopa.lopa_step(_conf([0.9]), _mask(1), k=0)


# ---------------------------------------------------------------------------
# Recipe card validation
# ---------------------------------------------------------------------------


def test_default_recipe_and_presets_validate():
    lopa.build_recipe()
    for name in lopa.recipe_presets():
        lopa.build_recipe(name)


def test_unknown_preset_rejected():
    with pytest.raises(ValueError):
        lopa.build_recipe("nope")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"branch_budget": 0},
        {"anchor_confidence": 0.4, "confidence_floor": 0.6},  # floor above anchor
        {"anchor_confidence": 1.1},
        {"confidence_floor": -0.1},
        {"max_fills_per_step": 0},
        {"temperature": 0.0},
        {"temperature": 5.0},
        {"distill_objective": "cosine"},
        {"draft_num_layers": 0},
        {"draft_param_budget": 0},
        {"lr": 0.0},
        {"train_steps": 0},
        {"memory_budget_gib": 0.0},
        {"seq_len": 1},
    ],
)
def test_recipe_rejects_invalid_fields(kwargs):
    with pytest.raises(ValueError):
        lopa.LoPADrafterRecipe(**kwargs).validate()


def test_recipe_roundtrips_through_json():
    import dataclasses
    import json

    recipe = lopa.build_recipe("d2f-gen8-mac")
    blob = json.loads(json.dumps(dataclasses.asdict(recipe)))
    assert blob["schema"] == lopa.SCHEMA
    assert blob["branch_budget"] == 2
    assert blob["memory_budget_gib"] == 8.0
