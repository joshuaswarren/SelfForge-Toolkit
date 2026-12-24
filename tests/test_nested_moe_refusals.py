"""The nested_moe refusals fire before a gradient or a Gram matrix sees bad input.

One test per refusal branch that no other test was reaching: the ending subset of
LayerStats.add, the zero-energy floor in remove_experts, the grouped-router walk in
moe_blocks, the ascending-pool check behind restrict_routing, the shared-shape check
in calibration_masks, and NestedOrder.from_json's model-size guard (WB #331, #333).
"""
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import nested_moe as nm  # noqa: E402
from test_nested_moe import E, FAMILIES, K, batch, tiny  # noqa: E402


def _zero_energy_stats():
    stats = nm.LayerStats(E)
    n = 2
    ids = torch.arange(K).expand(n, K)
    response = torch.ones(n, dtype=torch.bool)
    ending = response.clone()
    stats.add(torch.zeros(n, K, 8), ids, response, ending)
    return stats


def test_an_ending_outside_the_response_is_refused():
    stats = nm.LayerStats(E)
    n = 1
    ids = torch.arange(K).expand(n, K)
    response = torch.tensor([False])
    ending = torch.tensor([True])  # an ending the response does not cover
    with pytest.raises(ValueError, match="ending position must be a response position"):
        stats.add(torch.zeros(n, K, 8), ids, response, ending)


def test_removal_on_a_zero_energy_stats_is_refused():
    with pytest.raises(ValueError, match="no output energy"):
        nm.remove_experts(_zero_energy_stats(), 1)


def test_a_grouped_router_is_refused_by_the_walk():
    model = tiny(FAMILIES[0])
    for block in nm.moe_blocks(model):
        block.gate.num_group = 2
        break
    with pytest.raises(ValueError, match="picks expert groups first"):
        nm.moe_blocks(model)


def test_a_non_ascending_pool_is_refused():
    model = tiny(FAMILIES[0])
    layers = len(nm.moe_blocks(model))
    bad = [list(range(E - 1, -1, -1))] * layers  # descending: not a prefix of anything
    with pytest.raises(ValueError, match="a pool must be ascending ids"):
        with nm.restrict_routing(model, bad):
            pass


def test_calibration_masks_refuses_mismatched_shapes():
    ids = torch.tensor([[1, 2, 3, 4]])
    response = torch.ones(1, 1, dtype=torch.bool)  # [B, 1]: would broadcast over the row
    with pytest.raises(ValueError, match="share one"):
        nm.calibration_masks(ids, response, [4])


@pytest.mark.parametrize("bad", [True, -1, 2.9, 1 << 63])
def test_calibration_refuses_unrepresentable_or_noninteger_end_ids(bad):
    ids = torch.tensor([[1, 2, 3]])
    with pytest.raises(ValueError, match="end_ids must contain non-negative integer token IDs"):
        nm.calibration_masks(ids, torch.ones_like(ids), [bad])


@pytest.mark.parametrize("bad", [float("nan"), -1, 2])
@pytest.mark.parametrize("which", ["response", "attention_mask"])
def test_calibration_refuses_nonbinary_masks(bad, which):
    ids = torch.tensor([[1, 2, 3]])
    masks = {"response": torch.ones_like(ids), "attention_mask": torch.ones_like(ids)}
    masks[which] = torch.tensor([[1, bad, 1]])
    with pytest.raises(ValueError, match=rf"{which} must contain only 0 and 1"):
        nm.calibration_masks(ids, end_ids=[3], **masks)
    sampled, response, ending = nm.calibration_masks(ids, torch.ones_like(ids),
                                                     [3], attention_mask=torch.ones_like(ids), stride=1)
    assert sampled.tolist() == response.tolist() == [[True, True, True]]
    assert ending.tolist() == [[False, True, False]]


def test_from_json_refuses_another_models_size():
    model = tiny(FAMILIES[0])
    order = nm.order_model(model, [batch(), batch(3)], (E, 4))
    with pytest.raises(ValueError, match="not 99 of 99"):
        nm.NestedOrder.from_json(order.to_json(), layers=99, experts=99)


def test_from_json_roundtrip_still_agrees_with_the_model():
    model = tiny(FAMILIES[0])
    order = nm.order_model(model, [batch(), batch(3)], (E, 4))
    loaded = nm.NestedOrder.from_json(order.to_json(), layers=len(nm.moe_blocks(model)), experts=E)
    assert loaded == order
    assert json.loads(order.to_json())["schema"] == nm.ORDER_SCHEMA


def test_from_json_refuses_a_layer_that_names_an_expert_twice():
    text = json.dumps({
        "schema": nm.ORDER_SCHEMA,
        "budgets": [E, 2],
        "order": [[0, 0, 1, 2], [2, 1, 0, 3]],
        "removals": [],
    })
    with pytest.raises(ValueError, match="name each expert once"):
        nm.NestedOrder.from_json(text)
