"""Nested-MoE next to the rest of the toolkit, and the inputs it used to take without a word (WB #333).

The first half is the wiring: an order has to reach the run that trains it, the pair of backward
passes has to refuse before it writes a gradient, and the module has to work with an Embedding Skip
Connection (WB #330) and under the Gen-7 Qwen4 LoRA (WB #331) attached to the same model.
"""
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import esc_skip as es  # noqa: E402
import gen7_qwen4 as qwen  # noqa: E402
import nested_moe as nm  # noqa: E402
from gen7_dryrun import load_config  # noqa: E402
from test_esc_skip import build_qwen4  # noqa: E402
from torch.overrides import TorchFunctionMode  # noqa: E402
from test_nested_moe import E, FAMILIES, K, THINK_END, TURN_END, batch, loss_fn, outputs, some_pools, stats_of, tiny  # noqa: E402


# ---- the order reaches another process -----------------------------------------------------

@pytest.mark.parametrize("family", FAMILIES)
def test_an_order_written_as_json_routes_the_same_model(family):
    model, data = tiny(family), [batch(), batch(3)]
    order = nm.order_model(model, data, (E, 6, 4))
    text = order.to_json()
    assert json.loads(text)["schema"] == nm.ORDER_SCHEMA
    loaded = nm.NestedOrder.from_json(text, layers=len(nm.moe_blocks(model)), experts=E)
    assert loaded == order  # budgets, order and the receipt of every removal
    inputs = data[0][0]
    for budget in order.budgets:
        with nm.restrict_routing(model, order.pools(budget)):
            want = model(**inputs).logits
        with nm.restrict_routing(model, loaded.pools(budget)):
            assert torch.equal(model(**inputs).logits, want)


def _order_record(**change):
    order = nm.order_experts(lambda pools: [stats_of(*outputs(seed)) for seed in (1, 2)], layers=2, experts=E,
                             budgets=(E, 4), top_k=K)
    return json.dumps({**json.loads(order.to_json()), **change})


@pytest.mark.parametrize("change, reason", [
    ({"schema": "selfforge-nested-order/0"}, "not a selfforge-nested-order/1 record"),
    ({"order": [[0, 1, 2, 3, 4, 5, 6, 6], list(range(E))]}, "each expert once"),      # 7 is gone, 6 twice
    ({"order": [list(range(E)), list(range(E - 1))]}, "each expert once"),            # layers disagree
    ({"order": [[True, *range(1, E)], list(range(E))]}, "list of expert ids"),        # true == 1 in Python
    ({"order": [list(map(float, range(E)))] * 2}, "list of expert ids"),
    ({"order": []}, "list of expert ids"),
    ({"order": {"0": list(range(E))}}, "list of expert ids"),
    ({"budgets": [4, E]}, "budgets must fall"),
    ({"budgets": [E, 4, 4]}, "budgets must fall"),
    ({"budgets": [E]}, "budgets must fall"),
    ({"budgets": [E - 1, 4]}, "budgets must fall"),
    ({"budgets": [E, 0]}, "budgets must fall"),
    ({"budgets": "8,4"}, "list of whole numbers"),
    ({"removals": [[{"expert": 1}]]}, "malformed removals"),
    ({"removals": 3}, "malformed removals"),
], ids=lambda value: None if isinstance(value, str) else json.dumps(value)[:38])
def test_a_damaged_order_file_is_refused(change, reason):
    with pytest.raises(ValueError, match=reason):
        nm.NestedOrder.from_json(_order_record(**change))


@pytest.mark.parametrize("field,value", [
    ("expert", -1),
    ("cost", float("nan")),
    ("r_ending", float("inf")),
    ("r_response", "0.8"),
    ("fallback", 0),
])
def test_a_corrupt_removal_receipt_is_refused(field, value):
    data = json.loads(_order_record())
    data["removals"][0][0][field] = value
    with pytest.raises(ValueError, match="malformed removals"):
        nm.NestedOrder.from_json(json.dumps(data))


def test_removal_receipts_are_optional_but_cannot_be_partial():
    data = json.loads(_order_record())
    data["removals"][0].pop()
    with pytest.raises(ValueError, match="malformed removals"):
        nm.NestedOrder.from_json(json.dumps(data))
    del data["removals"]
    assert nm.NestedOrder.from_json(json.dumps(data)).pools(4) == nm.NestedOrder.from_json(_order_record()).pools(4)


def test_an_order_for_another_model_is_refused():
    text = _order_record()
    assert nm.NestedOrder.from_json(text).budgets == (E, 4)
    assert nm.NestedOrder.from_json(text, layers=2, experts=E).pools(4) == nm.NestedOrder.from_json(text).pools(4)
    for other in ({"layers": 3}, {"experts": 16}, {"layers": 2, "experts": 4}):
        with pytest.raises(ValueError, match="the order is for 2 layers of 8 experts"):
            nm.NestedOrder.from_json(text, **other)
    for not_a_record in ("[]", "null", '"order"'):
        with pytest.raises(ValueError, match="not a selfforge-nested-order/1 record"):
            nm.NestedOrder.from_json(not_a_record)
    with pytest.raises(ValueError):
        nm.NestedOrder.from_json("{")


# ---- a refusal writes no gradient ----------------------------------------------------------

def _no_gradient(model):
    return all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("family", FAMILIES)
def test_the_pair_refuses_before_its_first_backward(family):
    """The mask was looked at only when the second backward started. By then the smaller budget's
    half gradient was in ``.grad`` of the router and the dense layers, for the optimizer to step on."""
    model, (inputs, _) = tiny(family), batch()
    large = some_pools(model, 6)
    small = [pool[:3] for pool in large]
    blocks = nm.moe_blocks(model)
    for block in blocks:
        block.experts.requires_grad_(False)
    with pytest.raises(ValueError, match="nothing to mask"):
        nm.paired_backward(model, small, large, loss_fn(inputs))
    assert _no_gradient(model)

    for block in blocks:
        block.experts.requires_grad_(True)
    blocks[-1].experts.register_parameter("lora_A", torch.nn.Parameter(torch.zeros(4, 16)))
    with pytest.raises(ValueError, match="no row per expert"):
        nm.paired_backward(model, small, large, loss_fn(inputs))
    assert _no_gradient(model)
    assert all(not p._backward_hooks for block in blocks for p in block.experts.parameters())

    del blocks[-1].experts.lora_A
    nm.paired_backward(model, small, large, loss_fn(inputs))
    assert not _no_gradient(model)


@pytest.mark.parametrize("bad", [
    lambda pool: pool[::-1],  # a slice of `order.order`, which `order.pools(budget)` sorts
    lambda pool: [*pool, E],
    lambda pool: [-1, *pool],
    lambda pool: [*pool, pool[-1]],
], ids=["not-ascending", "past-the-experts", "negative", "twice"])
def test_a_bad_large_pool_is_refused_before_the_first_backward(bad):
    """Each of these holds the small pool, so the subset check passes. Only the second budget's routing
    refused them, with the first budget's half gradient in the parameters and no word about it."""
    model, (inputs, _) = tiny(FAMILIES[0]), batch()
    large = some_pools(model, 6)
    small = [pool[:3] for pool in large]
    with pytest.raises(ValueError, match="ascending ids"):
        nm.paired_backward(model, small, [*large[:-1], bad(large[-1])], loss_fn(inputs))
    assert _no_gradient(model)


@pytest.mark.parametrize("bad", [[], [0, 1, E], [-1, 0, 1]], ids=["empty", "past-the-experts", "negative"])
def test_the_mask_refuses_experts_the_model_does_not_have(bad):
    """-1 masked the last expert. The other two failed inside the backward, with some gradients written."""
    model, (inputs, _) = tiny(FAMILIES[0]), batch()
    pools = [*some_pools(model, 3)[:-1], bad]
    with pytest.raises(ValueError, match="ascending ids"):
        with nm.mask_shared_experts(model, pools):
            loss_fn(inputs)(model).backward()
    assert _no_gradient(model)
    assert all(not p._backward_hooks for block in nm.moe_blocks(model) for p in block.experts.parameters())


def test_a_second_loss_that_is_not_finite_says_a_half_gradient_is_left():
    """The first budget has stepped back already, and undoing it would need a copy of every gradient. A
    caller that skips the batch and goes on would add the next pair to that half."""
    model, (inputs, _) = tiny(FAMILIES[0]), batch()
    large = some_pools(model, 6)
    small = [pool[:3] for pool in large]
    real, calls = loss_fn(inputs), []

    def bad_from(call):
        def loss(m):
            calls.append(None)
            return real(m) * (float("nan") if len(calls) >= call else 1.0)
        calls.clear()
        return loss

    with pytest.raises(ValueError, match="not finite: nan$"):
        nm.paired_backward(model, small, large, bad_from(1))
    assert _no_gradient(model)
    with pytest.raises(ValueError, match=r"half gradient is already in \.grad, so call zero_grad"):
        nm.paired_backward(model, small, large, bad_from(2))
    assert not _no_gradient(model)
    assert all(not p._backward_hooks for block in nm.moe_blocks(model) for p in block.experts.parameters())


def test_the_statistics_reach_the_cpu_before_float64():
    """Metal has no float64, so ``.double()`` on an MPS tensor raises. This stands in for the device: it
    refuses ``.double()`` on any tensor that did not come out of ``.cpu()``."""
    class NoFloat64(TorchFunctionMode):
        def __init__(self):
            super().__init__()
            self.on_cpu = []

        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is torch.Tensor.double and not any(args[0] is t for t in self.on_cpu):
                raise TypeError("Cannot convert a MPS Tensor to float64 dtype")
            out = func(*args, **(kwargs or {}))
            if func is torch.Tensor.cpu:
                self.on_cpu.append(out)
            return out

    want = stats_of(*outputs())
    with NoFloat64():
        got = stats_of(*outputs())
    assert got.all.dtype == torch.float64 and torch.equal(got.all, want.all) and torch.equal(got.ending, want.ending)


# ---- inputs that were taken without a word --------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.int64, torch.int32, torch.uint8, torch.float32])
def test_masks_of_zeros_and_ones_are_refused(dtype):
    """To an index, an int64 mask is a list of rows: it counted tokens 0 and 1 over and over, and the floor
    was then judged on those two tokens."""
    values, ids, response, ending = outputs()
    for masks in ((response.to(dtype), ending), (response, ending.to(dtype))):
        stats = nm.LayerStats(E)
        with pytest.raises(ValueError, match="bool"):
            stats.add(values, ids, *masks)
        assert not stats.all.any()

    model, (inputs, masks) = tiny(FAMILIES[0]).eval(), batch()
    pools = [list(range(E)) for _ in nm.moe_blocks(model)]
    for which in range(3):
        damaged = tuple(m.to(dtype) if i == which else m for i, m in enumerate(masks))
        with pytest.raises(ValueError, match="bool"):
            nm.collect_stats(model, [(inputs, damaged)], pools)


def test_calibration_masks_refuse_a_grid_or_a_mask_nobody_asked_for():
    ids = torch.tensor([[7, 7, 9, 9, 9, THINK_END, 8, 8, TURN_END, 0]])
    response = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 1, 0]])
    ends = (THINK_END, TURN_END)
    assert nm.calibration_masks(ids, response, ends, stride=1)[2][0].nonzero().flatten().tolist() == [4, 7]
    for stride in (0, -2, 1.5, True, None, "4"):  # 0 divided by zero; -2 and 1.5 sampled some other grid
        with pytest.raises(ValueError, match="stride must be a whole number"):
            nm.calibration_masks(ids, response, ends, stride=stride)
    # A [B, 1] or [S] mask broadcasts: every token of the row became a response token.
    for wrong in (torch.ones(1, 1), response[0], response[:, :-1], response.T):
        with pytest.raises(ValueError, match=r"share one \[B, S\] shape"):
            nm.calibration_masks(ids, wrong, ends)
    with pytest.raises(ValueError, match=r"share one \[B, S\] shape"):
        nm.calibration_masks(ids, response, ends, attention_mask=torch.ones(1, 9))
    with pytest.raises(ValueError, match=r"share one \[B, S\] shape"):
        nm.calibration_masks(ids[0], response[0], ends)
    # Without end ids no position is an ending, and the order was refused only after every forward pass.
    for none in ((), [], iter(())):
        with pytest.raises(ValueError, match="end_ids is empty"):
            nm.calibration_masks(ids, response, none)


def test_removals_and_budgets_that_are_not_expert_counts_are_refused():
    stats = stats_of(*outputs())
    assert len(nm.remove_experts(stats, 2, [5])) == 2
    for count, removed in ((1.0, []), (True, []), (1, [E]), (1, [-1]), (1, [1.0]), (1, [True]), (1, [2, 2])):
        with pytest.raises(ValueError, match="cannot remove"):
            nm.remove_experts(stats, count, removed)
    for budgets in ((float(E), 4.0), (E, 4.0), (E, True, 4), "84", (E, "4")):
        with pytest.raises((ValueError, TypeError), match="budgets must start|not supported"):
            nm.order_experts(lambda pools: [stats], layers=1, experts=E, budgets=budgets, top_k=K)


# ---- with an Embedding Skip Connection on the same model (WB #330) -------------------------

def _qwen4_batch(seed=2, rows=2, length=12):
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(5, 500, (rows, length), generator=generator)
    ids[:, 7], ids[:, -1] = THINK_END, TURN_END
    response = torch.arange(length).expand(rows, -1) >= 3
    return {"input_ids": ids}, nm.calibration_masks(ids, response, (THINK_END, TURN_END), stride=1)


@pytest.fixture(scope="module")
def qwen4_shared():
    return build_qwen4()


@pytest.fixture
def qwen4(qwen4_shared):
    """The tiny Qwen4 of the ESC tests: four experts, two per token, four residual streams."""
    yield qwen4_shared
    if es.attached(qwen4_shared) is not None:
        es.attached(qwen4_shared).remove()
    qwen4_shared.eval().requires_grad_(True)
    qwen4_shared.zero_grad(set_to_none=True)


def test_a_zero_init_esc_changes_no_statistic_and_a_trained_one_is_measured(qwen4):
    data = [_qwen4_batch()]
    everything = [list(range(4))] * len(nm.moe_blocks(qwen4))
    base = nm.collect_stats(qwen4, data, everything)
    esc = es.attach(qwen4)
    for got, want in zip(nm.collect_stats(qwen4, data, everything), base, strict=True):
        assert torch.equal(got.all, want.all) and torch.equal(got.ending, want.ending)
    with torch.no_grad():
        esc.alpha.fill_(0.5)
    trained = nm.collect_stats(qwen4, data, everything)
    # The first layer has no shortcut, so its experts read the same input. Later layers do not.
    assert torch.equal(trained[0].all, base[0].all)
    assert not torch.allclose(trained[-1].all, base[-1].all)
    with esc.disabled():
        for got, want in zip(nm.collect_stats(qwen4, data, everything), base, strict=True):
            assert torch.equal(got.all, want.all)
    # The order is taken on the model that will be served: with the shortcut, and nested.
    order = nm.order_model(qwen4, data, (4, 3, 2))
    assert all(set(n) < set(w) for n, w in zip(order.pools(2), order.pools(3)))
    assert esc.is_zero() is False and es.attached(qwen4) is esc  # ordering left the ESC attached and as it was


def test_the_pair_trains_an_esc_with_both_budgets_and_masks_only_the_experts(qwen4):
    """The "All" mask is on the expert weights. The shortcut scalars belong to both budgets."""
    inputs, _ = _qwen4_batch()
    esc = es.attach(qwen4)
    with torch.no_grad():
        esc.alpha.fill_(0.1)
    blocks = nm.moe_blocks(qwen4)
    small, large = [[0, 2]] * len(blocks), [[0, 1, 2]] * len(blocks)

    def loss(model):
        return model(**inputs).logits.float().log_softmax(-1)[..., 7].mean().neg()

    def alone(pools):
        qwen4.zero_grad(set_to_none=True)
        esc.zero_grad(set_to_none=True)
        with nm.restrict_routing(qwen4, pools):
            (loss(qwen4) / 2).backward()
        return esc.alpha.grad.clone(), blocks[1].experts.down_proj.grad.clone()

    (alpha_small, expert_small), (alpha_large, expert_large) = alone(small), alone(large)
    qwen4.zero_grad(set_to_none=True)
    esc.zero_grad(set_to_none=True)
    nm.paired_backward(qwen4, small, large, loss)
    assert alpha_large.abs().sum() > 0
    torch.testing.assert_close(esc.alpha.grad, alpha_small + alpha_large)
    want = expert_small + expert_large
    want[small[1]] = expert_small[small[1]]
    assert expert_large[small[1]].abs().sum() > 0  # the mask had something to drop
    torch.testing.assert_close(blocks[1].experts.down_proj.grad, want)


# ---- under the Gen-7 Qwen4 LoRA (WB #331) --------------------------------------------------

def test_the_qwen4_lora_routes_within_a_pool_and_has_no_expert_to_mask(qwen4):
    """``gen7_qwen4.attach`` freezes the experts and trains attention LoRA only. A budget still routes
    through the PEFT wrapper, and the pair says that it has nothing to mask instead of training half."""
    pytest.importorskip("peft")
    preset = load_config(ROOT / "configs/gen7-selfforge-35b.yaml")["qwen4_lora"]
    inputs, masks = _qwen4_batch()
    blocks = nm.moe_blocks(qwen4)
    pools = [[1, 3]] * len(blocks)
    with nm.restrict_routing(qwen4, pools), torch.no_grad():
        want = qwen4(**inputs).logits
    policy = qwen.attach(qwen4, preset)
    try:
        assert len(nm.moe_blocks(policy)) == len(blocks)
        with nm.restrict_routing(policy, pools), torch.no_grad():
            assert torch.equal(policy(**inputs).logits, want)  # LoRA B starts at zero
        stats = nm.collect_stats(policy.eval(), [(inputs, masks)], [list(range(4))] * len(blocks))
        assert all(float(layer.all.sum()) > 0 for layer in stats)
        with pytest.raises(ValueError, match="nothing to mask"):
            nm.paired_backward(policy, [[1, 3]] * len(blocks), [[0, 1, 3]] * len(blocks),
                               lambda model: model(**inputs).logits.float().square().mean())
        assert all(p.grad is None for p in policy.parameters())
    finally:
        policy.unload()
