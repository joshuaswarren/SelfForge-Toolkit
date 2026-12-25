"""Tests for scripts/nested_moe.py (Nested-MoE expert order, ending floor and "All" mask, WB #333)."""
import itertools
import random
import sys
from fractions import Fraction
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import nested_moe as nm  # noqa: E402

E, K, D = 8, 2, 6
THINK_END, TURN_END = 3, 4


def outputs(seed=0, n=60, experts=E, k=K, d=D, every=7):
    """Weighted expert outputs of n tokens: ids [n, k], values [n, k, d], response and ending masks."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.stack([torch.randperm(experts, generator=g)[:k] for _ in range(n)])
    values = torch.randn(n, k, d, generator=g)
    response = torch.arange(n) >= n // 4
    ending = response & (torch.arange(n) % every == 0)
    return values, ids, response, ending


def stats_of(values, ids, response, ending, experts=E):
    s = nm.LayerStats(experts)
    s.add(values, ids, response, ending)
    return s


def dense(values, ids, experts=E):
    full = torch.zeros(len(ids), experts, values.shape[-1], dtype=torch.float64)
    return full.scatter_(1, ids[:, :, None].expand_as(values), values.double())


def lost(full, removed, mask):
    """Squared error of leaving out ``removed``, from the outputs and without any Gram matrix."""
    return float(full[mask][:, sorted(removed)].sum(1).square().sum())


def brute_force(values, ids, response, ending, count, experts=E, floor=True):
    """The rule of the paper, by trying each removal on the outputs."""
    full, everything = dense(values, ids, experts), torch.ones(len(ids), dtype=torch.bool)
    energy = {m: lost(full, range(experts), mask) for m, mask in (("r", response), ("e", ending))}
    removed = []
    for _ in range(count):
        rows = []
        for e in set(range(experts)) - set(removed):
            after = {*removed, e}
            r, end = 1 - lost(full, after, response) / energy["r"], 1 - lost(full, after, ending) / energy["e"]
            rows.append((lost(full, after, everything), e, end, end >= r or not floor))
        ok = [row for row in rows if row[3]]
        removed.append(min(ok)[1] if ok else max(rows, key=lambda row: (row[2], -row[1]))[1])
    return removed


# --- the signed Gram matrix -------------------------------------------------------------------------------------

def test_gram_matches_the_dense_outputs():
    values, ids, response, ending = outputs()
    s, full = stats_of(values, ids, response, ending), dense(values, ids)
    for gram, mask in ((s.all, slice(None)), (s.response, response), (s.ending, ending)):
        torch.testing.assert_close(gram, torch.einsum("ned,nfd->ef", full[mask], full[mask]), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8, torch.int16, torch.int32])
def test_gram_indexes_are_widened_before_decoding_expert_pairs(dtype):
    # The ids fit in each source dtype; ids[e] * experts + ids[f] does not.
    ids = torch.tensor([[10, 100], [10, 101], [0, 101], [1, 100]])
    values = torch.tensor([[[2.0], [-1.0]], [[1.0], [3.0]], [[4.0], [1.0]], [[1.0], [2.0]]])
    response = torch.tensor([True, True, True, False])
    ending = torch.tensor([True, False, True, False])
    expected = stats_of(values, ids, response, ending, experts=128)
    got = stats_of(values, ids.to(dtype), response, ending, experts=128)
    for field in ("all", "response", "ending"):
        assert torch.equal(getattr(got, field), getattr(expected, field))
    assert nm.remove_experts(got, 3) == nm.remove_experts(expected, 3)


def test_gram_adds_up_over_batches():
    parts = outputs()
    s = nm.LayerStats(E)
    for part in (slice(0, 25), slice(25, None)):
        s.add(*(p[part] for p in parts))
    torch.testing.assert_close(s.all, stats_of(*parts).all)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float64])
def test_gram_of_other_float_types_is_not_rounded_to_them(dtype):
    """A product rounded to bfloat16 is off by up to 0.4 %, and the greedy order compares sums of them."""
    values, ids, response, ending = outputs()
    values = values.to(dtype)
    s, full = stats_of(values, ids, response, ending), dense(values, ids)
    assert (s.all.dtype, s.all.device.type) == (torch.float64, "cpu")
    torch.testing.assert_close(s.all, torch.einsum("ned,nfd->ef", full, full), rtol=1e-5, atol=1e-5)


def test_gram_of_a_batch_without_response_or_ending_changes_only_the_first_matrix():
    values, ids, response, ending = outputs()
    s = stats_of(values, ids, response, ending)
    before = [m.clone() for m in (s.all, s.response, s.ending)]
    s.add(values[:0], ids[:0], response[:0], ending[:0])
    assert all(map(torch.equal, before, (s.all, s.response, s.ending)))
    nowhere = torch.zeros_like(response)
    s.add(values, ids, nowhere, nowhere)
    torch.testing.assert_close(s.all, 2 * before[0])
    assert torch.equal(s.response, before[1]) and torch.equal(s.ending, before[2])


@pytest.mark.parametrize("bad", [-1, E])
def test_a_batch_with_an_unknown_expert_adds_nothing(bad):
    values, ids, response, ending = outputs()
    s = stats_of(values, ids, response, ending)
    before = [m.clone() for m in (s.all, s.response, s.ending)]
    ids[-1, 1] = bad
    with pytest.raises(ValueError, match=f"expert ids must be from 0 to {E - 1}$"):
        s.add(values, ids, response, ending)
    assert all(map(torch.equal, before, (s.all, s.response, s.ending)))


@pytest.mark.parametrize("damage", [
    lambda v, i, r, e: (v[..., 0], i, r, e), lambda v, i, r, e: (v, i[:, :1], r, e),
    lambda v, i, r, e: (v, i, r[1:], e[1:]), lambda v, i, r, e: (v, i, r, e[1:]),
], ids=["outputs", "ids", "both-masks", "ending"])
def test_a_batch_whose_parts_do_not_fit_is_refused(damage):
    with pytest.raises(ValueError, match="expected outputs"):
        stats_of(*damage(*outputs()))


def test_costs_sum_to_the_error_of_the_missing_output():
    values, ids, response, ending = outputs(1)
    steps = nm.remove_experts(stats_of(values, ids, response, ending), E)
    full, everything = dense(values, ids), torch.ones(len(ids), dtype=torch.bool)
    gone = set()
    for total, step in zip(itertools.accumulate(s.cost for s in steps), steps):
        gone.add(step.expert)
        assert total == pytest.approx(lost(full, gone, everything), rel=1e-5)
        assert step.r_ending == pytest.approx(1 - lost(full, gone, ending) / lost(full, range(E), ending), abs=1e-5)
        assert step.r_response == pytest.approx(1 - lost(full, gone, response) / lost(full, range(E), response), abs=1e-5)


def cancelling():
    """Experts 0 and 1 are large and cancel; 2 and 3 are smaller and do not."""
    ids = torch.tensor([[0, 1], [2, 3]] * 4)
    big, small = torch.tensor([3.0, 0.0]), torch.tensor([0.0, 1.0])
    pair, single = torch.stack([big, -0.9 * big]), torch.stack([small, 2 * small])
    values = torch.stack([pair, single] * 4)
    mask = torch.ones(8, dtype=torch.bool)
    return values, ids, mask, mask


def test_a_cancelling_expert_gets_a_negative_cost():
    s = stats_of(*cancelling(), experts=4)
    first = nm.remove_experts(s, 1, removed=[0])[0]
    assert first.expert == 1  # by its size alone it is the second most expensive
    assert first.cost < 0
    assert s.all[1, 1] > s.all[3, 3] > s.all[2, 2]


CASES = [(seed, every) for seed in range(8) for every in (7, 25)]  # 25: two ending positions, so the floor is strict


@pytest.mark.parametrize("seed, every", CASES)
def test_order_matches_brute_force(seed, every):
    parts = outputs(seed, every=every)
    steps = nm.remove_experts(stats_of(*parts), E)
    assert [s.expert for s in steps[:-1]] == brute_force(*parts, E - 1)
    assert sorted(s.expert for s in steps) == list(range(E))


def exact_removals(full, response, ending):
    """The rule of the paper in whole numbers: no rounding, so a tie is a tie and the floor is met or not."""
    def loss(gone, mask):
        return sum(sum(token[e][i] for e in gone) ** 2 for token, on in zip(full, mask) if on for i in range(2))

    everyone, everything = range(len(full[0])), [True] * len(full)
    _, whole_r, whole_e = whole = [loss(everyone, mask) for mask in (everything, response, ending)]
    if not all(whole):
        return None
    gone, out = [], []
    while len(gone) < len(everyone):
        before, rows = loss(gone, everything), []
        for e in set(everyone) - set(gone):
            after = [*gone, e]
            rows.append((e, loss(after, everything) - before, 1 - Fraction(loss(after, ending), whole_e),
                         1 - Fraction(loss(after, response), whole_r)))
        ok = [row for row in rows if row[2] >= row[3]]
        pick = min(ok, key=lambda row: (row[1], row[0])) if ok else min(rows, key=lambda row: (-row[2], row[0]))
        out.append((*pick, not ok))
        gone.append(pick[0])
    return out


def test_order_matches_exact_arithmetic_with_ties_idle_and_cancelling_experts():
    """Outputs of -2 to 2: many removals tie, some experts are never routed, and some cancel others in
    full. Random floats have none of these."""
    rng, cases = random.Random(0), 0
    seen = {"tie": 0, "negative": 0, "fallback": 0, "idle": 0}
    for _ in range(300):
        tokens, experts = rng.randint(3, 9), rng.randint(3, 6)
        routed = [rng.sample(range(experts - rng.randint(0, 1)), 2) for _ in range(tokens)]
        values = [[[rng.randint(-2, 2) for _ in range(2)] for _ in range(2)] for _ in range(tokens)]
        response = [rng.random() < .8 for _ in range(tokens)]
        ending = [on and rng.random() < .5 for on in response]
        full = [[[0, 0] for _ in range(experts)] for _ in range(tokens)]
        for token, ids, slots in zip(full, routed, values):
            for e, value in zip(ids, slots):
                token[e] = value
        want = exact_removals(full, response, ending)
        if want is None:
            continue
        cases += 1
        got = nm.remove_experts(stats_of(torch.tensor(values, dtype=torch.float32), torch.tensor(routed),
                                         torch.tensor(response), torch.tensor(ending), experts), experts)
        assert [(r.expert, r.cost, r.fallback) for r in got] == [(e, cost, back) for e, cost, _, _, back in want]
        for r, (_, _, end, keep, _) in zip(got, want):
            assert (r.r_ending, r.r_response) == pytest.approx((float(end), float(keep)), abs=1e-12)
        costs = [row[1] for row in want]
        seen["tie"] += len(set(costs)) < len(costs)
        seen["negative"] += min(costs) < 0
        seen["fallback"] += any(row[4] for row in want)
        seen["idle"] += any(all(token[e] == [0, 0] for token in full) for e in range(experts))
    assert cases > 200 and min(seen.values()) > 20, (cases, seen)


def test_the_last_removal_is_not_a_fallback():
    # It leaves no expert, so both shares are 0. Worked out here, 1 - (0.3 + 0.2 + 0.1) / 0.6 is 2e-16 and not 0.
    s = nm.LayerStats(3)
    s.all = s.response = torch.diag(torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64))
    s.ending = torch.eye(3, dtype=torch.float64)
    last = nm.remove_experts(s, 3)[-1]
    assert (last.fallback, last.r_ending, last.r_response) == (False, 0.0, 0.0)


def test_cases_cover_the_floor_and_the_fallback():
    # The comparison above proves little unless the floor changes orders and the fallback runs.
    parts = [outputs(seed, every=every) for seed, every in CASES]
    assert any(brute_force(*p, E - 1) != brute_force(*p, E - 1, floor=False) for p in parts)
    assert any(r.fallback for p in parts for r in nm.remove_experts(stats_of(*p), E - 1))


# --- the ending floor -------------------------------------------------------------------------------------------

def ending_expert():
    """Expert 0 has the least energy, and nearly all of it is at the one ending position."""
    ids = torch.tensor([[1, 2]] * 9 + [[0, 1]])
    values = torch.ones(10, 2, 2)
    values[:, 1] *= 0.5                                       # expert 2 (and 1 at the ending) is small
    values[9, 0] = 1.2
    response = torch.ones(10, dtype=torch.bool)
    ending = torch.arange(10) == 9
    return values, ids, response, ending


def test_floor_keeps_the_expert_that_ends_the_reasoning():
    values, ids, response, ending = ending_expert()
    with_floor = nm.remove_experts(stats_of(values, ids, response, ending, 3), 1)[0]
    without = nm.remove_experts(stats_of(values, ids, response, response, 3), 1)[0]
    assert without.expert == 0
    assert with_floor.expert == 2 and not with_floor.fallback
    assert with_floor.r_ending >= with_floor.r_response


def test_fallback_keeps_the_most_at_the_endings():
    # Expert 0 was most of the ending output. After it, no removal brings the endings back above the response.
    # Expert 1 is cheaper than expert 2, but it is all that the ending position has left.
    values = torch.tensor([[[0.8, 0.0], [0.0, 1.0]]] * 9 + [[[1.2, 1.2], [0.1, 0.0]]])
    ids = torch.tensor([[1, 2]] * 9 + [[0, 1]])
    response = torch.ones(10, dtype=torch.bool)
    s = stats_of(values, ids, response, torch.arange(10) == 9, 3)
    step = nm.remove_experts(s, 1, removed=[0])[0]
    assert step.fallback and step.r_ending < step.r_response
    assert step.expert == 2
    without_floor = nm.remove_experts(stats_of(values, ids, response, response, 3), 1, removed=[0])[0]
    assert without_floor.expert == 1 and without_floor.cost < step.cost


def test_the_floor_is_decided_before_the_retentions_round_to_one():
    """A loss far below the float64 resolution of its energy gives a retention of exactly 1, so
    comparing the two retentions would admit every expert and the floor would never refuse. The
    expert the cost likes most (1, a rounding error everywhere but at the one ending position)
    hurts the endings ten times more than the whole response, and the errors below still show it."""
    s = nm.LayerStats(3)
    s.ending = torch.tensor([[2.5e-19, 0.0, 5e-10], [0.0, 1e-18, 1e-9], [5e-10, 1e-9, 1.0]], dtype=torch.float64)
    # nine further response positions where expert 1 is silent: the response shares its damage out
    s.response = s.ending + torch.tensor([[2.25e-18, 0.0, 4.5e-9], [0.0, 0.0, 0.0], [4.5e-9, 0.0, 9.0]],
                                         dtype=torch.float64)
    s.all = s.response
    step = nm.remove_experts(s, 1)[0]
    assert step.expert == 0 and not step.fallback
    assert step.r_ending == step.r_response == 1.0  # the receipt still rounds; the floor saw the errors


def test_replay_continues_the_same_order():
    s = stats_of(*outputs(4))
    whole = [r.expert for r in nm.remove_experts(s, 6)]
    first = [r.expert for r in nm.remove_experts(s, 2)]
    assert first + [r.expert for r in nm.remove_experts(s, 4, first)] == whole


def test_ties_go_to_the_lower_id():
    ids = torch.tensor([[0, 1], [2, 3]])
    mask = torch.ones(2, dtype=torch.bool)
    s = stats_of(torch.tensor([[[1.0, 0], [0, 1.0]]] * 2), ids, mask, mask, 4)
    steps = nm.remove_experts(s, 4)
    assert [r.expert for r in steps] == [0, 1, 2, 3]
    assert not any(r.fallback for r in steps)  # an ending share equal to the response share meets the floor


def test_statistics_that_cannot_support_the_floor_are_refused():
    values, ids, response, ending = outputs()
    with pytest.raises(ValueError, match="traces that end"):
        nm.remove_experts(stats_of(values, ids, response, torch.zeros_like(ending)), 1)
    with pytest.raises(ValueError, match="response position"):
        stats_of(values, ids, torch.zeros_like(response), ending)
    bad = stats_of(values, ids, response, ending)
    bad.ending[0, 0] = float("nan")
    with pytest.raises(ValueError, match="not finite"):
        nm.remove_experts(bad, 1)
    for count, removed in ((E + 1, ()), (E, (0,)), (1, (0, 0))):
        with pytest.raises(ValueError, match="cannot remove"):
            nm.remove_experts(stats_of(values, ids, response, ending), count, removed)


def test_calibration_masks():
    #                     0  1  2  3  4  5  6  7  8          9 is padding
    ids = torch.tensor([[7, 7, 9, 9, 9, THINK_END, 8, 8, TURN_END, 0]])
    response = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 1, 1]])
    attention = torch.tensor([[1] * 9 + [0]])
    sampled, r, e = nm.calibration_masks(ids, response, (THINK_END, TURN_END), attention_mask=attention, stride=1)
    assert sampled[0].nonzero().flatten().tolist() == list(range(9))
    assert r[0].nonzero().flatten().tolist() == list(range(2, 9))
    assert e[0].nonzero().flatten().tolist() == [4, 7]  # the positions that predict the two tokens
    sampled, r, e = nm.calibration_masks(ids, response, (THINK_END, TURN_END), attention_mask=attention)
    assert [m[0].nonzero().flatten().tolist() for m in (sampled, r, e)] == [[0, 4, 8], [4, 8], [4]]


# --- real transformers models -----------------------------------------------------------------------------------

def tiny(family, experts=E):
    torch.manual_seed(0)
    common = dict(vocab_size=32, hidden_size=16, intermediate_size=24, moe_intermediate_size=12, num_hidden_layers=3,
                  num_attention_heads=2, num_key_value_heads=2, head_dim=8, num_experts_per_tok=K,
                  max_position_embeddings=64, pad_token_id=0, bos_token_id=1, eos_token_id=TURN_END)
    if family == "qwen3_moe":  # softmax router
        config = transformers.Qwen3MoeConfig(**common, num_experts=experts, decoder_sparse_step=1, norm_topk_prob=True)
        model = transformers.Qwen3MoeForCausalLM(config)
    elif family in NEWER:  # the two families this toolkit trains: linear-attention layers and a shared expert
        config_class, model_class = (getattr(transformers, name, None) for name in NEWER[family])
        if model_class is None:
            pytest.skip(f"this transformers has no {NEWER[family][1]}")
        config = config_class(**common, num_experts=experts, shared_expert_intermediate_size=12,
                              layer_types=["linear_attention", "full_attention", "linear_attention"],
                              linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
                              linear_value_head_dim=8)
        model = model_class(config)
    else:  # sigmoid router with a selection bias
        config = transformers.Glm4MoeConfig(**common, n_routed_experts=experts, first_k_dense_replace=1,
                                            n_shared_experts=1, routed_scaling_factor=1.5)
        model = transformers.Glm4MoeForCausalLM(config)
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=generator) * (0.3 if p.ndim > 1 else 1.0))
        for block in nm.moe_blocks(model):
            if hasattr(block.gate, "e_score_correction_bias"):
                block.gate.e_score_correction_bias.copy_(torch.randn(experts, generator=generator) * 0.2)
    return model.eval()


NEWER = {"qwen3_5_moe": ("Qwen3_5MoeTextConfig", "Qwen3_5MoeForCausalLM"),  # SelfForge-35B's base
         "qwen4_moe": ("Qwen4MoeTextConfig", "Qwen4MoeForCausalLM")}        # Gen-7: four residual streams
FAMILIES = ("qwen3_moe", "glm4_moe", *NEWER)


def exported(model, family, pools):
    """A model with only the kept experts and router rows, as a checkpoint export would have."""
    small = tiny(family, experts=len(pools[0]))
    state = {name: t.clone() for name, t in model.state_dict().items()}
    names = {id(m): n for n, m in model.named_modules()}
    for block, pool in zip(nm.moe_blocks(model), pools):
        for name, t in state.items():
            if name.startswith((names[id(block)] + ".gate.", names[id(block)] + ".experts.")):
                state[name] = t[pool]
    small.load_state_dict(state)
    return small


def batch(seed=2, n=3, length=24):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(5, 32, (n, length), generator=g)
    ids[:, 13], ids[:, -1] = THINK_END, TURN_END
    response = torch.arange(length).expand(n, -1) >= 5
    return {"input_ids": ids}, nm.calibration_masks(ids, response, (THINK_END, TURN_END), stride=1)


def some_pools(model, size, seed=5):
    g = torch.Generator().manual_seed(seed)
    return [sorted(torch.randperm(E, generator=g)[:size].tolist()) for _ in nm.moe_blocks(model)]


@pytest.mark.parametrize("family", FAMILIES)
def test_restricted_routing_equals_an_export(family):
    model, (inputs, _) = tiny(family), batch()
    full = model(**inputs).logits
    pools = some_pools(model, 5)
    with nm.restrict_routing(model, pools):
        restricted = model(**inputs).logits
    torch.testing.assert_close(restricted, exported(model, family, pools)(**inputs).logits)
    assert not torch.allclose(restricted, full)
    assert torch.equal(model(**inputs).logits, full)  # and the model is as it was
    with nm.restrict_routing(model, [list(range(E))] * len(pools)):
        torch.testing.assert_close(model(**inputs).logits, full)


def test_restricted_routing_is_undone_after_an_error():
    model, (inputs, _) = tiny("glm4_moe"), batch()
    full = model(**inputs).logits
    with pytest.raises(RuntimeError, match="stop"):
        with nm.restrict_routing(model, some_pools(model, 4)):
            raise RuntimeError("stop")
    assert torch.equal(model(**inputs).logits, full)
    gate = nm.moe_blocks(model)[0].gate
    with nm.restrict_routing(model, some_pools(model, 4)), pytest.raises(Exception):
        gate(torch.zeros(2, 999))
    assert gate.num_experts == E and gate.weight.shape[0] == E and "forward" not in gate.__dict__


def test_restricted_routing_keeps_a_forward_that_a_hook_library_set():
    # accelerate replaces `forward` on the instance to move weights between devices.
    model, (inputs, _) = tiny("qwen3_moe"), batch()
    gate, calls = nm.moe_blocks(model)[0].gate, []
    native = gate.forward

    def hooked(x):
        calls.append(len(x))
        return native(x)

    gate.forward = hooked
    pools = some_pools(model, 4)
    with nm.restrict_routing(model, pools):
        restricted = model(**inputs).logits
    torch.testing.assert_close(restricted, exported(model, "qwen3_moe", pools)(**inputs).logits)
    assert len(calls) == 1 and gate.forward is hooked


def test_restricted_routing_refuses_bad_pools():
    model = tiny("qwen3_moe")
    good = some_pools(model, 4)
    for bad in ([0], [1, 0, 2], [0, 0, 1], [0, 1, E], [-1, 0, 1]):
        with pytest.raises(ValueError, match="ascending ids"):
            with nm.restrict_routing(model, [bad, *good[1:]]):
                pass
    with pytest.raises(ValueError, match="2 pools for 3"):
        with nm.restrict_routing(model, good[:2]):
            pass
    with nm.restrict_routing(model, good), pytest.raises(ValueError, match="already restricted"):
        with nm.restrict_routing(model, good):
            pass
    with pytest.raises(ValueError, match="no MoE block"):
        nm.moe_blocks(torch.nn.Linear(2, 2))
    nm.moe_blocks(model)[1].gate.num_group = 2
    with pytest.raises(ValueError, match="expert groups"):
        nm.moe_blocks(model)


@pytest.mark.parametrize("family", FAMILIES)
def test_collected_energy_is_the_routed_output(family):
    model, (inputs, masks) = tiny(family), batch()
    blocks, seen = nm.moe_blocks(model), []
    handles = [b.experts.register_forward_hook(lambda m, a, out: seen.append(out.detach())) for b in blocks]
    model(**inputs)
    for handle in handles:
        handle.remove()
    stats = nm.collect_stats(model, [(inputs, masks)], [list(range(E))] * len(blocks), chunk=7)
    for s, out in zip(stats, seen, strict=True):
        flat = out.reshape(-1, out.shape[-1]).double()
        for gram, mask in zip((s.all, s.response, s.ending), masks):
            assert float(gram.sum()) == pytest.approx(float(flat[mask.reshape(-1)].square().sum()), rel=1e-4)


def test_recalibration_measures_the_smaller_model_with_the_full_router():
    model, data = tiny("qwen3_moe"), [batch()]
    everything, pools = [list(range(E))] * 3, some_pools(model, 4)
    full, small = (nm.collect_stats(model, data, p) for p in (everything, pools))
    # The first MoE layer reads the same input in both, and the full router still sees the removed experts.
    torch.testing.assert_close(small[0].all, full[0].all)
    gone = sorted(set(range(E)) - set(pools[0]))
    assert float(small[0].all.diagonal()[gone].sum()) > 0
    # Later layers read what the smaller model computes.
    assert not torch.allclose(small[1].all, full[1].all)


@pytest.mark.parametrize("family", FAMILIES)
def test_order_model_is_nested(family):
    model, data = tiny(family), [batch(), batch(3)]
    result = nm.order_model(model, data, (E, 6, 4, 3))
    assert result.budgets == (E, 6, 4, 3)
    assert all(sorted(layer) == list(range(E)) for layer in result.order)
    for wide, narrow in zip(result.budgets, result.budgets[1:]):
        assert all(set(n) < set(w) for n, w in zip(result.pools(narrow), result.pools(wide)))
    for size in result.budgets:
        with nm.restrict_routing(model, result.pools(size)):
            assert bool(torch.isfinite(model(**data[0][0]).logits).all())
    with pytest.raises(ValueError, match="not one of"):
        result.pools(5)


def test_order_is_recalibrated_at_every_budget():
    calls = []

    def collect(pools):
        calls.append([list(p) for p in pools])
        return [stats_of(*outputs(10 * len(calls) + layer)) for layer in range(2)]

    result = nm.order_experts(collect, layers=2, experts=E, budgets=(3, E, 5), top_k=K)
    assert [len(c[0]) for c in calls] == [E, 5]
    assert calls[1] == result.pools(5)
    # The second step replays the first on its own statistics and also ranks the last three experts.
    first = [r.expert for r in nm.remove_experts(stats_of(*outputs(10)), 3)]
    second = [r.expert for r in nm.remove_experts(stats_of(*outputs(20)), 5, first)]
    assert list(result.order[0]) == (first + second)[::-1]


def test_order_refuses_bad_budgets_and_statistics():
    def collect(pools):
        return [stats_of(*outputs())]

    for budgets in ((E,), (6, 4), (E, K - 1)):
        with pytest.raises(ValueError, match="budgets must"):
            nm.order_experts(collect, layers=1, experts=E, budgets=budgets, top_k=K)
    with pytest.raises(ValueError, match="2 layers"):
        nm.order_experts(collect, layers=2, experts=E, budgets=(E, 4), top_k=K)


def test_collect_refuses_a_training_model_and_a_used_up_generator():
    model = tiny("qwen3_moe")
    with pytest.raises(ValueError, match="used up"):
        nm.order_model(model, (b for b in [batch()]), (E, 6, 4))
    with pytest.raises(ValueError, match="eval"):
        nm.order_model(model.train(), [batch()], (E, 4))


def test_a_collection_that_fails_leaves_the_model_as_it_was():
    """The second batch has the masks of a shorter one and is refused before its forward."""
    model, (inputs, masks) = tiny("qwen3_moe"), batch()
    full = model(**inputs).logits
    with pytest.raises(ValueError, match="calibration masks must share"):
        nm.collect_stats(model, [(inputs, masks), (inputs, tuple(m[:, 1:] for m in masks))], some_pools(model, 4))
    assert not any(block.gate._forward_pre_hooks for block in nm.moe_blocks(model))
    assert torch.equal(model(**inputs).logits, full)


# --- the "All" mask ---------------------------------------------------------------------------------------------

def loss_fn(inputs):
    target = torch.randn(3, 24, 32, generator=torch.Generator().manual_seed(9)).softmax(-1)
    return lambda model: torch.nn.functional.kl_div(model(**inputs).logits.log_softmax(-1), target, reduction="batchmean")


def grads(model, run):
    model.zero_grad(set_to_none=True)
    run()
    return {n: torch.zeros_like(p) if p.grad is None else p.grad.clone() for n, p in model.named_parameters()}


@pytest.mark.parametrize("family", FAMILIES)
def test_all_mask_drops_only_the_larger_budgets_gradient_on_shared_experts(family):
    model, (inputs, _) = tiny(family), batch()
    loss, large = loss_fn(inputs), some_pools(model, 6)
    small = [pool[:3] for pool in large]

    def alone(pools):
        with nm.restrict_routing(model, pools):
            (loss(model) / 2).backward()

    of_small, of_large = grads(model, lambda: alone(small)), grads(model, lambda: alone(large))
    paired = grads(model, lambda: nm.paired_backward(model, small, large, loss))
    names = {id(p): n for n, p in model.named_parameters()}
    expert_rows = {names[id(p)]: pool for block, pool in zip(nm.moe_blocks(model), small)
                   for p in block.experts.parameters()}
    dropped = 0.0
    for name, grad in paired.items():
        want = of_small[name] + of_large[name]
        if name in expert_rows:
            shared = expert_rows[name]
            dropped += float(of_large[name][shared].abs().sum())
            want[shared] = of_small[name][shared]
        torch.testing.assert_close(grad, want, msg=lambda m, n=name: f"{n}: {m}")
    assert dropped > 0  # the mask had something to drop
    again = grads(model, lambda: (alone(small), alone(large)))  # no hook is left behind
    torch.testing.assert_close(again, {n: of_small[n] + of_large[n] for n in again})


def test_all_mask_refuses_what_it_cannot_mask():
    model, (inputs, _) = tiny("qwen3_moe"), batch()
    small, large = some_pools(model, 3), some_pools(model, 3)
    with pytest.raises(ValueError, match="strict subset"):
        nm.paired_backward(model, small, large, loss_fn(inputs))
    with pytest.raises(ValueError, match="not finite"):
        nm.paired_backward(model, small, [list(range(E))] * 3, lambda m: m(**inputs).logits.sum() * float("nan"))
    block = nm.moe_blocks(model)[2]
    block.experts.register_parameter("lora_A", torch.nn.Parameter(torch.zeros(4, 16)))
    with pytest.raises(ValueError, match="no row per expert"):
        with nm.mask_shared_experts(model, small):
            pass
    assert not nm.moe_blocks(model)[0].experts.down_proj._backward_hooks  # the first layers' hooks are gone again
    for b in nm.moe_blocks(model):
        b.experts.requires_grad_(False)
    with pytest.raises(ValueError, match="nothing to mask"):
        with nm.mask_shared_experts(model, small):
            pass
