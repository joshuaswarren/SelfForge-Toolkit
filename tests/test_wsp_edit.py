"""Tests for scripts/wsp_edit.py (training-free weight-space patches, G15/WB dispatch).

Mechanics are checked against manual computations: loop capture against an
explicit unrolled forward, the rank-1 delta against its formula, the sweep
against a crafted recall curve. Gate logic runs on stubs, and a random-init
LT2 must fail the whole battery. test_bench_wsp_gates.py covers the gates on
a model with known answers.
"""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import bench_wsp_gates as bench
import loopres_recall_gate as lrg
import lt2
import wsp_edit as wsp


def tiny_lt2(d: int = 16, loops: int = 3, seed: int = 0) -> lt2.LoopedTransformerHybrid:
    torch.manual_seed(seed)
    # vocab 256 (the recall fixture's key/value ids go past 220) and max_len
    # 640 so the 512-token gate fixtures fit the position table
    # 320: the closed-slice answer tokens are 210..269 and sit IN the context
    return lt2.LoopedTransformerHybrid(vocab_size=320, d_model=d, n_heads=2,
                                       n_loops=loops, max_len=640)


def directions_of(model, seq: int = 8, batch: int = 2, seed: int = 0):
    ids = torch.randint(3, 60, (batch, seq))
    return wsp.extract_loop_directions(model, [ids], seed=seed)


# ---------------------------------------------------------------------------
# extraction


def test_extract_matches_manual_loop_capture():
    model = tiny_lt2(loops=3)
    ids = torch.randint(3, 60, (2, 8))
    got = wsp.extract_loop_directions(model, [ids], seed=5)

    # the same reduction, unrolled by hand: block output at each iteration,
    # summed over batch and positions
    block = model.looped.block
    mask = lt2.causal_mask(8)
    with torch.no_grad():
        x = start = model.embed(ids) + model.pos.weight[:8]
        outs = []
        for _ in range(3):
            y = block(x, attn_mask=mask)
            outs.append(y.sum(dim=(0, 1)).double())
            x = x + y
    positions = 2 * 8
    want_closing = ((outs[-1] - outs[0]) / positions).float()
    # the residual stream's whole movement, shared over the 3 loops
    want_loop = ((x - start).sum(dim=(0, 1)) / (positions * 3)).float()
    assert torch.allclose(got.closing, want_closing, atol=1e-4)
    assert torch.allclose(got.loop, want_loop, atol=1e-4)
    assert got.provenance["n_loops"] == 3
    assert got.provenance["model_digest"] == wsp.model_digest(model)


def test_loop_direction_is_not_the_closing_direction_again():
    """The mean difference between consecutive outputs telescopes to (last - first):
    the closing direction, rescaled. The increment itself does not."""
    dirs = directions_of(tiny_lt2(loops=3))
    ratio = dirs.loop / dirs.closing
    assert not torch.allclose(ratio, ratio[0].expand_as(ratio), rtol=1e-3)


def test_loop_direction_without_a_residual_stream():
    model = tiny_lt2(loops=2)
    model.looped.residual = False
    ids = torch.randint(3, 60, (2, 8))
    got = wsp.extract_loop_directions(model, [ids])
    with torch.no_grad():
        start = model.embed(ids) + model.pos.weight[:8]
        end = model.looped(start, attn_mask=lt2.causal_mask(8))
    assert torch.allclose(got.loop, (end - start).sum(dim=(0, 1)) / (2 * 8 * 2), atol=1e-4)


def test_extract_weighs_every_row_once_in_uneven_batches():
    model = tiny_lt2()
    ids = torch.randint(3, 60, (9, 8))
    whole = wsp.extract_loop_directions(model, [ids])
    split = wsp.extract_loop_directions(model, [ids[:4], ids[4:8], ids[8:]])
    assert torch.allclose(split.closing, whole.closing, atol=1e-5)
    assert torch.allclose(split.loop, whole.loop, atol=1e-5)
    assert split.provenance["rows"] == 9
    with pytest.raises(wsp.Refused, match="batches are empty"):
        wsp.extract_loop_directions(model, [ids[:0]])


def test_extract_refuses_a_single_loop_model():
    model = tiny_lt2(loops=1)
    with pytest.raises(wsp.Refused, match="n_loops >= 2"):
        directions_of(model)


def test_directions_are_deterministic_and_digest_bound():
    model = tiny_lt2()
    ids = torch.randint(3, 60, (2, 8))  # same batches in, same directions out
    a = wsp.extract_loop_directions(model, [ids], seed=3)
    b = wsp.extract_loop_directions(model, [ids], seed=3)
    assert torch.equal(a.closing, b.closing) and a.digest() == b.digest()
    c = wsp.extract_loop_directions(model, [ids * 0 + 1], seed=3)
    assert a.digest() != c.digest()  # different data, different digest


# ---------------------------------------------------------------------------
# placebos (Concept Country control)


def test_placebo_is_norm_matched_orthogonal():
    dirs = directions_of(tiny_lt2())
    for seed in (0, 1, 7):
        p = wsp.placebo_directions(dirs, seed)
        for real, fake in ((dirs.closing, p.closing), (dirs.loop, p.loop)):
            assert float(fake.norm()) == pytest.approx(float(real.norm()), rel=1e-4)
            assert abs(float(fake @ real)) < 1e-3 * float(real.norm())
    assert not torch.equal(wsp.placebo_directions(dirs, 0).closing,
                           wsp.placebo_directions(dirs, 1).closing)


def test_placebo_patch_changes_every_weight_as_much_as_the_edit():
    model, targets = tiny_lt2(), wsp.DEFAULT_TARGETS
    dirs = directions_of(model)
    with torch.no_grad():  # one layer answers the edit's direction far more than any other
        layer = dict(model.named_modules())[targets[0]]
        layer.weight += 50.0 * torch.outer(torch.ones(layer.out_features),
                                           dirs.closing / dirs.closing.norm())
    patch = wsp.build_lora_patch(model, dirs, scale=-1.5)
    want = wsp.delta_norms(patch)

    def deltas(p):
        return {name: p["tensors"][f"base_model.model.{name}.lora_B.weight"]
                @ p["tensors"][f"base_model.model.{name}.lora_A.weight"] for name in targets}

    plain = wsp.delta_norms(wsp.build_lora_patch(model, wsp.placebo_directions(dirs, 0), scale=-1.5))
    assert plain[targets[0]] < 0.5 * want[targets[0]]  # an equal direction norm is not enough
    drawn = [wsp.placebo_lora_patch(model, dirs, patch, seed) for seed in (0, 1, 7)]
    assert not torch.allclose(deltas(drawn[0])[targets[0]], deltas(drawn[1])[targets[0]])
    for placebo in drawn:
        for name, change in deltas(placebo).items():
            edit = deltas(patch)[name]
            assert float(change.norm()) == pytest.approx(float(edit.norm()), rel=1e-5)
            assert want[name] == pytest.approx(float(edit.norm()), rel=1e-5)
            assert abs(float((change * edit).sum())) < 1e-3 * float(edit.norm()) ** 2


def _one_column(column: int, rows: int = 4) -> tuple[torch.nn.Sequential, wsp.DirectionSet]:
    """A layer that reads only one input, and the direction of input 0."""
    model = torch.nn.Sequential(torch.nn.Linear(3, rows, bias=False))
    with torch.no_grad():
        model[0].weight.zero_()
        model[0].weight[:, column] = 1.0
    first = torch.tensor([1.0, 0.0, 0.0])
    return model, wsp.DirectionSet(first, first.clone(), {})


def test_placebo_patch_at_the_edges_of_what_a_layer_reads():
    model, dirs = _one_column(0)  # only the edit's own direction moves this layer
    patch = wsp.build_lora_patch(model, dirs, targets=["0"])
    with pytest.raises(wsp.Refused, match="does not change '0' at all"):
        wsp.placebo_lora_patch(model, dirs, patch, seed=0)
    model, dirs = _one_column(1)  # the edit leaves this layer alone, so its placebo does too
    patch = wsp.build_lora_patch(model, dirs, targets=["0"])
    assert wsp.delta_norms(patch) == wsp.delta_norms(
        wsp.placebo_lora_patch(model, dirs, patch, seed=0)) == {"0": 0.0}
    with torch.no_grad():
        model[0].weight.zero_()  # nothing moves this layer: 0 matches 0
    patch = wsp.build_lora_patch(model, dirs, targets=["0"])
    assert wsp.delta_norms(wsp.placebo_lora_patch(model, dirs, patch, seed=0)) == {"0": 0.0}


def test_placebo_patch_gets_the_budget_of_the_edit():
    model, dirs = _one_column(0, rows=60_000)
    with torch.no_grad():
        model[0].weight.fill_(1e-3)
    patch = wsp.build_lora_patch(model, dirs, targets=["0"], budget_bytes=200_000)
    assert patch["used_bytes"] > wsp.DEFAULT_BUDGET_BYTES
    placebo = wsp.placebo_lora_patch(model, dirs, patch, seed=0)
    assert wsp.delta_norms(placebo)["0"] == pytest.approx(wsp.delta_norms(patch)["0"], rel=1e-5)


def test_placebo_refuses_zero_direction():
    dirs = wsp.DirectionSet(torch.zeros(8), torch.zeros(8), {})
    with pytest.raises(wsp.Refused, match="identically zero"):
        wsp.placebo_directions(dirs, seed=0)


@pytest.mark.parametrize("vec, reason", [
    (torch.ones(1), "width 1"),
    (torch.tensor([math.inf, 1.0, 1.0]), "not finite"),
    (torch.tensor([math.nan, 1.0, 1.0]), "not finite")])
def test_placebo_refuses_instead_of_returning_nan(vec, reason):
    with pytest.raises(wsp.Refused, match=reason):
        wsp.placebo_directions(wsp.DirectionSet(vec, vec.clone(), {}), seed=0)


# ---------------------------------------------------------------------------
# LoRA packaging


def test_lora_delta_matches_the_first_order_formula():
    model = tiny_lt2(d=16, loops=2)
    dirs = directions_of(model)
    # mlp.0 reads the block width and mlp.2 (64 -> 16) writes it
    patch = wsp.build_lora_patch(model, dirs, scale=1.5)
    assert patch["targets"] == sorted(wsp.DEFAULT_TARGETS)

    modules = dict(model.named_modules())
    d_hat = dirs.closing / dirs.closing.norm()
    for name in wsp.DEFAULT_TARGETS:
        linear = modules[name]
        weight = linear.weight.detach()
        if linear.in_features == 16:
            want = 1.5 * torch.outer(weight @ dirs.closing, d_hat)
        else:
            want = 1.5 * torch.outer(dirs.closing, weight.T @ d_hat)
        key = f"base_model.model.{name}.lora_A.weight"
        a, b = patch["tensors"][key], patch["tensors"][f"base_model.model.{name}.lora_B.weight"]
        assert torch.allclose(b @ a, want, atol=1e-3)  # FP16 factors


def test_patched_linear_shifts_output_by_the_delta():
    model = tiny_lt2(d=16, loops=2)
    dirs = directions_of(model)
    patch = wsp.build_lora_patch(model, dirs, scale=1.0)
    name = "looped.block.mlp.0"
    linear = dict(model.named_modules())[name]
    work = tiny_lt2(d=16, loops=2)
    wsp.apply_lora_patch(work, patch)
    patched = dict(work.named_modules())[name]
    x = torch.randn(4, 16)
    delta = (patch["tensors"][f"base_model.model.{name}.lora_B.weight"]
             @ patch["tensors"][f"base_model.model.{name}.lora_A.weight"])
    with torch.no_grad():
        before = linear(x)
        after = patched(x)
    assert torch.allclose(after - before, x @ delta.T, atol=1e-5)


def test_budget_gate_refuses_with_needed_bytes():
    model = tiny_lt2(d=16, loops=2)
    dirs = directions_of(model)
    with pytest.raises(wsp.Refused, match=r"needs \d+ bytes"):
        wsp.build_lora_patch(model, dirs, budget_bytes=64)
    patch = wsp.build_lora_patch(model, dirs)  # the default fits easily
    assert patch["used_bytes"] == wsp._budget_bytes(
        [(n, patch["tensors"][f"base_model.model.{n}.lora_A.weight"].numel()
          + patch["tensors"][f"base_model.model.{n}.lora_B.weight"].numel())
         for n in patch["targets"]])


def test_first_order_refuses_non_matching_targets():
    model = tiny_lt2(d=16, loops=2)
    dirs = directions_of(model)
    with pytest.raises(wsp.Refused, match="not an nn.Linear"):
        wsp.build_lora_patch(model, dirs, targets=["looped.block.ln1"])
    with pytest.raises(wsp.Refused, match="not an nn.Linear"):
        wsp.build_lora_patch(model, dirs, targets=["looped"])
    wrong_width = wsp.DirectionSet(torch.zeros(8), torch.zeros(8), dirs.provenance)
    with pytest.raises(wsp.Refused, match="neither side matches"):
        wsp.build_lora_patch(model, wrong_width, targets=["looped.block.mlp.0"])


def test_save_roundtrip_fp16_and_under_budget(tmp_path: Path):
    model = tiny_lt2(d=16, loops=2)
    dirs = directions_of(model)
    patch = wsp.build_lora_patch(model, dirs, scale=2.0)
    out = wsp.save_lora_patch(patch, tmp_path / "adapter")
    assert (out / "adapter_config.json").exists()
    metadata = json.loads((out / "wsp_metadata.json").read_text())
    assert metadata["merged"] is False and metadata["training_free"] is True
    assert "never merge" in metadata["note"]

    from safetensors import safe_open
    with safe_open(str(out / "adapter_model.safetensors"), framework="pt") as f:
        dtypes = {key: f.get_slice(key).get_dtype() for key in f.keys()}
    assert set(dtypes.values()) == {"F16"}
    assert (out / "adapter_model.safetensors").stat().st_size < wsp.DEFAULT_BUDGET_BYTES

    loaded = wsp.load_lora_patch(out)
    assert loaded["targets"] == patch["targets"]
    assert loaded["directions_digest"] == patch["directions_digest"]
    for key, value in patch["tensors"].items():
        assert torch.equal(loaded["tensors"][key], value)  # the gated values are the shipped ones


def _broken(patch, name="looped.block.mlp.2", **factors):
    """The patch with some factors of one target replaced, or dropped for None."""
    keys = {f"base_model.model.{name}.lora_{side}.weight": value for side, value in factors.items()}
    tensors = {k: v for k, v in {**patch["tensors"], **keys}.items() if v is not None}
    return {**patch, "tensors": tensors}


@pytest.mark.parametrize("break_it, reason", [
    (lambda p: _broken(p, "gone", A=torch.zeros(1, 16), B=torch.zeros(16, 1)), "not in this model"),
    (lambda p: _broken(p, B=None), "both LoRA factors"),
    (lambda p: _broken(p, A=None), "both LoRA factors"),
    (lambda p: _broken(p, A=torch.zeros(1, 5)), "16x5 but the layer is 16x64"),
    (lambda p: _broken(p, B=torch.full((16, 1), math.nan)), "not finite")])
def test_a_refused_lora_patch_changes_nothing(break_it, reason):
    model = tiny_lt2(d=16, loops=2)
    patch = break_it(wsp.build_lora_patch(model, directions_of(model)))
    before = wsp.model_digest(model)
    with pytest.raises(wsp.Refused, match=reason):
        wsp.apply_lora_patch(model, patch)
    assert wsp.model_digest(model) == before  # mlp.0 was fine, and must not have landed alone


# ---------------------------------------------------------------------------
# GDN dt_bias sweep


class ToyGDN(torch.nn.Module):
    """One gated-delta layer: y = sigmoid(dt_bias) * state + x, with the decay
    bias as a parameter, plus a non-dt bias that must not be swept."""

    def __init__(self):
        super().__init__()
        self.dt_bias = torch.nn.Parameter(torch.zeros(4))
        self.other = torch.nn.Parameter(torch.zeros(3))
        self.other_bias = torch.nn.Parameter(torch.zeros(3))

    def forward(self, x):
        decay = torch.sigmoid(self.dt_bias)
        return decay * x + x


def test_gdn_dt_params_finds_only_dt_biases():
    names = wsp.gdn_dt_params(ToyGDN())
    assert names == ["dt_bias"]  # other_bias is not a decay bias
    # a model without GDN blocks must refuse the sweep, not return an empty set
    with pytest.raises(wsp.Refused, match="no GDN dt_bias"):
        wsp.gdn_dt_params(tiny_lt2())


def test_dt_sweep_picks_interior_maximum_and_leaves_model_untouched():
    module = ToyGDN()

    def score(work, offset):
        bias = float(dict(work.named_parameters())["dt_bias"][0])
        return {"recall": 1.0 - abs(bias - 0.1), "slice": 0.0, "effort": abs(offset)}

    report = wsp.gdn_dt_sweep(module, score, max_offset=0.25, points=5)
    # recall peaks at offset 0.1: the lattice point 0.125 wins, interior
    assert report["chosen_offset"] == pytest.approx(0.125)
    assert report["monotonic_gate"]["pass"] is True
    assert report["monotonic_gate"]["at_boundary"] is False
    assert float(module.dt_bias[0]) == 0.0  # the original was never modified
    # and the export is a config patch, applying cleanly to a fresh module
    touched = wsp.apply_dt_patch(module, report)
    assert touched == ["dt_bias"]
    assert float(module.dt_bias[0]) == pytest.approx(0.125)


def test_dt_sweep_boundary_maximum_fails_the_gate():
    module = ToyGDN()
    report = wsp.gdn_dt_sweep(
        module, lambda work, offset: {"recall": float(dict(work.named_parameters())["dt_bias"][0]),
                                      "slice": 0.0, "effort": abs(offset)},
        max_offset=0.25, points=5)
    assert report["chosen_offset"] == pytest.approx(0.25)
    assert report["monotonic_gate"]["pass"] is False
    assert report["monotonic_gate"]["at_boundary"] is True


def test_dt_sweep_lower_boundary_maximum_fails_the_gate():
    report = wsp.gdn_dt_sweep(
        ToyGDN(), lambda work, offset: {"recall": -float(work.dt_bias[0]),
                                        "slice": 0.0, "effort": abs(offset)},
        max_offset=0.25, points=5)
    assert report["chosen_index"] == 0
    assert report["chosen_offset"] == pytest.approx(-0.25)
    assert report["monotonic_gate"]["at_boundary"] is True
    assert report["monotonic_gate"]["pass"] is False


def test_dt_sweep_refuses_bad_ranges_and_missing_params():
    with pytest.raises(wsp.Refused, match="max_offset"):
        wsp.gdn_dt_sweep(ToyGDN(), lambda *_: {}, max_offset=2.0)
    with pytest.raises(wsp.Refused, match="odd"):
        wsp.gdn_dt_sweep(ToyGDN(), lambda *_: {}, points=4)
    with pytest.raises(wsp.Refused, match="no GDN dt_bias"):
        wsp.gdn_dt_sweep(tiny_lt2(), lambda *_: {})


def test_apply_dt_patch_refuses_unknown_params():
    with pytest.raises(wsp.Refused, match="does not have"):
        wsp.apply_dt_patch(ToyGDN(), {"per_param_offsets": {"nope.dt_bias": 0.1}})


@pytest.mark.parametrize("second, reason", [
    ({"nope.dt_bias": 0.1}, "does not have"),
    ({"other": 0.1}, "not a dt_bias"),
    ({"spare_dt_bias": math.nan}, "not finite"),
    ({"spare_dt_bias": math.inf}, "not finite")])
def test_a_refused_dt_patch_changes_nothing(second, reason):
    module = ToyGDN()
    module.spare_dt_bias = torch.nn.Parameter(torch.zeros(1))
    before = wsp.model_digest(module)
    with pytest.raises(wsp.Refused, match=reason):
        wsp.apply_dt_patch(module, {"per_param_offsets": {"dt_bias": 0.125, **second}})
    assert wsp.model_digest(module) == before


def test_dt_curve_must_run_in_order_through_zero():
    """Row order decides what counts as a bound, so a shuffled curve hid a peak there."""
    rows = [{"offset": o, "recall": r} for o, r in
            zip((-0.25, -0.125, 0.0, 0.125, 0.25), (0.1, 0.2, 0.3, 0.5, 0.9))]
    chosen, gate = wsp.judge_dt_curve(rows)
    assert rows[chosen]["offset"] == 0.25 and gate["at_boundary"] is True
    shuffled = [rows[i] for i in (0, 1, 4, 3, 2)]
    for bad in (shuffled, rows[::-1], [*rows, rows[-1]], rows[:2] + rows[3:], []):
        with pytest.raises(wsp.Refused, match="lowest offset"):
            wsp.judge_dt_curve(bad)
    with pytest.raises(wsp.Refused, match="'recall'"):
        wsp.judge_dt_curve([{"offset": 0.0}])


def test_dt_sweep_owns_its_offsets_and_needs_a_recall():
    report = wsp.gdn_dt_sweep(ToyGDN(), lambda _work, offset: {
        "recall": 1.0 - abs(offset - 0.125), "offset": 9.0})
    assert [row["offset"] for row in report["curve"]] == [-0.25, -0.125, 0.0, 0.125, 0.25]
    calls = []
    with pytest.raises(wsp.Refused, match="'recall'"):
        wsp.gdn_dt_sweep(ToyGDN(), lambda *_: calls.append(1) or {"slice": 1.0})
    assert len(calls) == 1  # said after the first evaluation, not after the whole sweep


def test_monotonic_effort_gate_units():
    ok = wsp.monotonic_effort_gate([0.2, 0.4, 0.7, 0.6], chosen=2,
                                   effort=[0.0, 0.1, 0.2, 0.3])
    assert ok["pass"] is True
    assert wsp.monotonic_effort_gate([0.2, 0.4, 0.3, 0.5], chosen=3)["pass"] is False
    assert wsp.monotonic_effort_gate([0.1, 0.2, 0.3, 0.4], chosen=3)["pass"] is False
    lower = wsp.monotonic_effort_gate([0.9, 0.5, 0.3, 0.2, 0.1], chosen=0,
                                      effort=[5, 4, 3, 2, 1])
    assert lower["at_boundary"] is True and lower["pass"] is False
    # one peak: a second bump fails on either side of it, a flat step does not
    bump = [0.1, 0.9, 0.3, 0.7, 0.2]
    after, before = (wsp.monotonic_effort_gate(q, q.index(0.9)) for q in (bump, bump[::-1]))
    assert (after["monotone_rise"], after["monotone_fall"], after["pass"]) == (True, False, False)
    assert (before["monotone_rise"], before["monotone_fall"], before["pass"]) == (False, True, False)
    assert wsp.monotonic_effort_gate([0.1, 0.9, 0.2, 0.2, 0.3], chosen=1)["pass"] is False
    assert wsp.monotonic_effort_gate([0.1, 0.5, 0.9, 0.5, 0.5], chosen=2)["pass"] is True
    # the point right after the chosen one counts too
    assert wsp.monotonic_effort_gate([0.1, 0.5, 0.9, 0.3], chosen=1)["monotone_fall"] is False
    # a farther-out point that outscores the chosen one means the choice is
    # the bound in disguise
    assert wsp.monotonic_effort_gate([0.5, 0.2, 0.3], chosen=2,
                                     effort=[0.3, 0.2, 0.1])["pass"] is False


# ---------------------------------------------------------------------------
# fixtures and gates


def test_closed_slice_contract_and_bounds():
    tasks = wsp.build_closed_slice(3, min_context=512, seed=11)
    for task in tasks:
        assert task["ctx_len"] == 512 and len(task["tokens"]) == 512
        pos = task["contract_position"]
        assert pos < 512 // 8  # early
        asked = [i for i, t in enumerate(task["tokens"]) if t == wsp.CLOSED_SLICE_MARKER]
        assert asked == [pos, 511]  # the contract, then the question
        assert [i for i, t in enumerate(task["tokens"]) if t == task["answer"]] == [pos + 1]
    big = wsp.build_closed_slice(1)  # the default is the real 5k+ slice
    assert wsp.CLOSED_SLICE_MIN_CONTEXT == 5120
    assert len(big[0]["tokens"]) == 5120
    with pytest.raises(wsp.Refused, match=">= 512"):
        wsp.build_closed_slice(1, min_context=100)


def test_score_closed_slice_and_paired_gate_units():
    tasks = wsp.build_closed_slice(4, min_context=512, seed=3)
    answers = {id(t["tokens"]): t["answer"] for t in tasks}

    def oracle(tokens):
        return answers[id(tokens)]

    assert wsp.score_closed_slice(oracle, tasks)["solve_rate"] == 1.0
    assert wsp.score_closed_slice(lambda _tokens: -1, tasks)["solve_rate"] == 0.0

    good = wsp.paired_seed_gate(lambda seed: {"edit": 0.6, "placebo": 0.1})
    assert good["pass"] is True and good["mean_delta"] == pytest.approx(0.5)
    flipped = wsp.paired_seed_gate(
        lambda seed: {"edit": 0.6, "placebo": 0.1} if seed == 0 else {"edit": 0.1, "placebo": 0.4})
    assert flipped["pass"] is False and flipped["all_seed_wins"] is False
    with pytest.raises(wsp.Refused, match="effect_fn"):
        wsp.paired_seed_gate(lambda seed: {"only_edit": 1.0})


def test_closed_slice_is_stratified_by_contract_depth():
    tasks = wsp.build_closed_slice(8, min_context=512, seed=11)
    assert [task["stratum"] for task in tasks] == [0, 1, 2, 3] * 2
    lo, span = 512 // 64, 512 // 8 - 512 // 64
    for task in tasks:  # each stratum is its own quarter of the allowed range
        k = task["stratum"]
        assert lo + k * span // 4 <= task["contract_position"] < lo + (k + 1) * span // 4
    answers = {id(t["tokens"]): t["answer"] for t in tasks}
    score = wsp.score_closed_slice(lambda tokens: answers[id(tokens)], tasks)
    assert score["strata"] == [{"n": 2, "solved": 2}] * 4


def _late_contract(task):
    tokens = [3 if t == task["answer"] else t for t in task["tokens"]]
    tokens[-3:-1] = wsp.CLOSED_SLICE_MARKER, task["answer"]
    return {**task, "tokens": tokens}


def test_a_stratum_is_measured_instead_of_read_from_its_label():
    """Four contracts from the nearest quarter, labelled 0 to 3, hid an edit
    that could not read the other three quarters."""
    tasks = wsp.build_closed_slice(16, min_context=512, seed=5)
    assert [wsp.contract_stratum(task) for task in tasks] == [task["stratum"] for task in tasks]
    near = [{**task, "stratum": k} for k, task in
            enumerate(task for task in tasks if task["stratum"] == 3)]
    score = wsp.score_closed_slice(lambda _tokens: -1, near)
    assert [s["n"] for s in score["strata"]] == [0, 0, 0, 4]
    with pytest.raises(wsp.Refused, match="each of the 4 depth strata"):
        wsp.closed_slice_gate(score, score)


@pytest.mark.parametrize("break_it", [
    _late_contract,
    lambda t: {**t, "tokens": [*t["tokens"][:-2], t["answer"], t["tokens"][-1]]},  # stated twice
    lambda t: {**t, "answer": 300},
    lambda t: {**t, "tokens": [3 if i == t["contract_position"] else v
                               for i, v in enumerate(t["tokens"])]}])  # no marker before it
def test_a_task_that_is_not_closed_book_and_early_is_refused(break_it):
    task = wsp.build_closed_slice(1, min_context=512, seed=5)[0]
    with pytest.raises(wsp.Refused, match="first eighth"):
        wsp.score_closed_slice(lambda _tokens: -1, [break_it(task)])


def test_a_task_with_a_second_contract_is_refused():
    task = wsp.build_closed_slice(1, min_context=512, seed=5)[0]
    tokens = [*task["tokens"]]
    tokens[300:302] = wsp.CLOSED_SLICE_MARKER, 210 + (task["answer"] == 210)
    with pytest.raises(wsp.Refused, match="second contract"):
        wsp.score_closed_slice(lambda _tokens: -1, [{**task, "tokens": tokens}])


def test_closed_slice_gate_names_a_task_lost_inside_a_stratum():
    """Tasks 0 and 4 share a stratum: its count cannot show one traded for the other."""
    tasks = wsp.build_closed_slice(12, min_context=512, seed=3)

    def all_but(lost):
        known = {id(t["tokens"]): t["answer"] for i, t in enumerate(tasks) if i != lost}
        return wsp.score_closed_slice(lambda tokens: known.get(id(tokens), -1), tasks)

    gate = wsp.closed_slice_gate(all_but(0), all_but(4))
    assert gate["strata"][0]["base"] == gate["strata"][0]["edit"]
    assert gate["regressed_strata"] == [] and gate["pass"] is True
    assert gate["lost_tasks"] == [4]
    assert wsp.closed_slice_gate(all_but(0), all_but(None))["lost_tasks"] == []


def test_closed_slice_gate_refuses_scores_of_different_slices():
    base, other = (wsp.score_closed_slice(lambda _tokens: -1, wsp.build_closed_slice(
        4, min_context=512, seed=seed)) for seed in (1, 2))
    again = wsp.score_closed_slice(lambda _tokens: 0, wsp.build_closed_slice(
        4, min_context=512, seed=1))
    assert wsp.closed_slice_gate(base, again)["slice_digest"] == base["slice_digest"]
    with pytest.raises(wsp.Refused, match="different slices"):
        wsp.closed_slice_gate(base, other)


def _blind_to(tasks, stratum):
    """An oracle that cannot read one depth stratum (None: reads them all)."""
    known = {id(t["tokens"]): t["answer"] for t in tasks if t["stratum"] != stratum}
    return lambda tokens: known.get(id(tokens), -1)


def test_closed_slice_gate_fails_a_stratum_the_total_hides():
    tasks = wsp.build_closed_slice(8, min_context=512, seed=3)
    far_blind, near_blind, oracle = (
        wsp.score_closed_slice(_blind_to(tasks, k), tasks) for k in (0, 3, None))
    nothing = wsp.score_closed_slice(lambda _tokens: -1, tasks)
    trade = wsp.closed_slice_gate(far_blind, near_blind)
    assert trade["base"] == trade["edit"] == 0.75  # the total cannot see the trade
    assert [s["base"] for s in trade["strata"]] == [0.0, 1.0, 1.0, 1.0]
    assert [s["edit"] for s in trade["strata"]] == [1.0, 1.0, 1.0, 0.0]
    assert trade["regressed_strata"] == [3] and trade["pass"] is False
    assert wsp.closed_slice_gate(far_blind, oracle)["pass"] is True
    # a stratum that neither solves is unmeasured; one that either solves is not
    both_blind = wsp.closed_slice_gate(far_blind, far_blind)
    assert both_blind["pass"] is True and both_blind["unmeasured_strata"] == [0]
    assert trade["unmeasured_strata"] == []
    assert wsp.closed_slice_gate(far_blind, oracle)["unmeasured_strata"] == []
    assert wsp.closed_slice_gate(nothing, nothing)["unmeasured_strata"] == [0, 1, 2, 3]
    assert wsp.closed_slice_gate(nothing, nothing)["pass"] is False  # 0 against 0
    few = wsp.score_closed_slice(lambda _tokens: -1,
                                 wsp.build_closed_slice(3, min_context=512, seed=3))
    with pytest.raises(wsp.Refused, match="each of the 4 depth strata"):
        wsp.closed_slice_gate(few, few)


def test_weight_outlier_ratio_is_max_over_median():
    # |w| sorted: 1, 1, 2, 8 -> median 1 (the lower middle), max 8
    assert wsp.weight_outlier_ratio(torch.tensor([[1.0, -1.0], [2.0, -8.0]])) == 8.0
    # more than half exact zeros: there is no typical weight to compare against
    assert wsp.weight_outlier_ratio(torch.tensor([0.0, 0.0, 0.0, 5.0])) is None


def test_weight_outlier_gate_fails_a_spike_past_the_limit():
    def linear(spike: float, fill: float = 1.0) -> torch.nn.Linear:
        layer = torch.nn.Linear(4, 4, bias=False)
        with torch.no_grad():
            layer.weight.fill_(fill)
            layer.weight[0, 0] = spike
        return layer

    flat = linear(1.0)
    at_limit = wsp.weight_outlier_gate(flat, linear(2.0), ["weight"])
    assert at_limit["per_tensor"]["weight"] == {
        "base": 1.0, "edit": 2.0, "growth": 2.0, "max": [1.0, 2.0], "median": [1.0, 1.0],
        "pass": True}
    assert at_limit["limit"] == wsp.OUTLIER_GROWTH_LIMIT == 2.0 and at_limit["pass"] is True
    spiked = wsp.weight_outlier_gate(flat, linear(2.5), ["weight"])
    assert spiked["per_tensor"]["weight"]["pass"] is False and spiked["pass"] is False
    assert wsp.weight_outlier_gate(flat, linear(-2.5), ["weight"])["pass"] is False  # magnitude
    assert wsp.weight_outlier_gate(flat, linear(2.5), ["weight"], limit=3.0)["pass"] is True
    # a sparse base has no ratio: reported as unmeasured, never as a pass on a number
    sparse = wsp.weight_outlier_gate(linear(5.0, fill=0.0), linear(50.0, fill=0.0), ["weight"])
    assert sparse["per_tensor"]["weight"] == {
        "base": None, "edit": None, "growth": None, "max": [5.0, 50.0], "median": [0.0, 0.0],
        "pass": True}
    assert sparse["measured"] == 0 and at_limit["measured"] == 1
    assert sparse["unmeasured"] == ["weight"] and at_limit["unmeasured"] == []
    # an edit that zeroes a measured tensor's median is not a pass
    assert wsp.weight_outlier_gate(flat, linear(5.0, fill=0.0), ["weight"])["pass"] is False
    # one spiked tensor fails the edit however many others stay flat
    mixed = wsp.weight_outlier_gate(torch.nn.Sequential(linear(1.0), linear(1.0)),
                                    torch.nn.Sequential(linear(1.0), linear(2.5)),
                                    ["0.weight", "1.weight"])
    assert [row["pass"] for row in mixed["per_tensor"].values()] == [True, False]
    assert mixed["measured"] == 2 and mixed["pass"] is False


def test_weight_outlier_report_tells_a_grown_max_from_a_shrunken_median():
    """Both edits double the ratio; only the report's max and median tell them apart."""
    def linear(values):
        layer = torch.nn.Linear(4, 1, bias=False)
        with torch.no_grad():
            layer.weight.copy_(torch.tensor([values]))
        return layer

    base = linear([2.0, 2.0, -2.0, 4.0])
    grown, shrunk = (wsp.weight_outlier_gate(base, linear(v), ["weight"])["per_tensor"]["weight"]
                     for v in ([2.0, 2.0, 2.0, -8.0], [1.0, 1.0, 1.0, 4.0]))
    assert (grown["base"], grown["edit"]) == (shrunk["base"], shrunk["edit"]) == (2.0, 4.0)
    assert (grown["max"], grown["median"]) == ([4.0, 8.0], [2.0, 2.0])
    assert (shrunk["max"], shrunk["median"]) == ([4.0, 4.0], [2.0, 1.0])


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("arm", ["base", "edit"])
def test_weight_outlier_gate_refuses_a_weight_that_is_not_finite(arm, bad):
    """NaN in the base read as "no typical weight" and Inf as a ratio no edit can double: both passed."""
    layers = {"base": torch.nn.Linear(4, 4), "edit": torch.nn.Linear(4, 4)}
    with torch.no_grad():
        layers[arm].weight[0, 0] = bad
    with pytest.raises(wsp.Refused, match="not finite"):
        wsp.weight_outlier_gate(layers["base"], layers["edit"], ["weight"])


def test_weight_outlier_gate_refuses_names_it_cannot_judge():
    """No names at all passed, and an unknown name was a bare KeyError."""
    layer = torch.nn.Linear(4, 4)
    for names in ([], ["nope.weight"], ["weight", "nope.weight"]):
        with pytest.raises(wsp.Refused, match="names of weights both models have"):
            wsp.weight_outlier_gate(layer, layer, names)


def test_weight_outlier_ratio_reaches_the_cpu_before_float64():
    """Metal has no float64. This stands in for the device: it refuses
    ``.double()`` on any tensor that did not come out of ``.cpu()``."""
    class NoFloat64OffCpu(torch.overrides.TorchFunctionMode):
        on_cpu: list = []

        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is torch.Tensor.double and not any(args[0] is t for t in self.on_cpu):
                raise TypeError("Cannot convert a MPS Tensor to float64 dtype")
            out = func(*args, **(kwargs or {}))
            if func is torch.Tensor.cpu:
                self.on_cpu.append(out)
            return out

    with NoFloat64OffCpu():
        assert wsp.weight_outlier_ratio(torch.tensor([1.0, 1.0, 2.0, 8.0])) == 8.0


def test_an_edit_of_a_tied_head_leaves_the_embedding_alone():
    """PEFT changes only the head. The gates scored a model whose embedding had
    changed too, and the outlier gate could not find ``head.weight``."""
    model = tiny_lt2(d=16, loops=2, seed=1)
    model.head = torch.nn.Linear(16, 320, bias=False)
    model.head.weight = model.embed.weight
    tasks = wsp.build_closed_slice(4, min_context=512, seed=5)
    dirs = wsp.directions_from_tasks(model, tasks)
    patch = wsp.build_lora_patch(model, dirs, targets=["head"])
    edited = copy.deepcopy(model)
    wsp.apply_lora_patch(edited, patch)
    assert torch.equal(edited.embed.weight, model.embed.weight)
    a, b = (patch["tensors"][f"base_model.model.head.lora_{x}.weight"] for x in "AB")
    assert torch.equal(edited.head.weight, model.head.weight + b @ a)
    report = wsp.run_gates(model, directions=dirs, patch=patch, slice_tasks=tasks,
                           niah_ctx=512, n_loops=2)
    assert list(report["gates"]["weight_outlier"]["per_tensor"]) == ["head.weight"]
    assert model.head.weight is model.embed.weight  # the base model stays tied


def test_one_recalled_needle_is_not_recall(monkeypatch):
    """A model that gives one value for every key recalls exactly one of four."""
    model = tiny_lt2(d=16, loops=2, seed=1)
    tasks = wsp.build_closed_slice(4, min_context=512, seed=5)
    dirs = wsp.directions_from_tasks(model, tasks)
    fixture = lrg.build_multi_needle_ntk4k_fixture(ctx_len=512, shuffle_values=True)
    for values, passes in (([221] * 4, False),
                           ([n.value_id for n in fixture.needles[:2]] + [0, 0], True)):
        guess = {n.label: value for n, value in zip(fixture.needles, values)}
        score = lrg.score_needle_hits(fixture, guess, seed=10815)
        monkeypatch.setattr(wsp, "score_niah_recall", lambda *_a, **_k: score)
        gate = wsp.run_gates(model, directions=dirs, patch=wsp.build_lora_patch(model, dirs),
                             slice_tasks=tasks, niah_ctx=512)["gates"]["niah_recall_nonregression"]
        assert (gate["edit"], gate["pass"]) == (0.5 if passes else 0.25, passes)


def test_gate_verdict_is_not_a_plain_pass_with_a_short_needle_context():
    def gates(ctx_len, **closed):
        return {"closed": {"pass": True, **closed},
                "niah_recall_nonregression": {"pass": True, "ctx_len": ctx_len}}

    assert wsp.NIAH_FLOOR == lrg.NTK_4K_CTX == 4096
    assert wsp.gate_verdict(gates(4096), 5120) == "pass"
    assert wsp.gate_verdict(gates(4095), 5120) == "pass-short-niah"
    assert wsp.gate_verdict(gates(512), 512) == "pass-below-5k"
    assert wsp.gate_verdict(gates(512, unmeasured_strata=[0]), 5120) == "pass-short-niah"


def test_gate_verdict_keeps_pass_for_the_5k_slice():
    clean = {"closed": {"pass": True}, "dt": None}  # None: gate not active
    assert wsp.CLOSED_SLICE_FLOOR == 5000
    assert wsp.gate_verdict(clean, 5000) == "pass"
    assert wsp.gate_verdict(clean, 4999) == "pass-below-5k"
    failed = {**clean, "weight_outlier": {"pass": False}}
    assert wsp.gate_verdict(failed, 5120) == wsp.gate_verdict(failed, 512) == "fail"


def test_gate_verdict_is_not_a_plain_pass_with_an_unmeasured_depth():
    def gates(unmeasured, passes=True):
        return {"closed": {"pass": passes, "unmeasured_strata": unmeasured}, "dt": None,
                "niah": {"pass": True}}

    assert wsp.gate_verdict(gates([]), 5120) == "pass"
    assert wsp.gate_verdict(gates([0]), 5120) == "pass-unmeasured-depth"
    assert wsp.gate_verdict(gates([0]), 4999) == "pass-below-5k"  # the 5k slice never ran at all
    assert wsp.gate_verdict(gates([0], passes=False), 5120) == "fail"


def test_gate_verdict_is_not_a_plain_pass_with_an_unjudged_weight():
    """A touched weight that is half zeros has no ratio. The outlier gate passed it unjudged, and
    the verdict was ``pass``."""
    def gates(unmeasured, **closed):
        return {"closed": {"pass": True, **closed}, "dt": None,
                "weight_outlier": {"pass": True, "unmeasured": unmeasured}}

    assert wsp.gate_verdict(gates([]), 5120) == "pass"
    assert wsp.gate_verdict(gates(["mlp.0.weight"]), 5120) == "pass-unmeasured-weights"
    assert wsp.gate_verdict(gates(["mlp.0.weight"]), 4999) == "pass-below-5k"
    assert wsp.gate_verdict(gates(["mlp.0.weight"], unmeasured_strata=[0]),
                            5120) == "pass-unmeasured-depth"
    assert wsp.gate_verdict({"weight_outlier": {"pass": False, "unmeasured": ["w"]}}, 5120) == "fail"


def test_paired_gate_needs_a_gain_over_the_unedited_model():
    def gate(base, placebo=0.5):
        return wsp.paired_seed_gate(lambda _seed: {"edit": 0.75, "placebo": placebo, "base": base})

    won = gate(0.5)
    assert won["mean_gain"] == 0.25 and won["pass"] is True
    assert [row["gain"] for row in won["per_seed"]] == [0.25, 0.25]
    for base in (0.75, 1.0):  # no better than the model without the edit
        level = gate(base)
        assert level["all_seed_wins"] is True and level["pass"] is False
    assert gate(0.5, placebo=0.75)["pass"] is False  # a gain alone is not a win over the placebo
    # one seed gains and one loses as much: the mean is not a gain
    bases = {0: 0.5, 1: 1.0}
    mixed = wsp.paired_seed_gate(lambda seed: {"edit": 0.75, "placebo": 0.5, "base": bases[seed]})
    assert mixed["mean_gain"] == 0.0 and mixed["pass"] is False
    for bad in (math.nan, math.inf):
        with pytest.raises(wsp.Refused, match="non-finite"):
            gate(bad)
    with pytest.raises(wsp.Refused, match="some seeds only"):
        wsp.paired_seed_gate(lambda seed: {"edit": 1.0, "placebo": 0.0, **({"base": 0.0} if seed else {})})
    # a caller's own effect_fn without a base is judged against the placebo alone
    plain = wsp.paired_seed_gate(lambda _seed: {"edit": 1.0, "placebo": 0.0})
    assert plain["mean_gain"] is None and plain["pass"] is True


def test_an_edit_that_only_beats_a_harmful_placebo_does_not_pass():
    """The edit left every answer of a healthy model as it was. Its placebos broke some, so the
    paired gate counted three wins and every gate passed."""
    healthy = bench.planted_model(0.0)
    dirs, patch = bench.idle_edit(healthy)
    report = wsp.run_gates(healthy, directions=dirs, patch=patch, seeds=(0, 1, 2), niah_ctx=512,
                           slice_tasks=wsp.build_closed_slice(8, min_context=512, seed=11))
    gates = report["gates"]
    assert gates["closed_slice_nonregression"]["base"] == gates["closed_slice_nonregression"]["edit"] == 1.0
    paired = gates["paired_seed_placebo"]
    assert all(row["edit"] == row["base"] == 1.0 > row["placebo"] for row in paired["per_seed"])
    assert paired["all_seed_wins"] is True and paired["mean_delta"] > 0.0
    assert paired["mean_gain"] == 0.0 and paired["pass"] is False
    assert [name for name, gate in gates.items() if gate and not gate["pass"]] == ["paired_seed_placebo"]
    assert report["verdict"] == "fail"
    # the same run: no weight of this sparse model was judged, and the report says which
    assert gates["weight_outlier"]["measured"] == 0
    assert gates["weight_outlier"]["unmeasured"] == [f"{name}.weight" for name in patch["targets"]]
    # and it says how far each recalled needle was from its question
    fixture = lrg.build_multi_needle_ntk4k_fixture(ctx_len=512, shuffle_values=True)
    niah = gates["niah_recall_nonregression"]
    assert niah["recalled_keys"] == ["k0", "k1", "k2", "k3"]
    assert niah["needle_distance"] == {
        needle.label: asked - needle.position
        for needle, asked in zip(fixture.needles, fixture.query_positions)}
    assert all(0 < distance < 512 for distance in niah["needle_distance"].values())


def test_the_gain_of_a_lora_edit_is_over_the_dt_patch_alone():
    """With a dt patch that repairs the model, the LoRA edit next to it has nothing left to gain."""
    model = bench.planted_model()
    dirs, patch = bench.closing_edit(model)
    sweep = wsp.gdn_dt_sweep(model, bench.slice_recall)
    tasks = wsp.build_closed_slice(8, min_context=512, seed=11)
    alone = wsp.run_gates(model, directions=dirs, patch=patch, slice_tasks=tasks, niah_ctx=512)
    assert alone["gates"]["paired_seed_placebo"]["mean_gain"] > 0.0
    assert alone["gates"]["paired_seed_placebo"]["pass"] is True
    both = wsp.run_gates(model, directions=dirs, patch=patch, dt_patch=sweep, slice_tasks=tasks,
                         niah_ctx=512)["gates"]["paired_seed_placebo"]
    assert [row["base"] for row in both["per_seed"]] == [1.0, 1.0]
    assert both["mean_gain"] <= 0.0 and both["pass"] is False


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_a_merge_that_rounds_the_delta_away_is_refused(dtype):
    """PEFT adds the adapter's output to the layer's. The gates add the delta to the weight, and a
    half-precision weight kept three quarters of it or less."""
    model = tiny_lt2(d=16, loops=2, seed=1)
    dirs = wsp.directions_from_tasks(model, wsp.build_closed_slice(4, min_context=512, seed=5))
    patch = wsp.build_lora_patch(model, dirs, scale=0.05)
    half = copy.deepcopy(model).to(dtype)
    before = copy.deepcopy(half.state_dict())
    with pytest.raises(wsp.Refused, match=rf"{dtype}.*rounds away.*float32 copy"):
        wsp.apply_lora_patch(half, patch)
    assert all(torch.equal(value, before[name]) for name, value in half.state_dict().items())
    # the float32 copy of the same half-precision weights holds the whole delta
    wide = half.float()
    assert wsp.apply_lora_patch(wide, patch) == sorted(patch["targets"])
    for name in patch["targets"]:
        a, b = (patch["tensors"][f"base_model.model.{name}.lora_{x}.weight"] for x in "AB")
        landed = wide.get_submodule(name).weight.detach() - before[f"{name}.weight"].float()
        assert float((landed - b @ a).norm() / (b @ a).norm()) < 1e-4


CONFIG_CHANGES = [{"lora_alpha": 2}, {"r": 2}, {"target_modules": ["looped.block.mlp.0"]},
                  {"target_modules": "looped.block.mlp.*"}, {"lora_dropout": 0.1},
                  {"use_rslora": True}, {"bias": "all"}, {"peft_type": "LOHA"},
                  {"alpha_pattern": {"looped.block.mlp.0": 4}}]


@pytest.mark.parametrize("change", CONFIG_CHANGES, ids=lambda change: next(iter(change)))
def test_load_refuses_a_config_that_peft_would_apply_differently(tmp_path: Path, change):
    """``load_lora_patch`` read the tensors and never the config. With ``lora_alpha`` 2 the gates
    scored the edit at half the strength PEFT runs it at, under the same ``adapter_digest``."""
    model = tiny_lt2(d=16, loops=2, seed=1)
    dirs = wsp.directions_from_tasks(model, wsp.build_closed_slice(4, min_context=512, seed=5))
    patch = wsp.build_lora_patch(model, dirs)
    adapter = wsp.save_lora_patch(patch, tmp_path / "adapter")
    assert wsp.patch_digest(wsp.load_lora_patch(adapter)) == wsp.patch_digest(patch)
    config = json.loads((adapter / "adapter_config.json").read_text())
    (adapter / "adapter_config.json").write_text(json.dumps({**config, **change}))
    with pytest.raises(wsp.Refused, match=rf"adapter_config.json.*{next(iter(change))}"):
        wsp.load_lora_patch(adapter)


def test_load_accepts_the_config_peft_itself_writes(tmp_path: Path):
    """PEFT writes every option it knows, at its default, and the targets in any order."""
    import peft

    model = tiny_lt2(d=16, loops=2, seed=1)
    dirs = wsp.directions_from_tasks(model, wsp.build_closed_slice(4, min_context=512, seed=5))
    patch = wsp.build_lora_patch(model, dirs)
    adapter = wsp.save_lora_patch(patch, tmp_path / "adapter")
    resaved = tmp_path / "resaved"
    peft.PeftModel.from_pretrained(copy.deepcopy(model), str(adapter)).save_pretrained(str(resaved))
    (resaved / "wsp_metadata.json").write_text((adapter / "wsp_metadata.json").read_text())
    assert len(json.loads((resaved / "adapter_config.json").read_text())) > 7
    assert wsp.patch_digest(wsp.load_lora_patch(resaved)) == wsp.patch_digest(patch)


def test_run_gates_measures_the_slice_instead_of_trusting_its_label():
    """Only a 5,000-token slice earns ``pass``; a 512-token slice that says 5,120 is still 512."""
    model = tiny_lt2(d=16, loops=2, seed=1)
    tasks = [{**task, "ctx_len": wsp.CLOSED_SLICE_MIN_CONTEXT}
             for task in wsp.build_closed_slice(4, min_context=512, seed=5)]
    dirs = wsp.directions_from_tasks(model, tasks)
    report = wsp.run_gates(model, directions=dirs, patch=wsp.build_lora_patch(model, dirs, scale=1.0),
                           slice_tasks=tasks, niah_ctx=512, n_loops=2)
    assert report["gates"]["closed_slice_nonregression"]["ctx_len"] == 512


def test_run_gates_draws_a_size_matched_placebo_for_every_seed(monkeypatch):
    model = tiny_lt2(d=16, loops=2, seed=1)
    tasks = wsp.build_closed_slice(4, min_context=512, seed=5)
    dirs = wsp.directions_from_tasks(model, tasks)
    patch = wsp.build_lora_patch(model, dirs)
    real, seeds = wsp.placebo_lora_patch, []

    def record(model, directions, patch, seed):
        seeds.append(seed)
        return real(model, directions, patch, seed)

    monkeypatch.setattr(wsp, "placebo_lora_patch", record)
    report = wsp.run_gates(model, directions=dirs, patch=patch, seeds=(3, 5),
                           slice_tasks=tasks, niah_ctx=512, n_loops=2)
    assert seeds == [3, 5]
    rows = report["gates"]["paired_seed_placebo"]["per_seed"]
    assert [row["placebo_delta_ratio"] for row in rows] == pytest.approx([1.0, 1.0], rel=1e-5)


def test_the_placebo_arm_gets_the_dt_patch_too():
    """An idle LoRA edit passed the paired gate on what the dt patch repaired."""
    model = bench.planted_model()
    dirs, patch = bench.closing_edit(model)
    idle = wsp.placebo_directions(dirs, seed=99)
    idle_patch = wsp.build_lora_patch(model, idle, scale=patch["scale"])
    sweep = wsp.gdn_dt_sweep(model, bench.slice_recall)
    gates = {"niah_ctx": 512, "slice_tasks": wsp.build_closed_slice(8, min_context=512, seed=11)}
    both = wsp.run_gates(model, directions=idle, patch=idle_patch, dt_patch=sweep, **gates)
    assert both["gates"]["dt_monotonic"]["pass"] is True
    assert both["gates"]["closed_slice_nonregression"]["edit"] == 1.0  # dt did repair the model
    paired = both["gates"]["paired_seed_placebo"]
    assert [row["placebo"] for row in paired["per_seed"]] == [1.0, 1.0]
    assert paired["mean_delta"] == 0.0 and both["verdict"] == "fail"


def test_run_gates_fails_a_model_that_solves_nothing():
    model = tiny_lt2(d=16, loops=2, seed=1)
    # the longer tasks come first: the gate must report the SHORTEST context
    tasks = (wsp.build_closed_slice(4, min_context=576, seed=6)
             + wsp.build_closed_slice(4, min_context=512, seed=5))
    dirs = wsp.directions_from_tasks(model, tasks)
    patch = wsp.build_lora_patch(model, dirs, scale=1.0)
    report = wsp.run_gates(model, directions=dirs, patch=patch, slice_tasks=tasks,
                           niah_ctx=512, n_loops=2)
    assert json.loads(json.dumps(report))["schema"] == "wsp-gate-report/1"
    assert set(report["gates"]) == {"paired_seed_placebo", "closed_slice_nonregression",
                                    "niah_recall_nonregression", "dt_monotonic",
                                    "weight_outlier"}
    closed = report["gates"]["closed_slice_nonregression"]
    assert closed["ctx_len"] == 512
    assert [s["n"] for s in closed["strata"]] == [2, 2, 2, 2]
    outlier = report["gates"]["weight_outlier"]["per_tensor"]
    assert sorted(outlier) == sorted(f"{name}.weight" for name in patch["targets"])
    assert all(row["base"] > 1.0 and row["edit"] > 1.0 for row in outlier.values())
    assert report["touched"] == sorted(patch["targets"])
    assert report["gates"]["dt_monotonic"] is None  # no dt patch, not active
    assert report["gates"]["closed_slice_nonregression"]["edit"] == 0.0
    assert report["gates"]["closed_slice_nonregression"]["pass"] is False
    assert report["verdict"] == "fail"
    # the base model is untouched by the whole battery
    assert wsp.model_digest(model) == dirs.provenance["model_digest"]

    with pytest.raises(wsp.Refused, match="needs something to gate"):
        wsp.run_gates(model)
    with pytest.raises(wsp.Refused, match="directions="):
        wsp.run_gates(model, patch=patch)
    with pytest.raises(wsp.Refused, match="every delta in the patch is 0"):
        wsp.run_gates(model, directions=dirs, patch=wsp.build_lora_patch(model, dirs, scale=0.0))


def test_run_gates_refuses_a_dt_patch_that_skips_a_swept_parameter():
    """Naming only a parameter the model never reads, the patch changed nothing and passed."""
    model = tiny_lt2(d=16, loops=2)
    model.a_dt_bias = torch.nn.Parameter(torch.zeros(1))
    model.spare_dt_bias = torch.nn.Parameter(torch.zeros(1))
    sweep = wsp.gdn_dt_sweep(model, lambda _work, offset: {"recall": 1.0 - abs(offset - 0.125)})
    sweep["per_param_offsets"] = {"spare_dt_bias": 0.125}
    with pytest.raises(wsp.Refused, match="every parameter its sweep moved"):
        wsp.run_gates(model, dt_patch=sweep)


def test_run_gates_keeps_the_budget_and_mode_and_names_what_it_judged(tmp_path: Path):
    model = tiny_lt2(d=16, loops=2)
    model.wide = torch.nn.Linear(16, 60_000, bias=False)  # over the default 100 KB
    dirs = directions_of(model)
    patch = wsp.build_lora_patch(model, dirs, targets=["wide"], budget_bytes=200_000)
    model.train()
    model.norm.eval()
    # the placebo is as big as the edit, and was refused under the default budget
    report = wsp.run_gates(model, directions=dirs, patch=patch, niah_ctx=512,
                           slice_tasks=wsp.build_closed_slice(4, min_context=512, seed=5))
    assert model.training and model.looped.training and not model.norm.training
    assert report["model_digest"] == report["directions_model_digest"] == wsp.model_digest(model)
    shipped = wsp.load_lora_patch(wsp.save_lora_patch(patch, tmp_path / "adapter"))
    assert report["adapter_digest"] == wsp.patch_digest(shipped)
    other = wsp.build_lora_patch(model, dirs, targets=["wide"], budget_bytes=200_000, scale=0.5)
    assert report["adapter_digest"] != wsp.patch_digest(other)
    assert report["dt_offsets"] is None


def test_cli_definitions_prints_schema_terms(capsys):
    assert wsp.main(["definitions"]) == 0
    captured = capsys.readouterr().out
    for term in ("closing direction", "Concept Country", "Closed 5k+", "Weight-Space Patch"):
        assert term in captured
