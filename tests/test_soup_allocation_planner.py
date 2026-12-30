"""Tests for scripts/soup_allocation_planner.py (WB #284 allocation law).

All tensors are tiny synthetic state dicts on CPU — no weights are downloaded.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import soup_allocation_planner as sap


def _sd(w, dtype=torch.float32):
    """One-tensor state dict with a non-float buffer."""
    return {
        "layers.0.w": torch.tensor(w, dtype=dtype).reshape(-1),
        "step": torch.tensor(7),
    }


def _anchor_and_ckpts(anchor_w, *ckpt_ws, dtype=torch.float32):
    anchor = _sd(anchor_w, dtype=dtype)
    ckpts = {f"ckpt{i}": _sd(w, dtype=dtype) for i, w in enumerate(ckpt_ws)}
    return anchor, ckpts


# ---------------------------------------------------------------------------
# The allocation law
# ---------------------------------------------------------------------------

def test_model_stock_t_matches_the_closed_form():
    assert sap.model_stock_t(2, 1.0) == pytest.approx(1.0)          # 2c/(1+c)
    assert sap.model_stock_t(2, 0.5) == pytest.approx(2 / 3)
    assert sap.model_stock_t(3, 0.5) == pytest.approx(0.75)         # 3c/(2c+1)
    assert sap.model_stock_t(4, 0.8) == pytest.approx(3.2 / 3.4)


def test_model_stock_t_clamps_and_rejects():
    assert sap.model_stock_t(2, 0.0) == 0.0       # orthogonal deltas -> pure anchor
    assert sap.model_stock_t(2, -0.9) == 0.0      # divergent deltas -> pure anchor
    assert sap.model_stock_t(5, -1.0) == 0.0      # denom <= 0 regime -> pure anchor
    with pytest.raises(ValueError, match=">= 2"):
        sap.model_stock_t(1, 1.0)
    with pytest.raises(ValueError, match="finite"):
        sap.model_stock_t(2, float("nan"))


def test_ema_window_weights_newest_is_heaviest():
    w = sap.ema_window_weights(3, 0.5)  # raw [0.25, 0.5, 1.0] / 1.75
    assert w == pytest.approx([1 / 7, 2 / 7, 4 / 7])
    assert sum(w) == pytest.approx(1.0)
    assert sap.ema_window_weights(4, 1.0) == pytest.approx([0.25] * 4)
    with pytest.raises(ValueError, match="decay"):
        sap.ema_window_weights(3, 0.0)
    with pytest.raises(ValueError, match="decay"):
        sap.ema_window_weights(3, 1.5)


def test_density_floor_clamps_but_never_below():
    assert sap.enforce_density_floor(0.10) == pytest.approx(sap.TIES_DENSITY_FLOOR)
    assert sap.enforce_density_floor(0.30) == pytest.approx(0.30)
    assert sap.enforce_density_floor(0.80) == pytest.approx(0.80)
    assert sap.enforce_density_floor(5.0) == pytest.approx(1.0)
    for bad in (0.0, -0.2, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="density"):
            sap.enforce_density_floor(bad)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def test_delta_cosine_known_directions():
    anchor = _sd([0.0, 0.0])
    keys = sap._float_keys(anchor)
    a = sap.delta_vector(_sd([1.0, 0.0]), anchor, keys)
    b = sap.delta_vector(_sd([0.0, 1.0]), anchor, keys)
    assert sap.delta_cosine(a, b) == pytest.approx(0.0)
    c = sap.delta_vector(_sd([2.0, 2.0]), anchor, keys)
    assert sap.delta_cosine(a, c) == pytest.approx(math.sqrt(0.5))
    with pytest.raises(ValueError, match="zero-magnitude"):
        sap.delta_cosine(a, sap.delta_vector(anchor, anchor, keys))


def test_mean_pairwise_cosine_averages_pairs():
    anchor = _sd([0.0, 0.0])
    keys = sap._float_keys(anchor)
    deltas = [sap.delta_vector(_sd(w), anchor, keys)
              for w in ([1.0, 0.0], [1.0, 0.0], [0.0, 1.0])]
    # pairs: cos=1.0, 0.0, 0.0 -> mean 1/3
    assert sap.mean_pairwise_cosine(deltas) == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        sap.mean_pairwise_cosine(deltas[:1])


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------

def test_plan_allocations_builds_uniform_and_ema_per_window():
    anchor, ckpts = _anchor_and_ckpts([0.0, 0.0], [1.0, 0.2], [1.0, -0.2], [1.0, 0.1])
    plans = sap.plan_allocations(ckpts, anchor,
                                 window_sizes=(2, 3), ema_decays=(0.5, 0.9))
    assert len(plans) == 6                              # 2 windows x (uniform + 2 EMA)
    by_key = {(p.strategy, p.window, p.extra.get("decay")): p for p in plans}
    k2 = by_key[("uniform", ("ckpt1", "ckpt2"), None)]  # trailing window, newest last
    assert k2.weights == pytest.approx((0.5, 0.5))
    assert k2.anchor_weight == pytest.approx(1 - k2.t_star)
    ema = by_key[("ema_window", ("ckpt0", "ckpt1", "ckpt2"), 0.5)]
    assert ema.weights[-1] > ema.weights[-2] > ema.weights[0]
    assert sum(ema.weights) == pytest.approx(1.0)
    # every plan in a window shares that window's t*/cos_theta
    k3_uniform = by_key[("uniform", ("ckpt0", "ckpt1", "ckpt2"), None)]
    assert ema.t_star == pytest.approx(k3_uniform.t_star)
    assert 0.0 < k2.t_star < 1.0 and -1.0 <= k2.cos_theta <= 1.0


def test_plan_names_are_unique_even_when_decay_tags_collide():
    # Regression: 0.95 and 1.0 both rounded to "ema10" at one decimal; a
    # duplicated name made --materialize-winner export the wrong plan.
    anchor, ckpts = _anchor_and_ckpts([0.0], [1.0], [1.1])
    plans = sap.plan_allocations(ckpts, anchor, window_sizes=(2,),
                                 ema_decays=(0.95, 1.0, 0.9, 0.9))
    assert len(plans) == 5                          # 1 uniform + 4 EMA
    assert len({p.name for p in plans}) == len(plans)
    # the duplicate-decay plans share weights but not names
    by_decay = [p for p in plans if p.extra.get("decay") == 0.9]
    assert len(by_decay) == 2 and by_decay[0].name != by_decay[1].name


def test_select_on_holdout_winner_index_identifies_the_winning_plan():
    # The report must let a caller recover the exact winning plan by index,
    # not by a name that could collide.
    anchor, ckpts = _anchor_and_ckpts([0.0, 0.0], [1.0, 0.2], [1.0, -0.2])
    plans = sap.plan_allocations(ckpts, anchor, window_sizes=(2,),
                                 ema_decays=(0.5, 0.9))
    report = sap.select_on_holdout(
        plans, anchor, ckpts, _bowl_eval(torch.tensor([1.0, 0.0])),
        primary=("holdout_bpb", "lower"))
    assert report["decision"] == "PROMOTE"
    winner_plan = plans[report["winner_index"]]
    assert winner_plan.name == report["winner"]
    # the indexed plan's materialization reproduces the winning metrics
    sd = sap.materialize(winner_plan, anchor, ckpts)
    remeasured = _bowl_eval(torch.tensor([1.0, 0.0]))(sd)
    assert remeasured["holdout_bpb"] == pytest.approx(
        report["winner_metrics"]["holdout_bpb"])


def test_plan_allocations_enforces_density_floor_and_records_request():
    anchor, ckpts = _anchor_and_ckpts([0.0], [1.0], [1.1])
    plans = sap.plan_allocations(ckpts, anchor, density=0.10, merge="ties")
    assert all(p.density == pytest.approx(0.30) for p in plans)
    assert all(p.requested_density == pytest.approx(0.10) for p in plans)
    assert all(p.merge == "ties" for p in plans)


def test_plan_allocations_validates_inputs():
    anchor, ckpts = _anchor_and_ckpts([0.0], [1.0])
    with pytest.raises(ValueError, match=">= 2"):
        sap.plan_allocations(ckpts, anchor)
    ckpts["extra"] = {"layers.0.w": torch.zeros(1), "step": torch.tensor(7)}
    anchor_bad = _sd([0.0])
    anchor_bad["other"] = torch.ones(2)
    with pytest.raises(ValueError, match="keys differ"):
        sap.plan_allocations({"a": _sd([1.0]), "b": _sd([2.0])}, anchor_bad)
    with pytest.raises(ValueError, match="merge"):
        sap.plan_allocations({"a": _sd([1.0]), "b": _sd([2.0])}, _sd([0.0]),
                             merge="slerp")
    nan_ck = _sd([1.0])
    nan_ck["layers.0.w"][0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        sap.plan_allocations({"a": nan_ck, "b": _sd([2.0])}, _sd([0.0]))


# ---------------------------------------------------------------------------
# Materialization
# ---------------------------------------------------------------------------

def test_materialize_linear_is_anchor_plus_t_times_weighted_delta():
    anchor, ckpts = _anchor_and_ckpts([0.0, 0.0], [1.0, 0.2], [1.0, -0.2])
    plan = sap.AllocationPlan(
        name="manual", strategy="uniform", window=("ckpt0", "ckpt1"),
        weights=(0.5, 0.5), t_star=0.80, cos_theta=0.9, density=0.30)
    out = sap.materialize(plan, anchor, ckpts)
    # centroid = [1, 0]; anchor + 0.8 * (centroid - anchor) = [0.8, 0]
    assert torch.allclose(out["layers.0.w"], torch.tensor([0.8, 0.0]))
    assert out["step"].item() == 7                      # non-float passthrough
    out["layers.0.w"].add_(10.0)
    assert torch.equal(anchor["layers.0.w"], torch.zeros(2))  # no aliasing


def test_materialize_linear_t_one_is_pure_centroid_t_zero_is_anchor():
    anchor, ckpts = _anchor_and_ckpts([0.0], [1.0], [3.0])
    for t, expect in ((1.0, 2.0), (0.0, 0.0), (0.5, 1.0)):
        plan = sap.AllocationPlan(
            name=f"t{int(t*10)}", strategy="uniform", window=("ckpt0", "ckpt1"),
            weights=(0.5, 0.5), t_star=t, cos_theta=1.0, density=1.0)
        out = sap.materialize(plan, anchor, ckpts)
        assert float(out["layers.0.w"]) == pytest.approx(expect)


def test_materialize_ties_trims_below_top_density():
    anchor, ckpts = _anchor_and_ckpts([0.0, 0.0, 0.0],
                                     [1.0, 0.01, 2.0], [0.9, 0.02, 1.8])
    plan = sap.AllocationPlan(
        name="ties30", strategy="uniform", window=("ckpt0", "ckpt1"),
        weights=(0.5, 0.5), t_star=1.0, cos_theta=1.0,
        density=0.30, merge="ties")
    out = sap.materialize(plan, anchor, ckpts)
    # density 0.30 on numel 3 keeps the top-1 coordinate (index 2) only.
    assert torch.allclose(out["layers.0.w"], torch.tensor([0.0, 0.0, 1.9]))


def test_materialize_ties_refuses_sub_floor_density():
    anchor, ckpts = _anchor_and_ckpts([0.0], [1.0], [1.1])
    plan = sap.AllocationPlan(
        name="bad", strategy="uniform", window=("ckpt0", "ckpt1"),
        weights=(0.5, 0.5), t_star=1.0, cos_theta=1.0,
        density=0.20, merge="ties")
    with pytest.raises(ValueError, match="floor"):
        sap.materialize(plan, anchor, ckpts)


def test_materialize_validates_plan_and_inputs():
    anchor, ckpts = _anchor_and_ckpts([0.0], [1.0], [1.1])
    base = dict(strategy="uniform", window=("ckpt0", "ckpt1"),
                weights=(0.5, 0.5), t_star=1.0, cos_theta=1.0, density=1.0)
    with pytest.raises(ValueError, match="unknown"):
        sap.materialize(sap.AllocationPlan(
            name="x", window=("ckpt0", "ghost"), **{k: v for k, v in base.items() if k != "window"}),
            anchor, ckpts)
    with pytest.raises(ValueError, match="sum to 1.0"):
        sap.materialize(sap.AllocationPlan(
            name="x", weights=(0.5, 0.4), **{k: v for k, v in base.items() if k != "weights"}),
            anchor, ckpts)
    with pytest.raises(ValueError, match="t_star"):
        sap.materialize(sap.AllocationPlan(
            name="x", t_star=1.2, **{k: v for k, v in base.items() if k != "t_star"}),
            anchor, ckpts)
    diverging = dict(ckpts)
    diverging["ckpt0"] = _sd([1.0])
    diverging["ckpt0"]["step"] = torch.tensor(9)
    with pytest.raises(ValueError, match="non-float"):
        sap.materialize(sap.AllocationPlan(name="x", **base), anchor, diverging)


def test_materialize_preserves_dtype():
    anchor, ckpts = _anchor_and_ckpts([0.0], [1.0], [3.0], dtype=torch.bfloat16)
    plan = sap.AllocationPlan(
        name="bf16", strategy="uniform", window=("ckpt0", "ckpt1"),
        weights=(0.5, 0.5), t_star=1.0, cos_theta=1.0, density=1.0)
    out = sap.materialize(plan, anchor, ckpts)
    assert out["layers.0.w"].dtype == torch.bfloat16
    assert float(out["layers.0.w"]) == pytest.approx(2.0, abs=0.02)


# ---------------------------------------------------------------------------
# Holdout-verified selection
# ---------------------------------------------------------------------------

def _bowl_eval(target):
    """Held-out metric: squared distance of the (single-tensor) soup to target."""
    def eval_fn(sd):
        d = float((sd["layers.0.w"] - target).norm())
        return {"holdout_bpb": d}
    return eval_fn


def test_holdout_gate_beats_every_reference_or_nothing():
    cand = {"holdout_bpb": 0.10}
    refs = {"anchor": {"holdout_bpb": 1.0}, "ckpt0": {"holdout_bpb": 0.2},
            "ckpt1": {"holdout_bpb": 0.3}}
    assert sap.holdout_gate(cand, refs, primary=("holdout_bpb", "lower"))["eligible"]
    # tie against one reference fails the gate
    refs["ckpt1"] = {"holdout_bpb": 0.10}
    gate = sap.holdout_gate(cand, refs, primary=("holdout_bpb", "lower"))
    assert not gate["eligible"] and gate["worst_primary_margin"] == pytest.approx(0.0)
    # guard regression against a single reference fails the gate
    refs = {"anchor": {"holdout_bpb": 1.0, "canary": 0.5},
            "ckpt0": {"holdout_bpb": 0.2, "canary": 0.5},
            "ckpt1": {"holdout_bpb": 0.3, "canary": 0.9}}
    cand["canary"] = 0.8
    gate = sap.holdout_gate(cand, refs, primary=("holdout_bpb", "lower"),
                            guards={"canary": "higher"})
    assert not gate["eligible"]
    assert gate["regressions"][0]["reference"] == "ckpt1"
    with pytest.raises(ValueError, match="finite"):
        sap.holdout_gate({"holdout_bpb": float("nan")}, refs,
                         primary=("holdout_bpb", "lower"))


def test_select_on_holdout_promotes_a_strictly_better_soup():
    # Optimum sits at the centroid of two agreeing checkpoints; anchor is far.
    anchor, ckpts = _anchor_and_ckpts([0.0, 0.0], [1.0, 0.2], [1.0, -0.2])
    plans = sap.plan_allocations(ckpts, anchor, window_sizes=(2,), ema_decays=(0.9,))
    report = sap.select_on_holdout(
        plans, anchor, ckpts, _bowl_eval(torch.tensor([1.0, 0.0])),
        primary=("holdout_bpb", "lower"))
    assert report["decision"] == "PROMOTE"
    assert report["winner_metrics"]["holdout_bpb"] < 0.05
    # every reference was scored once: anchor + the two windowed checkpoints
    assert set(report["references"]) == {"anchor", "checkpoint:ckpt0", "checkpoint:ckpt1"}
    assert report["references"]["anchor"]["holdout_bpb"] == pytest.approx(1.0)


def test_select_on_holdout_holds_when_a_single_checkpoint_wins():
    # Optimum is ckpt0 itself; any anchor pull-back makes the soup worse.
    anchor, ckpts = _anchor_and_ckpts([0.0, 0.0], [1.0, 0.2], [1.0, -0.2])
    plans = sap.plan_allocations(ckpts, anchor, window_sizes=(2,), ema_decays=(0.9,))
    report = sap.select_on_holdout(
        plans, anchor, ckpts, _bowl_eval(torch.tensor([1.0, 0.2])),
        primary=("holdout_bpb", "lower"))
    assert report["decision"] == "HOLD" and report["winner"] is None


def test_select_on_holdout_fails_closed_on_nan_eval():
    anchor, ckpts = _anchor_and_ckpts([0.0], [1.0], [1.1])
    plans = sap.plan_allocations(ckpts, anchor, window_sizes=(2,), ema_decays=())
    report = sap.select_on_holdout(
        plans, anchor, ckpts,
        lambda sd: {"holdout_bpb": float("nan")},
        primary=("holdout_bpb", "lower"))
    assert report["decision"] == "HOLD"
    assert all(r["gate"]["verdict"] == "INCOMPLETE" for r in report["candidates"])


def test_select_on_holdout_higher_is_better_primary():
    anchor, ckpts = _anchor_and_ckpts([0.0, 0.0], [1.0, 0.2], [1.0, -0.2])
    plans = sap.plan_allocations(ckpts, anchor, window_sizes=(2,), ema_decays=(0.9,))

    def eval_fn(sd):
        return {"holdout_score": -float((sd["layers.0.w"] - torch.tensor([1.0, 0.0])).norm())}

    report = sap.select_on_holdout(
        plans, anchor, ckpts, eval_fn, primary=("holdout_score", "higher"))
    assert report["decision"] == "PROMOTE"
    assert report["primary_metric"]["direction"] == "higher"


def test_select_on_holdout_scores_a_checkpoint_named_anchor():
    # Regression: a checkpoint literally named "anchor" must be scored as its
    # own reference — not deduplicated away, not clobbering the true anchor.
    anchor = _sd([0.0, 0.0])
    ckpts = {"anchor": _sd([1.0, 0.2]), "ckpt1": _sd([1.0, -0.2])}
    plans = sap.plan_allocations(ckpts, anchor, window_sizes=(2,), ema_decays=())
    scored: list[float] = []

    def eval_fn(sd):
        w = sd["layers.0.w"]
        scored.append(float(w[0]))
        return {"holdout_bpb": float((w - torch.tensor([1.0, 0.2])).norm())}

    report = sap.select_on_holdout(plans, anchor, ckpts, eval_fn,
                                   primary=("holdout_bpb", "lower"))
    # the "anchor"-named checkpoint IS the optimum -> every soup must hold
    assert report["decision"] == "HOLD"
    assert set(report["references"]) == {"anchor", "checkpoint:anchor", "checkpoint:ckpt1"}
    assert report["references"]["checkpoint:anchor"]["holdout_bpb"] == pytest.approx(0.0)
    assert report["references"]["anchor"]["holdout_bpb"] == pytest.approx(math.sqrt(1.04))
    # 3 references + 1 materialized plan = 4 eval calls; nothing scored twice
    assert len(scored) == 4


def test_eval_cmd_nonzero_exit_fails_even_with_valid_json(tmp_path):
    # Regression: a crashed evaluator's JSON receipt is not a measurement.
    ctx = {"sd_dir": str(tmp_path), "name": "x", "out": str(tmp_path / "m.json")}
    crash = (f'{sys.executable} -c "import json,sys;'
             f'print(json.dumps(dict(holdout_bpb=0.0)));sys.exit(3)"')
    with pytest.raises(RuntimeError, match="eval exit 3"):
        sap._run_eval_cmd(crash, ctx, 30)
    # exit 0 with JSON on the last stdout line still parses
    ok = (f'{sys.executable} -c "import json;'
          f'print(\'noise\');print(json.dumps(dict(holdout_bpb=1.5)))"')
    assert sap._run_eval_cmd(ok, ctx, 30) == {"holdout_bpb": 1.5}
    # exit 0 with {out} receipt file parses
    write = (f'{sys.executable} -c "import json,sys;'
             f'open(sys.argv[1],\'w\').write(json.dumps(dict(ok=1)))" {{out}}')
    assert sap._run_eval_cmd(write, ctx, 30) == {"ok": 1}
    # exit 0 without JSON is still a failure
    silent = f'{sys.executable} -c "pass"'
    with pytest.raises(RuntimeError):
        sap._run_eval_cmd(silent, ctx, 30)


def test_select_on_holdout_min_gain_and_empty_plans():
    anchor, ckpts = _anchor_and_ckpts([0.0, 0.0], [1.0, 0.2], [1.0, -0.2])
    plans = sap.plan_allocations(ckpts, anchor, window_sizes=(2,), ema_decays=())
    # soup margin vs ckpt0 (~0.15) is below an inflated min gain -> HOLD
    report = sap.select_on_holdout(
        plans, anchor, ckpts, _bowl_eval(torch.tensor([1.0, 0.0])),
        primary=("holdout_bpb", "lower"), min_primary_gain=0.2)
    assert report["decision"] == "HOLD"
    with pytest.raises(ValueError, match="at least one plan"):
        sap.select_on_holdout([], anchor, ckpts, _bowl_eval(torch.tensor([0.0])))


# ---------------------------------------------------------------------------
# Audit: TIES sign-election ties & atomic candidate export
# ---------------------------------------------------------------------------

def test_ties_merge_deltas_exact_tie_elects_no_sign():
    """An exact weighted-mass tie has no consensus: the coordinate is zeroed,
    matching adapter_soup_lab.merge_ties(base_sd=anchor) dense-mode behavior."""
    d1 = torch.tensor([1.0, 2.0])
    d2 = torch.tensor([-1.0, 1.0])  # coord 0 ties exactly; coord 1 agrees
    merged = sap._ties_merge_deltas([d1, d2], [0.5, 0.5], 1.0)
    assert merged[0].item() == 0.0  # never inherits one checkpoint's sign
    assert merged[1].item() == pytest.approx(1.5)


def test_materialize_ties_exact_tie_matches_adapter_soup_lab_merge_ties():
    """The planner's ties materialization must stay equivalent to
    adapter_soup_lab.merge_ties(base_sd=anchor) — including on exact ties."""
    import adapter_soup_lab as lab  # noqa: E402

    anchor = {"w": torch.tensor([5.0, 5.0]), "step": torch.tensor(7)}
    cks = {
        "c0": {"w": torch.tensor([6.0, 4.0]), "step": torch.tensor(7)},
        "c1": {"w": torch.tensor([4.0, 6.0]), "step": torch.tensor(7)},
    }
    plan = sap.AllocationPlan(
        name="ties_tie", strategy="uniform", window=("c0", "c1"),
        weights=(0.5, 0.5), t_star=1.0, cos_theta=1.0, density=0.5, merge="ties")
    m = sap.materialize(plan, anchor, cks)
    lab_sd, _ = lab.merge_ties(
        [anchor, cks["c0"], cks["c1"]], [0.0, 0.5, 0.5],
        density=0.5, base_sd=anchor, scale=1.0)
    assert torch.allclose(m["w"], lab_sd["w"])
    assert torch.allclose(m["w"], anchor["w"])  # tie dropped -> anchor untouched
    assert m["step"].item() == 7  # non-float buffer passes through in both


def test_save_sd_is_atomic_with_no_temp_leftovers(tmp_path):
    from safetensors.torch import load_file  # noqa: E402

    d = tmp_path / "sd"
    sap._save_sd({"w": torch.tensor([1.0, 2.0]), "step": torch.tensor(7)}, d)
    assert [p.name for p in d.iterdir()] == ["model.safetensors"]
    sd = load_file(str(d / "model.safetensors"))
    assert torch.equal(sd["w"], torch.tensor([1.0, 2.0]))
    assert sd["step"].item() == 7


# ---------------------------------------------------------------------------
# Parity & edge-case tests for vectorized Gram, radix selection & tiled merge
# ---------------------------------------------------------------------------

def _ref_plan_cosines(ckpts, anchor, window_sizes):
    """Un-fused reference: flat delta_vector + pairwise delta_cosine per window."""
    names = list(ckpts)
    float_keys = sap._float_keys(anchor)
    deltas = {name: sap.delta_vector(ckpts[name], anchor, float_keys) for name in names}
    out = {}
    for k in window_sizes:
        win = tuple(names[-k:])
        acc, count = 0.0, 0
        for i in range(k):
            for j in range(i + 1, k):
                acc += sap.delta_cosine(deltas[win[i]], deltas[win[j]])
                count += 1
        out[win] = acc / count
    return out


def _ref_materialize(plan, anchor, ckpts):
    """Un-fused FP64 reference matching pre-optimization materialize."""
    out = {}
    for k, a in anchor.items():
        if not a.is_floating_point():
            out[k] = a.clone()
            continue
        base = a.to(torch.float64)
        deltas = [ckpts[c][k].to(torch.float64) - base for c in plan.window]
        if plan.merge == "ties":
            trimmed = []
            for d in deltas:
                flat_abs = d.abs().reshape(-1)
                keep = max(1, int(math.ceil(flat_abs.numel() * plan.density)))
                if keep >= flat_abs.numel():
                    trimmed.append(d.clone())
                else:
                    th = torch.kthvalue(flat_abs, flat_abs.numel() - keep + 1).values
                    trimmed.append(torch.where(d.abs() >= th, d, torch.zeros_like(d)))
            mass = torch.zeros_like(base)
            for tr, w in zip(trimmed, plan.weights):
                mass = mass + tr * w
            elected = torch.sign(mass)
            num = torch.zeros_like(base)
            den = torch.zeros_like(base)
            for tr, w in zip(trimmed, plan.weights):
                same = (tr != 0) & (torch.sign(tr) == elected) & (elected != 0)
                num = num + torch.where(same, tr * w, torch.zeros_like(base))
                den = den + torch.where(same, torch.full_like(base, w), torch.zeros_like(base))
            merged = num / torch.where(den > 0, den, torch.ones_like(den))
        else:
            merged = torch.zeros_like(base)
            for d, w in zip(deltas, plan.weights):
                merged = merged + d * w
        out[k] = (base + plan.t_star * merged).to(dtype=a.dtype)
    return out


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64])
def test_vectorized_plan_and_materialize_parity_across_dtypes_and_tile_boundaries(dtype):
    """Covers multi-tile tensors (short final tile), packed small tensors,
    0-D scalars, empty tensors, non-contiguous views, and tie-heavy deltas."""
    g = torch.Generator().manual_seed(17)
    # 40_003 crosses both 16_384 and 32_768 tile boundaries with an odd tail
    big = torch.randn(40_003, generator=g).to(dtype)
    mat_src = torch.randn(64, 96, generator=g).to(dtype)
    anchor = {
        "big": big,
        "transposed": mat_src.T,          # non-contiguous strided view
        "small_a": torch.randn(17, generator=g).to(dtype),
        "small_b": torch.randn(5, 7, generator=g).to(dtype),
        "scalar": torch.tensor(0.75, dtype=dtype),
        "empty": torch.empty(0, 4, dtype=dtype),
        "step": torch.tensor(12),
    }
    ckpts = {}
    for idx in range(4):
        scale = 0.01 if idx < 2 else 0.25
        sd = {}
        for k, v in anchor.items():
            if not v.is_floating_point():
                sd[k] = v.clone()
            elif k == "transposed":
                delta = (torch.randn(v.shape, generator=g) * scale).to(dtype)
                sd[k] = (v.float() + delta.float()).to(dtype).T.contiguous().T
            else:
                delta = (torch.randn(v.shape, generator=g) * scale).to(dtype)
                sd[k] = (v.float() + delta.float()).to(dtype)
        # Inject exact sign-election ties and exact zeros into `big`
        if idx == 0:
            sd["big"][:200] = anchor["big"][:200]
        elif idx == 1:
            sd["big"][200:300] = (anchor["big"][200:300].float() + 0.5).to(dtype)
        elif idx == 2:
            sd["big"][200:300] = (anchor["big"][200:300].float() - 0.5).to(dtype)
        ckpts[f"c{idx}"] = sd

    ref_cos = _ref_plan_cosines(ckpts, anchor, (2, 3, 4))
    for merge in ("linear", "ties"):
        plans = sap.plan_allocations(
            ckpts, anchor, window_sizes=(2, 3, 4), ema_decays=(0.7,),
            density=0.35, merge=merge,
        )
        for plan in plans:
            assert plan.cos_theta == pytest.approx(ref_cos[plan.window], rel=0, abs=1e-12)
        for plan in (plans[0], plans[-1]):
            got = sap.materialize(plan, anchor, ckpts)
            ref = _ref_materialize(plan, anchor, ckpts)
            for k in anchor:
                assert got[k].shape == ref[k].shape and got[k].dtype == ref[k].dtype
                if dtype is torch.float64:
                    assert torch.allclose(got[k], ref[k], rtol=0, atol=1e-14)
                else:
                    assert torch.equal(got[k], ref[k]), f"{dtype} {merge} {k} mismatch"


def test_streaming_two_pass_ties_threshold_matches_reference(monkeypatch):
    """Force the bounded-memory streaming 2-pass top-16-bit threshold path
    (including both exact-zero short-circuit and octave collection)."""
    monkeypatch.setattr(sap, "_CPU_SELECT_MAX_ELEMS", 4096)
    monkeypatch.setattr(sap, "_CPU_HIST_TILE_ELEMS", 2048)
    g = torch.Generator().manual_seed(99)
    anchor = {
        "dense": torch.randn(10_000, generator=g, dtype=torch.bfloat16),
        "mostly_zero": torch.randn(10_000, generator=g, dtype=torch.float32),
        "all_equal": torch.zeros(10_000, dtype=torch.float32),
    }
    ckpts = {}
    for i in range(3):
        mz = anchor["mostly_zero"].clone()
        mz[:1500] += (i + 1) * 0.25  # 85% zeros -> triggers zero short-circuit at density 0.30
        ckpts[f"c{i}"] = {
            "dense": (anchor["dense"].float() + 0.05 * torch.randn(10_000, generator=g)).bfloat16(),
            "mostly_zero": mz,
            "all_equal": torch.full((10_000,), float(i + 1) * 0.125, dtype=torch.float32),
        }
    plan = sap.AllocationPlan(
        name="stream_ties", strategy="uniform", window=("c0", "c1", "c2"),
        weights=(1 / 3, 1 / 3, 1 / 3), t_star=0.85, cos_theta=0.8,
        density=0.30, merge="ties",
    )
    got = sap.materialize(plan, anchor, ckpts)
    ref = _ref_materialize(plan, anchor, ckpts)
    for k in anchor:
        assert torch.equal(got[k], ref[k])


def test_is_finite_tensor_covers_all_dtypes_and_special_values():
    for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        finfo = torch.finfo(dt)
        ok = torch.tensor([0.0, -0.0, finfo.tiny, finfo.max, -finfo.max], dtype=dt)
        assert sap._is_finite_tensor(ok)
        assert sap._is_finite_tensor(torch.empty(0, dtype=dt))
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            t = torch.zeros(128, dtype=dt)
            t[77] = bad_val
            assert not sap._is_finite_tensor(t)
            assert not sap._is_finite_tensor(t.reshape(8, 16).T)  # non-contiguous


def test_plan_allocations_validates_inactive_checkpoints_and_handles_zero_inactive_delta():
    """Checkpoints outside max_window still get finiteness checks, while a
    zero-magnitude inactive checkpoint does not spuriously reject active windows."""
    anchor = _sd([1.0, 2.0])
    # c0 == anchor (zero delta), but window_sizes=(2,) only evaluates (c1, c2)
    ckpts = {"c0": _sd([1.0, 2.0]), "c1": _sd([2.0, 2.0]), "c2": _sd([2.0, 2.5])}
    plans = sap.plan_allocations(ckpts, anchor, window_sizes=(2,), ema_decays=())
    assert len(plans) == 1 and plans[0].window == ("c1", "c2")

    bad_ckpts = dict(ckpts)
    bad_ckpts["c0"] = _sd([float("nan"), 2.0])
    with pytest.raises(ValueError, match="non-finite"):
        sap.plan_allocations(bad_ckpts, anchor, window_sizes=(2,), ema_decays=())

    zero_active = {"c0": _sd([2.0, 2.0]), "c1": _sd([1.0, 2.0]), "c2": _sd([2.0, 2.5])}
    with pytest.raises(ValueError, match="zero-magnitude"):
        sap.plan_allocations(zero_active, anchor, window_sizes=(2,), ema_decays=())


def test_mean_pairwise_cosine_large_tiled_and_fp64_overflow_fallback():
    g = torch.Generator().manual_seed(7)
    # Multi-tile path (> _CPU_TILE_ELEMS)
    deltas = [torch.randn(20_000, generator=g, dtype=torch.float64) for _ in range(4)]
    expected = sum(
        sap.delta_cosine(deltas[i], deltas[j])
        for i in range(4) for j in range(i + 1, 4)
    ) / 6.0
    assert sap.mean_pairwise_cosine(deltas) == pytest.approx(expected, rel=0, abs=1e-13)

    # Large FP64 values whose squares overflow in Gram diagonal fall back safely
    huge = [torch.tensor([1e200, 0.0], dtype=torch.float64),
            torch.tensor([1e200, 1e200], dtype=torch.float64)]
    with pytest.raises(ValueError, match="zero-magnitude"):
        sap.mean_pairwise_cosine([torch.zeros(4), torch.ones(4)])
    # Does not crash; matches pairwise delta_cosine behavior
    c_got = sap.mean_pairwise_cosine(huge)
    c_ref = sap.delta_cosine(huge[0], huge[1])
    assert (math.isnan(c_got) and math.isnan(c_ref)) or c_got == pytest.approx(c_ref)


def test_select_on_holdout_invalidates_threshold_cache_on_inplace_mutation():
    """Threshold and finiteness caches key on tensor _version so in-place
    mutations between plans cannot leak stale thresholds."""
    anchor = {"w": torch.zeros(16, dtype=torch.float32)}
    ckpts = {
        "c0": {"w": torch.arange(1, 17, dtype=torch.float32)},
        "c1": {"w": torch.arange(1, 17, dtype=torch.float32) * 0.5},
    }
    plans = [
        sap.AllocationPlan(
            name="p0", strategy="uniform", window=("c0", "c1"),
            weights=(0.5, 0.5), t_star=1.0, cos_theta=1.0, density=0.5, merge="ties"),
        sap.AllocationPlan(
            name="p1", strategy="uniform", window=("c0", "c1"),
            weights=(0.5, 0.5), t_star=1.0, cos_theta=1.0, density=0.5, merge="ties"),
    ]
    seen_sums: list[float] = []

    def eval_fn(sd):
        val = float(sd["w"].sum())
        seen_sums.append(val)
        if len(seen_sums) == 4:  # right after p0 is evaluated, mutate c0 in place
            ckpts["c0"]["w"].mul_(10.0)
        return {"holdout_bpb": -val}

    sap.select_on_holdout(plans, anchor, ckpts, eval_fn, primary=("holdout_bpb", "lower"))
    # p1 must match a fresh uncached materialize on the mutated c0
    expected_p1 = float(sap.materialize(plans[1], anchor, ckpts)["w"].sum())
    assert seen_sums[-1] == pytest.approx(expected_p1)
    assert seen_sums[-1] > seen_sums[-2] * 5.0


def test_inference_mode_state_dicts_plan_and_select_on_holdout():
    """Inference tensors carry no ``_version`` counter; the finite-check
    verified set and the TIES threshold cache must skip caching them
    instead of raising RuntimeError."""
    with torch.inference_mode():
        anchor, ckpts = _anchor_and_ckpts([0.0, 0.0], [1.0, 0.2], [1.0, -0.2])
    plans = sap.plan_allocations(ckpts, anchor, window_sizes=(2,),
                                 ema_decays=(0.5,), density=0.10, merge="ties")
    report = sap.select_on_holdout(
        plans, anchor, ckpts, _bowl_eval(torch.tensor([1.0, 0.0])),
        primary=("holdout_bpb", "lower"))
    assert report["decision"] == "PROMOTE"
    assert report["winner_metrics"]["holdout_bpb"] == pytest.approx(
        _bowl_eval(torch.tensor([1.0, 0.0]))(
            sap.materialize(plans[report["winner_index"]], anchor, ckpts))["holdout_bpb"])


def test_concentrated_non_identical_bucket_over_4096_through_threshold_selection(monkeypatch):
    """A >4096-element bucket of distinct values sharing the same top-16 IEEE-754
    bits exercises `_select_kth_narrow` (`np.bincount` must accept a signed index
    dtype on NumPy 1.26.x as well as NumPy 2.x) across both direct selection and
    streaming two-pass TIES threshold selection."""
    rng = np.random.default_rng(123)
    for arr in (
        np.linspace(1.0, 1.01, 8192, dtype=np.float64),
        1.0 + np.arange(8192, dtype=np.float64) * 1e-12,
    ):
        perm = arr[rng.permutation(arr.size)]
        ordered = np.sort(arr)
        for k in (0, 1, 2048, 4095, 4096, 6144, 8191):
            assert sap._select_kth_f64(perm, k) == float(ordered[k])

    anchor = {"w": torch.zeros(8192, dtype=torch.float64)}
    c0_delta = torch.linspace(1.0, 1.01, 8192, dtype=torch.float64)
    c1_delta = torch.linspace(1.0, 1.005, 8192, dtype=torch.float64).flip(0)
    ckpts = {"c0": {"w": c0_delta}, "c1": {"w": c1_delta}}
    plan = sap.AllocationPlan(
        name="concentrated_ties", strategy="uniform", window=("c0", "c1"),
        weights=(0.5, 0.5), t_star=0.8, cos_theta=0.9,
        density=0.35, merge="ties",
    )
    ref = _ref_materialize(plan, anchor, ckpts)
    got_direct = sap.materialize(plan, anchor, ckpts)
    assert torch.allclose(got_direct["w"], ref["w"], rtol=0, atol=1e-14)

    # Also exercise `_select_kth_narrow` via the 2-pass streaming path
    monkeypatch.setattr(sap, "_CPU_SELECT_MAX_ELEMS", 4096)
    monkeypatch.setattr(sap, "_CPU_HIST_TILE_ELEMS", 2048)
    got_stream = sap.materialize(plan, anchor, ckpts)
    assert torch.allclose(got_stream["w"], ref["w"], rtol=0, atol=1e-14)
