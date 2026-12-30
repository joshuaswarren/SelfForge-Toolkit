"""Tests for scripts/graft_sensitivity.py (Workbook #207) — the
clean-room virtual-grafting sensitivity estimator and the 3-axis
(trunk/mtp/aux) quant budget validator. All fixtures synthetic.
"""
import json
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import graft_sensitivity as gs  # noqa: E402
import rco_recipe as rco  # noqa: E402

def _manifest(tmp: Path, tensors: list[dict]) -> Path:
    p = tmp / "manifest.json"
    p.write_text(json.dumps({"tensors": tensors}))
    return p


W1 = {"name": "blk.0.attn_q.weight", "numel": 256 * 256, "shape": [256, 256]}
W2 = {"name": "blk.0.ffn_down.weight", "numel": 256 * 256, "shape": [256, 256]}
MTP = {"name": "blk.40.mtp_head.weight", "numel": 256 * 256,
       "shape": [256, 256]}
NORM = {"name": "output_norm.weight", "numel": 256, "shape": [256]}
EMBD = {"name": "token_embd.weight", "numel": 256 * 256, "shape": [256, 256]}


# ---------------- virtual graft ----------------

def test_graft_is_deterministic_and_non_mutating():
    import torch
    w = torch.randn(64, 256)
    w0 = w.clone()
    a = gs.graft_rtn(w, 3)
    b = gs.graft_rtn(w, 3)
    assert torch.equal(a, b)
    assert a.shape == w.shape
    assert torch.equal(w, w0)  # virtual: the source never changes


def test_graft_error_decreases_with_bits():
    import torch
    w = torch.randn(128, 256)
    errs = {b: gs.rel_error(gs.graft_rtn(w, b), w) for b in (2, 3, 4)}
    assert errs[2] > errs[3] > errs[4] > 0


def test_graft_8bit_is_close_and_1d_passthrough():
    import torch
    w = torch.randn(64, 256)
    assert gs.rel_error(gs.graft_rtn(w, 8), w) < 0.02
    v = torch.randn(37)  # 1-D: nothing to graft, returned untouched
    assert torch.equal(gs.graft_rtn(v, 2), v)


def test_graft_row_fallback_on_nondivisible_last_dim():
    import torch
    w = torch.randn(16, 100)  # 100 % 128 != 0 -> per-row affine
    assert gs.rel_error(gs.graft_rtn(w, 4, group=128), w) < 0.12


def test_activation_weighting_changes_the_error():
    import torch
    w = torch.randn(64, 256)
    wq = gs.graft_rtn(w, 2)
    x = torch.randn(32, 256)
    weight_err = gs.rel_error(wq, w)
    out_err = gs.output_error(x, wq, w)
    assert out_err > 0 and out_err != weight_err


@pytest.mark.parametrize("shape,dtype,group,calibrated", [
    ((263, 256), "float32", 128, True),
    ((263, 256), "float32", 128, False),
    ((203, 349), "float32", 128, True),  # nondivisible groups are whole rows
    ((2, 137, 256), "bfloat16", 64, False),
    ((263, 256), "float16", 0, False),
])
def test_tiled_scores_match_unrounded_reference_bits(monkeypatch, shape, dtype, group, calibrated):
    import torch

    rng = torch.Generator().manual_seed(29)
    w = torch.randn(shape, generator=rng).to(getattr(torch, dtype))
    w[..., 0, :] = 0
    w[..., 1, :] = 0.75  # constant ranges exercise the reference scale floor
    before = w.clone()
    # A noncontiguous activation view also has to keep the reference BLAS shape.
    x = torch.randn((31, 2 * shape[-1]), generator=rng)[:, ::2] if calibrated else None
    bits = (2, 3, 4, 8, 16)
    expected = {}
    for b in bits:
        graft = gs.graft_rtn(w, b, group)
        expected[b] = gs.output_error(x, graft, w) if calibrated else gs.rel_error(graft, w)

    visited = []
    run_tiles = gs._measure_cpu_tiles

    def track(*args):
        visited.append(True)
        return run_tiles(*args)

    monkeypatch.setattr(gs, "_measure_cpu_tiles", track)
    actual = gs.measure_tensor(w, bits, group, x)
    assert visited == [True]
    assert {b: struct.pack("<d", s) for b, s in actual.items()} == {
        b: struct.pack("<d", s) for b, s in expected.items()
    }
    assert torch.equal(w, before)


def test_calibrated_sweep_projects_reference_once(monkeypatch):
    import torch
    import torch.nn.functional as F

    rng = torch.Generator().manual_seed(11)
    w = torch.randn(257, 256, generator=rng)
    x = torch.randn(17, 256, generator=rng)
    bits = [2, 3, 4, 6]
    linear = F.linear
    calls = []

    def track(acts, weight):
        calls.append((acts.shape, weight.shape, weight.data_ptr() == w.data_ptr()))
        return linear(acts, weight)

    monkeypatch.setattr(F, "linear", track)
    gs.measure_tensor(w, bits, acts=x)
    assert calls == [(x.shape, w.shape, True)] + [(x.shape, w.shape, False)] * len(bits)


# ---------------- axis classification ----------------

def test_axis_classification():
    assert gs.axis_of("blk.0.attn_q.weight", [256, 256], 40) == "trunk"
    assert gs.axis_of("blk.41.attn_q.weight", [256, 256], 40) == "mtp"
    assert gs.axis_of("draft_head.weight", [256, 256], 40) == "mtp"
    assert gs.axis_of("nextn_head.weight", [256, 256], 40) == "mtp"
    assert gs.axis_of("token_embd.weight", [256, 256], 40) == "aux"
    assert gs.axis_of("output_norm.weight", [256], 40) == "aux"


# ---------------- estimate ----------------

def test_estimate_reports_measured_and_missing(tmp_path):
    import torch
    weights = {"blk.0.attn_q.weight": torch.randn(256, 256)}
    tensors = [W1, W2, NORM, EMBD]
    report = gs.estimate(tensors, weights, [2, 3], group=128,
                         trunk_layers=40)
    assert set(report["measured"]) == {"blk.0.attn_q.weight"}
    assert report["missing_weights"] == ["blk.0.ffn_down.weight"]
    row = report["measured"]["blk.0.attn_q.weight"]
    assert row["axis"] == "trunk"
    assert row["errors"]["2"] > row["errors"]["3"] > 0


def test_scores_feed_rco_make_plan(tmp_path):
    import torch
    torch.manual_seed(0)
    # W2 gets genuine within-group dynamic range: column-scale cycling
    # puts 1x/10x/100x magnitudes in every 128-group, so abs-max affine
    # destroys the small elements (a plain scalar multiplier is scale-
    # invariant and would produce an identical relative error).
    w2 = torch.randn(256, 256)
    w2 *= torch.tensor([10.0 ** (j % 3) for j in range(256)])
    weights = {W1["name"]: torch.randn(256, 256), W2["name"]: w2}
    report = gs.estimate([W1, W2], weights, [2, 3], trunk_layers=40)
    assert (report["measured"][W2["name"]]["errors"]["2"]
            > report["measured"][W1["name"]]["errors"]["2"])
    scores = gs.scores_for_rco(report)
    # exactly the rco_recipe --scores shape: {tensor: {type: float}}
    assert set(scores[W1["name"]]) == set(rco.TIER_2) | set(rco.TIER_3)
    plan = rco.make_plan([W1, W2], bpw=3.0, scores=scores)
    assert plan["assignment"].keys() == {W1["name"], W2["name"]}
    # the high-error tensor draws the finer type under the budget
    assert rco.MENUS[0][plan["assignment"][W2["name"]]] > \
        rco.MENUS[0][plan["assignment"][W1["name"]]]


# ---------------- validate ----------------

def _valid_assignment():
    return {W1["name"]: "Q3_K", W2["name"]: "Q3_K",
            MTP["name"]: "Q3_K", EMBD["name"]: "F16"}


def test_validate_passes_a_clean_plan():
    tensors = [W1, W2, MTP, NORM, EMBD]
    out = gs.validate_budget(tensors, _valid_assignment(), budget_bpw=4.0,
                             axes={}, trunk_layers=40)
    assert out["pass"], out["violations"]
    assert out["axes"]["trunk"]["tensors"] == 2
    assert out["axes"]["mtp"]["tensors"] == 1
    assert out["axes"]["aux"]["tensors"] == 2  # norm + embd at F16 default


def test_validate_refuses_over_budget_and_floors():
    tensors = [W1, W2, MTP, NORM, EMBD]
    out = gs.validate_budget(tensors, _valid_assignment(), budget_bpw=2.0,
                             axes={}, trunk_layers=40)
    assert not out["pass"]
    assert any("over" in v and "budget" in v for v in out["violations"])
    tight = {"mtp": {"min_bpw": 8.0}}
    out2 = gs.validate_budget(tensors, _valid_assignment(), budget_bpw=4.0,
                              axes=tight, trunk_layers=40)
    assert not out2["pass"]
    assert any("mtp" in v and "floor" in v for v in out2["violations"])


def test_validate_refuses_quantized_aux_and_holes():
    tensors = [W1, W2, MTP, NORM, EMBD]
    bad = {**_valid_assignment(), EMBD["name"]: "Q2_K"}
    out = gs.validate_budget(tensors, bad, budget_bpw=6.0, axes={},
                             trunk_layers=40)
    assert not out["pass"]
    assert any("aux" in v and "source" in v for v in out["violations"])
    hole = {k: v for k, v in _valid_assignment().items() if k != W2["name"]}
    out2 = gs.validate_budget(tensors, hole, budget_bpw=4.0, axes={},
                              trunk_layers=40)
    assert not out2["pass"]
    assert any("plan hole" in v for v in out2["violations"])


def test_validate_refuses_unknown_tensor_and_type():
    tensors = [W1, W2, MTP, NORM, EMBD]
    out = gs.validate_budget(
        tensors, {**_valid_assignment(), "ghost.weight": "Q3_K"},
        budget_bpw=4.0, axes={}, trunk_layers=40)
    assert not out["pass"]
    assert any("not in the manifest" in v for v in out["violations"])
    out2 = gs.validate_budget(
        tensors, {**_valid_assignment(), W1["name"]: "ZQ99"},
        budget_bpw=4.0, axes={}, trunk_layers=40)
    assert not out2["pass"]
    assert any("unknown type" in v for v in out2["violations"])


def test_validate_aux_policy_any_relaxes():
    tensors = [W1, W2, MTP, NORM, EMBD]
    bad = {**_valid_assignment(), EMBD["name"]: "Q4_K"}
    out = gs.validate_budget(tensors, bad, budget_bpw=6.0,
                             axes={"aux": {"policy": "any"}},
                             trunk_layers=40)
    assert out["pass"], out["violations"]


# ---------------- CLI ----------------

def test_cli_estimate_and_validate(tmp_path, capsys):
    import torch
    weights = {W1["name"]: torch.randn(256, 256),
               W2["name"]: torch.randn(256, 256),
               MTP["name"]: torch.randn(256, 256),
               EMBD["name"]: torch.randn(256, 256)}
    wp = tmp_path / "w.pt"
    torch.save(weights, wp)
    mp = _manifest(tmp_path, [W1, W2, MTP, NORM, EMBD])
    scores_p = tmp_path / "scores.json"
    assert gs.main(["estimate", "--manifest", str(mp), "--weights", str(wp),
                    "--bits", "2,3", "--trunk-layers", "40",
                    "--scores-out", str(scores_p)]) == 0
    capsys.readouterr()  # drain the estimate summary
    scores = json.loads(scores_p.read_text())
    assert MTP["name"] in scores

    plan = {"assignment": _valid_assignment(),
            "pinned": {NORM["name"]: "F16", EMBD["name"]: "F16"}}
    pp = tmp_path / "plan.json"
    pp.write_text(json.dumps(plan))
    assert gs.main(["validate", "--manifest", str(mp), "--plan", str(pp),
                    "--bpw", "4.0", "--trunk-layers", "40"]) == 0
    verdict = json.loads(capsys.readouterr().out)
    assert verdict["pass"]
    assert gs.main(["validate", "--manifest", str(mp), "--plan", str(pp),
                    "--bpw", "2.0", "--trunk-layers", "40"]) == 1
