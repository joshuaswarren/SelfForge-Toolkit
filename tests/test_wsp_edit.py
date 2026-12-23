"""Tests for scripts/wsp_edit.py (training-free weight-space patches, G15/WB dispatch).

Mechanics are checked against manual computations: loop capture against an
explicit unrolled forward, the rank-1 delta against its formula, the sweep
against a crafted recall curve. Gate logic runs on stubs; the end-to-end
battery runs on a real random-init LT2 and is allowed to honestly fail.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import lt2
import loopres_recall_gate as lrg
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
        x = model.embed(ids) + model.pos.weight[:8]
        outs = []
        for _ in range(3):
            y = block(x, attn_mask=mask)
            outs.append(y.sum(dim=(0, 1)).double())
            x = x + y
    positions = 2 * 8
    want_closing = ((outs[-1] - outs[0]) / positions).float()
    want_loop = (sum((b - a) for a, b in zip(outs, outs[1:]))
                 / (positions * 2)).float()
    assert torch.allclose(got.closing, want_closing, atol=1e-4)
    assert torch.allclose(got.loop, want_loop, atol=1e-4)
    assert got.provenance["n_loops"] == 3
    assert got.provenance["model_digest"] == wsp.model_digest(model)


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


def test_placebo_refuses_zero_direction():
    dirs = wsp.DirectionSet(torch.zeros(8), torch.zeros(8), {})
    with pytest.raises(wsp.Refused, match="identically zero"):
        wsp.placebo_directions(dirs, seed=0)


# ---------------------------------------------------------------------------
# LoRA packaging


def test_lora_delta_matches_the_first_order_formula():
    model = tiny_lt2(d=16, loops=2)
    dirs = directions_of(model)
    # mlp.2 is 64 -> 16: non-square, so it can only take the writing side
    targets = (*wsp.DEFAULT_TARGETS, "looped.block.mlp.2")
    patch = wsp.build_lora_patch(model, dirs, scale=1.5, targets=targets)
    assert patch["targets"] == sorted(targets)

    modules = dict(model.named_modules())
    d_hat = dirs.closing / dirs.closing.norm()
    for name in targets:
        linear = modules[name]
        weight = linear.weight.detach()
        if linear.in_features == 16:
            want = 1.5 * torch.outer(weight @ dirs.closing, d_hat)
        else:
            want = 1.5 * torch.outer(dirs.closing, weight.T @ d_hat)
        key = f"base_model.model.{name}.lora_A.weight"
        a, b = patch["tensors"][key], patch["tensors"][f"base_model.model.{name}.lora_B.weight"]
        assert torch.allclose(b @ a, want, atol=1e-4)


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
        assert torch.allclose(loaded["tensors"][key], value, atol=1e-2)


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


def test_monotonic_effort_gate_units():
    ok = wsp.monotonic_effort_gate([0.2, 0.4, 0.7, 0.6], chosen=2,
                                   effort=[0.0, 0.1, 0.2, 0.3])
    assert ok["pass"] is True
    assert wsp.monotonic_effort_gate([0.2, 0.4, 0.3, 0.5], chosen=3)["pass"] is False
    assert wsp.monotonic_effort_gate([0.1, 0.2, 0.3, 0.4], chosen=3)["pass"] is False
    lower = wsp.monotonic_effort_gate([0.9, 0.5, 0.3, 0.2, 0.1], chosen=0,
                                      effort=[5, 4, 3, 2, 1])
    assert lower["at_boundary"] is True and lower["pass"] is False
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
        marker = 205
        assert task["tokens"].count(marker) == 1  # the contract is unique
        pos = task["contract_position"]
        assert task["tokens"][pos] == marker
        assert task["answer"] == task["tokens"][pos + 1]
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


def test_niah_recall_runs_the_gate_fixture():
    assert lrg.NTK_4K_CTX == 4096  # the default gate is the real 4k fixture
    report = wsp.score_niah_recall(tiny_lt2(d=16, loops=2), ctx_len=512, seed=2)
    assert report["n_keys"] == 4 and report["ctx_len"] == 512
    assert 0.0 <= report["recall"] <= 1.0


def test_run_gates_end_to_end_honest_battery(tmp_path: Path):
    model = tiny_lt2(d=16, loops=2, seed=1)
    tasks = wsp.build_closed_slice(4, min_context=512, seed=5)
    dirs = wsp.directions_from_tasks(model, tasks)
    patch = wsp.build_lora_patch(model, dirs, scale=1.0)
    report = wsp.run_gates(model, directions=dirs, patch=patch, seeds=(0,),
                           slice_tasks=tasks, niah_ctx=512, n_loops=2)
    assert report["schema"] == "wsp-gate-report/1"
    assert set(report["gates"]) == {"paired_seed_placebo", "closed_slice_nonregression",
                                    "niah_recall_nonregression", "dt_monotonic"}
    assert report["touched"] == sorted(patch["targets"])
    assert report["gates"]["dt_monotonic"]["pass"] is None  # no dt patch, not active
    assert report["verdict"] in ("pass", "fail")  # honest on a random-init model
    # the base model is untouched by the whole battery
    assert wsp.model_digest(model) == dirs.provenance["model_digest"]

    with pytest.raises(wsp.Refused, match="needs something to gate"):
        wsp.run_gates(model)
    with pytest.raises(wsp.Refused, match="no directions"):
        wsp.run_gates(model, patch=patch)  # no directions, no calibration either

    (tmp_path / "report.json").write_text(json.dumps(report))
    assert json.loads((tmp_path / "report.json").read_text())["schema"] == "wsp-gate-report/1"


def test_cli_gates_runs_and_writes_report(tmp_path: Path):
    out = tmp_path / "receipts" / "wsp-gates.json"
    rc = wsp.main(["gates", "--out", str(out), "--n-loops", "2", "--slice-tasks", "4",
                   "--niah-ctx", "512", "--seeds", "0"])
    assert rc in (0, 44)  # honest verdict either way
    report = json.loads(out.read_text())
    assert report["schema"] == "wsp-gate-report/1"
    assert "Weight-Space Patch" in wsp.__doc__


def test_cli_definitions_prints_schema_terms(capsys):
    assert wsp.main(["definitions"]) == 0
    captured = capsys.readouterr().out
    for term in ("closing direction", "Concept Country", "Closed 5k+", "Weight-Space Patch"):
        assert term in captured
