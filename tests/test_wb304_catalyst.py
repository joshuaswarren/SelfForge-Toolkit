"""Tests for the WB #304 catalyst merge, adapter cache and four-axis retention gate.

A tiny deterministic model stands in for the checkpoints. Every expected number is either
computed here from the formula, or comes from arithmetic done twice.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import catalyst_cache  # noqa: E402
import catalyst_merge  # noqa: E402
from catalyst_merge import Checkpoint  # noqa: E402
import four_axis_retention_gate as gate_mod  # noqa: E402

DTYPE = torch.bfloat16
ALPHA, RANK = 8.0, 1


def tensor(values, dtype=torch.float32):
    return torch.tensor(values, dtype=dtype)


def save_dir(path: Path, tensors: dict[str, torch.Tensor]) -> Path:
    from safetensors.torch import save_file

    path.mkdir(parents=True)
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(path / "model.safetensors"), metadata={"format": "pt"})
    return path


def read(dir):
    return dict(Checkpoint(dir))


def post_weights():
    return {
        "model.layers.0.self_attn.q_proj.weight": tensor([[1.0, 2.0], [3.0, 4.0]]),
        "model.layers.0.mlp.gate_proj.weight": tensor([[0.5, -0.5]]),
        "model.layers.0.mlp.experts.0.gate_proj.weight": tensor([[2.0, -2.0]]),
        "model.layers.0.mlp.experts.1.gate_proj.weight": tensor([[4.0, -4.0]]),
        "model.embed_tokens.weight": tensor([[1.0, 0.0], [0.0, 1.0]]),
        "model.ple.primes": tensor([10000019]).to(torch.int64),
    }


def save_post(path: Path) -> Path:
    return save_dir(path, post_weights())


def save_adapter(path: Path, modules: dict[str, tuple[list[float], list[float]]], post: Path | None = None,
                 rank: int = RANK, alpha: float = ALPHA, trained: bool = True) -> Path:
    """An adapter whose A/B shapes come from the model itself, so they always fit."""
    from safetensors.torch import save_file

    path.mkdir(parents=True)
    weights = {}
    for name, (a, b) in modules.items():
        shape = Checkpoint(post).shape(f"{name}.weight") if post else (len(b), len(a))
        weights[f"base_model.model.{name}.lora_A.weight"] = tensor([a]).reshape(rank, shape[1])
        weights[f"base_model.model.{name}.lora_B.weight"] = tensor([b]).reshape(shape[0], rank)
    if not trained:
        for key in list(weights):
            if ".lora_B." in key:
                weights[key] = torch.zeros_like(weights[key])
    save_file(weights, str(path / "adapter_model.safetensors"), metadata={"format": "pt"})
    (path / "adapter_config.json").write_text(json.dumps({"r": rank, "lora_alpha": alpha}))
    return path


def flat(*values):
    return tensor(list(values)).reshape(1, -1)


def close(a, b, tol=0.02):
    return torch.allclose(a.float(), b.float(), atol=tol, rtol=0)


def delta_of(a, b, alpha=ALPHA):
    return (tensor([b]).reshape(-1, 1).float() @ tensor([a]).reshape(1, -1).float()) * (alpha / RANK)


@pytest.fixture()
def tiny(tmp_path):
    return save_post(tmp_path / "post")


# ---------------------------------------------------------------------------
# fisher_mask
# ---------------------------------------------------------------------------

def test_mask_new_writes_the_highest_fisher():
    assert catalyst_merge.fisher_mask(tensor([10.0, 1.0, 5.0, 0.0]), 0.5, "new").tolist() == [True, False, True, False]


def test_mask_retained_writes_the_lowest_fisher():
    assert catalyst_merge.fisher_mask(tensor([10.0, 1.0, 5.0, 3.0]), 0.5, "retained").tolist() == [False, True, False, True]


def test_mask_never_writes_an_unmeasured_entry():
    assert catalyst_merge.fisher_mask(tensor([7.0, 0.0, 0.0, 0.0]), 1.0, "new").tolist() == [True, False, False, False]


def test_mask_rounds_half_up_so_a_third_of_four_is_one():
    assert catalyst_merge.fisher_mask(tensor([4.0, 3.0, 2.0, 1.0]), 1 / 3, "new").sum() == 1
    assert catalyst_merge.fisher_mask(tensor([4.0, 3.0, 2.0, 1.0]), 0.625, "new").sum() == 3  # 2.5 -> 3


def test_mask_ranks_each_expert_of_a_fused_tensor_by_itself():
    # one global ranking would spend the whole budget on expert 0 and leave expert 1 with nothing
    fisher = tensor([[[9.0, 7.0], [8.0, 0.0]], [[4.0, 1.0], [0.0, 0.0]]])  # [experts, out, in]
    mask = catalyst_merge.fisher_mask(fisher, 0.5, "new")
    assert mask[0].tolist() == [[True, False], [True, False]]  # expert 0: its 9 and its 8
    assert mask[1].tolist() == [[True, True], [False, False]]  # expert 1: both of its measured entries
    # a global ranking would write {9, 8, 7, 4}: expert 0 gets 7, which its own ranking denies


@pytest.mark.parametrize("mode", ["new", "retained"])
def test_fisher_partition_preserves_per_expert_tie_order(mode):
    fisher = tensor([[[0, 5, 5], [1, 5, 1]], [[3, 0, 3], [0, 0, 3]]])
    mask = catalyst_merge.fisher_mask(fisher, 0.375, mode)
    want0 = [[False, True, True], [False, False, False]] if mode == "new" else [
        [False, False, False], [True, False, True]]
    assert mask.tolist() == [want0, [[True, False, True], [False, False, False]]]


def test_mask_refuses_bad_input():
    with pytest.raises(catalyst_merge.Refused, match="fisher_on"):
        catalyst_merge.fisher_mask(tensor([1.0]), 0.5, "beats")
    with pytest.raises(catalyst_merge.Refused, match="rho"):
        catalyst_merge.fisher_mask(tensor([1.0]), 0.0, "new")
    with pytest.raises(catalyst_merge.Refused, match="finite"):
        catalyst_merge.fisher_mask(tensor([float("nan")]), 0.5, "new")
    with pytest.raises(catalyst_merge.Refused, match="not negative"):
        catalyst_merge.fisher_mask(tensor([-1.0]), 0.5, "new")


# ---------------------------------------------------------------------------
# merge_tensor and merge
# ---------------------------------------------------------------------------

def test_merge_tensor_is_the_formula():
    post, sim, sim_ft = tensor([1.0]), tensor([5.0]), tensor([9.0])
    assert close(catalyst_merge.merge_tensor(post, sim, sim_ft, torch.tensor([True]), 0.25), tensor([2.0]))
    assert close(catalyst_merge.merge_tensor(post, sim, sim_ft, torch.tensor([True]), 1.0), tensor([5.0]))


@pytest.mark.parametrize("sim, sim_ft", [([9.0], [1.0]), ([1.0], [9.0])])  # negative and positive deltas
def test_masked_off_entries_keep_their_exact_bits(sim, sim_ft):
    merged = catalyst_merge.merge_tensor(tensor([1.0, float("-0.0")]), tensor(sim), tensor(sim_ft),
                                         torch.tensor([True, False]), 1.0)
    assert str(merged[1].item()) == "-0.0"  # adding a masked zero turns -0.0 into +0.0


def test_merge_writes_only_the_mask_and_counts_it(tmp_path):
    post = read(save_post(tmp_path / "post"))
    sim = {"model.layers.0.self_attn.q_proj.weight": tensor([[0.0, 0.0], [0.0, 0.0]])}
    sim_ft = {"model.layers.0.self_attn.q_proj.weight": tensor([[2.0, 4.0], [6.0, 8.0]])}
    fisher = {"model.layers.0.self_attn.q_proj.weight": tensor([[8.0, 0.0], [0.0, 4.0]])}
    report = {}
    out = dict(catalyst_merge.merge(post, sim, sim_ft, fisher, rho=0.5, fisher_on="new", lambdas=(0.25, 1.0), report=report))
    assert report["written"] == 2 and report["entries"] == 4 and report["unmeasured"] == 2
    assert report["changed"][0.25] == 2 and report["by_class"]["full_attn_q"] == 2
    start = post["model.layers.0.self_attn.q_proj.weight"]
    delta = tensor([[2.0, 4.0], [6.0, 8.0]])
    written = torch.tensor([[True, False], [False, True]])  # the two entries with Fisher above 0
    for lam in (0.25, 1.0):
        assert close(out["model.layers.0.self_attn.q_proj.weight"][lam],
                     torch.where(written, start + lam * delta, start))
    catalyst_merge.check_report(report)


@pytest.mark.parametrize("rho", [0.2, 0.9])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float64])
def test_lambda_sweep_matches_dense_formula_and_receipt_bits(rho, dtype):
    key = "model.layers.0.self_attn.q_proj.weight"
    # Noncontiguous FP64 weights exercise the strided packing path, signed
    # zero preservation, and the required FP32 intermediate round trip.
    post = tensor([[-0., 2., -3.], [1.00000000001, 8., 17.5]], torch.float64).T
    before = tensor([[2., 3., 0.], [1., -1., 8.]], torch.float64).T
    after = tensor([[1., 6., 5.], [-2., 7., 11.]], torch.float64).T
    fisher = tensor([[0., 3., 3.], [2., 3., 5.]]).T
    mask = catalyst_merge.fisher_mask(fisher, rho, "new")
    report = {}
    result = dict(catalyst_merge.merge(
        {key: post}, {key: before}, {key: after}, {key: fisher},
        rho=rho, fisher_on="new", dtype=dtype, report=report,
    ))[key]
    for lam, actual in result.items():
        reference = catalyst_merge.merge_tensor(post, before, after, mask, lam).to(dtype)
        assert torch.equal(actual.contiguous().view(torch.uint8), reference.contiguous().view(torch.uint8))
        assert report["changed"][lam] == int((reference != post.to(dtype)).sum())
    assert report["written"] == int(mask.sum()) and report["unmeasured"] == 1


def test_merge_keeps_the_output_type_of_every_other_tensor(tmp_path):
    post = {"kept": tensor([1.0])}
    report = {}
    out = dict(catalyst_merge.merge(post, {}, {}, {}, rho=0.5, fisher_on="new", lambdas=(1.0,), report=report))
    assert out["kept"][1.0].dtype == DTYPE and report["not_simulated"] == ["kept"]


def test_merge_passes_integer_buffers_through_bit_exact(tmp_path):
    post = {"packed": tensor([10000019]).to(torch.int64)}
    out = dict(catalyst_merge.merge(post, {}, {}, {}, rho=0.5, fisher_on="new", lambdas=(1.0,)))
    assert out["packed"][1.0].dtype == torch.int64 and out["packed"][1.0][0] == 10000019


def test_merge_refuses_a_silent_no_op(tmp_path):
    post = {"w": tensor([1.0])}
    report = {}
    list(catalyst_merge.merge(post, {"w": tensor([1.0])}, {"w": tensor([1.0])}, {}, rho=0.5, fisher_on="new",
                              lambdas=(1.0,), report=report))
    with pytest.raises(catalyst_merge.Refused, match="writes nothing"):
        catalyst_merge.check_report(report)


def test_merge_refuses_an_update_that_rounds_to_nothing(tmp_path):
    post = {"w": tensor([1.0])}
    report = {}
    list(catalyst_merge.merge(post, {"w": tensor([1.0])}, {"w": tensor([1.0 + 1e-4])}, {"w": tensor([1.0])},
                              rho=1.0, fisher_on="new", lambdas=(0.5,), report=report))
    with pytest.raises(catalyst_merge.Refused, match="rounding"):
        catalyst_merge.check_report(report)


def test_merge_refuses_mismatched_inputs(tmp_path):
    post, sim = {"w": tensor([1.0])}, {"w": tensor([1.0])}
    with pytest.raises(catalyst_merge.Refused, match="sim and sim_ft"):
        list(catalyst_merge.merge(post, sim, {"x": tensor([1.0])}, {}, rho=1.0, fisher_on="new"))
    with pytest.raises(catalyst_merge.Refused, match="not in post"):
        list(catalyst_merge.merge(post, {**sim, "x": tensor([1.0])}, {**sim, "x": tensor([1.0])}, {}, rho=1.0, fisher_on="new"))
    with pytest.raises(catalyst_merge.Refused, match="no Fisher"):
        list(catalyst_merge.merge(post, sim, {"w": tensor([2.0])}, {}, rho=1.0, fisher_on="new"))
    with pytest.raises(catalyst_merge.Refused, match="Fisher has shape"):
        list(catalyst_merge.merge(post, sim, {"w": tensor([2.0])}, {"w": tensor([1.0, 2.0])}, rho=1.0, fisher_on="new"))
    with pytest.raises(catalyst_merge.Refused, match="shapes differ"):
        list(catalyst_merge.merge(post, sim, {"w": tensor([2.0, 3.0])}, {"w": tensor([1.0])}, rho=1.0, fisher_on="new"))
    with pytest.raises(catalyst_merge.Refused, match="the simulated model's is not"):
        list(catalyst_merge.merge({"w": tensor([1.0])}, {"w": tensor([1]).to(torch.int64)},
                                  {"w": tensor([1]).to(torch.int64)}, {}, rho=1.0, fisher_on="new"))


def test_merge_refuses_bad_lambdas_and_nonfinite_weights(tmp_path):
    post, sim, sim_ft, fisher = {"w": tensor([1.0])}, {"w": tensor([1.0])}, {"w": tensor([3.0])}, {"w": tensor([1.0])}
    for lambdas in ((), (0.5, 0.5), (1.5,), (-1.0,)):
        with pytest.raises(catalyst_merge.Refused, match="lambdas"):
            list(catalyst_merge.merge(post, sim, sim_ft, fisher, rho=1.0, fisher_on="new", lambdas=lambdas))
    with pytest.raises(catalyst_merge.Refused, match="not finite"):
        list(catalyst_merge.merge({"w": tensor([float("inf")])}, sim, sim_ft, fisher, rho=1.0, fisher_on="new"))
    with pytest.raises(catalyst_merge.Refused, match="not finite"):
        list(catalyst_merge.merge(post, {"w": tensor([float("nan")])}, sim_ft, fisher, rho=1.0, fisher_on="new"))


def test_merge_refuses_a_half_updated_tensor(tmp_path):
    post = {"w": tensor([1.0]), "v": tensor([1.0])}
    sim = {"w": tensor([1.0]), "v": tensor([1.0])}
    sim_ft = {"w": tensor([2.0]), "v": tensor([1.0])}
    with pytest.raises(catalyst_merge.Refused, match="no Fisher"):
        list(catalyst_merge.merge(post, sim, sim_ft, {"v": tensor([1.0])}, rho=1.0, fisher_on="new"))


# ---------------------------------------------------------------------------
# the catalyst: key resolution, scaling, simulate
# ---------------------------------------------------------------------------

def test_catalyst_targets_maps_every_key_exactly_once(tiny):
    def pair(name):
        return {f"{name}.lora_A.weight": tensor([[1.0]]), f"{name}.lora_B.weight": tensor([[1.0]])}
    adapter = {**pair("model.layers.0.self_attn.q_proj"), **pair("model.layers.0.mlp.gate_proj")}
    targets = catalyst_merge.catalyst_targets(read(tiny), adapter, {"r": 1, "lora_alpha": 2})
    assert set(targets) == {"model.layers.0.self_attn.q_proj.weight", "model.layers.0.mlp.gate_proj.weight"}


def test_catalyst_targets_handles_the_composite_class_prefix(tiny):
    side = "base_model.model.model.model.layers.0.self_attn.q_proj.{}.weight"
    adapter = {side.format(s): tensor([[1.0]]) for s in ("lora_A", "lora_B")}
    targets = catalyst_merge.catalyst_targets(read(tiny), adapter, {"r": 1, "lora_alpha": 2})
    assert list(targets) == ["model.layers.0.self_attn.q_proj.weight"]


def test_catalyst_targets_refuses_stray_and_ambiguous_keys(tiny):
    name = "model.layers.0.self_attn.q_proj"
    one = {f"{name}.{s}.weight": tensor([[1.0]]) for s in ("lora_A", "lora_B")}
    model = read(tiny)
    with pytest.raises(catalyst_merge.Refused, match="not LoRA pairs"):
        catalyst_merge.catalyst_targets(model, {**one, f"{name}.lora_C.weight": tensor([[1.0]])}, {"r": 1, "lora_alpha": 2})
    with pytest.raises(catalyst_merge.Refused, match="two adapter modules"):
        twin = {f"model.model.{name.removeprefix('model.')}.{s}.weight": tensor([[1.0]]) for s in ("lora_A", "lora_B")}
        catalyst_merge.catalyst_targets(model, {**one, **twin}, {"r": 1, "lora_alpha": 2})
    with pytest.raises(catalyst_merge.Refused, match="modules_to_save"):
        catalyst_merge.catalyst_targets(model, one, {"r": 1, "lora_alpha": 2, "modules_to_save": ["x"]})
    with pytest.raises(catalyst_merge.Refused, match="bias"):
        catalyst_merge.catalyst_targets(model, one, {"r": 1, "lora_alpha": 2, "bias": "all"})


def test_catalyst_delta_uses_alpha_over_rank(tmp_path):
    adapter = {"x.lora_A.weight": tensor([2.0, 2.0, 2.0, 2.0]).reshape(4, 1),
               "x.lora_B.weight": tensor([3.0, 3.0, 3.0, 3.0]).reshape(1, 4)}
    keys = ("x.lora_A.weight", "x.lora_B.weight")
    assert close(catalyst_merge.catalyst_delta(adapter, keys, {"r": 4, "lora_alpha": 8}), tensor([48.0]))  # 3 * 2 * 8/4
    rs = catalyst_merge.catalyst_delta(adapter, keys, {"r": 4, "lora_alpha": 8, "use_rslora": True})
    assert close(rs, tensor([96.0]))  # alpha is scaled by sqrt(r), so 16/4
    with pytest.raises(catalyst_merge.Refused, match="rank"):
        catalyst_merge.catalyst_delta(adapter, keys, {"r": 2, "lora_alpha": 8})


def test_simulate_applies_the_catalyst_and_keeps_the_rest(tmp_path, tiny):
    adapter = save_adapter(tmp_path / "adapter", {
        "model.layers.0.self_attn.q_proj": ([1.0, 0.0], [4.0, -2.0]),
        "model.layers.0.mlp.gate_proj": ([0.0, 4.0], [0.5]),
    }, post=tiny)
    weights, config = catalyst_merge.soup.load_adapter_dir(adapter)
    names = ["model.layers.0.self_attn.q_proj.weight", "model.layers.0.mlp.gate_proj.weight",
             "model.embed_tokens.weight", "model.ple.primes"]
    out = dict(catalyst_merge.simulate(read(tiny), weights, config, names=names))
    start = read(tiny)
    for name in ("model.layers.0.self_attn.q_proj.weight", "model.layers.0.mlp.gate_proj.weight"):
        pair = next(k for k in weights if k.startswith(f"base_model.model.{name[:-7]}.lora_A"))
        keys = (pair, pair.replace(".lora_A.", ".lora_B."))
        assert close(out[name], start[name] + catalyst_merge.catalyst_delta(weights, keys, config))
    assert out["model.embed_tokens.weight"].dtype == DTYPE
    assert out["model.ple.primes"].dtype == torch.int64


def test_simulate_refuses_an_adapter_that_does_not_fit(tmp_path, tiny):
    with pytest.raises(catalyst_merge.Refused, match="the adapter gives"):
        list(catalyst_merge.simulate(read(tiny), {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": tensor([[1.0]]),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": tensor([[1.0]])},
            {"r": 1, "lora_alpha": 8}))


# ---------------------------------------------------------------------------
# merge_dirs: whole directories, one output per lambda
# ---------------------------------------------------------------------------

SIM = {
    "model.layers.0.self_attn.q_proj.weight": tensor([[0.0, 0.0], [0.0, 0.0]]),
    "model.layers.0.mlp.gate_proj.weight": tensor([[0.0, 0.0]]),
    "model.layers.0.mlp.experts.0.gate_proj.weight": tensor([[0.0, 0.0]]),
    "model.layers.0.mlp.experts.1.gate_proj.weight": tensor([[0.0, 0.0]]),
    "model.embed_tokens.weight": tensor([[1.0, 0.0], [0.0, 1.0]]),
    "model.ple.primes": tensor([10000019]).to(torch.int64),
}
SIM_FT = {
    "model.layers.0.self_attn.q_proj.weight": tensor([[2.0, 4.0], [6.0, 8.0]]),
    "model.layers.0.mlp.gate_proj.weight": tensor([[1.0, -1.0]]),
    "model.layers.0.mlp.experts.0.gate_proj.weight": tensor([[2.0, 2.0]]),
    "model.layers.0.mlp.experts.1.gate_proj.weight": tensor([[0.0, 0.0]]),
    "model.embed_tokens.weight": tensor([[1.0, 0.0], [0.0, 1.0]]),
    "model.ple.primes": tensor([10000019]).to(torch.int64),
}
FISHER = {
    "model.layers.0.self_attn.q_proj.weight": tensor([[8.0, 0.0], [0.0, 4.0]]),
    "model.layers.0.mlp.gate_proj.weight": tensor([[1.0, 2.0]]),
    "model.layers.0.mlp.experts.0.gate_proj.weight": tensor([[3.0, 0.0]]),
}


def test_merge_dirs_writes_a_model_per_lambda_with_a_receipt(tmp_path, tiny):
    from safetensors.torch import load_file, save_file

    sim, sim_ft = save_dir(tmp_path / "sim", SIM), save_dir(tmp_path / "sim_ft", SIM_FT)
    fisher = tmp_path / "fisher.safetensors"
    save_file(FISHER, str(fisher), metadata={"format": "pt"})

    out = tmp_path / "merged"
    receipts = catalyst_merge.merge_dirs(tiny, sim, sim_ft, fisher, out, rho=0.5, fisher_on="new")
    assert [d.name for d in sorted(out.iterdir())] == ["lambda-0.25", "lambda-0.5", "lambda-0.75", "lambda-1"]
    # two tensors changed; each written group is exactly half its entries; expert 1 is unmeasured
    for receipt in receipts.values():
        assert receipt["written"] == 4 and receipt["entries"] == 14 and receipt["unmeasured"] == 3
        assert receipt["by_class"]["full_attn_q"] == 2 and receipt["by_class"]["mlp"] == 1
        assert receipt["by_class"]["moe_expert"] == 1
    for name, receipt in receipts.items():
        lam = receipt["lambda"]
        merged = load_file(str(out / name / "model.safetensors"))
        start = post_weights()
        # the mask writes the entries with Fisher above 0, at most rho of each tensor
        assert close(merged["model.layers.0.self_attn.q_proj.weight"],
                     torch.where(torch.tensor([[True, False], [False, True]]),
                                 start["model.layers.0.self_attn.q_proj.weight"] + lam * tensor([[2.0, 4.0], [6.0, 8.0]]),
                                 start["model.layers.0.self_attn.q_proj.weight"]).to(DTYPE))
        assert close(merged["model.layers.0.mlp.gate_proj.weight"],
                     torch.where(torch.tensor([[False, True]]),
                                 start["model.layers.0.mlp.gate_proj.weight"] + lam * tensor([[1.0, -1.0]]),
                                 start["model.layers.0.mlp.gate_proj.weight"]).to(DTYPE))  # the higher-Fisher column
        assert close(merged["model.layers.0.mlp.experts.0.gate_proj.weight"],
                     torch.where(torch.tensor([[True, False]]),
                                 start["model.layers.0.mlp.experts.0.gate_proj.weight"] + lam * tensor([[2.0, 2.0]]),
                                 start["model.layers.0.mlp.experts.0.gate_proj.weight"]).to(DTYPE))
        assert close(merged["model.layers.0.mlp.experts.1.gate_proj.weight"], tensor([[4.0, -4.0]], dtype=DTYPE))
        assert merged["model.ple.primes"].dtype == torch.int64 and merged["model.ple.primes"][0] == 10000019
        assert receipt["not_simulated"] == []  # the embedding is simulated, it just does not change
    assert set(load_file(str(out / "lambda-1" / "model.safetensors"))) == set(SIM)  # one shard, like the post model


def test_merge_dirs_refuses_an_existing_output_before_reading(tmp_path, tiny):
    out = tmp_path / "merged"
    out.mkdir()
    with pytest.raises(catalyst_merge.Refused, match="exists"):
        catalyst_merge.merge_dirs(tiny, tiny, tiny, tmp_path / "none", out, rho=0.5, fisher_on="new")


def test_merge_dirs_refuses_differing_sim_and_sim_ft(tmp_path, tiny):
    sim = save_dir(tmp_path / "sim", SIM)
    sim_ft = save_dir(tmp_path / "sim_ft", {**SIM_FT, "model.layers.0.mlp.experts.2.gate_proj.weight": tensor([[0.0]])})
    with pytest.raises(catalyst_merge.Refused, match="sim and sim_ft"):
        catalyst_merge.merge_dirs(tiny, sim, sim_ft, tmp_path / "f", tmp_path / "out", rho=1.0, fisher_on="new")


def test_simulate_dir_writes_a_model(tmp_path, tiny):
    adapter = save_adapter(tmp_path / "adapter", {"model.layers.0.mlp.gate_proj": ([0.0, 1.0], [1.0])}, post=tiny)
    out = tmp_path / "sim"
    catalyst_merge.simulate_dir(tiny, adapter, out)
    from safetensors.torch import load_file

    sim = load_file(str(out / "model.safetensors"))
    assert close(sim["model.layers.0.mlp.gate_proj.weight"], tensor([[0.5, 7.5]], dtype=DTYPE))
    assert json.loads((out / "catalyst_merge.json").read_text())["post"] == str(tiny)
    with pytest.raises(catalyst_merge.Refused, match="exists"):
        catalyst_merge.simulate_dir(tiny, adapter, out)


def test_cli_refuses_with_44(tmp_path, tiny, capsys):
    sim = save_dir(tmp_path / "sim", read(tiny))
    assert catalyst_merge.main(["merge", "--post", str(tiny), "--sim", str(sim), "--sim-ft", str(sim),
                                "--fisher", str(tmp_path / "none"), "--rho", "1", "--out", str(tmp_path / "o")]) == 44
    assert "refused" in json.loads(capsys.readouterr().out)


# ---------------------------------------------------------------------------
# Fisher accumulation
# ---------------------------------------------------------------------------

def test_accumulate_fisher_is_the_mean_squared_gradient(tmp_path):
    model = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(tensor([[1.0, -1.0]]))
    items = [(tensor([2.0, 0.0]), tensor([-2.0])), (tensor([0.0, 3.0]), tensor([3.0]))]

    def loss_fn(m, item):
        x, y = item
        return ((m(x) - y) ** 2).sum() / 2

    fisher = catalyst_merge.accumulate_fisher(model, loss_fn, items)
    # d/dw = (wx - y) x; square it, then average the two examples
    assert close(fisher["weight"], (tensor([[64.0, 0.0]]) + tensor([[0.0, 324.0]])) / 2)
    with pytest.raises(catalyst_merge.Refused, match="one example"):
        catalyst_merge.accumulate_fisher(model, loss_fn, [])


# ---------------------------------------------------------------------------
# catalyst_cache
# ---------------------------------------------------------------------------

RECIPE = {"data": "fineweb-sample", "steps": 300, "rank": RANK, "seed": 7}
MODULES = {"model.layers.0.mlp.experts.0.gate_proj": ([1.0, 0.0], [4.0]),
           "model.layers.0.mlp.experts.1.gate_proj": ([0.0, 1.0], [-4.0])}


def _post(tmp_path: Path) -> Path:
    return save_post(tmp_path / "post")


def test_cache_key_changes_with_the_model_and_the_recipe(tmp_path):
    post, same = _post(tmp_path / "a"), _post(tmp_path / "b")
    assert catalyst_cache.cache_key(post, RECIPE) == catalyst_cache.cache_key(same, RECIPE)
    twin_weights = {**post_weights(), "model.layers.0.mlp.experts.1.gate_proj.weight": tensor([[5.0, -5.0]])}
    twin = save_dir(tmp_path / "twin", twin_weights)  # same names, shapes and shard sizes, different numbers
    assert catalyst_cache.cache_key(twin, RECIPE) != catalyst_cache.cache_key(post, RECIPE)
    assert catalyst_cache.cache_key(post, {**RECIPE, "steps": 301}) != catalyst_cache.cache_key(post, RECIPE)
    with pytest.raises(catalyst_cache.Refused, match="recipe"):
        catalyst_cache.cache_key(post, {})


def test_cache_store_find_and_tamper_round_trip(tmp_path):
    post = _post(tmp_path)
    adapter = save_adapter(tmp_path / "adapter", MODULES, post=post)
    cache = catalyst_cache.CatalystCache(tmp_path / "cache")

    def build(work: Path) -> None:
        for name in ("adapter_model.safetensors", "adapter_config.json"):
            (work / name).write_bytes((adapter / name).read_bytes())

    entry = cache.get_or_build(post, RECIPE, build)
    assert entry.name == catalyst_cache.cache_key(post, RECIPE)
    manifest = json.loads((entry / "catalyst.json").read_text())
    assert manifest["layout"] == "moe" and manifest["experts"] == 2 and manifest["experts_with_adapter"] == 2
    assert cache.find(post, RECIPE) == entry
    assert cache.find(post, {**RECIPE, "seed": 8}) is None
    weights = entry / "adapter_model.safetensors"
    weights.write_bytes(weights.read_bytes()[:-1])  # flip the tail: the entry must stop serving
    with pytest.raises(catalyst_cache.Refused, match="damaged"):
        cache.find(post, RECIPE)
    assert cache.get_or_build(post, RECIPE, build) == entry  # the rebuild replaces the damaged one
    assert cache.find(post, RECIPE) == entry  # and serves again


def test_cache_rejects_an_untrained_adapter(tmp_path):
    post = _post(tmp_path)
    zero = save_adapter(tmp_path / "zero", MODULES, post=post, trained=False)
    cache = catalyst_cache.CatalystCache(tmp_path / "cache")

    def copy(work: Path, source: Path) -> None:
        for name in ("adapter_model.safetensors", "adapter_config.json"):
            (work / name).write_bytes((source / name).read_bytes())

    with pytest.raises(catalyst_cache.Refused, match="never trained"):
        cache.get_or_build(post, RECIPE, lambda w: copy(w, zero))
    bad = save_adapter(tmp_path / "bad", {"model.embed_tokens": ([1.0, 0.0], [4.0])})  # rank 1 on a 2x2 weight
    with pytest.raises(catalyst_cache.Refused, match="the adapter gives"):
        cache.get_or_build(post, RECIPE, lambda w: copy(w, bad))


def test_cache_cli_exit_codes(tmp_path, capsys):
    post, recipe = _post(tmp_path), tmp_path / "recipe.json"
    recipe.write_text(json.dumps(RECIPE))
    assert catalyst_cache.main(["find", "--cache", str(tmp_path / "c"), "--post", str(post), "--recipe", str(recipe)]) == 1
    assert json.loads(capsys.readouterr().out)["found"] is None
    assert catalyst_cache.main(["store", "--cache", str(tmp_path / "c"), "--post", str(post),
                                "--recipe", str(recipe), "--adapter", str(tmp_path / "missing")]) == catalyst_cache.REFUSE


# ---------------------------------------------------------------------------
# four-axis retention gate
# ---------------------------------------------------------------------------

def run(seed, math=0.9, coding=0.9, tool=0.9, close_rate=0.9, target=None, ids=32):
    axes = {
        "math": [{"id": f"m{i}", "ok": i / ids < math} for i in range(ids)],
        "coding": [{"id": f"c{i}", "ok": i / ids < coding} for i in range(ids)],
        "tool_use": [{"id": f"t{i}", "ok": i / ids < tool} for i in range(ids)],
        "think_close": [{"id": f"k{i}", "text": "42 </think> answer" if i / ids < close_rate else "42 unfinished"}
                        for i in range(ids)],
    }
    return {"seed": seed, "axes": axes, **({"target": target} if target is not None else {})}


def test_closes_think_answers():
    assert gate_mod.closes_think("step</think> 42") and gate_mod.closes_think("<think>step</think> 42")
    assert not gate_mod.closes_think("step")  # never closed
    assert not gate_mod.closes_think("no tags at all")
    assert not gate_mod.closes_think("one</think> two</think>")  # closed twice
    assert not gate_mod.closes_think("one</think> <think>again")  # opened after closing


def test_gate_passes_a_healthy_candidate_and_reports_the_best_lambda():
    result = gate_mod.gate([run(1), run(2), run(3)],
                           {"lambda-0.25": [run(4, math=0.97, target=0.3), run(5, math=0.97, target=0.3), run(6, math=0.97, target=0.3)],
                            "lambda-1": [run(7, math=0.95, target=0.7), run(8, math=0.95, target=0.7), run(9, math=0.95, target=0.7)]})
    assert result["passed"] == ["lambda-0.25", "lambda-1"] and result["best"] == "lambda-1"
    assert result["axes"]["math"]["floor"] == pytest.approx(1 / 32)


def test_gate_rejects_a_real_drop_on_one_axis():
    result = gate_mod.gate([run(1), run(2), run(3)], {"cand": [run(4, coding=0.8), run(5, coding=0.8), run(6, coding=0.8)]})
    assert not result["passed"] and result["candidates"]["cand"]["failed_axes"] == ["coding"]


def test_gate_floor_scales_with_the_reference_runs():
    noisy = [run(1, math=0.75), run(2, math=1.0), run(3, math=0.75), run(4, math=1.0)]
    result = gate_mod.gate(noisy, {"cand": [run(5, math=0.7), run(6, math=0.7), run(7, math=0.7)]}, max_floor=0.6)
    assert result["passed"]  # sigma is 0.144, so the floor is 0.289: a drop of 0.2 is inside it
    with pytest.raises(gate_mod.Refused, match="Add items"):
        gate_mod.gate(noisy, {"cand": [run(5, math=0.7), run(6, math=0.7), run(7, math=0.7)]}, max_floor=0.2)


def test_gate_floor_never_drops_below_one_item():
    exact = [run(1), run(2), run(3)]  # identical runs: sigma is 0
    result = gate_mod.gate(exact, {"cand": [run(4, math=1 - 1 / 32), run(5, math=1 - 1 / 32), run(6, math=1 - 1 / 32)]})
    assert result["passed"] and result["axes"]["math"]["floor"] == pytest.approx(1 / 32)
    assert not gate_mod.gate(exact, {"cand": [run(4, math=0.84), run(5, math=0.84), run(6, math=0.84)]})["passed"]


def test_gate_refuses_inputs_that_cannot_decide():
    with pytest.raises(gate_mod.Refused, match="the gate needs"):
        gate_mod.gate([run(1)], {"cand": [run(2)] * 3})
    with pytest.raises(gate_mod.Refused, match="seed of its own"):
        gate_mod.gate([run(1), run(1), run(3)], {"cand": [run(4), run(5), run(6)]})
    with pytest.raises(gate_mod.Refused, match="different items"):
        gate_mod.gate([run(1), run(2), run(3)], {"cand": [run(4, ids=16), run(5, ids=16), run(6, ids=16)]})
    with pytest.raises(gate_mod.Refused, match="no candidate"):
        gate_mod.gate([run(1), run(2), run(3)], {})
    with pytest.raises(gate_mod.Refused, match="Add items"):
        gate_mod.gate([run(1, tool=0.5), run(2, tool=1.0), run(3, tool=1.0)], {"cand": [run(4), run(5), run(6)]})
    with pytest.raises(gate_mod.Refused, match="in every run or in none"):
        gate_mod.gate([run(1), run(2), run(3)], {"cand": [run(4, target=0.5), run(5), run(6)]})


def test_gate_think_close_counts_the_answers():
    result = gate_mod.gate([run(1), run(2), run(3)], {"cand": [run(4, close_rate=0.8), run(5, close_rate=0.8), run(6, close_rate=0.8)]})
    assert result["candidates"]["cand"]["failed_axes"] == ["think_close"]
    assert result["axes"]["think_close"]["reference"] == pytest.approx(29 / 32)


def test_gate_names_the_best_of_a_sweep_and_reports_its_target():
    result = gate_mod.gate([run(1), run(2), run(3)],
                           {"lambda-0.25": [run(4, target=0.3), run(5, target=0.3), run(6, target=0.3)],
                            "lambda-1": [run(7, target=0.7), run(8, target=0.7), run(9, target=0.7)]})
    assert result["best"] == "lambda-1" and result["candidates"]["lambda-1"]["target"] == pytest.approx(0.7)


def test_gate_cli(tmp_path, capsys):
    d = tmp_path
    for name, runs in (("ref", [run(1), run(2), run(3)]), ("cand", [run(4), run(5), run(6)])):
        for i, r in enumerate(runs):
            (d / f"{name}{i}.json").write_text(json.dumps(r))
    rc = gate_mod.main(["--reference", str(d / "ref0.json"), str(d / "ref1.json"), str(d / "ref2.json"),
                        "--candidate", "cand", str(d / "cand0.json"), str(d / "cand1.json"), str(d / "cand2.json")])
    assert rc == 0 and json.loads(capsys.readouterr().out)["best"] is None
    (d / "bad.json").write_text("{}")
    assert gate_mod.main(["--reference", str(d / "bad.json"), "--candidate", "cand", str(d / "cand0.json")]) == gate_mod.REFUSE
    assert "the gate needs 3" in capsys.readouterr().out
    assert gate_mod.main(["--reference", str(d / "ref0.json"), "--candidate", "same", str(d / "cand0.json"),
                          "--candidate", "same", str(d / "cand1.json")]) == gate_mod.REFUSE
    assert "must differ" in capsys.readouterr().out
