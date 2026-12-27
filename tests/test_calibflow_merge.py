from __future__ import annotations

import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from bench_calibflow_merge import MergeCase, _metrics, benchmark_case, main as bench_main, synthetic_case
from calibflow_merge import calibflow_merge, main as merge_main


@pytest.fixture(autouse=True)
def one_torch_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("count", range(4, 17))
def test_common_offset_and_order_invariance(count):
    rng = torch.Generator().manual_seed(count)

    def rand(*shape):
        return torch.randn(shape, generator=rng, dtype=torch.float64)

    base, offset = rand(3, 7), rand(3, 7)
    experts = [base + 0.1 * rand(3, 7) for _ in range(count)]
    rows = [rand(6, 7) for _ in experts]
    general = rand(5, 7)
    result = calibflow_merge(base, experts, rows, general=general)
    translated = calibflow_merge(base + offset, [w + offset for w in experts], rows, general=general)
    reversed_order = calibflow_merge(base, experts[::-1], rows[::-1], general=general)
    torch.testing.assert_close(translated - offset, result, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(reversed_order, result, rtol=1e-12, atol=1e-12)


def test_identical_nonzero_specialists_follow_analytic_flow_and_preserve_nullspace():
    base = torch.tensor([[1.5, 2.0, -4.0]], dtype=torch.float64)
    update = torch.tensor([[2.0, 0.0, 0.0]], dtype=base.dtype)
    experts = [base + update] * 4
    rows = torch.tensor([[1.0, 0.0, 0.0]], dtype=base.dtype)
    time = 0.6
    for lam in (0.0, 3.0):
        equilibrium = 4.0 / (4.0 + lam)
        expected = base + (equilibrium + (4.0 - equilibrium) * math.exp(-time * 3)) * update
        got = calibflow_merge(base, experts, [rows] * 4, general=rows, lambda_gen=lam, time_horizon=time)
        torch.testing.assert_close(got, expected, rtol=1e-12, atol=1e-12)
        assert torch.equal(got[:, 1:], base[:, 1:])
    zero_time = calibflow_merge(base, experts, time_horizon=0.0)
    torch.testing.assert_close(zero_time, base + 4 * update)


@pytest.mark.parametrize("width", [2, 40])
def test_zero_deltas_and_empty_calibration(width):
    base = torch.zeros((1, width), dtype=torch.float64)
    base[0, :2] = torch.tensor([3.0, -1.0])
    rows = torch.zeros_like(base)
    rows[0, 0] = 2.0
    empty = rows[:0]
    assert torch.equal(calibflow_merge(base, [base] * 16, [rows] * 16, general=rows), base)
    experts = [base + rows] * 3 + [base]
    no_observation = calibflow_merge(base, experts, [empty] * 4, general=empty)
    torch.testing.assert_close(no_observation, calibflow_merge(base, experts))
    # An unchanged specialist with observed inputs still demands the base function.
    with_observation = calibflow_merge(base, experts, [empty] * 3 + [rows])
    assert base[0, 0] < with_observation[0, 0] < no_observation[0, 0]


def test_prompt_grams_give_each_prompt_equal_weight_after_even_sampling():
    base = torch.zeros((1, 2), dtype=torch.float64)
    experts = [torch.tensor([[1.0, n]], dtype=base.dtype) for n in (-1.0, 1.0, 2.0, -2.0)]
    prompts = torch.zeros((2, 64, 2), dtype=base.dtype)
    # Selected positions are even. Ignored tokens are deliberately large.
    prompts[0, ::2, 0] = 100.0
    prompts[1, ::2, 1] = 0.01
    prompts[:, 1::2, 1] = 1e4
    sampled = torch.eye(2, dtype=base.dtype)
    got = calibflow_merge(base, experts, [prompts] * 4, general=prompts)
    expected = calibflow_merge(base, experts, [sampled] * 4, general=sampled)
    torch.testing.assert_close(got, expected, rtol=1e-12, atol=1e-12)


def test_strided_bf16_prompts_match_explicit_sampling():
    rng = torch.Generator().manual_seed(520)
    base = torch.zeros((2, 64), dtype=torch.float64)
    experts = [torch.randn(base.shape, generator=rng, dtype=base.dtype) for _ in range(4)]
    prompts = torch.randn((3, 131, 128), generator=rng, dtype=torch.bfloat16)[..., ::2]
    prompts[0].zero_()
    sampled = prompts[:, [i * 131 // 32 for i in range(32)]].to(base)
    got = calibflow_merge(base, experts, [prompts] * 4, general=prompts)
    expected = calibflow_merge(base, experts, [sampled] * 4, general=sampled)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


@pytest.mark.parametrize("width", [4, 40])
def test_two_pass_flow_matches_augmented_matrix_exponential(width):
    # Independent affine ODE solution using matrix_exp, not eigendecomposition.
    rng = torch.Generator().manual_seed(72)
    deltas = torch.randn((5, 2, width), generator=rng, dtype=torch.float64) * torch.arange(1, 6)[:, None, None]
    rows = torch.randn((5, 3, width), generator=rng, dtype=torch.float64)
    general = rows[0] + rows[-1]
    proxy = deltas.mT @ deltas / deltas.square().sum((1, 2))[:, None, None]
    cov = rows.mT @ rows / rows.square().sum((1, 2))[:, None, None]
    cosine = torch.nn.functional.cosine_similarity(proxy.flatten(1), cov.flatten(1))
    alpha = (0.42 + 0.75 * (1 - cosine / cosine.mean())).clip(0.24, 0.62)[:, None, None]
    grams = (1 - alpha) * proxy + alpha * cov
    initial = deltas.sum(0)
    lam, horizon = 1.7, 0.9

    def integrate(weights):
        weighted = grams * weights[:, None, None]
        hessian = weighted.sum(0) + lam * (general.mT @ general) / general.square().sum()
        forcing = (deltas @ weighted).sum(0)
        block = torch.zeros((width + 2, width + 2), dtype=deltas.dtype)
        block[:width, :width] = -hessian
        block[width:, :width] = forcing
        start = torch.cat([initial, torch.eye(2, dtype=deltas.dtype)], dim=1)
        return (start @ torch.matrix_exp(block * horizon * width / (5 + lam)))[:, :width]

    pilot = integrate(torch.ones(5, dtype=deltas.dtype))
    error = pilot - deltas
    log_r = (((error @ grams) * error).sum((1, 2)) / ((deltas @ grams) * deltas).sum((1, 2))).log()
    centered = log_r - log_r.median()
    scale = max(1.4826 * centered.abs().median().item(), 0.25)
    weights = torch.exp(math.log(1.26) * torch.tanh(centered / (2 * scale)))
    expected = integrate(5 * weights / weights.sum())
    assert not torch.allclose(expected, pilot)
    got = calibflow_merge(torch.zeros_like(initial), list(deltas), list(rows), general=general,
                         lambda_gen=lam, time_horizon=horizon)
    torch.testing.assert_close(got, expected, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("lam", [0.0, 1.7])
def test_wide_flow_matches_dense_flow_on_the_embedded_row_space(lam):
    rng = torch.Generator().manual_seed(484)

    def rand(rows):
        return torch.randn(rows, 5, generator=rng, dtype=torch.float64)

    base = rand(2)
    experts = [base + rand(2), base, base + 3 * rand(2), base, base + 0.2 * rand(2)]
    rows = [rand(2), rand(1), rand(0), rand(0), rand(3)]
    general = rand(4)
    wide = 48

    def pad(x):
        return torch.nn.functional.pad(x, (0, wide - base.shape[1]))

    expected = calibflow_merge(base, experts, rows, general=general, lambda_gen=lam)
    actual = calibflow_merge(pad(base), [pad(x) for x in experts], [pad(x) for x in rows],
                             general=pad(general), lambda_gen=lam, time_horizon=2.5 * 5 / wide)
    torch.testing.assert_close(actual, pad(expected), rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("count", [3, 17])
def test_rejects_specialist_counts_outside_supported_range(count):
    base = torch.zeros(2, 3)
    with pytest.raises(ValueError, match="4–16"):
        calibflow_merge(base, [base] * count)


def test_rejects_mismatched_inputs():
    base = torch.zeros(2, 3)
    experts = [torch.ones_like(base)] * 4
    with pytest.raises(ValueError, match="same shape"):
        calibflow_merge(base, experts[:3] + [base.T])
    with pytest.raises(ValueError, match="activation tensor per specialist"):
        calibflow_merge(base, experts, [base])
    with pytest.raises(ValueError, match="in_features"):
        calibflow_merge(base, experts, [base.T] * 4)
    with pytest.raises(ValueError, match="requires general"):
        calibflow_merge(base, experts, lambda_gen=1)


def test_merge_cli_mixed_safetensors_and_numpy(tmp_path):
    base = torch.ones((2, 4), dtype=torch.bfloat16)
    keys = {"layer.weight": base, "layer.bias": base[:, 0].contiguous(), "counter": torch.tensor(7)}
    base_file = tmp_path / "base.safetensors"
    save_file(keys, base_file)
    experts = [base + i for i in range(1, 5)]
    files, activations = [], []
    rows = torch.eye(4)
    for i, expert in enumerate(experts):
        path = tmp_path / f"expert-{i}.safetensors"
        save_file({"layer.weight": expert}, path)
        files.append(str(path))
        path = tmp_path / f"rows-{i}.npz"
        np.savez(path, **{"layer.weight": rows.numpy()})
        activations.append(str(path))
    out = tmp_path / "merged.safetensors"
    assert merge_main(["--base", str(base_file), "--specialists", *files, "--activations", *activations,
                       "--general-activations", activations[0], "--out", str(out)]) == 0
    saved = load_file(out)
    torch.testing.assert_close(saved["layer.weight"], calibflow_merge(base, experts, [rows] * 4, general=rows))
    assert torch.equal(saved["layer.bias"], keys["layer.bias"])
    assert torch.equal(saved["counter"], keys["counter"])


def test_npy_merge_and_local_benchmark(tmp_path, capsys):
    base = np.zeros((1, 4), dtype=np.float32)
    base_file, out = tmp_path / "base.npy", tmp_path / "merged.npy"
    np.save(base_file, base)
    experts, heldout = [], []
    for i, row in enumerate(np.eye(4, dtype=np.float32)):
        expert_path, input_path = tmp_path / f"expert-{i}.npy", tmp_path / f"input-{i}.npy"
        np.save(expert_path, row[None])
        np.save(input_path, row[None])
        experts.append(str(expert_path))
        heldout.append(str(input_path))
    weights = ["--base", str(base_file), "--specialists", *experts]
    assert merge_main([*weights, "--out", str(out)]) == 0
    np.testing.assert_array_equal(np.load(out), np.ones_like(base))
    assert bench_main(["local", *weights, "--heldout", *heldout, "--ties-density", "1", "--repeats", "1"]) == 0
    result = json.loads(capsys.readouterr().out)["runs"][0]["methods"]
    assert result["calibflow"]["task_retention"] == pytest.approx(1)
    assert result["ties"]["task_retention"] == pytest.approx(1)
    assert result["linear-50"]["task_retention"] == pytest.approx(1 - (1 - 0.5 / 4) ** 2)
    assert result["linear-50"]["cosine_interference"] == pytest.approx(0)
    assert all(m["merge_ms"] > 0 for m in result.values())


def test_weight_only_control_holds_general_anchor_and_heldout_rows_fixed():
    case = synthetic_case(4, seed=17)
    combined = benchmark_case(case, repeats=1, lambda_gen=1)
    control = benchmark_case(replace(case, activations=None), repeats=1, lambda_gen=1)

    assert "calibflow-weight-only" not in control
    for metric in ("task_retention", "worst_task_retention", "general_drift", "spectral_drift"):
        assert combined["calibflow-weight-only"][metric] == control["calibflow"][metric]
    assert combined["calibflow"]["task_retention"] != combined["calibflow-weight-only"]["task_retention"]


def test_heldout_scoring_distinguishes_exact_merge_from_reversed_update():
    base = torch.zeros((1, 4))
    experts = [row[None] for row in torch.eye(4)]
    case = MergeCase(base, experts, None, experts, None, None)
    merged = sum(experts[1:], experts[0])

    assert _metrics(merged, case)["task_retention"] == 1
    assert _metrics(-merged, case)["task_retention"] == -3


@pytest.mark.parametrize("count", [4, 8, 16])
def test_head_to_head_with_overlapping_calibrated_tasks(count):
    case: MergeCase = synthetic_case(count, seed=17)
    results = benchmark_case(case, repeats=1)
    flow, ties, linear = (results[k] for k in ("calibflow", "ties", "linear-50"))
    assert all(math.isfinite(v) for result in results.values() for v in result.values())
    assert flow["task_retention"] > max(ties["task_retention"], linear["task_retention"])
    assert flow["cosine_interference"] < min(ties["cosine_interference"], linear["cosine_interference"])
    assert linear["spectral_drift"] < flow["spectral_drift"]
