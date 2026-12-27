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
import calibflow_merge as cm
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


def test_cholesky_clenshaw_spectral_step_matches_eigh_and_handles_fallbacks():
    # Verify uniform scalar approximation accuracy on [0, 1e8] for both presets.
    xs = np.concatenate(([0.0], np.geomspace(1e-8, 1e8, 4096)))
    xs_pos = np.where(xs > 0.0, xs, 1.0)
    exact = np.where(xs > 0.0, -np.expm1(-xs_pos) / xs_pos, 1.0)
    for gamma, degree, tol in ((0.10, 14, 5e-8), (0.05, 32, 5e-15)):
        coeffs = cm._cheb_phi1_coeffs(gamma, degree)
        s = 2.0 / (1.0 + gamma * xs) - 1.0
        b1 = np.zeros_like(s)
        b2 = np.zeros_like(s)
        for ck in coeffs[:0:-1]:
            b0 = 2.0 * s * b1 - b2 + ck
            b2, b1 = b1, b0
        approx = s * b1 - b2 + coeffs[0]
        assert float(np.max(np.abs(approx - exact))) < tol

    rng = torch.Generator().manual_seed(314)
    # FP64 Cholesky-Clenshaw path (n=144, q=16 -> q/n <= 0.15)
    f64 = torch.randn((144, 180), generator=rng, dtype=torch.float64) / 14.0
    h64 = f64 @ f64.mT
    g64 = torch.randn((16, 144), generator=rng, dtype=torch.float64)
    got64 = cm._spectral_step(h64, g64, 12.5)
    ref64 = cm._eigh_spectral_step(h64, g64, 12.5)
    torch.testing.assert_close(got64, ref64, rtol=1e-12, atol=1e-12)

    # Rank-1 singular PSD Hessian with large time (zero + spike eigenvalues)
    v = torch.randn((144, 1), generator=rng, dtype=torch.float64)
    v = v / v.norm()
    h_rank1 = v @ v.mT
    torch.testing.assert_close(
        cm._spectral_step(h_rank1, g64, 500.0),
        cm._eigh_spectral_step(h_rank1, g64, 500.0),
        rtol=1e-11,
        atol=1e-11,
    )

    # FP32 Cholesky-Clenshaw path (n=128, q=48) matches FP64 reference at FP32 accuracy
    h32, g32 = h64[:128, :128].float(), g64[:, :128].float()
    ref32_from_64 = cm._eigh_spectral_step(h32.double(), g32.double(), 12.5).float()
    got32 = cm._spectral_step(h32, g32, 12.5)
    torch.testing.assert_close(got32, ref32_from_64, rtol=1e-5, atol=1e-5)

    # Zero time, huge-trace conditioning guard, and non-SPD Cholesky fallback
    assert torch.equal(cm._spectral_step(h32, g32, 0.0), torch.zeros_like(g32))
    torch.testing.assert_close(
        cm._spectral_step(h32, g32, 1e6),
        cm._eigh_spectral_step(h32, g32, 1e6),
        rtol=1e-5,
        atol=1e-5,
    )
    h_indef = h32.clone()
    h_indef[0, 0] = -100.0
    torch.testing.assert_close(
        cm._spectral_step(h_indef, g32, 1.0),
        cm._eigh_spectral_step(h_indef, g32, 1.0),
        rtol=1e-5,
        atol=1e-5,
    )

    # The latent band: indefinite H whose shifted form I + gamma*t*H is still
    # definite passes the shifted factorisation but evaluates the polynomial
    # off-interval. The PSD certificate must route it to eigh instead.
    evals, evecs = torch.linalg.eigh(h64)
    evals[0] = -0.5  # inside (-1/(gamma*t), 0) for gamma=0.05, t=12.5
    h_band = (evecs * evals) @ evecs.mT
    assert torch.linalg.cholesky_ex(torch.eye(144, dtype=torch.float64) + 0.05 * 12.5 * h_band)[1].item() == 0
    torch.testing.assert_close(
        cm._spectral_step(h_band, g64, 12.5),
        cm._eigh_spectral_step(h_band, g64, 12.5),
        rtol=1e-12,
        atol=1e-12,
    )


def test_clenshaw_recurrence_matches_direct_chebyshev_sum():
    # Worked check: the fused b2.addmm_ chain must equal the explicit
    # sum_k c_k T_k(S) @ G (T_0 = I, T_1 = S, T_{k+1} = 2 S T_k - T_{k-1}).
    rng = torch.Generator().manual_seed(2718)
    for dtype, gamma, degree, n, q, time in (
        (torch.float64, 0.05, 32, 144, 16, 12.5),
        (torch.float64, 0.05, 32, 144, 8, 1.0),
        (torch.float32, 0.10, 14, 128, 20, 0.3),
        (torch.float32, 0.10, 14, 96, 12, 40.0),
    ):
        f = torch.randn((n, n + 24), generator=rng, dtype=dtype) * 0.1
        h = f @ f.mT
        g = torch.randn((q, n), generator=rng, dtype=dtype)
        coeffs = cm._cheb_phi1_coeffs(gamma, degree)
        s_mat = 2.0 * torch.linalg.inv(torch.eye(n, dtype=dtype) + gamma * time * h) - torch.eye(n, dtype=dtype)
        t_prev, t_cur = torch.eye(n, dtype=dtype), s_mat.clone()
        direct = coeffs[0] * g + coeffs[1] * (g @ t_cur)
        for ck in coeffs[2:]:
            t_next = 2.0 * (t_cur @ s_mat) - t_prev
            t_prev, t_cur = t_cur, t_next
            direct += ck * (g @ t_cur)
        direct *= time
        torch.testing.assert_close(
            cm._spectral_step(h, g, time), direct,
            rtol=1e-4 if dtype == torch.float32 else 1e-10,
            atol=1e-4 if dtype == torch.float32 else 1e-10,
        )


@pytest.mark.parametrize(
    ("out_dim", "width", "act_rows", "lam", "zero_spec", "drop_act"),
    [
        # Dual path (factor_count < width), lam=1 fast pass-1 and lam=1.7 scaled pass-1
        (6, 96, (4, 6, 4, 5), 1.0, False, False),
        (6, 96, (4, 0, 5, 4), 1.7, True, False),
        (6, 96, (0, 0, 0, 0), 0.0, False, True),
        # Dense paths across all four (out_dim vs width) x (act_rows vs width) regimes
        (10, 24, (8, 10, 6, 12), 1.0, False, False),       # out < W, n < W (mixed n_i)
        (10, 24, (8, 8, 8, 8), 1.4, True, False),          # out < W, n < W, zero delta + equal n
        (28, 24, (6, 6, 6, 6), 0.8, False, False),         # out > W, n < W (tall)
        (12, 16, (20, 22, 18, 20), 1.0, False, False),     # out < W, n >= W
        (20, 16, (20, 0, 24, 18), 0.5, True, False),       # out >= W, mixed n >= W & empty, zero delta
        (24, 16, (0, 0, 0, 0), 0.0, False, True),          # out > W, no activations
        # contributing-superset-active with batched wide activations: the zero
        # delta expert (norm==0) shares a_batch views with two same-shape wide
        # active experts, and lam>0 with anchor rows >= width.
        (10, 16, (18, 18, 0, 18), 1.0, True, False),
        (10, 16, (20, 20, 0, 20), 0.7, True, False),
    ],
)
def test_dual_cached_dense_and_streaming_dense_agree_in_fp64(
    monkeypatch, out_dim, width, act_rows, lam, zero_spec, drop_act
):
    rng = torch.Generator().manual_seed(out_dim * 1000 + width * 10 + int(lam * 10) + int(zero_spec))
    base = torch.randn((out_dim, width), generator=rng, dtype=torch.float64)
    experts = [base + (0.1 + 0.05 * i) * torch.randn((out_dim, width), generator=rng, dtype=torch.float64)
               for i in range(4)]
    if zero_spec:
        experts[3] = base.clone()
    if drop_act:
        acts = None
        general = None
    else:
        acts = [torch.randn((n, width), generator=rng, dtype=torch.float64) for n in act_rows]
        general = torch.randn((max(4, act_rows[0]), width), generator=rng, dtype=torch.float64) if lam else None

    got_default = calibflow_merge(base, experts, acts, general=general, lambda_gen=lam, time_horizon=1.8)

    # Compare against streaming dense fallback (cache budget = 0) and explicit reference ODE.
    monkeypatch.setattr(cm, "_DENSE_GRAM_MAX_ELEMENTS", 0)
    got_stream = calibflow_merge(base, experts, acts, general=general, lambda_gen=lam, time_horizon=1.8)
    torch.testing.assert_close(got_default, got_stream, rtol=1e-12, atol=1e-12)

    # Also verify cached-Gram dense path directly against streaming path when factor_count >= width,
    # and verify dual path matches cached-Gram dense path when forced dense.
    deltas_stack = torch.stack(experts).sub_(base)
    norms = deltas_stack.square().sum(dim=(-2, -1)).tolist()
    rows_f = [cm._activation_factor(x, base) for x in acts] if acts is not None else [base.new_empty((0, width))] * 4
    anc_f = cm._activation_factor(general, base) if lam and general is not None else rows_f[0][:0]
    eff_lam = lam if anc_f.numel() else 0.0
    contrib = [i for i, (n, x) in enumerate(zip(norms, rows_f)) if n or x.numel()]
    active = [i for i in contrib if norms[i]]
    initial = deltas_stack.sum(dim=0)
    t_val = 1.8 * width / (len(contrib) + eff_lam)

    cached_delta = cm._dense_cached_gram_flow(
        base, deltas_stack, norms, rows_f, anc_f, eff_lam, initial, contrib, active, t_val
    )
    stream_delta = cm._dense_streaming_flow(
        base, deltas_stack, norms, rows_f, anc_f, eff_lam, initial, contrib, active, t_val
    )
    torch.testing.assert_close(base + cached_delta, got_default, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(base + stream_delta, got_default, rtol=1e-12, atol=1e-12)


def test_bf16_dual_and_dense_preserve_dtype_and_match_fp32():
    rng = torch.Generator().manual_seed(909)
    for out_dim, width, act_rows in ((16, 192, 8), (32, 64, 16)):
        base = torch.randn((out_dim, width), generator=rng, dtype=torch.bfloat16)
        experts = [base + 0.1 * torch.randn((out_dim, width), generator=rng, dtype=torch.bfloat16) for _ in range(4)]
        acts = [torch.randn((act_rows, width), generator=rng, dtype=torch.bfloat16) for _ in range(4)]
        gen = torch.randn((act_rows, width), generator=rng, dtype=torch.bfloat16)
        got = calibflow_merge(base, experts, acts, general=gen)
        assert got.dtype == torch.bfloat16
        assert torch.isfinite(got).all()
        ref = calibflow_merge(base.float(), [e.float() for e in experts], [x.float() for x in acts], general=gen.float())
        torch.testing.assert_close(got.float(), ref.to(torch.bfloat16).float(), rtol=1e-2, atol=1e-2)
