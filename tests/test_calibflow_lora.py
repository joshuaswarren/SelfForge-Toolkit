from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from adapter_soup_lab import load_adapter_dir
from calibflow_lora import calibflow_merge_lora, main as lora_cli_main, merge_lora_adapters
from calibflow_merge import calibflow_merge


@pytest.fixture(autouse=True)
def one_torch_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize(
    ("out_dim", "width", "count", "ranks", "act_rows"),
    [
        # Dual path (factor_count < width), q < out_dim
        (36, 72, 4, (2, 3, 4, 3), 5),
        # Dual path, q == out_dim (sum(ranks) > out_dim)
        (8, 64, 4, (3, 3, 3, 3), 4),
        # Dense fallback path (factor_count >= width), q < out_dim
        (32, 24, 4, (3, 4, 5, 2), 8),
        # Dense fallback path, r_i > out_dim
        (3, 12, 4, (5, 4, 3, 6), 6),
        # Larger specialist counts (8 and 16)
        (28, 96, 8, (2,) * 8, 4),
        (24, 32, 16, (2,) * 16, 4),
    ],
)
def test_exact_fp64_parity_with_dense_calibflow(out_dim, width, count, ranks, act_rows):
    rng = torch.Generator().manual_seed(out_dim * 100 + width + count)
    base = torch.randn((out_dim, width), generator=rng, dtype=torch.float64)
    lora_a = [torch.randn((r, width), generator=rng, dtype=torch.float64) * 0.2 for r in ranks]
    lora_b = [torch.randn((out_dim, r), generator=rng, dtype=torch.float64) * 0.2 for r in ranks]
    scales = [0.5 + 0.3 * i for i in range(count)]
    acts = [torch.randn((act_rows, width), generator=rng, dtype=torch.float64) for _ in range(count)]
    general = torch.randn((act_rows, width), generator=rng, dtype=torch.float64)

    specialists = [base + s * (b @ a) for a, b, s in zip(lora_a, lora_b, scales)]
    expected_delta = calibflow_merge(base, specialists, acts, general=general, lambda_gen=1.3, time_horizon=2.1) - base
    merged_a, merged_b = calibflow_merge_lora(
        lora_a, lora_b, acts, scales=scales, general=general, lambda_gen=1.3, time_horizon=2.1
    )

    q_expected = min(out_dim, sum(ranks))
    assert merged_a.shape == (q_expected, width)
    assert merged_b.shape == (out_dim, q_expected)
    torch.testing.assert_close(merged_b.mT @ merged_b, torch.eye(q_expected, dtype=torch.float64), rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(merged_b @ merged_a, expected_delta, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("width", [16, 128])
def test_order_invariance_no_activations_zero_specialists_and_zero_horizon(width):
    rng = torch.Generator().manual_seed(width + 7)
    out_dim = 24
    base = torch.randn((out_dim, width), generator=rng, dtype=torch.float64)
    lora_a = [torch.randn((3, width), generator=rng, dtype=torch.float64) * 0.1 for _ in range(4)]
    lora_b = [torch.randn((out_dim, 3), generator=rng, dtype=torch.float64) * 0.1 for _ in range(4)]
    # Make specialist 3 a zero-delta specialist with observed activations.
    lora_b[3] = torch.zeros_like(lora_b[3])
    acts = [torch.randn((6, width), generator=rng, dtype=torch.float64) for _ in range(4)]
    acts[1] = acts[1][:0]  # empty activation tensor
    general = torch.randn((5, width), generator=rng, dtype=torch.float64)
    specialists = [base + (b @ a) for a, b in zip(lora_a, lora_b)]

    # With mixed activations + zero-delta anchor + general anchor
    ma, mb = calibflow_merge_lora(lora_a, lora_b, acts, general=general)
    ma_rev, mb_rev = calibflow_merge_lora(lora_a[::-1], lora_b[::-1], acts[::-1], general=general)
    expected = calibflow_merge(base, specialists, acts, general=general) - base
    torch.testing.assert_close(mb @ ma, expected, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(mb_rev @ ma_rev, mb @ ma, rtol=1e-11, atol=1e-11)

    # Without any activations (weight-proxy metrics only)
    ma_noact, mb_noact = calibflow_merge_lora(lora_a, lora_b)
    expected_noact = calibflow_merge(base, specialists) - base
    torch.testing.assert_close(mb_noact @ ma_noact, expected_noact, rtol=1e-11, atol=1e-11)

    # Zero time horizon returns exact sum of deltas
    ma_t0, mb_t0 = calibflow_merge_lora(lora_a, lora_b, acts, time_horizon=0.0)
    expected_sum = sum(b @ a for a, b in zip(lora_a, lora_b))
    torch.testing.assert_close(mb_t0 @ ma_t0, expected_sum, rtol=1e-11, atol=1e-11)

    # All-zero deltas return exact zero factors
    zero_b = [torch.zeros_like(b) for b in lora_b]
    za, zb = calibflow_merge_lora(lora_a, zero_b, acts, general=general)
    assert torch.equal(za, torch.zeros_like(za))
    assert torch.equal(zb, torch.zeros_like(zb))


@pytest.mark.parametrize("width", [8, 96])
def test_matches_independent_augmented_matrix_exponential(width):
    rng = torch.Generator().manual_seed(99 + width)
    out_dim = 6
    lora_a = [torch.randn((2, width), generator=rng, dtype=torch.float64) * (i + 1) * 0.1 for i in range(5)]
    lora_b = [torch.randn((out_dim, 2), generator=rng, dtype=torch.float64) * 0.2 for _ in range(5)]
    deltas = torch.stack([b @ a for a, b in zip(lora_a, lora_b)])
    rows = torch.randn((5, 3, width), generator=rng, dtype=torch.float64)
    general = rows[0] + rows[-1]

    proxy = deltas.mT @ deltas / deltas.square().sum((1, 2))[:, None, None]
    cov = rows.mT @ rows / rows.square().sum((1, 2))[:, None, None]
    cosine = torch.nn.functional.cosine_similarity(proxy.flatten(1), cov.flatten(1))
    alpha = (0.42 + 0.75 * (1 - cosine / cosine.mean())).clip(0.24, 0.62)[:, None, None]
    grams = (1 - alpha) * proxy + alpha * cov
    initial = deltas.sum(0)
    lam, horizon = 1.4, 0.8

    def integrate(weights):
        weighted = grams * weights[:, None, None]
        hessian = weighted.sum(0) + lam * (general.mT @ general) / general.square().sum()
        forcing = (deltas @ weighted).sum(0)
        block = torch.zeros((width + out_dim, width + out_dim), dtype=torch.float64)
        block[:width, :width] = -hessian
        block[width:, :width] = forcing
        start = torch.cat([initial, torch.eye(out_dim, dtype=torch.float64)], dim=1)
        return (start @ torch.matrix_exp(block * horizon * width / (5 + lam)))[:, :width]

    pilot = integrate(torch.ones(5, dtype=torch.float64))
    error = pilot - deltas
    log_r = (((error @ grams) * error).sum((1, 2)) / ((deltas @ grams) * deltas).sum((1, 2))).log()
    centered = log_r - log_r.median()
    scale = max(1.4826 * centered.abs().median().item(), 0.25)
    weights = torch.exp(math.log(1.26) * torch.tanh(centered / (2 * scale)))
    expected = integrate(5 * weights / weights.sum())

    ma, mb = calibflow_merge_lora(lora_a, lora_b, list(rows), general=general, lambda_gen=lam, time_horizon=horizon)
    torch.testing.assert_close(mb @ ma, expected, rtol=1e-11, atol=1e-11)


def test_dtype_and_3d_prompt_activations():
    rng = torch.Generator().manual_seed(2026)
    lora_a = [torch.randn((4, 64), generator=rng, dtype=torch.bfloat16) * 0.1 for _ in range(4)]
    lora_b = [torch.randn((32, 4), generator=rng, dtype=torch.bfloat16) * 0.1 for _ in range(4)]
    prompts = [torch.randn((2, 48, 64), generator=rng, dtype=torch.bfloat16) for _ in range(4)]
    ma, mb = calibflow_merge_lora(lora_a, lora_b, prompts, general=prompts[0])
    assert ma.dtype == torch.bfloat16 and mb.dtype == torch.bfloat16
    assert torch.isfinite(ma).all() and torch.isfinite(mb).all()


def test_merge_lora_adapters_end_to_end_and_cli(tmp_path):
    rng = torch.Generator().manual_seed(55)
    modules = [
        ("base_model.model.model.layers.0.self_attn.q_proj", 32, 96),
        ("base_model.model.model.layers.0.self_attn.v_proj", 16, 96),
    ]
    ranks = [4, 6, 4, 8]
    use_rslora = [False, True, False, True]
    alphas = [8, 12, 4, 16]

    spec_dirs, act_files = [], []
    per_mod_specs = {m: ([], [], [], []) for m, _, _ in modules}
    gen_acts = {}
    for m, _, width in modules:
        bare = m.removeprefix("base_model.model.") + ".weight"
        gen_acts[bare] = torch.randn((8, width), generator=rng, dtype=torch.float32).numpy()
    gen_path = tmp_path / "general.npz"
    np.savez(gen_path, **gen_acts)

    for i in range(4):
        d = tmp_path / f"spec-{i}"
        d.mkdir()
        sd = {}
        act_dict = {}
        for m, out_d, width in modules:
            r = ranks[i]
            a_t = torch.randn((r, width), generator=rng, dtype=torch.float32) * 0.1
            b_t = torch.randn((out_d, r), generator=rng, dtype=torch.float32) * 0.1
            sd[f"{m}.lora_A.weight"] = a_t
            sd[f"{m}.lora_B.weight"] = b_t
            scale = alphas[i] / (math.sqrt(r) if use_rslora[i] else r)
            act_t = torch.randn((8, width), generator=rng, dtype=torch.float32)
            bare = m.removeprefix("base_model.model.") + ".weight"
            act_dict[bare] = act_t.numpy()
            per_mod_specs[m][0].append(a_t)
            per_mod_specs[m][1].append(b_t)
            per_mod_specs[m][2].append(scale)
            per_mod_specs[m][3].append(act_t)
        save_file(sd, str(d / "adapter_model.safetensors"))
        (d / "adapter_config.json").write_text(
            json.dumps({
                "peft_type": "LORA",
                "r": ranks[i],
                "lora_alpha": alphas[i],
                "use_rslora": use_rslora[i],
                "bias": "none",
            }),
            encoding="utf-8",
        )
        spec_dirs.append(d)
        act_path = tmp_path / f"act-{i}.npz"
        np.savez(act_path, **act_dict)
        act_files.append(act_path)

    out_dir = tmp_path / "merged"
    assert lora_cli_main([
        "--specialists", *[str(d) for d in spec_dirs],
        "--activations", *[str(p) for p in act_files],
        "--general-activations", str(gen_path),
        "--out", str(out_dir),
    ]) == 0

    merged_sd, merged_cfg = load_adapter_dir(out_dir)
    assert merged_cfg["peft_type"] == "LORA"
    assert merged_cfg["use_rslora"] is False
    # q_proj has out_dim=32 >= sum(ranks)=22 -> rank 22; v_proj has out_dim=16 < 22 -> rank 16.
    assert merged_cfg["r"] == merged_cfg["lora_alpha"]
    for m, out_d, width in modules:
        a_list, b_list, scales_list, acts_list = per_mod_specs[m]
        bare = m.removeprefix("base_model.model.") + ".weight"
        gen_t = torch.from_numpy(gen_acts[bare])
        base = torch.zeros((out_d, width), dtype=torch.float32)
        expected = calibflow_merge(
            base,
            [s * (b @ a) for a, b, s in zip(a_list, b_list, scales_list)],
            acts_list,
            general=gen_t,
        )
        got_a = merged_sd[f"{m}.lora_A.weight"]
        got_b = merged_sd[f"{m}.lora_B.weight"]
        assert got_a.shape == (min(out_d, sum(ranks)), width)
        assert got_b.shape == (out_d, min(out_d, sum(ranks)))
        torch.testing.assert_close(got_b @ got_a, expected, rtol=1e-4, atol=1e-5)


def test_rejects_invalid_inputs(tmp_path):
    a = [torch.ones((2, 4))] * 4
    b = [torch.ones((3, 2))] * 4
    with pytest.raises(ValueError, match="4–16"):
        calibflow_merge_lora(a[:3], b[:3])
    with pytest.raises(ValueError, match="shapes"):
        calibflow_merge_lora(a, b[:3] + [torch.ones((3, 3))])
    with pytest.raises(ValueError, match="requires general"):
        calibflow_merge_lora(a, b, lambda_gen=1.0)
    with pytest.raises(ValueError, match="finite"):
        calibflow_merge_lora(a, b, scales=[1.0, 1.0, 1.0, math.inf])

    # Unsupported PEFT feature (use_dora) is rejected
    dirs = []
    for i in range(4):
        d = tmp_path / f"dora-{i}"
        d.mkdir()
        save_file({
            "base_model.model.layer.lora_A.weight": torch.ones((2, 4)),
            "base_model.model.layer.lora_B.weight": torch.ones((3, 2)),
        }, str(d / "adapter_model.safetensors"))
        (d / "adapter_config.json").write_text(
            json.dumps({"peft_type": "LORA", "r": 2, "lora_alpha": 4, "use_dora": True}),
            encoding="utf-8",
        )
        dirs.append(d)
    with pytest.raises(ValueError, match="use_dora"):
        merge_lora_adapters(dirs, tmp_path / "out-dora")

    # Explicit positive lambda_gen refuses missing general activations
    valid_dirs = []
    for i in range(4):
        d = tmp_path / f"ok-{i}"
        d.mkdir()
        save_file({
            "base_model.model.layer.lora_A.weight": torch.ones((2, 4)),
            "base_model.model.layer.lora_B.weight": torch.ones((3, 2)),
        }, str(d / "adapter_model.safetensors"))
        (d / "adapter_config.json").write_text(
            json.dumps({"peft_type": "LORA", "r": 2, "lora_alpha": 4}),
            encoding="utf-8",
        )
        valid_dirs.append(d)
    with pytest.raises(ValueError, match="requires general"):
        merge_lora_adapters(valid_dirs, tmp_path / "out-missing-gen", lambda_gen=1.0)
