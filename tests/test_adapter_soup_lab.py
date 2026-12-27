"""Tests for scripts/adapter_soup_lab.py (TIES, DARE-TIES, Breadcrumbs, SLERP,
Layer-Typed, Curvature-DWM, Exact LoRA delta merging, and Zero-Cost Evaluator CLI)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import adapter_soup_lab as lab  # noqa: E402


def _make_fake_moe_sd(seed: int, scale: float = 0.1) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "model.layers.3.self_attn.q_proj.weight": torch.randn(16, 16, generator=g) * scale,
        "model.layers.3.self_attn.k_proj.weight": torch.randn(16, 16, generator=g) * scale,
        "model.layers.3.self_attn.v_proj.weight": torch.randn(16, 16, generator=g) * scale,
        "model.layers.3.self_attn.o_proj.weight": torch.randn(16, 16, generator=g) * scale,
        "model.layers.2.linear_attn.q_proj.weight": torch.randn(16, 16, generator=g) * scale,
        "model.layers.3.mlp.gate.weight": torch.randn(8, 16, generator=g) * scale,
        "model.layers.3.mlp.experts.0.up_proj.weight": torch.randn(16, 16, generator=g) * scale,
        "model.embed_tokens.weight": torch.randn(32, 16, generator=g) * scale,
        "step_counter": torch.tensor([100], dtype=torch.int64),
    }


def _make_fake_lora_sd(seed: int, rank: int = 8, dim: int = 24) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    sd = {}
    for layer in (3, 7):
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            prefix = f"base_model.model.model.layers.{layer}.self_attn.{proj}"
            sd[f"{prefix}.lora_A.weight"] = torch.randn(rank, dim, generator=g) * 0.1
            sd[f"{prefix}.lora_B.weight"] = torch.randn(dim, rank, generator=g) * 0.1
    return sd


def test_classify_tensor_key_and_layer_index():
    assert lab.extract_layer_index("base_model.model.model.layers.39.self_attn.o_proj.lora_A.weight") == 39
    assert lab.extract_layer_index("model.embed_tokens.weight") is None
    assert lab.classify_tensor_key("model.layers.3.self_attn.q_proj.weight") == "full_attn_q"
    assert lab.classify_tensor_key("model.layers.7.self_attn.k_proj.lora_B.weight") == "full_attn_k"
    assert lab.classify_tensor_key("model.layers.11.self_attn.v_proj.weight") == "full_attn_v"
    assert lab.classify_tensor_key("model.layers.15.self_attn.o_proj.weight") == "full_attn_o"
    assert lab.classify_tensor_key("model.layers.2.linear_attn.q_proj.weight") == "linear_attn"
    assert lab.classify_tensor_key("model.layers.3.mlp.gate.weight") == "moe_router"
    assert lab.classify_tensor_key("model.layers.3.mlp.experts.4.down_proj.weight") == "moe_expert"
    assert lab.classify_tensor_key("model.embed_tokens.weight") == "embed_head"
    assert lab.classify_tensor_key("lm_head.weight") == "embed_head"


def test_ties_strips_opposing_signs_and_scopes_to_full_attn_layers():
    sft = {
        "model.layers.3.self_attn.v_proj.weight": torch.tensor([1.0, -1.0, 0.01, 2.0]),
        "model.layers.2.linear_attn.v_proj.weight": torch.tensor([5.0, 5.0, 5.0, 5.0]),
    }
    rl = {
        "model.layers.3.self_attn.v_proj.weight": torch.tensor([0.5, 2.0, -0.01, -0.5]),
        "model.layers.2.linear_attn.v_proj.weight": torch.tensor([-9.0, -9.0, -9.0, -9.0]),
    }
    merged, info = lab.merge_ties(
        [sft, rl], [0.80, 0.20], density=0.50,
        layer_indices=lab.QWEN4_FULL_ATTN_LAYERS,
    )
    # Layer 2 is outside Qwen4 full-attention layers -> preserved verbatim from SFT anchor
    assert torch.equal(
        merged["model.layers.2.linear_attn.v_proj.weight"],
        sft["model.layers.2.linear_attn.v_proj.weight"],
    )
    # Layer 3 coordinate 2 (0.01 vs -0.01) trimmed to 0
    assert merged["model.layers.3.self_attn.v_proj.weight"][2].item() == 0.0
    # Coordinate 3: SFT=+2.0 (w=0.8), RL=-0.5 (w=0.2) -> mass > 0 -> elects +, RL opposing sign excluded -> +2.0
    assert merged["model.layers.3.self_attn.v_proj.weight"][3].item() == pytest.approx(2.0, abs=1e-5)
    assert info["method"] == "ties"
    assert info["merged_keys"] == 1


def test_ties_keeps_the_magnitude_of_a_small_but_only_agreeing_weight():
    out, _ = lab.merge_ties(
        [{"x": torch.tensor([0.0])}, {"x": torch.tensor([2.0])}],
        [1.0, 1e-14], density=1.0,
    )
    assert out["x"].item() == pytest.approx(2.0)


def test_ties_normalizes_finite_weights_whose_sum_would_overflow():
    out, info = lab.merge_ties(
        [{"x": torch.tensor([2.0])}, {"x": torch.tensor([4.0])}],
        [1e308, 1e308], density=1.0,
    )
    assert info["weights"] == [0.5, 0.5]
    assert out["x"].item() == pytest.approx(3.0)


def test_ties_refuses_non_finite_scaling():
    with pytest.raises(ValueError, match="scale"):
        lab.merge_ties([{"x": torch.tensor([1.0])}], [1.0], scale=float("nan"))


def test_ties_keeps_the_value_of_a_coordinate_with_one_small_positive_weight():
    import soup_allocation_planner as planner

    deltas = [torch.tensor([0.0, 0.0], dtype=torch.float64), torch.tensor([3.0, 0.0], dtype=torch.float64)]
    weights = [1.0 - 1e-14, 1e-14]
    merged, diagnostics = lab.merge_ties([{"delta": d} for d in deltas], weights, density=1.0)
    assert torch.equal(merged["delta"], deltas[1])
    assert diagnostics["mean_active_fraction"] == 0.5
    assert torch.equal(planner._ties_merge_deltas(deltas, weights, 1.0), deltas[1])


def test_normalize_weights_refuses_whole_numbers_past_the_float_range():
    # a JSON weights list can carry a whole number past the float range;
    # float() raises OverflowError on it, which must land in the same
    # named refusal as any other non-weight, not a traceback
    huge = 10 ** 400
    for bad in ([1.0, huge], [huge, 0.5]):
        with pytest.raises(ValueError, match="finite and >= 0"):
            lab._normalize_weights(bad, 2)


@pytest.mark.parametrize("merge", [lab.merge_ties, lab.merge_dare_ties, lab.merge_breadcrumbs_ties])
@pytest.mark.parametrize("anchor_idx", [-1, 2, True])
def test_ties_rejects_an_invalid_anchor_instead_of_copying_the_wrong_checkpoint(merge, anchor_idx):
    key = "model.layers.0.weight"
    sft, rl = {key: torch.tensor([1.0])}, {key: torch.tensor([2.0])}
    with pytest.raises(ValueError, match="anchor_idx"):
        merge([sft, rl], [0.8, 0.2], anchor_idx=anchor_idx, layer_indices=frozenset())
    merged, _ = merge([sft, rl], [0.8, 0.2], anchor_idx=1, layer_indices=frozenset())
    assert torch.equal(merged[key], rl[key])


def test_dare_ties_is_deterministic_with_seed_and_preserves_anchor():
    sft = _make_fake_moe_sd(1)
    rl = _make_fake_moe_sd(2)
    m1, i1 = lab.merge_dare_ties([sft, rl], [0.8, 0.2], drop_rate=0.5, density=0.4, seed=123)
    m2, _ = lab.merge_dare_ties([sft, rl], [0.8, 0.2], drop_rate=0.5, density=0.4, seed=123)
    for k in m1:
        assert torch.equal(m1[k], m2[k])
    assert i1["method"] == "dare_ties"
    assert i1["preserve_anchor"] is True


def test_breadcrumbs_strips_both_noise_tail_and_outlier_spikes():
    sft = {"w": torch.zeros(100)}
    delta = torch.linspace(0.01, 1.0, 100)
    delta[-1] = 500.0  # massive RL outlier spike
    rl = {"w": delta}
    merged, info = lab.merge_breadcrumbs(sft, rl, alpha=1.0, beta=0.20, gamma=0.05)
    # Bottom noise and top extreme spike both zeroed out
    assert merged["w"][0].item() == 0.0
    assert merged["w"][-1].item() == 0.0
    # Mid-band signal preserved
    assert merged["w"][50].item() == pytest.approx(delta[50].item(), abs=1e-5)
    assert info["method"] == "breadcrumbs"


def test_breadcrumbs_ties_masks_spikes_then_sign_merges():
    sft = {"w": torch.zeros(100)}
    rl = torch.linspace(0.01, 1.0, 100)
    rl[-1] = 500.0  # outlier spike that TIES alone would elect + merge
    merged, info = lab.merge_breadcrumbs_ties(
        [sft, {"w": rl}], [0.5, 0.5], density=1.0, beta=0.20, gamma=0.05,
        scale=1.0)
    assert merged["w"][-1].item() == 0.0       # spike removed before merging
    assert merged["w"][0].item() == 0.0        # noise tail removed
    # only rl's delta is nonzero/sign-agreeing -> merged keeps its magnitude
    assert merged["w"][50].item() == pytest.approx(rl[50].item(), abs=1e-4)
    assert info["method"] == "breadcrumbs_ties"
    assert info["beta"] == 0.20 and info["gamma"] == 0.05


def test_breadcrumbs_ties_rejects_bad_trims():
    sft = {"w": torch.zeros(4)}
    with pytest.raises(ValueError):
        lab.merge_breadcrumbs_ties([sft, sft], [0.5, 0.5], beta=0.9, gamma=0.2)


def test_breadcrumbs_mask_drops_nan_deltas_like_the_unfused_mask():
    # Public merges reject non-finite checkpoints before reaching the mask.
    delta = torch.linspace(0.01, 1.0, 100, dtype=torch.float64)
    delta[40] = float("nan")
    magnitudes = delta.abs()
    lo = lab._exact_quantile_1d(magnitudes, 0.20)
    hi = lab._exact_quantile_1d(magnitudes, 0.95)
    keep = (magnitudes >= lo) & (magnitudes <= hi)
    expected = torch.where(keep, delta, 0.0)

    kept = lab._breadcrumbs_mask_inplace(delta, beta=0.20, gamma=0.05)
    assert torch.equal(delta, expected)
    assert kept == pytest.approx(keep.count_nonzero().item() / keep.numel())


def test_ties_micro_sweep_grid_covers_winner_neighbourhood():
    grid = lab.ties_micro_sweep_grid()
    assert len(grid) == 24  # 12 ties + 12 breadcrumbs_ties
    ties = [s for s in grid if s.method == "ties"]
    bties = [s for s in grid if s.method == "breadcrumbs_ties"]
    assert {s.params["w_sft"] for s in ties} == {0.85, 0.90, 0.92}
    assert {s.params["density"] for s in ties} == {0.20, 0.25, 0.30, 0.35}
    assert all(s.params["beta"] == 0.20 and s.params["gamma"] == 0.02
               for s in bties)
    names = [s.name for s in grid]
    assert "ties_85_15_d35" in names and "bties_90_10_d35" in names
    assert len(names) == len(set(names))  # unique


def test_build_soup_candidate_breadcrumbs_ties_dense():
    sft = _make_fake_moe_sd(11, scale=0.05)
    rl = _make_fake_moe_sd(12, scale=0.05)
    spec = lab.SoupSpec("bties_test", "breadcrumbs_ties", {
        "w_sft": 0.90, "density": 0.30, "beta": 0.20, "gamma": 0.02,
    })
    out, info = lab.build_soup_candidate(spec, sft, rl)
    assert info["method"] == "breadcrumbs_ties"
    assert set(out) == set(sft)
    assert torch.equal(out["step_counter"], sft["step_counter"])


def test_slerp_preserves_norm_on_orthogonal_tensors():
    a = {"w": torch.tensor([3.0, 0.0])}
    b = {"w": torch.tensor([0.0, 3.0])}
    merged, info = lab.merge_slerp(a, b, t=0.5)
    # Linear average norm would shrink to 3/sqrt(2)=2.121; SLERP preserves norm=3.0!
    assert float(torch.linalg.norm(merged["w"]).item()) == pytest.approx(3.0, abs=1e-5)
    assert info["lerp_fallbacks"] == 0
    # Collinear / zero-norm gracefully falls back without NaN
    m_zero, info_z = lab.merge_slerp({"w": torch.zeros(4)}, {"w": torch.ones(4)}, t=0.25)
    assert torch.allclose(m_zero["w"], torch.full((4,), 0.25))
    assert info_z["lerp_fallbacks"] == 1


def test_layer_typed_differential_souping_and_router_protection():
    sft = _make_fake_moe_sd(10)
    rl = _make_fake_moe_sd(20)
    merged, info = lab.merge_layer_typed(
        sft, rl,
        rl_weights_by_type={
            "full_attn_q": 0.0,
            "full_attn_v": 0.5,
            "moe_router": 0.0,
            "embed_head": 0.0,
        },
    )
    # Router, Q-proj, and embeddings untouched (alpha=0)
    assert torch.equal(merged["model.layers.3.mlp.gate.weight"], sft["model.layers.3.mlp.gate.weight"])
    assert torch.equal(merged["model.layers.3.self_attn.q_proj.weight"], sft["model.layers.3.self_attn.q_proj.weight"])
    assert torch.equal(merged["model.embed_tokens.weight"], sft["model.embed_tokens.weight"])
    # V-proj blended 50/50
    expected_v = 0.5 * sft["model.layers.3.self_attn.v_proj.weight"] + 0.5 * rl["model.layers.3.self_attn.v_proj.weight"]
    assert torch.allclose(merged["model.layers.3.self_attn.v_proj.weight"], expected_v, atol=1e-6)
    # Integer buffer preserved verbatim
    assert torch.equal(merged["step_counter"], sft["step_counter"])
    assert info["method"] == "layer_typed"


def test_curvature_dwm_soup_damps_high_curvature_benign_directions():
    sft = {"w": torch.zeros(4, 4)}
    rl = {"w": torch.ones(4, 4)}  # uniform RL delta across all 4 input dims
    # Dim 0 has huge benign curvature (1000.0); dims 1..3 have tiny curvature (0.01)
    H = torch.diag(torch.tensor([1000.0, 0.01, 0.01, 0.01], dtype=torch.float64))
    merged, info = lab.merge_curvature_dwm_soup(sft, rl, hessians={"w": H}, alpha=1.0, rho=1.0)
    assert info["curvature_keys"] == 1
    assert info["mean_benign_energy_ratio"] < 0.5
    # High-curvature column 0 must be damped much harder than low-curvature column 1
    col0 = merged["w"][:, 0].abs().mean().item()
    col1 = merged["w"][:, 1].abs().mean().item()
    assert col0 < col1 * 0.5


def test_exact_lora_delta_space_merge_and_concat_lora_soup():
    sft = _make_fake_lora_sd(1, rank=8, dim=24)
    rl = _make_fake_lora_sd(2, rank=8, dim=24)

    # 1. Exact rank-concat soup matches 0.80 * dW_sft + 0.20 * dW_rl bit-accurately
    concat_sd = lab.concat_lora_soup(sft, rl, w_sft=0.80)
    d_sft, _ = lab.lora_to_effective_deltas(sft, lora_alpha=64.0)
    d_rl, _ = lab.lora_to_effective_deltas(rl, lora_alpha=64.0)
    d_cat, _ = lab.lora_to_effective_deltas(concat_sd, lora_alpha=128.0)  # r=16, alpha=128
    for k in d_sft:
        expected = 0.80 * d_sft[k] + 0.20 * d_rl[k]
        assert torch.allclose(d_cat[k], expected, atol=1e-5)

    # 2. Delta-space TIES + SVD re-factorization keeps rank=8 drop-in shape
    spec = lab.SoupSpec("ties_test", "ties", {"w_sft": 0.80, "density": 0.40})
    out_sd, info = lab.build_soup_candidate(spec, sft, rl, lora_alpha=64.0, target_rank=8)
    assert set(out_sd.keys()) == set(sft.keys())
    for k in sft:
        assert out_sd[k].shape == sft[k].shape
        assert torch.isfinite(out_sd[k]).all()
    assert info["lora_mode"] is True
    assert info["target_rank"] == 8


def test_ties_reconstructs_disjoint_effective_deltas_with_mixed_lora_ranks():
    prefix = "base_model.model.layers.0.self_attn.q_proj"
    ka, kb = f"{prefix}.lora_A.weight", f"{prefix}.lora_B.weight"
    sft = {ka: torch.tensor([[1.0, 0.0]]), kb: torch.tensor([[1.0], [0.0]])}
    rl = {ka: torch.eye(2), kb: torch.diag(torch.tensor([-1.0, 3.0]))}
    spec = lab.SoupSpec("mixed-rank", "ties", {"w_sft": 0.75, "density": 1.0})

    adapter, receipt = lab.build_soup_candidate(spec, sft, rl, lora_alpha=2.0, target_rank=3)
    effective, _ = lab.lora_to_effective_deltas(adapter, lora_alpha=2.0)

    # Alpha/r gives SFT diag(2, 0) and RL diag(-1, 3). On the first
    # coordinate the RL vote loses; on the second the zero SFT delta casts no vote.
    expected = torch.diag(torch.tensor([2.0, 3.0], dtype=torch.float64))
    torch.testing.assert_close(effective[prefix], expected)
    assert adapter[ka].shape == (3, 2) and adapter[kb].shape == (2, 3)
    assert torch.count_nonzero(adapter[ka][2, :]) == torch.count_nonzero(adapter[kb][:, 2]) == 0
    assert receipt["target_rank"] == 3 and receipt["svd_max_fro_error_pct"] == pytest.approx(0.0)


def test_zero_cost_soup_evaluator_promotes_only_strict_zero_regression_winner():
    sft = _make_fake_lora_sd(1, rank=4, dim=16)
    rl = _make_fake_lora_sd(2, rank=4, dim=16)
    incumbent = {"optbench_v4": 47.0, "python_bpb": 0.3370, "coding_canary": 49.0}
    sft_m = {"optbench_v4": 50.0, "python_bpb": 0.3364, "coding_canary": 50.0}

    # Case 1: TIES strictly beats incumbent AND clears both incumbent and SFT guards
    scores_promote = {
        "uniform_80_20": {"optbench_v4": 46.0, "python_bpb": 0.3383, "coding_canary": 50.0},
        "ties_80_20_d35": {"optbench_v4": 51.0, "python_bpb": 0.3360, "coding_canary": 50.0, "total_tokens_to_solve": 41000},
        "slerp_t20": {"optbench_v4": 51.0, "python_bpb": 0.3390, "coding_canary": 50.0},  # regressed BPB!
    }
    specs = [
        lab.SoupSpec("uniform_80_20", "linear", {"w_sft": 0.80}),
        lab.SoupSpec("ties_80_20_d35", "ties", {"w_sft": 0.80, "density": 0.35}),
        lab.SoupSpec("slerp_t20", "slerp", {"t": 0.20}),
    ]
    report = lab.evaluate_soup_sweep(
        sft, rl,
        eval_fn=lambda name, _sd: scores_promote[name],
        incumbent_metrics=incumbent,
        sft_metrics=sft_m,
        specs=specs,
    )
    assert report["decision"] == "PROMOTE"
    assert report["winner"] == "ties_80_20_d35"
    assert report["winner_state_dict"] is not None
    md = lab.render_sweep_markdown(report)
    assert "PROMOTE" in md and "ties_80_20_d35" in md and "REGRESSED (python_bpb)" in md

    # Case 2: Every candidate either ties or regresses -> HOLD!
    scores_hold = {
        "uniform_80_20": {"optbench_v4": 47.0, "python_bpb": 0.3360, "coding_canary": 50.0},  # tie, not strict gain
        "ties_80_20_d35": {"optbench_v4": 50.0, "python_bpb": 0.3368, "coding_canary": 50.0},  # regressed vs SFT BPB!
        "slerp_t20": {"optbench_v4": 49.0, "python_bpb": 0.3360, "coding_canary": 48.0},  # regressed canary!
    }
    report_hold = lab.evaluate_soup_sweep(
        sft, rl,
        eval_fn=lambda name, _sd: scores_hold[name],
        incumbent_metrics=incumbent,
        sft_metrics=sft_m,
        specs=specs,
    )
    assert report_hold["decision"] == "HOLD"
    assert report_hold["winner"] is None
    assert report_hold["winner_state_dict"] is None


def test_eval_refuses_to_reuse_a_published_winner_directory(tmp_path, monkeypatch, capsys):
    out = tmp_path / "sweep"
    winner = out / "promoted_winner" / "adapter_model.safetensors"
    winner.parent.mkdir(parents=True)
    winner.write_bytes(b"last promoted adapter")
    monkeypatch.setattr(lab, "load_adapter_dir", lambda *_: pytest.fail("existing output was accepted"))
    with pytest.raises(SystemExit) as err:
        lab.main(["--sft", "sft", "--rl", "rl", "--out-dir", str(out),
                  "--incumbent-metrics", "incumbent.json", "--eval-cmd", "eval {adapter_dir}"])
    assert err.value.code == 2
    assert "fresh" in capsys.readouterr().err
    assert winner.read_bytes() == b"last promoted adapter"


def test_cli_build_grid_only_roundtrip(tmp_path):
    sft_dir = tmp_path / "sft"
    rl_dir = tmp_path / "rl"
    out_dir = tmp_path / "grid"
    cfg = {"r": 4, "lora_alpha": 8, "peft_type": "LORA"}
    lab.save_adapter_dir(_make_fake_lora_sd(1, rank=4, dim=16), sft_dir, cfg_override=cfg)
    lab.save_adapter_dir(_make_fake_lora_sd(2, rank=4, dim=16), rl_dir, cfg_override=cfg)

    rc = lab.main([
        "--sft", str(sft_dir),
        "--rl", str(rl_dir),
        "--out-dir", str(out_dir),
        "--grid", "default",
        "--full-attn-only",
        "--build-grid-only",
    ])
    assert rc == 0
    manifest = json.loads((out_dir / "sweep_manifest.json").read_text())
    assert len(manifest) >= 7  # legacy research sweep preserved on the explicit flag
    for entry in manifest:
        adir = Path(entry["adapter_dir"])
        assert (adir / "adapter_model.safetensors").is_file()
        assert (adir / "adapter_config.json").is_file()


@pytest.mark.parametrize(("method", "param"), [
    ("ties", "w_sft"),
    ("ties", "density"),
    ("ties", "scale"),
    ("dare_ties", "density"),
    ("dare_ties", "drop_rate"),
    ("breadcrumbs_ties", "density"),
])
@pytest.mark.parametrize("value", [False, True])
def test_ties_spec_does_not_coerce_a_boolean_to_a_number(method, param, value):
    key = "model.layers.3.self_attn.v_proj.weight"
    sft, rl = {key: torch.tensor([1.0, 2.0])}, {key: torch.tensor([2.0, 4.0])}
    with pytest.raises(ValueError, match=f"{param} must be a number"):
        lab.build_soup_candidate(lab.SoupSpec("bad", method, {param: value}), sft, rl)


def test_build_soup_candidate_dense_ties_and_dare_ties_use_sft_anchor():
    """Dense TIES / DARE-TIES in build_soup_candidate must compute task vectors
    relative to work_sft (base_sd=work_sft), never trimming raw SFT weights."""
    sft = {
        "model.layers.3.self_attn.v_proj.weight": torch.tensor([10.0, -8.0, 6.0, 4.0]),
    }
    # Case 1: identical RL checkpoint -> zero task vector -> SFT preserved verbatim
    for method in ("ties", "dare_ties"):
        spec = lab.SoupSpec(f"dense_{method}_id", method, {"w_sft": 0.80, "density": 0.25, "drop_rate": 0.50, "seed": 7})
        merged, _ = lab.build_soup_candidate(spec, sft, sft)
        assert torch.allclose(
            merged["model.layers.3.self_attn.v_proj.weight"],
            sft["model.layers.3.self_attn.v_proj.weight"],
            atol=1e-6,
        )

    # Case 2: small noise on coords 0..2, large RL delta on coord 3 -> trimmed coords stay exact SFT
    delta = torch.tensor([0.001, -0.002, 0.003, 5.0])
    rl = {"model.layers.3.self_attn.v_proj.weight": sft["model.layers.3.self_attn.v_proj.weight"] + delta}
    spec_ties = lab.SoupSpec("dense_ties", "ties", {"w_sft": 0.80, "density": 0.25})
    out_ties, _ = lab.build_soup_candidate(spec_ties, sft, rl)
    w_out = out_ties["model.layers.3.self_attn.v_proj.weight"]
    # Coords 0..2 trimmed -> equal to raw SFT anchor
    assert torch.allclose(w_out[:3], sft["model.layers.3.self_attn.v_proj.weight"][:3], atol=1e-6)
    # Coord 3 survives with scale = (1 - w_sft) = 0.20 -> 4.0 + 0.20 * 5.0 = 5.0
    assert w_out[3].item() == pytest.approx(5.0, abs=1e-5)

    # Case 3: density=1.0 recovers exact 0.80 * sft + 0.20 * rl
    spec_full = lab.SoupSpec("dense_ties_full", "ties", {"w_sft": 0.80, "density": 1.0})
    out_full, _ = lab.build_soup_candidate(spec_full, sft, rl)
    expected = 0.80 * sft["model.layers.3.self_attn.v_proj.weight"] + 0.20 * rl["model.layers.3.self_attn.v_proj.weight"]
    assert torch.allclose(out_full["model.layers.3.self_attn.v_proj.weight"], expected, atol=1e-5)


@pytest.mark.parametrize("method", ["linear", "ties"])
def test_per_adapter_lora_alpha_not_reused_from_sft(method):
    # Identical raw A/B, RL trained with alpha=16 vs SFT alpha=64 (r=2):
    # a 50/50 soup must be (32+8)/2 = 20/32 = 0.625 of the SFT delta, not 1.0.
    g = torch.Generator().manual_seed(0)
    A = torch.randn(2, 4, generator=g)
    B = torch.randn(3, 2, generator=g)
    sft = {"m.lora_A.weight": A.clone(), "m.lora_B.weight": B.clone()}
    rl = {"m.lora_A.weight": A.clone(), "m.lora_B.weight": B.clone()}
    out, _ = lab.build_soup_candidate(
        lab.SoupSpec("alpha", method, {"w_sft": 0.5, "density": 1.0}), sft, rl,
        lora_alpha=64.0, target_rank=2, rl_lora_alpha=16.0)
    ratio = (lab.lora_to_effective_deltas(out, lora_alpha=64.0)[0]["m"].norm()
             / lab.lora_to_effective_deltas(sft, lora_alpha=64.0)[0]["m"].norm()).item()
    assert ratio == pytest.approx(0.625, abs=1e-6)


def test_lora_conversion_refuses_non_lora_and_orphan_tensors():
    sd = _make_fake_lora_sd(1, rank=2, dim=4)
    with pytest.raises(ValueError, match="non-LoRA tensors"):
        lab.lora_to_effective_deltas({**sd, "plain.weight": torch.ones(2, 2)}, lora_alpha=64.0)
    with pytest.raises(ValueError, match="lora_B without matching"):
        lab.lora_to_effective_deltas({**sd, "orphan.lora_B.weight": torch.ones(2, 2)}, lora_alpha=64.0)
    duplicate = {f"m.lora_{factor}.{name}.weight": torch.ones(2, 2)
                 for factor in ("A", "B") for name in ("one", "two")}
    with pytest.raises(ValueError, match="multiple LoRA adapter pairs"):
        lab.lora_to_effective_deltas(duplicate, lora_alpha=64.0)
    # PEFT's own bookkeeping copy of the wrapped base weight is not adapter
    # data: real saves of e.g. an lm_head adapter carry it, and the adapter
    # always loads onto a base model that supplies the same tensor.
    with_base = {**sd, "m.base_layer.weight": torch.ones(4, 4)}
    assert lab.lora_to_effective_deltas(with_base, lora_alpha=64.0)[0].keys() == \
        lab.lora_to_effective_deltas(sd, lora_alpha=64.0)[0].keys()


def test_concat_lora_mismatched_parent_alphas_merge_exactly():
    """The RL parent's own alpha is respected exactly (never reused from SFT):
    identical A/B tensors with alpha 64 vs alpha 16 (r=2) must soup to
    0.5*(32*B@A) + 0.5*(8*B@A) = 0.625 of the SFT delta, under the saved
    (r=4, alpha=128) config."""
    g = torch.Generator().manual_seed(0)
    A = torch.randn(2, 4, generator=g, dtype=torch.float64)
    B = torch.randn(3, 2, generator=g, dtype=torch.float64)
    sft = {"m.lora_A.weight": A.clone(), "m.lora_B.weight": B.clone()}
    rl = {"m.lora_A.weight": A.clone(), "m.lora_B.weight": B.clone()}
    out, info = lab.build_soup_candidate(
        lab.SoupSpec("concat", "concat_lora", {"w_sft": 0.5}), sft, rl,
        lora_alpha=64.0, rl_lora_alpha=16.0)
    assert info["out_r"] == 4 and info["out_alpha"] == 128.0
    d_out, _ = lab.lora_to_effective_deltas(out, lora_alpha=info["out_alpha"])
    d_sft, _ = lab.lora_to_effective_deltas(sft, lora_alpha=64.0)
    d_rl, _ = lab.lora_to_effective_deltas(rl, lora_alpha=16.0)
    expected = 0.5 * d_sft["m"] + 0.5 * d_rl["m"]
    torch.testing.assert_close(d_out["m"], expected, rtol=1e-12, atol=1e-12)
    assert d_out["m"].norm().item() / d_sft["m"].norm().item() == pytest.approx(0.625, abs=1e-12)
# ---------------------------------------------------------------------------
# Audit: TIES prune ties & sign-election ties (offline synthetic fixtures)
# ---------------------------------------------------------------------------

def test_ties_prune_ties_are_deterministic_and_keep_the_density_share():
    """Entries tied at the trim threshold are kept as a group, deterministically."""
    delta = torch.tensor([4.0, 1.0, -1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    t1 = lab._trim_tensor(delta, 0.25)  # k = ceil(8 * 0.25) = 2 -> thresh 1.0
    t2 = lab._trim_tensor(delta, 0.25)
    assert torch.equal(t1, t2)  # repeated trims are bit-identical
    kept = int((t1 != 0).sum())
    assert kept >= 2  # at least the density share survives
    assert kept == 5  # the max plus the whole tie group at the threshold, never split
    # exact survivors: the max and the full tie group, below-threshold entries zeroed
    assert torch.equal(t1, torch.tensor([4.0, 1.0, -1.0, 1.0, 1.0, 0.0, 0.0, 0.0]))


def test_ties_exact_mass_tie_breaks_toward_anchor_sign():
    """Equal weights with opposing deltas -> mass 0 -> anchor (first) sign wins."""
    a = {"w": torch.tensor([1.0, -1.0, 2.0])}
    b = {"w": torch.tensor([-1.0, 1.0, -2.0])}
    merged, _ = lab.merge_ties([a, b], [0.5, 0.5], density=1.0)
    assert torch.allclose(merged["w"], a["w"])


def test_ties_dense_mode_exact_tie_drops_the_coordinate():
    """With base_sd=anchor the anchor's task vector is identically zero, so an
    exact weighted-mass tie elects no sign and the coordinate stays at the base
    value (never silently inherited from one RL side)."""
    base = {"w": torch.tensor([5.0, 5.0])}
    c1 = {"w": torch.tensor([6.0, 4.0])}  # deltas +1 / -1
    c2 = {"w": torch.tensor([4.0, 6.0])}  # deltas -1 / +1 (exact tie on both)
    merged, _ = lab.merge_ties(
        [base, c1, c2], [1.0 / 3.0] * 3, density=1.0, base_sd=base, scale=1.0)
    assert torch.allclose(merged["w"], base["w"])


def test_normalize_weights_scales_any_positive_weights_to_sum_one():
    assert lab._normalize_weights([2.0, 0.5], 2) == pytest.approx([0.8, 0.2])
    assert lab._normalize_weights([7.0, 3.0, 0.0], 3) == pytest.approx([0.7, 0.3, 0.0])
    for bad in ([0.0, 0.0], [-1.0, 2.0], [float("nan"), 1.0]):
        with pytest.raises(ValueError):
            lab._normalize_weights(bad, 2)
    with pytest.raises(ValueError):
        lab._normalize_weights([1.0, 1.0], 3)  # wrong arity


# ---------------------------------------------------------------------------
# Audit: atomic adapter export & all-or-nothing grid/sweep outputs
# ---------------------------------------------------------------------------

def test_save_adapter_dir_is_atomic_and_leaves_no_temp_files(tmp_path):
    from safetensors.torch import load_file

    d = tmp_path / "adapter"
    lab.save_adapter_dir(
        _make_fake_lora_sd(3, rank=4, dim=16), d, cfg_override={"r": 4, "lora_alpha": 8})
    assert sorted(p.name for p in d.iterdir()) == [
        "adapter_config.json", "adapter_model.safetensors"]
    sd = load_file(str(d / "adapter_model.safetensors"))
    assert sd and any(".lora_A.weight" in k for k in sd)
    assert all(torch.isfinite(t).all() for t in sd.values())


def test_build_grid_only_failure_is_all_or_nothing(tmp_path, monkeypatch):
    """A candidate that fails mid-grid must leave no candidate dirs and no
    manifest behind: a manifest-less grid consumer must never see a partial grid."""
    sft_dir, rl_dir, out_dir = tmp_path / "sft", tmp_path / "rl", tmp_path / "grid"
    cfg = {"r": 4, "lora_alpha": 8, "peft_type": "LORA"}
    lab.save_adapter_dir(_make_fake_lora_sd(1, rank=4, dim=16), sft_dir, cfg_override=cfg)
    lab.save_adapter_dir(_make_fake_lora_sd(2, rank=4, dim=16), rl_dir, cfg_override=cfg)

    real_build = lab.build_soup_candidate
    calls = {"n": 0}

    def flaky(spec, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("boom on candidate 2")
        return real_build(spec, *args, **kwargs)

    monkeypatch.setattr(lab, "build_soup_candidate", flaky)
    with pytest.raises(RuntimeError, match="boom"):
        lab.main([
            "--sft", str(sft_dir), "--rl", str(rl_dir),
            "--out-dir", str(out_dir), "--grid", "default", "--build-grid-only",
        ])
    assert calls["n"] == 2  # failed on the second candidate, after writing the first
    assert out_dir.is_dir()
    assert list(out_dir.iterdir()) == []  # no candidates, no manifest, no staging


def test_sweep_eval_failure_is_fail_closed_incomplete_row(tmp_path):
    """A crashed eval command must not abort the sweep: the row is INCOMPLETE
    (never eligible), the decision is HOLD, and the receipt is still written.
    When every leg fails the sweep exits nonzero: a mistyped --eval-cmd is an
    unusable sweep, not a "no candidate was good enough" HOLD."""
    sft_dir, rl_dir, out_dir = tmp_path / "sft", tmp_path / "rl", tmp_path / "sweep"
    cfg = {"r": 4, "lora_alpha": 8, "peft_type": "LORA"}
    lab.save_adapter_dir(_make_fake_lora_sd(1, rank=4, dim=16), sft_dir, cfg_override=cfg)
    lab.save_adapter_dir(_make_fake_lora_sd(2, rank=4, dim=16), rl_dir, cfg_override=cfg)
    incumbent = tmp_path / "incumbent.json"
    incumbent.write_text(json.dumps(
        {"optbench_v4": 47.0, "python_bpb": 0.337, "coding_canary": 49.0}))

    rc = lab.main([
        "--sft", str(sft_dir), "--rl", str(rl_dir), "--out-dir", str(out_dir),
        "--grid", "default",
        "--incumbent-metrics", str(incumbent),
        "--eval-cmd", f"{sys.executable} -c 'import sys; sys.exit(3)'",
    ])
    assert rc == 1
    report = json.loads((out_dir / "sweep_receipt.json").read_text())
    assert report["decision"] == "HOLD"
    assert report["evaluated"] == 0
    assert report["winner"] is None
    assert report["candidates"], "every candidate ran"
    for row in report["candidates"]:
        assert row["gate"]["eligible"] is False
        assert row["gate"]["verdict"] == "INCOMPLETE"
    assert not (out_dir / "promoted_winner").exists()
    assert "INCOMPLETE" in (out_dir / "leaderboard.md").read_text()


def test_sweep_with_one_evaluated_candidate_still_exits_zero(tmp_path):
    """One failed eval leg must not end the sweep (the other rows still
    compete); only a sweep where NO candidate was evaluated exits nonzero."""
    sft_dir, rl_dir, out_dir = tmp_path / "sft", tmp_path / "rl", tmp_path / "sweep"
    cfg = {"r": 4, "lora_alpha": 8, "peft_type": "LORA"}
    lab.save_adapter_dir(_make_fake_lora_sd(1, rank=4, dim=16), sft_dir, cfg_override=cfg)
    lab.save_adapter_dir(_make_fake_lora_sd(2, rank=4, dim=16), rl_dir, cfg_override=cfg)
    incumbent = tmp_path / "incumbent.json"
    incumbent.write_text(json.dumps(
        {"optbench_v4": 47.0, "python_bpb": 0.337, "coding_canary": 49.0}))
    eval_stub = tmp_path / "eval_stub.py"
    eval_stub.write_text(
        "import json, sys\n"
        "if sys.argv[1] != 'uniform_80_20':\n"
        "    sys.exit(3)\n"
        "print(json.dumps({'optbench_v4': 50.0, 'python_bpb': 0.30, 'coding_canary': 52.0}))\n")

    rc = lab.main([
        "--sft", str(sft_dir), "--rl", str(rl_dir), "--out-dir", str(out_dir),
        "--grid", "default",
        "--incumbent-metrics", str(incumbent),
        "--eval-cmd", f"{sys.executable} {eval_stub} {{name}}",
    ])
    assert rc == 0
    report = json.loads((out_dir / "sweep_receipt.json").read_text())
    assert report["evaluated"] == 1
    assert report["decision"] == "PROMOTE" and report["winner"] == "uniform_80_20"
# ---------------------------------------------------------------------------
# Exact default grid (--grid exact): zero-SVD concat soup, PEFT-consistent save
# ---------------------------------------------------------------------------

def _save_lora_pair(tmp_path, rank=4, dim=16, alpha=8, seed_sft=1, seed_rl=2, rl_cfg=None):
    cfg = {"r": rank, "lora_alpha": alpha, "peft_type": "LORA"}
    sft_dir = tmp_path / "sft"
    rl_dir = tmp_path / "rl"
    lab.save_adapter_dir(_make_fake_lora_sd(seed_sft, rank=rank, dim=dim), sft_dir, cfg_override=cfg)
    lab.save_adapter_dir(_make_fake_lora_sd(seed_rl, rank=rank, dim=dim), rl_dir,
                         cfg_override=rl_cfg if rl_cfg is not None else dict(cfg))
    return sft_dir, rl_dir


def test_default_cli_grid_is_exact_concat(tmp_path, capsys):
    """Running the CLI with no --grid builds exactly ONE zero-SVD concat
    candidate whose saved PEFT config (r=2r, alpha=2a) is consistent with the
    concatenated tensors and reproduces 0.8 dW_sft + 0.2 dW_rl on reload."""
    from safetensors.torch import load_file

    sft_dir, rl_dir = _save_lora_pair(tmp_path)
    out_dir = tmp_path / "grid"
    rc = lab.main([
        "--sft", str(sft_dir), "--rl", str(rl_dir),
        "--out-dir", str(out_dir), "--build-grid-only",
    ])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["grid"] == "exact" and summary["built"] == 1
    manifest = json.loads((out_dir / "sweep_manifest.json").read_text())
    assert len(manifest) == 1
    entry = manifest[0]
    assert entry["name"] == "concat_80_20" and entry["method"] == "concat_lora"
    assert entry["parent_ranks"] == [4, 4]
    assert entry["out_r"] == 8 and entry["out_alpha"] == 16  # Gen-7 (2r, 2a) recipe
    adir = Path(entry["adapter_dir"])
    saved_cfg = json.loads((adir / "adapter_config.json").read_text())
    assert saved_cfg["r"] == 8 and saved_cfg["lora_alpha"] == 16
    saved = load_file(str(adir / "adapter_model.safetensors"))
    assert saved["base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight"].shape == (8, 16)
    d_sft, _ = lab.lora_to_effective_deltas(_make_fake_lora_sd(1, rank=4, dim=16), lora_alpha=8.0)
    d_rl, _ = lab.lora_to_effective_deltas(_make_fake_lora_sd(2, rank=4, dim=16), lora_alpha=8.0)
    d_out, _ = lab.lora_to_effective_deltas(saved, lora_alpha=16.0)
    for prefix in d_sft:
        expected = 0.80 * d_sft[prefix] + 0.20 * d_rl[prefix]
        torch.testing.assert_close(d_out[prefix], expected, rtol=1e-6, atol=1e-6)


def test_exact_mode_never_invokes_svd(tmp_path, monkeypatch):
    sft_dir, rl_dir = _save_lora_pair(tmp_path)
    out_dir = tmp_path / "grid"

    def _no_svd(*_a, **_k):
        raise AssertionError("torch.linalg.svd must not run in exact mode")

    monkeypatch.setattr(torch.linalg, "svd", _no_svd)
    assert lab.main([
        "--sft", str(sft_dir), "--rl", str(rl_dir),
        "--out-dir", str(out_dir), "--build-grid-only",
    ]) == 0
    out, info = lab.build_soup_candidate(
        lab.SoupSpec("concat", "concat_lora", {"w_sft": 0.8}),
        _make_fake_lora_sd(1, rank=2, dim=6), _make_fake_lora_sd(2, rank=2, dim=6),
        lora_alpha=4.0)
    assert info["method"] == "concat_lora" and info["out_r"] == 4 and info["out_alpha"] == 8.0
    # control: the patch really guards the SVD path (legacy delta-space leg)
    with pytest.raises(AssertionError, match="must not run"):
        lab.build_soup_candidate(
            lab.SoupSpec("ties", "ties", {"w_sft": 0.8, "density": 1.0}),
            _make_fake_lora_sd(1, rank=2, dim=6), _make_fake_lora_sd(2, rank=2, dim=6),
            lora_alpha=4.0, target_rank=2)


def _hetero_pair(rank_sft=4, alpha_sft=8.0, rank_rl=6, alpha_rl=9.0, dim=12, seed=7):
    def mk(rank, off):
        g = torch.Generator().manual_seed(seed + off)
        sd = {}
        for prefix in ("m", "n"):
            sd[f"{prefix}.lora_A.weight"] = torch.randn(rank, dim, generator=g, dtype=torch.float64) * 0.2
            sd[f"{prefix}.lora_B.weight"] = torch.randn(dim, rank, generator=g, dtype=torch.float64) * 0.2
        return sd
    return mk(rank_sft, 0), mk(rank_rl, 1)


def test_concat_lora_heterogeneous_ranks_and_alphas_parity():
    """Unequal parent ranks AND alphas merge exactly: the concatenated adapter
    under (r=sum r_i, alpha=(alpha_sft/r_sft)*r_out) equals the weighted B@A
    sum 0.7 dW_sft + 0.3 dW_rl in FP64."""
    sft, rl = _hetero_pair()
    out, info = lab.build_soup_candidate(
        lab.SoupSpec("concat", "concat_lora", {"w_sft": 0.70}), sft, rl,
        lora_alpha=8.0, rl_lora_alpha=9.0)
    assert info["parent_ranks"] == [4, 6]
    assert info["out_r"] == 10
    assert info["out_alpha"] == 20.0  # SFT ratio 8/4 = 2 scaled by r_out=10
    assert out["m.lora_A.weight"].shape == (10, 12)
    assert out["m.lora_B.weight"].shape == (12, 10)
    d_sft, _ = lab.lora_to_effective_deltas(sft, lora_alpha=8.0)
    d_rl, _ = lab.lora_to_effective_deltas(rl, lora_alpha=9.0)
    d_out, _ = lab.lora_to_effective_deltas(out, lora_alpha=info["out_alpha"])
    for prefix in d_sft:
        expected = 0.70 * d_sft[prefix] + 0.30 * d_rl[prefix]
        torch.testing.assert_close(d_out[prefix], expected, rtol=1e-12, atol=1e-12)


def test_concat_lora_scope_and_sft_retention():
    """With a layer scope, in-scope modules soup; out-of-scope modules keep the
    SFT tensors verbatim and still evaluate to the exact SFT delta."""
    def mk(layer, rank, seed):
        g = torch.Generator().manual_seed(seed)
        return {
            f"base.model.layers.{layer}.attn.m.lora_A.weight": torch.randn(rank, 6, generator=g, dtype=torch.float64) * 0.3,
            f"base.model.layers.{layer}.attn.m.lora_B.weight": torch.randn(6, rank, generator=g, dtype=torch.float64) * 0.3,
        }

    sft = {**mk(3, 2, 31), **mk(7, 2, 32)}
    rl = {**mk(3, 2, 41), **mk(7, 2, 42)}
    out = lab.concat_lora_soup(sft, rl, w_sft=0.8, layer_indices=frozenset({3}))
    # Layer 7 is outside the scope: the SFT delta is retained, expressed at the
    # concatenated rank ([A_sft; 0] / [B_sft | 0]) so one global r stays valid
    ka7 = "base.model.layers.7.attn.m.lora_A.weight"
    kb7 = "base.model.layers.7.attn.m.lora_B.weight"
    assert out[ka7].shape == (4, 6) and out[kb7].shape == (6, 4)
    assert torch.equal(out[ka7][:2], sft[ka7]) and torch.equal(out[ka7][2:], torch.zeros(2, 6))
    assert torch.equal(out[kb7][:, :2], sft[kb7]) and torch.equal(out[kb7][:, 2:], torch.zeros(6, 2))
    # Layer 3 is souped: rank-concat layout
    assert out["base.model.layers.3.attn.m.lora_A.weight"].shape == (4, 6)
    d_sft, _ = lab.lora_to_effective_deltas(sft, lora_alpha=8.0)
    d_rl, _ = lab.lora_to_effective_deltas(rl, lora_alpha=8.0)
    d_out, _ = lab.lora_to_effective_deltas(out, lora_alpha=16.0)
    expected3 = 0.8 * d_sft["base.model.layers.3.attn.m"] + 0.2 * d_rl["base.model.layers.3.attn.m"]
    torch.testing.assert_close(d_out["base.model.layers.3.attn.m"], expected3, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(d_out["base.model.layers.7.attn.m"],
                               d_sft["base.model.layers.7.attn.m"], rtol=1e-12, atol=1e-12)


def test_concat_lora_supports_extra_rl_checkpoints():
    """--extra-rl semantics are preserved in exact mode: each RL checkpoint is
    weighted (1 - w_sft) / n_rl, exactly as the linear research candidate."""
    def mk(rank, seed):
        g = torch.Generator().manual_seed(seed)
        return {
            "m.lora_A.weight": torch.randn(rank, 8, generator=g, dtype=torch.float64) * 0.25,
            "m.lora_B.weight": torch.randn(8, rank, generator=g, dtype=torch.float64) * 0.25,
        }

    sft, rl1, rl2 = mk(2, 51), mk(2, 52), mk(3, 53)
    out, info = lab.build_soup_candidate(
        lab.SoupSpec("concat", "concat_lora", {"w_sft": 0.8}), sft, rl1,
        lora_alpha=8.0, rl_lora_alpha=8.0,
        extra_rl_sds=[rl2], extra_lora_alphas=[12.0])
    assert info["parent_ranks"] == [2, 2, 3]
    assert info["out_r"] == 7 and info["out_alpha"] == 28.0  # SFT ratio 8/2=4 * 7
    d = [lab.lora_to_effective_deltas(sd, lora_alpha=a)[0]
         for sd, a in ((sft, 8.0), (rl1, 8.0), (rl2, 12.0))]
    d_out, _ = lab.lora_to_effective_deltas(out, lora_alpha=info["out_alpha"])
    expected = 0.8 * d[0]["m"] + 0.1 * d[1]["m"] + 0.1 * d[2]["m"]
    torch.testing.assert_close(d_out["m"], expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_concat_lora_low_precision_scaling_before_rounding(dtype):
    ranks, alphas, weight = (2, 3, 5), (5.0, 7.0, 8.0), 0.817
    ka, kb = "m.lora_A.weight", "m.lora_B.weight"
    gen = torch.Generator().manual_seed(94)
    parents = [{ka: torch.randn(r, 7, generator=gen).to(dtype),
                kb: torch.randn(r, 513, generator=gen).T.to(dtype)} for r in ranks]
    result = lab.concat_lora_soup(*parents[:2], w_sft=weight,
                                 extra_rl_sds=parents[2:], parent_alphas=alphas)
    weights = (weight, (1 - weight) / 2, (1 - weight) / 2)
    expected_b = torch.cat([
        (sd[kb].float() * (w * ((alpha / r) / (alphas[0] / ranks[0])))).to(dtype)
        for sd, w, alpha, r in zip(parents, weights, alphas, ranks)
    ], dim=1)
    assert torch.equal(result[kb].view(torch.int16), expected_b.view(torch.int16))
    assert result[kb].is_contiguous()


def test_concat_lora_refuses_incompatible_parents():
    good_sft, good_rl = _hetero_pair(rank_sft=2, rank_rl=2, seed=61)
    spec = lab.SoupSpec("concat", "concat_lora", {"w_sft": 0.8})
    # incompatible bases: mixed LoRA/dense parents
    dense = {"model.layers.3.self_attn.v_proj.weight": torch.randn(4, 4)}
    with pytest.raises(ValueError, match="incompatible soup parents"):
        lab.build_soup_candidate(spec, good_sft, dense, lora_alpha=8.0)
    with pytest.raises(ValueError, match="is not a plain-LoRA state dict"):
        lab.build_soup_candidate(spec, good_sft, good_rl,
                                 lora_alpha=8.0, extra_rl_sds=[dense])
    # inconsistent parent layout: different module sets
    rl_missing = {k: v for k, v in good_rl.items() if not k.startswith("n.")}
    with pytest.raises(ValueError, match="incompatible parent layouts"):
        lab.build_soup_candidate(spec, good_sft, rl_missing, lora_alpha=8.0)
    # inconsistent base shapes: same key, different in-dim
    rl_wrong_dim = {k: (torch.randn(2, 5, dtype=torch.float64) if k.endswith("lora_A.weight")
                        else torch.randn(12, 2, dtype=torch.float64))
                    for k in good_rl}
    with pytest.raises(ValueError, match="incompatible base shapes"):
        lab.build_soup_candidate(spec, good_sft, rl_wrong_dim, lora_alpha=8.0)
    # dtype mismatch across parents
    rl_f32 = {k: v.to(torch.float32) for k, v in good_rl.items()}
    with pytest.raises(ValueError, match="dtype mismatch"):
        lab.concat_lora_soup(good_sft, rl_f32, w_sft=0.8)
    # auxiliary / nonlinear PEFT tensors are never silently dropped: the key
    # sets must match first, so the aux tensor is added to BOTH parents
    aux = torch.ones(12, dtype=torch.float64)
    with pytest.raises(ValueError, match="non-LoRA tensors"):
        lab.concat_lora_soup({**good_sft, "m.lora_magnitude_vector.weight": aux},
                             {**good_rl, "m.lora_magnitude_vector.weight": aux},
                             w_sft=0.8, parent_alphas=[8.0, 8.0])
    orphan = torch.ones(12, 2, dtype=torch.float64)
    with pytest.raises(ValueError, match="lora_B without matching"):
        lab.concat_lora_soup({**good_sft, "x.lora_B.weight": orphan},
                             {**good_rl, "x.lora_B.weight": orphan.clone()},
                             w_sft=0.8)
    # rank/alpha patterns not implemented: mixed per-module ranks in one adapter
    mixed_rank = {**good_sft,
                  "n.lora_A.weight": torch.randn(5, 12, dtype=torch.float64),
                  "n.lora_B.weight": torch.randn(12, 5, dtype=torch.float64)}
    with pytest.raises(ValueError, match="mixed per-module LoRA ranks"):
        lab.concat_lora_soup(mixed_rank, good_rl, w_sft=0.8)
    with pytest.raises(ValueError, match="mixed per-module LoRA ranks"):
        lab.lora_parent_rank(mixed_rank)


def test_validate_plain_lora_config_refuses_unsupported_peft_variants():
    lab.validate_plain_lora_config({"r": 4, "lora_alpha": 8, "peft_type": "LORA"})
    lab.validate_plain_lora_config({})  # minimal config still accepted
    bad = [
        ({"peft_type": "IA3"}, "is not plain LoRA"),
        ({"peft_type": "LORA", "use_rslora": True}, "use_rslora"),
        ({"peft_type": "LORA", "use_dora": True}, "use_dora"),
        ({"peft_type": "LORA", "rank_pattern": {"q_proj": 2}}, "rank_pattern"),
        ({"peft_type": "LORA", "alpha_pattern": {"q_proj": 16}}, "alpha_pattern"),
        ({"peft_type": "LORA", "layer_replication": [[0, 1]]}, "layer_replication"),
    ]
    for cfg, match in bad:
        with pytest.raises(ValueError, match=match):
            lab.validate_plain_lora_config(cfg, source="rl")


def test_cli_refuses_lora_configs_it_does_not_implement(tmp_path, capsys):
    sft_dir, rl_dir = _save_lora_pair(tmp_path)
    out_dir = tmp_path / "grid"
    # RL trained with rsLoRA scaling: refuse, never silently misinterpret
    rslora_dir = tmp_path / "rl_rslora"
    lab.save_adapter_dir(_make_fake_lora_sd(2, rank=4, dim=16), rslora_dir,
                         cfg_override={"r": 4, "lora_alpha": 8, "peft_type": "LORA",
                                       "use_rslora": True})
    with pytest.raises(SystemExit) as err:
        lab.main(["--sft", str(sft_dir), "--rl", str(rslora_dir),
                  "--out-dir", str(out_dir), "--build-grid-only"])
    assert err.value.code == 2
    assert "use_rslora" in capsys.readouterr().err
    assert list(out_dir.iterdir()) == [] if out_dir.exists() else True
    # config r inconsistent with the saved tensors: refuse the layout
    out_dir2 = tmp_path / "grid2"
    bad_rank_dir = tmp_path / "rl_bad_rank"
    lab.save_adapter_dir(_make_fake_lora_sd(2, rank=4, dim=16), bad_rank_dir,
                         cfg_override={"r": 8, "lora_alpha": 8, "peft_type": "LORA"})
    with pytest.raises(SystemExit) as err2:
        lab.main(["--sft", str(sft_dir), "--rl", str(bad_rank_dir),
                  "--out-dir", str(out_dir2), "--build-grid-only"])
    assert err2.value.code == 2
    assert "does not match adapter tensor rank" in capsys.readouterr().err


def test_legacy_research_grids_preserved_on_explicit_flag(tmp_path):
    sft_dir, rl_dir = _save_lora_pair(tmp_path)
    for grid, count, first in (("default", 9, "uniform_80_20"),
                               ("ties-micro", 24, "ties_85_15_d20")):
        out_dir = tmp_path / f"grid_{grid}"
        rc = lab.main([
            "--sft", str(sft_dir), "--rl", str(rl_dir),
            "--out-dir", str(out_dir), "--grid", grid, "--build-grid-only",
        ])
        assert rc == 0
        manifest = json.loads((out_dir / "sweep_manifest.json").read_text())
        assert len(manifest) == count
        assert manifest[0]["name"] == first
        # legacy candidates keep the parents' rank/alpha in the saved config
        cfg = json.loads(
            (Path(manifest[0]["adapter_dir"]) / "adapter_config.json").read_text())
        assert cfg["r"] == 4 and cfg["lora_alpha"] == 8


def test_exact_grid_dense_parents_build_exact_linear_candidate(tmp_path):
    sft_dir = tmp_path / "sft"
    rl_dir = tmp_path / "rl"
    sft_sd = _make_fake_moe_sd(70, scale=0.05)
    rl_sd = _make_fake_moe_sd(71, scale=0.05)
    lab.save_adapter_dir(sft_sd, sft_dir, cfg_override={"r": 4, "lora_alpha": 8})
    lab.save_adapter_dir(rl_sd, rl_dir, cfg_override={"r": 4, "lora_alpha": 8})
    out_dir = tmp_path / "grid"
    rc = lab.main([
        "--sft", str(sft_dir), "--rl", str(rl_dir),
        "--out-dir", str(out_dir), "--build-grid-only",
    ])
    assert rc == 0
    manifest = json.loads((out_dir / "sweep_manifest.json").read_text())
    assert len(manifest) == 1
    assert manifest[0]["name"] == "linear_80_20" and manifest[0]["method"] == "linear"
    from safetensors.torch import load_file
    saved = load_file(str(Path(manifest[0]["adapter_dir"]) / "adapter_model.safetensors"))
    for k in sft_sd:
        if sft_sd[k].is_floating_point():
            expected = 0.8 * sft_sd[k] + 0.2 * rl_sd[k]
            torch.testing.assert_close(saved[k], expected.to(saved[k].dtype), rtol=1e-5, atol=1e-6)
        else:
            assert torch.equal(saved[k], sft_sd[k])


def test_exact_sweep_promotes_with_concat_config(tmp_path):
    """Full default sweep (with eval): the promoted winner is saved with the
    concatenated (r, lora_alpha), not the parents'."""
    sft_dir, rl_dir = _save_lora_pair(tmp_path)
    out_dir = tmp_path / "sweep"
    incumbent = tmp_path / "incumbent.json"
    incumbent.write_text(json.dumps(
        {"optbench_v4": 47.0, "python_bpb": 0.337, "coding_canary": 49.0}))
    eval_stub = tmp_path / "eval_stub.py"
    eval_stub.write_text(
        "import json, sys\n"
        "print(json.dumps({'optbench_v4': 52.0, 'python_bpb': 0.30, 'coding_canary': 51.0}))\n")
    rc = lab.main([
        "--sft", str(sft_dir), "--rl", str(rl_dir), "--out-dir", str(out_dir),
        "--incumbent-metrics", str(incumbent),
        "--eval-cmd", f"{sys.executable} {eval_stub}",
    ])
    assert rc == 0
    report = json.loads((out_dir / "sweep_receipt.json").read_text())
    assert report["decision"] == "PROMOTE" and report["winner"] == "concat_80_20"
    winner_cfg = json.loads((out_dir / "promoted_winner" / "adapter_config.json").read_text())
    assert winner_cfg["r"] == 8 and winner_cfg["lora_alpha"] == 16


def test_exact_soup_grid_shape_and_defaults():
    grid = lab.exact_soup_grid()
    assert len(grid) == 1
    assert grid[0].name == "concat_80_20"
    assert grid[0].method == "concat_lora"
    assert grid[0].params["w_sft"] == 0.80 and grid[0].params["layer_indices"] is None
    scoped = lab.exact_soup_grid(full_attn_only=True)
    assert scoped[0].params["layer_indices"] == sorted(lab.QWEN4_FULL_ATTN_LAYERS)
    dense = lab.exact_soup_grid(lora=False)
    assert dense[0].name == "linear_80_20" and dense[0].method == "linear"
    with pytest.raises(ValueError, match="w_sft must be in"):
        lab.exact_soup_grid(w_sft=True)
    assert lab.concat_lora_output_config([4, 6], [8.0, 9.0]) == (10, 20.0)
    with pytest.raises(ValueError, match="parent alphas"):
        lab.concat_lora_output_config([4, 4], [8.0, 0.0])


def test_lora_subspace_soup_matches_dense_deltas_and_bounds_svd_size(monkeypatch):
    """QR-core LoRA path matches dense expand -> merge -> dense SVD across
    linear, SLERP, non-TIES layer-typed, and Curvature-DWM (diag + dense H),
    while keeping every SVD inside the R x R factor core."""
    g = torch.Generator().manual_seed(2026)

    def _make(rank: int) -> dict[str, torch.Tensor]:
        sd = {}
        for layer in (2, 3):
            for proj in ("q_proj", "k_proj"):
                prefix = f"base_model.model.model.layers.{layer}.self_attn.{proj}"
                sd[f"{prefix}.lora_A.weight"] = torch.randn(rank, 64, generator=g, dtype=torch.float64) * 0.05
                sd[f"{prefix}.lora_B.weight"] = torch.randn(48, rank, generator=g, dtype=torch.float64) * 0.05
        return sd

    sft = _make(4)
    rl = _make(6)
    extra = _make(3)
    d_sft, meta = lab.lora_to_effective_deltas(sft, lora_alpha=64.0)
    d_rl, _ = lab.lora_to_effective_deltas(rl, lora_alpha=32.0)
    d_extra, _ = lab.lora_to_effective_deltas(extra, lora_alpha=16.0)

    prefixes = list(d_sft.keys())
    hess_diag = {k: torch.rand(64, generator=g, dtype=torch.float64) + 0.1 for k in prefixes}
    h_mat = torch.randn(64, 64, generator=g, dtype=torch.float64)
    hess_dense = {k: (h_mat.T @ h_mat) / 64.0 + 0.2 * torch.eye(64, dtype=torch.float64) for k in prefixes}

    orig_svd = torch.linalg.svd
    max_svd_dim = 0

    def _tracked_svd(mat, *args, **kwargs):
        nonlocal max_svd_dim
        max_svd_dim = max(max_svd_dim, max(mat.shape))
        return orig_svd(mat, *args, **kwargs)

    cases = [
        (
            lab.SoupSpec("lin3", "linear", {"w_sft": 0.6, "layer_indices": [3]}),
            lambda: lab.merge_linear([d_sft, d_rl, d_extra], [0.6, 0.2, 0.2], layer_indices=frozenset({3})),
            None, [extra], 13,
        ),
        (
            lab.SoupSpec("slerp", "slerp", {"t": 0.3}),
            lambda: lab.merge_slerp(d_sft, d_rl, t=0.3),
            None, None, 10,
        ),
        (
            lab.SoupSpec("lt", "layer_typed", {
                "rl_weights_by_type": {"full_attn_q": 0.35, "full_attn_k": 0.0},
                "layer_alpha_overrides": {2: 0.15},
            }),
            lambda: lab.merge_layer_typed(
                d_sft, d_rl,
                rl_weights_by_type={"full_attn_q": 0.35, "full_attn_k": 0.0},
                layer_alpha_overrides={2: 0.15},
            ),
            None, None, 10,
        ),
        (
            lab.SoupSpec("cdiag", "curvature_dwm", {"alpha": 0.3, "rho": 5.0}),
            lambda: lab.merge_curvature_dwm_soup(d_sft, d_rl, hessians=hess_diag, alpha=0.3, rho=5.0),
            hess_diag, None, 10,
        ),
        (
            lab.SoupSpec("cdense", "curvature_dwm", {"alpha": 0.3, "rho": 5.0}),
            lambda: lab.merge_curvature_dwm_soup(d_sft, d_rl, hessians=hess_dense, alpha=0.3, rho=5.0),
            hess_dense, None, 10,
        ),
    ]

    for spec, ref_fn, hess, extras, max_core in cases:
        ref_merged, ref_info = ref_fn()
        ref_lora, ref_err = lab.effective_deltas_to_lora(ref_merged, meta, target_rank=4, lora_alpha=64.0)
        ref_deltas, _ = lab.lora_to_effective_deltas(ref_lora, lora_alpha=64.0)

        max_svd_dim = 0
        monkeypatch.setattr(torch.linalg, "svd", _tracked_svd)
        got_lora, got_info = lab.build_soup_candidate(
            spec, sft, rl,
            lora_alpha=64.0, target_rank=4,
            hessians=hess, extra_rl_sds=extras,
            rl_lora_alpha=32.0,
            extra_lora_alphas=[16.0] if extras else None,
        )
        monkeypatch.setattr(torch.linalg, "svd", orig_svd)

        assert max_svd_dim <= max_core
        got_deltas, _ = lab.lora_to_effective_deltas(got_lora, lora_alpha=64.0)
        for k in ref_deltas:
            assert torch.allclose(got_deltas[k], ref_deltas[k], atol=1e-11, rtol=1e-11)
        for k, v in ref_info.items():
            assert got_info[k] == v
        assert got_info["svd_max_fro_error_pct"] == max(ref_err.values())
        assert got_info["svd_mean_fro_error_pct"] == round(sum(ref_err.values()) / len(ref_err), 5)


def test_lora_subspace_soup_edge_cases_and_refusals():
    p = "base_model.model.layers.3.self_attn.q_proj"
    ka, kb = f"{p}.lora_A.weight", f"{p}.lora_B.weight"
    zero = {ka: torch.zeros(3, 12, dtype=torch.float64), kb: torch.zeros(8, 3, dtype=torch.float64)}
    g = torch.Generator().manual_seed(9)
    nz = {ka: torch.randn(3, 12, generator=g, dtype=torch.float64), kb: torch.randn(8, 3, generator=g, dtype=torch.float64)}

    # All-zero, one-zero, and cancelling B@A == 0 factors
    B_cancel = torch.tensor([[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]], dtype=torch.float64)
    A_cancel = torch.tensor([[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    cancel = {ka: A_cancel, kb: B_cancel}
    for method in ("linear", "slerp", "layer_typed", "swudi", "aswudi", "curvature_dwm"):
        spec = lab.SoupSpec(method, method, {})
        out_z, info_z = lab.build_soup_candidate(spec, zero, zero, lora_alpha=16.0, target_rank=3)
        assert torch.count_nonzero(out_z[ka]) == 0 and torch.count_nonzero(out_z[kb]) == 0
        assert info_z["svd_max_fro_error_pct"] == 0.0

        out_c, _ = lab.build_soup_candidate(spec, cancel, cancel, lora_alpha=16.0, target_rank=2)
        d_c, _ = lab.lora_to_effective_deltas(out_c, lora_alpha=16.0)
        assert torch.allclose(d_c[p], torch.zeros_like(d_c[p]), atol=1e-14)

    # Over-rank tiny matrix (R > min(d_out, d_in) and target_rank > min(d_out, d_in))
    tiny_a = {ka: torch.randn(3, 2, generator=g, dtype=torch.float64), kb: torch.randn(2, 3, generator=g, dtype=torch.float64)}
    tiny_b = {ka: torch.randn(3, 2, generator=g, dtype=torch.float64), kb: torch.randn(2, 3, generator=g, dtype=torch.float64)}
    out_tiny, info_tiny = lab.build_soup_candidate(
        lab.SoupSpec("tiny", "linear", {"w_sft": 0.5}), tiny_a, tiny_b, lora_alpha=16.0, target_rank=5
    )
    assert out_tiny[ka].shape == (5, 2) and out_tiny[kb].shape == (2, 5)
    assert info_tiny["svd_max_fro_error_pct"] == 0.0

    # Refusals match dense contract
    bad_nan = {ka: nz[ka].clone(), kb: nz[kb].clone()}
    bad_nan[ka][0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        lab.build_soup_candidate(lab.SoupSpec("nan", "swudi", {}), nz, bad_nan, lora_alpha=64.0)
    with pytest.raises(ValueError, match="target_rank"):
        lab.build_soup_candidate(lab.SoupSpec("r", "linear", {}), nz, nz, lora_alpha=64.0, target_rank=-1)
    with pytest.raises(ValueError, match="lora_alpha"):
        lab.build_soup_candidate(lab.SoupSpec("a", "linear", {}), nz, nz, lora_alpha=0.0)
    with pytest.raises(ValueError, match="Hessian shape"):
        lab.build_soup_candidate(
            lab.SoupSpec("h", "curvature_dwm", {}), nz, nz,
            lora_alpha=64.0, hessians={p: torch.ones(5)},
        )
