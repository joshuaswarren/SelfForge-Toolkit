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
        "--full-attn-only",
        "--build-grid-only",
    ])
    assert rc == 0
    manifest = json.loads((out_dir / "sweep_manifest.json").read_text())
    assert len(manifest) >= 7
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


def test_rank_concatenation_refuses_mismatched_parent_alphas():
    sd = _make_fake_lora_sd(1, rank=2, dim=4)
    with pytest.raises(ValueError, match="equal parent alphas"):
        lab.build_soup_candidate(lab.SoupSpec("concat", "concat_lora", {}), sd, sd,
                                 lora_alpha=64.0, rl_lora_alpha=16.0)
