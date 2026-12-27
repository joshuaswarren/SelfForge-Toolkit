"""Tests for closed-form Frobenius-normalized SWUDI / ASWUDI spectral merging
(arXiv:2606.07289) in scripts/adapter_soup_lab.py."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import adapter_soup_lab as lab  # noqa: E402


def _task_vectors(seed: int = 0, d: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(d, d, generator=g, dtype=torch.float64) * 0.1
    b = torch.randn(d, d, generator=g, dtype=torch.float64) * 0.1
    return a, b


def _wudi_loss(taus: list[torch.Tensor], tau: torch.Tensor) -> float:
    """Frobenius-normalized WUDI objective of arXiv:2606.07289 (Eq. 2)."""
    total = 0.0
    for t in taus:
        total += float(((tau - t) @ t.T).pow(2).sum()) / float((t * t).sum())
    return total


def _fake_lora_sd(seed: int, rank: int = 8, dim: int = 24, scale: float = 0.1) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    sd: dict[str, torch.Tensor] = {}
    prefixes = [
        f"base_model.model.model.layers.{layer}.self_attn.{proj}"
        for layer in (3, 7)
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj")
    ]
    # Embedding / LM-head adapters are excluded from the 2-D spectral solve.
    prefixes += [
        "base_model.model.model.embed_tokens",
        "base_model.model.lm_head",
    ]
    for prefix in prefixes:
        sd[f"{prefix}.lora_A.weight"] = torch.randn(rank, dim, generator=g) * scale
        sd[f"{prefix}.lora_B.weight"] = torch.randn(dim, rank, generator=g) * scale
    return sd


# ---------------- spectral filter ----------------

def test_swudi_filter_matches_closed_form_formula():
    lam = torch.tensor([2.0, 1.0, 0.5, 0.01], dtype=torch.float64)
    h = lab.swudi_spectral_filter(lam, exp_time=1.0, rank_ratio=0.5)
    # ceil(0.5 * 4) = 2 directions kept, each scaled by 1 - exp(-t * lambda_k)
    expected = torch.tensor(
        [1.0 - torch.exp(torch.tensor(-2.0)).item(),
         1.0 - torch.exp(torch.tensor(-1.0)).item(),
         0.0, 0.0], dtype=torch.float64)
    assert torch.allclose(h, expected, atol=1e-12)
    # exp_time=None drops the soft factor, leaving the hard mask only
    h_hard = lab.swudi_spectral_filter(lam, exp_time=None, rank_ratio=0.5)
    assert torch.equal(h_hard, torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float64))
    # rank_ratio=1.0 keeps every direction
    assert float(lab.swudi_spectral_filter(lam, exp_time=None, rank_ratio=1.0).sum()) == 4.0
    # exp_time=0 zeroes the whole soft filter
    h0 = lab.swudi_spectral_filter(lam, exp_time=0.0, rank_ratio=1.0)
    assert torch.allclose(h0, torch.zeros_like(lam))


def test_aswudi_adaptive_rank_is_participation_ratio():
    # Flat spectrum: (sum sqrt(lam))^2 / sum lam = (4 * 1)^2 / 4 = 4 -> keep all
    flat = torch.ones(4, dtype=torch.float64)
    assert lab.swudi_kept_rank(flat, None) == 4
    assert torch.equal(
        lab.swudi_spectral_filter(flat, exp_time=None, rank_ratio=None),
        torch.ones(4, dtype=torch.float64),
    )
    # (3 + 1)^2 / (9 + 1) = 1.6 -> ceil = 2 of 4
    skewed = torch.tensor([9.0, 1.0, 0.0, 0.0], dtype=torch.float64)
    assert lab.swudi_kept_rank(skewed, None) == 2
    assert torch.equal(
        lab.swudi_spectral_filter(skewed, exp_time=None, rank_ratio=None),
        torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float64),
    )
    # Rank-1 spectrum keeps exactly one direction; an all-zero spectrum keeps none
    assert lab.swudi_kept_rank(torch.tensor([4.0, 0.0, 0.0], dtype=torch.float64), None) == 1
    assert lab.swudi_kept_rank(torch.zeros(4, dtype=torch.float64), None) == 0


def test_swudi_filter_rejects_bad_hyperparameters():
    lam = torch.ones(4, dtype=torch.float64)
    with pytest.raises(ValueError):
        lab.swudi_spectral_filter(lam, rank_ratio=0.0)
    with pytest.raises(ValueError):
        lab.swudi_spectral_filter(lam, rank_ratio=1.5)
    with pytest.raises(ValueError):
        lab.swudi_spectral_filter(lam, exp_time=-1.0)


# ---------------- closed-form solve ----------------

def test_swudi_full_rank_solution_satisfies_normal_equation():
    a, b = _task_vectors(0)
    tau_m, info = lab.swudi_solve_2d([a, b], exp_time=None, rank_ratio=1.0)
    C, D, tau_init = lab.swudi_normal_equations([a, b])
    assert torch.allclose(tau_m @ C, D, atol=1e-9)
    assert info["kept_rank"] == a.shape[1]
    assert info["method"] == "swudi"
    # With no spectral truncation the solution is D @ C^{-1}, independent of tau_init
    assert torch.allclose(tau_m, D @ torch.linalg.inv(C), atol=1e-9)
    # Convex-weighted tau_init: the uniform mean, not the raw sum
    assert torch.allclose(tau_init, (a + b) / 2)
    assert info["init_weights"] == [0.5, 0.5]


def test_swudi_init_weights_anchor_at_blend_point():
    a, b = _task_vectors(1, d=8)
    _, _, tau_init = lab.swudi_normal_equations([a, b], init_weights=[0.8, 0.2])
    assert torch.allclose(tau_init, 0.8 * a + 0.2 * b)
    # non-normalized inputs are renormalized to a convex combination
    _, _, tau_init2 = lab.swudi_normal_equations([a, b], init_weights=[8.0, 2.0])
    assert torch.allclose(tau_init2, 0.8 * a + 0.2 * b)


def test_swudi_zero_time_falls_back_to_convex_mean():
    a, b = _task_vectors(1, d=8)
    tau_m, info = lab.swudi_solve_2d([a, b], exp_time=0.0, rank_ratio=1.0)
    assert torch.allclose(tau_m, (a + b) / 2, atol=1e-12)
    assert info["filter_sum"] == 0.0


def test_swudi_collinear_adapters_do_not_inflate():
    """Regression for the 12-adapter CloudRift collapse: near-collinear
    same-domain task vectors (sign_agreement ~= 1.0) used to sum to ~n x a
    single adapter's magnitude -> 0/60 OptBench. The convex tau_init keeps
    the merged vector at adapter scale even with the filter truncated."""
    torch.manual_seed(7)
    v = torch.randn(6, 8, dtype=torch.float64)
    a = v + 0.01 * torch.randn(6, 8, dtype=torch.float64)
    b = 1.7 * v + 0.01 * torch.randn(6, 8, dtype=torch.float64)
    c = 0.6 * v + 0.01 * torch.randn(6, 8, dtype=torch.float64)
    # heavy truncation (rank 1 of 8): correction cannot compensate a huge init
    tau_m, _ = lab.swudi_solve_2d([a, b, c], exp_time=0.0, rank_ratio=0.125)
    n_merged = float(torch.linalg.norm(tau_m).item())
    n_max = max(float(torch.linalg.norm(t).item()) for t in (a, b, c))
    assert n_merged <= 1.5 * n_max  # old raw-sum init: ~3x n_max through truncation
    assert torch.allclose(tau_m, (a + b + c) / 3, atol=1e-12)


def test_swudi_zero_task_vectors_return_zero():
    z = torch.zeros(4, 4, dtype=torch.float64)
    tau_m, info = lab.swudi_solve_2d([z, z], exp_time=1300.0, rank_ratio=0.65)
    assert torch.equal(tau_m, torch.zeros(4, 4, dtype=torch.float64))
    assert info["kept_rank"] == 0


def test_swudi_solution_beats_naive_candidates_on_wudi_objective():
    a, b = _task_vectors(2, d=8)
    tau_m, _ = lab.swudi_solve_2d([a, b], exp_time=None, rank_ratio=1.0)
    assert _wudi_loss([a, b], tau_m) < _wudi_loss([a, b], a)
    assert _wudi_loss([a, b], tau_m) < _wudi_loss([a, b], b)
    assert _wudi_loss([a, b], tau_m) < _wudi_loss([a, b], a + b)
    assert _wudi_loss([a, b], tau_m) < _wudi_loss([a, b], 0.5 * (a + b))


def test_swudi_stable_under_14x_heterogeneous_norm_spread():
    """A 14x adapter norm spread leaves the Frobenius-normalized curvature
    unchanged and the closed-form solution bounded - no domination by the
    larger-norm adapter, unlike the un-normalized normal matrix."""
    a, b = _task_vectors(0, d=16)
    b14 = b * 14.0
    assert abs(float(b14.norm() / a.norm()) - 14.0) < 0.6

    # C = sum tau_i^T tau_i / ||tau_i||_F^2 is invariant to per-adapter scaling
    C1, D1, _ = lab.swudi_normal_equations([a, b])
    C14, D14, _ = lab.swudi_normal_equations([a, b14])
    assert torch.allclose(C1, C14, atol=1e-12)
    # D is linear in the task-vector scale: scaling b by 14 adds 13 * D_b
    _, Db, _ = lab.swudi_normal_equations([b])
    assert torch.allclose(D14 - D1, 13.0 * Db, atol=1e-9)
    # ...and the curvature stays well conditioned instead of growing as 14^2
    cond_norm_1 = float(torch.linalg.cond(C1))
    cond_norm_14 = float(torch.linalg.cond(C14))
    assert abs(cond_norm_14 - cond_norm_1) / cond_norm_1 < 1e-9
    raw_1 = a.T @ a + b.T @ b
    raw_14 = a.T @ a + 196.0 * (b.T @ b)
    assert float(torch.linalg.cond(raw_14)) > 10.0 * float(torch.linalg.cond(raw_1))

    # The solved merge stays finite, bounded by the sum of task-vector norms and
    # lower on the WUDI objective than the mean, the sum or the big adapter alone.
    tau_m, info = lab.swudi_solve_2d([a, b14], exp_time=1300.0, rank_ratio=0.65)
    assert torch.isfinite(tau_m).all()
    assert info["kept_rank"] == 11  # ceil(0.65 * 16)
    assert float(tau_m.norm()) <= float(a.norm()) + float(b14.norm())
    assert _wudi_loss([a, b14], tau_m) < _wudi_loss([a, b14], b14)
    assert _wudi_loss([a, b14], tau_m) < _wudi_loss([a, b14], 0.5 * (a + b14))
    assert _wudi_loss([a, b14], tau_m) < _wudi_loss([a, b14], a + b14)

    # ASWUDI's adaptive rank also stays finite and bounded under the same spread
    tau_as, info_as = lab.swudi_solve_2d([a, b14], exp_time=None, rank_ratio=None)
    assert torch.isfinite(tau_as).all()
    assert 1 <= info_as["kept_rank"] <= 16
    assert float(tau_as.norm()) <= float(a.norm()) + float(b14.norm())
    assert _wudi_loss([a, b14], tau_as) < _wudi_loss([a, b14], b14)


def test_swudi_14x_spread_is_linear_in_the_scaled_adapter():
    """Scaling one adapter 14x moves the closed-form solution linearly through
    D (C is unchanged): no quadratic/cubic blow-up from the norm spread."""
    a, b = _task_vectors(3, d=8)
    b14 = b * 14.0
    tau1, _ = lab.swudi_solve_2d([a, b], exp_time=None, rank_ratio=1.0)
    tau14, _ = lab.swudi_solve_2d([a, b14], exp_time=None, rank_ratio=1.0)
    C, _, _ = lab.swudi_normal_equations([a, b])
    _, Db, _ = lab.swudi_normal_equations([b])
    predicted = tau1 + 13.0 * (Db @ torch.linalg.inv(C))
    assert torch.allclose(tau14, predicted, atol=1e-8)


# ---------------- key exclusions + LoRA delta space ----------------

def test_swudi_exclusion_predicate_covers_embeddings_norms_biases_routers():
    assert lab.is_swudi_excluded("model.embed_tokens.weight")
    assert lab.is_swudi_excluded("model.lm_head.weight")
    assert lab.is_swudi_excluded("model.layers.3.input_layernorm.weight")
    assert lab.is_swudi_excluded("model.norm.weight")
    assert lab.is_swudi_excluded("model.layers.3.self_attn.q_proj.bias")
    assert lab.is_swudi_excluded("model.layers.3.mlp.gate.weight")  # MoE router
    assert lab.is_swudi_excluded("model.layers.3.moe_router.weight")
    assert not lab.is_swudi_excluded("model.layers.3.self_attn.q_proj.weight")
    assert not lab.is_swudi_excluded("model.layers.3.mlp.gate_proj.weight")


def test_merge_swudi_averages_excluded_keys_and_solves_2d_keys():
    g = torch.Generator().manual_seed(7)
    d1 = {
        "model.layers.3.self_attn.q_proj.weight": torch.randn(8, 8, generator=g) * 0.1,
        "model.embed_tokens.weight": torch.randn(16, 8, generator=g) * 0.1,
        "model.layers.3.input_layernorm.weight": torch.randn(8, generator=g) * 0.1,
        "model.layers.3.mlp.gate.weight": torch.randn(4, 8, generator=g) * 0.1,
        "step_counter": torch.tensor([10], dtype=torch.int64),
    }
    d2 = {k: (v * 14.0 if v.is_floating_point() else v) for k, v in d1.items()}

    merged, info = lab.merge_swudi([d1, d2], exp_time=1300.0, rank_ratio=0.65)
    assert info["method"] == "swudi"
    assert info["spectral_keys"] == 1        # only the 2-D q_proj matrix
    assert info["averaged_keys"] == 3        # embed_tokens, norm, router
    # 2-D linear key goes through the closed-form spectral solve
    expected_q, _ = lab.swudi_solve_2d(
        [d1["model.layers.3.self_attn.q_proj.weight"], d2["model.layers.3.self_attn.q_proj.weight"]],
        exp_time=1300.0, rank_ratio=0.65,
    )
    assert torch.allclose(merged["model.layers.3.self_attn.q_proj.weight"].double(), expected_q, atol=1e-5)
    # excluded keys and non-2-D tensors are merged by averaging their task vectors
    for k in ("model.embed_tokens.weight", "model.layers.3.input_layernorm.weight",
              "model.layers.3.mlp.gate.weight"):
        assert torch.allclose(merged[k].double(), 0.5 * (d1[k].double() + d2[k].double()), atol=1e-5)
    # integer tensors are copied verbatim from the anchor
    assert torch.equal(merged["step_counter"], d1["step_counter"])


def test_merge_swudi_base_sd_and_layer_scope():
    g = torch.Generator().manual_seed(11)
    keys = [
        "model.layers.3.self_attn.q_proj.weight",
        "model.layers.7.self_attn.q_proj.weight",
    ]
    base = {k: torch.randn(8, 8, generator=g) for k in keys}
    sd1 = {k: base[k] + torch.randn(8, 8, generator=g) * 0.1 for k in keys}
    sd2 = {k: base[k] + 14.0 * torch.randn(8, 8, generator=g) * 0.1 for k in keys}

    merged, info = lab.merge_swudi(
        [sd1, sd2], exp_time=1300.0, rank_ratio=0.65, base_sd=base,
        layer_indices=frozenset({7}),
    )
    assert info["spectral_keys"] == 1
    # layer 3 is outside the scope -> the anchor is copied verbatim
    assert torch.equal(
        merged["model.layers.3.self_attn.q_proj.weight"],
        sd1["model.layers.3.self_attn.q_proj.weight"],
    )
    # layer 7 = base + closed-form solve of the task vectors (sd_i - base)
    tau_m, _ = lab.swudi_solve_2d(
        [sd1[keys[1]].double() - base[keys[1]].double(),
         sd2[keys[1]].double() - base[keys[1]].double()],
        exp_time=1300.0, rank_ratio=0.65,
    )
    assert torch.allclose(
        merged[keys[1]].double(), base[keys[1]].double() + tau_m, atol=1e-5)


def test_swudi_lora_delta_space_merge_and_candidate_builder():
    sft = _fake_lora_sd(1, rank=8, dim=24)
    rl = _fake_lora_sd(2, rank=8, dim=24)
    d_sft, _ = lab.lora_to_effective_deltas(sft, lora_alpha=64.0)
    d_rl, _ = lab.lora_to_effective_deltas(rl, lora_alpha=64.0)

    # Direct delta-space call: 2-D adapters solved spectrally, embeddings averaged
    merged_delta, info = lab.merge_swudi([d_sft, d_rl], exp_time=1300.0, rank_ratio=0.65)
    q_key = "base_model.model.model.layers.3.self_attn.q_proj"
    assert info["spectral_keys"] == 8
    assert info["averaged_keys"] == 2
    expected, _ = lab.swudi_solve_2d(
        [d_sft[q_key], d_rl[q_key]], exp_time=1300.0, rank_ratio=0.65)
    assert torch.allclose(merged_delta[q_key], expected, atol=1e-12)
    emb_key = "base_model.model.model.embed_tokens"
    assert torch.allclose(merged_delta[emb_key], 0.5 * (d_sft[emb_key] + d_rl[emb_key]), atol=1e-12)

    # Through build_soup_candidate: SVD re-factorization keeps the LoRA schema
    spec = lab.SoupSpec("swudi_test", "swudi", {"exp_time": 1300.0, "rank_ratio": 0.65})
    out_sd, cinfo = lab.build_soup_candidate(spec, sft, rl, lora_alpha=64.0, target_rank=8)
    assert set(out_sd.keys()) == set(sft.keys())
    for k in sft:
        assert out_sd[k].shape == sft[k].shape
        assert torch.isfinite(out_sd[k]).all()
    assert cinfo["method"] == "swudi"
    assert cinfo["lora_mode"] is True
    assert cinfo["target_rank"] == 8


def test_aswudi_candidate_and_default_grid_entries():
    sft = _fake_lora_sd(3, rank=8, dim=24)
    rl = _fake_lora_sd(4, rank=8, dim=24)
    spec = lab.SoupSpec("aswudi_test", "aswudi", {})
    out_sd, info = lab.build_soup_candidate(spec, sft, rl, lora_alpha=64.0, target_rank=8)
    assert set(out_sd.keys()) == set(sft.keys())
    assert all(torch.isfinite(v).all() for v in out_sd.values())
    assert info["method"] == "aswudi"
    assert info["exp_time"] is None and info["rank_ratio"] is None

    # merge_aswudi convenience matches the ASWUDI spec (no soft filter, adaptive rank)
    d_sft, _ = lab.lora_to_effective_deltas(sft, lora_alpha=64.0)
    d_rl, _ = lab.lora_to_effective_deltas(rl, lora_alpha=64.0)
    conv, conv_info = lab.merge_aswudi([d_sft, d_rl])
    assert conv_info["method"] == "aswudi"
    direct, _ = lab.merge_swudi([d_sft, d_rl], exp_time=None, rank_ratio=None)
    for k in conv:
        assert torch.allclose(conv[k], direct[k], atol=1e-12)

    names = [spec.name for spec in lab.default_soup_grid()]
    assert "swudi_r65_t1300" in names
    assert "aswudi_adaptive" in names


def test_swudi_lora_merge_stable_under_14x_adapter_delta_spread():
    sft = _fake_lora_sd(5, rank=8, dim=24)
    rl = _fake_lora_sd(6, rank=8, dim=24)
    # scale the RL adapter's deltas by 14x in exact LoRA delta space
    rl14 = dict(rl)
    for k in list(rl14):
        if ".lora_B." in k:
            rl14[k] = rl14[k] * 14.0
    d_sft, _ = lab.lora_to_effective_deltas(sft, lora_alpha=64.0)
    d_rl, _ = lab.lora_to_effective_deltas(rl, lora_alpha=64.0)
    d_rl14, _ = lab.lora_to_effective_deltas(rl14, lora_alpha=64.0)
    q_key = "base_model.model.model.layers.7.self_attn.v_proj"
    assert float(d_rl14[q_key].norm() / d_sft[q_key].norm()) > 10.0

    # the Frobenius-normalized normal matrix is the same at 1x and 14x spread
    # (to float32 adapter-weight rounding when the 14x scale is applied)
    C_1x, _, _ = lab.swudi_normal_equations([d_sft[q_key], d_rl[q_key]])
    C_14x, _, _ = lab.swudi_normal_equations([d_sft[q_key], d_rl14[q_key]])
    assert torch.allclose(C_1x, C_14x, atol=1e-8)

    for spec in (
        lab.SoupSpec("swudi_spread", "swudi", {"exp_time": 1300.0, "rank_ratio": 0.65}),
        lab.SoupSpec("aswudi_spread", "aswudi", {}),
    ):
        out_sd, info = lab.build_soup_candidate(spec, sft, rl14, lora_alpha=64.0, target_rank=8)
        assert all(torch.isfinite(v).all() for v in out_sd.values())
        d_out, _ = lab.lora_to_effective_deltas(out_sd, lora_alpha=64.0)
        for k in d_out:
            # the 14x spread does not blow the merged delta up past a small
            # multiple of the sum of task-vector norms
            bound = 2.0 * (float(d_sft[k].norm()) + float(d_rl14[k].norm())) + 1e-3
            assert float(d_out[k].norm()) <= bound
        assert info["svd_max_fro_error_pct"] < 100.0


def _reference_swudi_solve_2d(
    task_vectors,
    *,
    exp_time=1300.0,
    rank_ratio=0.65,
    init_weights=None,
):
    """Unoptimized textbook reference directly implementing the normal equation."""
    mats = [t.to(torch.float64) for t in task_vectors]
    ws = lab._normalize_weights(
        init_weights if init_weights is not None else [1.0] * len(mats),
        len(mats),
    )
    d_out, d_in = mats[0].shape
    C = torch.zeros(d_in, d_in, dtype=torch.float64)
    D = torch.zeros(d_out, d_in, dtype=torch.float64)
    tau_init = torch.zeros(d_out, d_in, dtype=torch.float64)
    for t, w in zip(mats, ws):
        f2 = float((t * t).sum().item())
        if f2 <= lab._SWUDI_EIG_EPS:
            continue
        tau_init = tau_init + w * t
        vtv = t.T @ t
        C = C + vtv / f2
        D = D + (t @ vtv) / f2
    if float(C.abs().max().item()) == 0.0:
        return torch.zeros(d_out, d_in, dtype=torch.float64), {
            "kept_rank": 0, "eig_max": 0.0, "filter_sum": 0.0,
        }
    eigvals, eigvecs = torch.linalg.eigh(0.5 * (C + C.T))
    order = torch.argsort(eigvals, descending=True)
    lam = eigvals[order].clamp(min=0.0)
    Q = eigvecs[:, order]
    h = lab.swudi_spectral_filter(lam, exp_time=exp_time, rank_ratio=rank_ratio)
    gain = torch.where(lam > lab._SWUDI_EIG_EPS, h / lam.clamp(min=lab._SWUDI_EIG_EPS), torch.zeros_like(lam))
    merged = tau_init + (((D - tau_init @ C) @ Q) * gain) @ Q.T
    return merged, {
        "kept_rank": lab.swudi_kept_rank(lam, rank_ratio),
        "eig_max": float(lam[0].item()),
        "filter_sum": float(h.sum().item()),
    }


@pytest.mark.parametrize(
    "d_out,d_in,n_tasks,exp_time,rank_ratio",
    [
        (16, 96, 1, 1300.0, 0.65),   # wide dual, single task vector
        (16, 96, 2, 1300.0, 0.65),   # wide dual, SWUDI
        (16, 96, 2, None, None),     # wide dual, ASWUDI
        (16, 96, 2, None, 0.5),      # wide dual, hard mask with trailing zero eigs
        (16, 96, 2, 0.0, 0.65),      # wide dual, zero flow time
        (16, 96, 3, 400.0, 0.25),    # wide dual, 3 task vectors
        (24, 48, 2, 1300.0, 0.65),   # exact dual/primal boundary (m * d_out == d_in)
        (48, 48, 2, 1300.0, 0.65),   # primal square, explicit D
        (48, 48, 2, None, None),     # primal square, ASWUDI chained DQ_a
        (48, 48, 2, 1300.0, 0.20),   # primal square, rank_ratio < 1/3 chained DQ_a
        (64, 32, 3, None, None),     # primal tall, 3 task vectors
        (20, 48, 3, 1300.0, 0.20),   # primal wide (m*d_out > d_in, d_out < d_in)
    ],
)
def test_swudi_solve_2d_exact_parity_across_dual_and_primal_regimes(
    d_out, d_in, n_tasks, exp_time, rank_ratio
):
    g = torch.Generator().manual_seed(1000 + d_out * 7 + d_in + n_tasks)
    tasks = [
        torch.randn(d_out, d_in, generator=g, dtype=torch.float64) * (10.0 ** i)
        for i in range(n_tasks)
    ]
    init_w = [float(i + 1) for i in range(n_tasks)]
    got, info = lab.swudi_solve_2d(
        tasks, exp_time=exp_time, rank_ratio=rank_ratio, init_weights=init_w
    )
    ref, ref_info = _reference_swudi_solve_2d(
        tasks, exp_time=exp_time, rank_ratio=rank_ratio, init_weights=init_w
    )
    ref_norm = max(float(ref.norm().item()), 1.0)
    assert float((got - ref).abs().max().item()) / ref_norm < 1e-11
    assert info["kept_rank"] == ref_info["kept_rank"]
    assert info["eig_max"] == pytest.approx(ref_info["eig_max"], rel=1e-11, abs=1e-12)
    assert info["filter_sum"] == pytest.approx(ref_info["filter_sum"], rel=1e-11, abs=1e-12)


def test_swudi_solve_2d_mixed_zero_and_wide_normal_equations():
    g = torch.Generator().manual_seed(77)
    t1 = torch.randn(12, 80, generator=g, dtype=torch.float64)
    z = torch.zeros(12, 80, dtype=torch.float64)
    t2 = torch.randn(12, 80, generator=g, dtype=torch.float64) * 3.0
    got, info = lab.swudi_solve_2d([t1, z, t2], exp_time=1300.0, rank_ratio=0.65, init_weights=[0.5, 0.2, 0.3])
    ref, ref_info = _reference_swudi_solve_2d([t1, z, t2], exp_time=1300.0, rank_ratio=0.65, init_weights=[0.5, 0.2, 0.3])
    assert torch.allclose(got, ref, atol=1e-11, rtol=1e-11)
    assert info["kept_rank"] == ref_info["kept_rank"]
    # Also check swudi_normal_equations left-associative wide path matches explicit formula
    C, D, tau_init = lab.swudi_normal_equations([t1, t2], init_weights=[0.7, 0.3])
    expected_C = (t1.T @ t1) / (t1 * t1).sum() + (t2.T @ t2) / (t2 * t2).sum()
    expected_D = (t1 @ (t1.T @ t1)) / (t1 * t1).sum() + (t2 @ (t2.T @ t2)) / (t2 * t2).sum()
    assert torch.allclose(C, expected_C, atol=1e-12, rtol=1e-12)
    assert torch.allclose(D, expected_D, atol=1e-12, rtol=1e-12)
    assert torch.allclose(tau_init, 0.7 * t1 + 0.3 * t2, atol=1e-12)


def test_lora_subspace_swudi_aswudi_parity_and_never_runs_full_eigh_or_svd(monkeypatch):
    g = torch.Generator().manual_seed(404)

    def _make(rank: int, scale: float = 0.1) -> dict[str, torch.Tensor]:
        sd = {}
        for prefix in (
            "base_model.model.model.layers.3.self_attn.q_proj",
            "base_model.model.model.layers.7.self_attn.v_proj",
            "base_model.model.model.embed_tokens",
        ):
            sd[f"{prefix}.lora_A.weight"] = torch.randn(rank, 80, generator=g, dtype=torch.float64) * scale
            sd[f"{prefix}.lora_B.weight"] = torch.randn(64, rank, generator=g, dtype=torch.float64) * scale
        return sd

    sft = _make(rank=6, scale=0.1)
    rl = _make(rank=8, scale=10.0)   # heterogeneous rank + 100x scale spread
    extra = _make(rank=4, scale=0.01)

    d_sft, meta = lab.lora_to_effective_deltas(sft, lora_alpha=64.0)
    d_rl, _ = lab.lora_to_effective_deltas(rl, lora_alpha=32.0)
    d_extra, _ = lab.lora_to_effective_deltas(extra, lora_alpha=16.0)

    max_eigh_dim = 0
    max_svd_dim = 0
    orig_eigh = torch.linalg.eigh
    orig_svd = torch.linalg.svd

    def _tracked_eigh(mat, *args, **kwargs):
        nonlocal max_eigh_dim
        max_eigh_dim = max(max_eigh_dim, max(mat.shape))
        return orig_eigh(mat, *args, **kwargs)

    def _tracked_svd(mat, *args, **kwargs):
        nonlocal max_svd_dim
        max_svd_dim = max(max_svd_dim, max(mat.shape))
        return orig_svd(mat, *args, **kwargs)

    for method, params, exp_t, rr in (
        ("swudi", {"exp_time": 1300.0, "rank_ratio": 0.65, "scaling_factor": 0.9, "layer_indices": [3]}, 1300.0, 0.65),
        ("swudi", {"exp_time": None, "rank_ratio": 0.50}, None, 0.50),
        ("aswudi", {}, None, None),
    ):
        spec = lab.SoupSpec(f"{method}_check", method, params)
        weights = [0.80, 0.10, 0.10]
        layer_scope = frozenset(params["layer_indices"]) if "layer_indices" in params else None
        # Reference: dense expand -> dense merge_swudi -> dense effective_deltas_to_lora
        ref_merged, ref_info = lab.merge_swudi(
            [d_sft, d_rl, d_extra],
            exp_time=exp_t,
            rank_ratio=rr,
            scaling_factor=float(params.get("scaling_factor", 1.0)),
            layer_indices=layer_scope,
            init_weights=weights,
        )
        ref_lora, ref_err = lab.effective_deltas_to_lora(ref_merged, meta, target_rank=6, lora_alpha=64.0)
        ref_deltas, _ = lab.lora_to_effective_deltas(ref_lora, lora_alpha=64.0)

        max_eigh_dim = 0
        max_svd_dim = 0
        monkeypatch.setattr(torch.linalg, "eigh", _tracked_eigh)
        monkeypatch.setattr(torch.linalg, "svd", _tracked_svd)
        got_lora, got_info = lab.build_soup_candidate(
            spec, sft, rl,
            lora_alpha=64.0, target_rank=6,
            extra_rl_sds=[extra], rl_lora_alpha=32.0, extra_lora_alphas=[16.0],
        )
        monkeypatch.setattr(torch.linalg, "eigh", orig_eigh)
        monkeypatch.setattr(torch.linalg, "svd", orig_svd)

        # Total stacked rank R = 6 + 8 + 4 = 18 << 64, 80: never factorizes full dims!
        assert max_eigh_dim <= 18
        assert max_svd_dim <= 18

        got_deltas, _ = lab.lora_to_effective_deltas(got_lora, lora_alpha=64.0)
        for k in ref_deltas:
            scale = max(float(ref_deltas[k].norm().item()), 1.0)
            assert float((got_deltas[k] - ref_deltas[k]).abs().max().item()) / scale < 1e-11
        assert got_info["spectral_keys"] == ref_info["spectral_keys"]
        assert got_info["averaged_keys"] == ref_info["averaged_keys"]
        assert got_info["mean_kept_rank"] == ref_info["mean_kept_rank"]
        assert got_info["svd_max_fro_error_pct"] == max(ref_err.values())
        assert got_info["svd_mean_fro_error_pct"] == round(sum(ref_err.values()) / len(ref_err), 5)


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_swudi_solve_2d_repeated_eigenvalue_cut_keeps_primal_selection(order):
    """A rank cut inside a repeated eigenvalue must not let the dual Gram
    eigensolver pick a different direction than the primal decomposition."""
    vecs = [torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float64),
            torch.tensor([[0.0, 1.0, 0.0, 0.0]], dtype=torch.float64)]
    merged, _ = lab.swudi_solve_2d(
        [vecs[i] for i in order], exp_time=None, rank_ratio=0.25)
    assert torch.allclose(
        merged, torch.tensor([[1.0, 0.5, 0.0, 0.0]], dtype=torch.float64), atol=1e-9)
