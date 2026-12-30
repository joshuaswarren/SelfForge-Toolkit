"""Tests for scripts/soup_module_diagnostics.py (#15594)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import soup_module_diagnostics as smd  # noqa: E402


def _sd() -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    return {
        "base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight": torch.randn(
            8, 16, generator=g
        ),
        "base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight": torch.randn(
            16, 8, generator=g
        ),
        "base_model.model.model.layers.7.mlp.experts.0.gate_proj.lora_A.weight": torch.randn(
            4, 8, generator=g
        ),
        "base_model.model.model.layers.7.mlp.shared_expert.down_proj.lora_A.weight": torch.randn(
            4, 8, generator=g
        ),
        "base_model.model.model.layers.11.linear_attn.conv1d.weight": torch.randn(
            4, 4, generator=g
        ),
        "base_model.model.lm_head.lora_A.weight": torch.randn(4, 8, generator=g),
        "non_float_marker": torch.tensor([1, 2, 3]),
    }


Q_KEY = "base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight"


def test_nan_in_rl_tensor_is_excluded_not_confident_wrong():
    sft = {Q_KEY: torch.tensor([[1.0, 0.5], [-0.5, 2.0]])}
    rl = {Q_KEY: torch.tensor([[1.5, 0.4], [-0.4, 2.5]])}
    rl[Q_KEY][0][0] = float("nan")
    report = smd.analyze_pair(sft, rl, density=0.5)
    assert report["nonfinite_tensors"] == 1
    assert report["skipped_tensors"] == 0
    assert report["shared_tensors"] == 0
    assert report["by_type"] == {}
    assert report["total_delta_fro"] == 0.0
    rep = {
        "schema": smd.SCHEMA,
        "generated_at": "2026-12-25T00:00:00Z",
        "sft": "/x/sft",
        "density": 0.35,
        "pairs": [report],
    }
    rep["pairs"][0]["rl"] = "/x/rl"
    assert "non-finite 1" in smd.render_markdown(rep)


def test_inf_sft_tensor_excluded_clean_tensor_still_scored():
    sft = {
        Q_KEY: torch.tensor([[float("inf"), 0.5], [-0.5, 2.0]]),
        "base_model.model.model.layers.7.mlp.experts.0.gate_proj.lora_A.weight": torch.tensor(
            [[1.0, 0.0], [0.0, 1.0]]
        ),
    }
    rl = {
        Q_KEY: torch.tensor([[1.5, 0.4], [-0.4, 2.5]]),
        "base_model.model.model.layers.7.mlp.experts.0.gate_proj.lora_A.weight": torch.tensor(
            [[2.0, 0.0], [0.0, 2.0]]
        ),
    }
    report = smd.analyze_pair(sft, rl, density=0.5)
    assert report["nonfinite_tensors"] == 1
    assert report["shared_tensors"] == 1
    g = report["by_type"]["moe_routed_expert"]
    assert g["tensors"] == 1
    assert g["cosine"] == 1.0
    assert g["delta_share"] == 1.0
    assert g["trim_mass_retention"] == 1.0


def test_finite_pair_has_zero_nonfinite_tally():
    sft = {Q_KEY: torch.tensor([[1.0, 0.5], [-0.5, 2.0]])}
    rl = {Q_KEY: torch.tensor([[1.5, 0.4], [-0.4, 2.5]])}
    report = smd.analyze_pair(sft, rl, density=0.5)
    assert report["nonfinite_tensors"] == 0
    assert report["shared_tensors"] == 1
    g = report["by_type"]["full_attn_q"]
    assert 0.0 < g["cosine"] <= 1.0
    assert g["sign_agree_rate"] == 1.0


def test_analyze_pair_groups_by_module_type():
    sft = _sd()
    rl = {
        k: (v * 1.5 + 0.01) if v.is_floating_point() else v.clone()
        for k, v in sft.items()
    }
    report = smd.analyze_pair(sft, rl, density=0.5)
    assert report["shared_tensors"] == 6
    assert report["skipped_tensors"] == 1
    types = report["by_type"]
    assert "full_attn_q" in types
    assert "moe_routed_expert" in types
    assert "moe_shared_expert" in types
    assert "linear_attn" in types
    assert "embed_head" in types
    # q_proj group has 2 tensors
    assert types["full_attn_q"]["tensors"] == 2
    # delta shares sum to ~1
    total = sum(g["delta_share"] for g in types.values())
    assert total == pytest.approx(1.0, abs=1e-4)


def test_sign_agreement_and_cosine_known_values():
    sft = {"k.lora_A.weight": torch.tensor([[1.0, -1.0], [2.0, 0.0]])}
    rl_same = {"k.lora_A.weight": torch.tensor([[2.0, -3.0], [1.0, 0.0]])}
    report = smd.analyze_pair(sft, rl_same, density=0.5)
    g = report["by_type"]["other"]
    # all both-nonzero signs agree -> 1.0
    assert g["sign_agree_rate"] == pytest.approx(1.0)
    # cosine positive (7 / (sqrt(6) * sqrt(14)) ~= 0.764)
    assert g["cosine"] == pytest.approx(0.7638, abs=1e-3)

    rl_flip = {"k.lora_A.weight": torch.tensor([[-2.0, 3.0], [-1.0, 0.0]])}
    report2 = smd.analyze_pair(sft, rl_flip, density=0.5)
    g2 = report2["by_type"]["other"]
    assert g2["sign_agree_rate"] == pytest.approx(0.0)
    assert g2["cosine"] < 0.0


def test_trim_mass_retention_concentrated_vs_diffuse():
    # concentrated delta: one huge entry, rest tiny -> retention high at low density
    a = torch.zeros(100)
    b = torch.zeros(100)
    b[0] = 100.0
    b[1:] = 0.001
    st = smd._tensor_pair_stats(a, b, density=0.05)
    assert st["trim_mass_retention"] > 0.99
    # diffuse delta (uniform magnitudes) -> retention ~= density exactly
    b2 = torch.ones(100)
    a2 = torch.zeros(100)
    st2 = smd._tensor_pair_stats(a2, b2, density=0.10)
    assert st2["trim_mass_retention"] == pytest.approx(0.10, abs=0.01)


def test_per_layer_breakdown():
    sft = _sd()
    rl = {k: v + 0.01 for k, v in sft.items() if v.is_floating_point()}
    report = smd.analyze_pair(sft, rl, density=0.5, per_layer=True)
    layers = report["by_layer"]
    assert any(r["layer"] == 3 and r["layer_type"] == "full_attn_q" for r in layers)
    assert any(
        r["layer"] == 7 and r["layer_type"] == "moe_routed_expert" for r in layers
    )


def test_schema_mismatch_counts():
    sft = _sd()
    rl = dict(sft)
    rl["extra.rl.only.weight"] = torch.randn(2, 2)
    del rl["base_model.model.lm_head.lora_A.weight"]
    report = smd.analyze_pair(sft, rl)
    assert report["sft_only_tensors"] == 1
    assert report["rl_only_tensors"] == 1


def test_render_markdown():
    sft = _sd()
    rl = {k: v * 1.2 for k, v in sft.items() if v.is_floating_point()}
    rep = {
        "schema": smd.SCHEMA,
        "generated_at": "2026-12-21T00:00:00Z",
        "sft": "/x/sft",
        "density": 0.35,
        "pairs": [smd.analyze_pair(sft, rl)],
    }
    rep["pairs"][0]["rl"] = "/x/rl"
    md = smd.render_markdown(rep)
    assert "Soup module diagnostics" in md
    assert "full_attn_q" in md
    assert "moe_routed_expert" in md


def test_cli_end_to_end(tmp_path, capsys):
    from safetensors.torch import save_file

    sft_dir = tmp_path / "sft"
    rl_dir = tmp_path / "rl"
    sft_dir.mkdir()
    rl_dir.mkdir()
    sft = _sd()
    rl = {k: v * 1.3 for k, v in sft.items()}
    save_file(
        {k: v for k, v in sft.items() if v.is_floating_point()},
        str(sft_dir / "adapter_model.safetensors"),
    )
    save_file(
        {k: v for k, v in rl.items() if v.is_floating_point()},
        str(rl_dir / "adapter_model.safetensors"),
    )
    out_json = tmp_path / "diag.json"
    out_md = tmp_path / "diag.md"
    rc = smd.main(
        [
            "--sft",
            str(sft_dir),
            "--rl",
            str(rl_dir),
            "--density",
            "0.5",
            "--per-layer",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )
    assert rc == 0
    report = json.loads(out_json.read_text())
    assert report["schema"] == smd.SCHEMA
    assert report["pairs"][0]["by_type"]["full_attn_q"]["tensors"] == 2
    assert "by_layer" in report["pairs"][0]
    assert out_md.read_text().startswith("# Soup module diagnostics")
