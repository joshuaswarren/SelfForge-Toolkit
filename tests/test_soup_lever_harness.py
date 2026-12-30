"""Tests for scripts/soup_lever_harness.py — module-scoped souping levers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import soup_lever_harness as harness  # noqa: E402
from adapter_soup_lab import load_adapter_dir, save_adapter_dir  # noqa: E402


def _sd() -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Two tiny state dicts: one full_attn_q tensor, one moe expert tensor."""
    sft = {
        "model.layers.3.self_attn.q_proj.weight": torch.ones(4, 4),
        "model.layers.3.mlp.experts.0.up_proj.weight": torch.full((4, 4), 2.0),
        "model.layers.7.self_attn.q_proj.weight": torch.full((4, 4), 3.0),
    }
    rl = {
        "model.layers.3.self_attn.q_proj.weight": torch.full((4, 4), 3.0),
        "model.layers.3.mlp.experts.0.up_proj.weight": torch.zeros(4, 4),
        "model.layers.7.self_attn.q_proj.weight": torch.full((4, 4), 1.0),
    }
    return sft, rl


def test_merge_scoped_linear_partitions_by_module_type():
    sft, rl = _sd()
    in_scope = harness._scope_predicate(frozenset({"full_attn_q"}), None)
    out, info = harness.merge_scoped(
        "linear",
        {"w_sft": 0.5},
        sft,
        rl,
        [],
        lora_mode=False,
        in_scope=in_scope,
    )
    # In-scope full_attn_q tensors get the 50/50 blend.
    assert torch.equal(
        out["model.layers.3.self_attn.q_proj.weight"], torch.full((4, 4), 2.0)
    )
    assert torch.equal(
        out["model.layers.7.self_attn.q_proj.weight"], torch.full((4, 4), 2.0)
    )
    # Out-of-scope MoE expert keeps the SFT anchor verbatim.
    assert torch.equal(
        out["model.layers.3.mlp.experts.0.up_proj.weight"], torch.full((4, 4), 2.0)
    )
    assert info["scope_merged_keys"] == 2
    assert info["scope_total_keys"] == 3


def test_merge_scoped_layer_intersection():
    sft, rl = _sd()
    in_scope = harness._scope_predicate(
        frozenset({"full_attn_q"}),
        frozenset({7}),
    )
    out, info = harness.merge_scoped(
        "linear",
        {"w_sft": 0.0},
        sft,
        rl,
        [],
        lora_mode=False,
        in_scope=in_scope,
    )
    # Only layer 7 q_proj is in scope -> pure RL there; everything else is SFT.
    assert torch.equal(
        out["model.layers.7.self_attn.q_proj.weight"], torch.full((4, 4), 1.0)
    )
    assert torch.equal(out["model.layers.3.self_attn.q_proj.weight"], torch.ones(4, 4))
    assert info["scope_merged_keys"] == 1


def test_merge_scoped_empty_scope_returns_anchor():
    sft, rl = _sd()
    in_scope = harness._scope_predicate(frozenset({"no_such_type"}), None)
    out, info = harness.merge_scoped(
        "ties",
        {},
        sft,
        rl,
        [],
        lora_mode=False,
        in_scope=in_scope,
    )
    assert set(out) == set(sft)
    for k in sft:
        assert torch.equal(out[k], sft[k])
    assert info["merged_keys"] == 0


def test_select_focus_types_explicit_and_top_share():
    explicit = harness._select_focus_types(None, ["full_attn_q"], None)
    assert explicit == frozenset({"full_attn_q"})

    diag = {
        "by_type": {
            "full_attn_q": {"delta_share": 0.30},
            "moe_routed_expert": {"delta_share": 0.50},
            "mlp": {"delta_share": 0.20},
        }
    }
    top = harness._select_focus_types(diag, None, 0.6)
    assert top == frozenset({"moe_routed_expert", "full_attn_q"})
    assert harness._select_focus_types(None, None, 0.6) is None
    assert harness._select_focus_types(diag, ["mlp"], 0.6) == frozenset({"mlp"})


def test_load_diagnostics_both_shapes(tmp_path: Path):
    pair = tmp_path / "pair.json"
    pair.write_text(json.dumps({"by_type": {"full_attn_q": {"delta_share": 1.0}}}))
    assert (
        harness._load_diagnostics(pair)["by_type"]["full_attn_q"]["delta_share"] == 1.0
    )

    soup = tmp_path / "soup.json"
    soup.write_text(json.dumps({"pairs": [{"by_type": {"mlp": {"delta_share": 0.4}}}]}))
    assert harness._load_diagnostics(soup)["by_type"]["mlp"]["delta_share"] == 0.4

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"nope": 1}))
    with pytest.raises(ValueError, match="by_type"):
        harness._load_diagnostics(bad)


def test_parse_params():
    parsed = harness._parse_params(
        [
            "ties.density=0.5",
            "slerp.t=0.35",
            "swudi.exp_time=null",
            'layer_typed.rl_weights_by_type={"full_attn_q": 0.5}',
        ]
    )
    assert parsed["ties"]["density"] == 0.5
    assert parsed["slerp"]["t"] == 0.35
    assert parsed["swudi"]["exp_time"] is None
    assert parsed["layer_typed"]["rl_weights_by_type"] == {"full_attn_q": 0.5}
    with pytest.raises(ValueError, match="METHOD.KEY"):
        harness._parse_params(["bogus"])


def _fake_lora_sd(seed: int, rank: int = 4, dim: int = 8) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    sd: dict[str, torch.Tensor] = {}
    for layer in (3, 7):
        for proj in ("q_proj", "k_proj"):
            prefix = f"base_model.model.model.layers.{layer}.self_attn.{proj}"
            sd[f"{prefix}.lora_A.weight"] = torch.randn(rank, dim, generator=g) * 0.1
            sd[f"{prefix}.lora_B.weight"] = torch.randn(dim, rank, generator=g) * 0.1
        prefix = f"base_model.model.model.layers.{layer}.mlp.experts.0.up_proj"
        sd[f"{prefix}.lora_A.weight"] = torch.randn(rank, dim, generator=g) * 0.1
        sd[f"{prefix}.lora_B.weight"] = torch.randn(dim, rank, generator=g) * 0.1
    return sd


def _write_adapter(sd: dict[str, torch.Tensor], path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "adapter_config.json").write_text(
        json.dumps({"r": 4, "lora_alpha": 16, "peft_type": "LORA"})
    )
    return save_adapter_dir(sd, path, cfg_override={"r": 4, "lora_alpha": 16})


def test_build_lever_grid_lora_end_to_end(tmp_path: Path):
    sft_dir = _write_adapter(_fake_lora_sd(1), tmp_path / "sft")
    rl_dir = _write_adapter(_fake_lora_sd(2), tmp_path / "rl")
    out_dir = tmp_path / "grid"

    receipt = harness.build_lever_grid(
        sft_dir,
        rl_dir,
        methods=["linear", "slerp", "ties"],
        focus_types=frozenset({"full_attn_q"}),
        out_dir=out_dir,
    )
    assert receipt["lora_mode"] is True
    assert receipt["candidates"] == 3

    manifest = json.loads((out_dir / "sweep_manifest.json").read_text())
    assert {m["name"] for m in manifest} == {"linear", "slerp", "ties"}
    assert manifest[0]["scope"]["focus_types"] == ["full_attn_q"]

    # Every candidate is a loadable PEFT adapter with the same key schema.
    ref_sd, _ = load_adapter_dir(sft_dir)
    for row in manifest:
        cand_sd, _ = load_adapter_dir(Path(row["adapter_dir"]))
        assert set(cand_sd) == set(ref_sd)

    # Candidates differ from each other (scoping + method both bite).
    linear_sd, _ = load_adapter_dir(Path(manifest[0]["adapter_dir"]))
    slerp_sd, _ = load_adapter_dir(Path(manifest[1]["adapter_dir"]))
    assert any(
        not torch.allclose(linear_sd[k], slerp_sd[k], atol=1e-5) for k in linear_sd
    )


def test_build_lever_grid_unscoped_matches_methods(tmp_path: Path):
    sft = {
        "model.layers.3.self_attn.q_proj.weight": torch.ones(4, 4),
        "model.layers.3.mlp.down_proj.weight": torch.full((4, 4), 2.0),
    }
    rl = {
        "model.layers.3.self_attn.q_proj.weight": torch.full((4, 4), 2.0),
        "model.layers.3.mlp.down_proj.weight": torch.zeros(4, 4),
    }
    sft_dir = tmp_path / "sft"
    rl_dir = tmp_path / "rl"
    out = tmp_path / "o"
    save_adapter_dir(sft, sft_dir)
    save_adapter_dir(rl, rl_dir)
    harness.build_lever_grid(
        sft_dir,
        rl_dir,
        methods=["linear"],
        out_dir=out,
    )
    manifest = json.loads((out / "sweep_manifest.json").read_text())
    assert manifest[0]["lora_mode"] is False
    cand_sd, _ = load_adapter_dir(Path(manifest[0]["adapter_dir"]))
    # w_sft=0.8 default: 0.8*1 + 0.2*2 = 1.2 ; 0.8*2 + 0.2*0 = 1.6
    assert torch.allclose(
        cand_sd["model.layers.3.self_attn.q_proj.weight"], torch.full((4, 4), 1.2)
    )
    assert torch.allclose(
        cand_sd["model.layers.3.mlp.down_proj.weight"], torch.full((4, 4), 1.6)
    )


def test_unknown_method_rejected():
    with pytest.raises(ValueError, match="Unsupported lever method"):
        harness._merge_method("bogus", {}, {}, {}, [], lora_mode=False)


def test_build_lever_grid_failure_is_all_or_nothing(tmp_path, monkeypatch):
    """A lever that fails mid-build must leave no candidate dirs, no manifest
    and no staging leftovers: consumers must never see a partial grid."""
    sft = {"model.layers.3.self_attn.q_proj.weight": torch.ones(4, 4)}
    rl = {"model.layers.3.self_attn.q_proj.weight": torch.full((4, 4), 2.0)}
    sft_dir, rl_dir, out = tmp_path / "sft", tmp_path / "rl", tmp_path / "grid"
    save_adapter_dir(sft, sft_dir)
    save_adapter_dir(rl, rl_dir)

    real_merge_scoped = harness.merge_scoped
    calls = {"n": 0}

    def flaky(method, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("boom on lever 2")
        return real_merge_scoped(method, *args, **kwargs)

    monkeypatch.setattr(harness, "merge_scoped", flaky)
    with pytest.raises(RuntimeError, match="boom"):
        harness.build_lever_grid(sft_dir, rl_dir, methods=["linear", "ties"], out_dir=out)
    assert calls["n"] == 2  # failed on the second lever, after writing the first
    assert out.is_dir()
    assert list(out.iterdir()) == []  # no candidates, no manifest, no staging


def test_build_lever_grid_receipt_error_publishes_nothing(tmp_path, monkeypatch):
    sft_dir, rl_dir, out = tmp_path / "sft", tmp_path / "rl", tmp_path / "grid"
    save_adapter_dir({"layer.weight": torch.ones(2, 2)}, sft_dir)
    save_adapter_dir({"layer.weight": torch.full((2, 2), 2.0)}, rl_dir)
    write_text = Path.write_text

    def fail_receipt(self, *args, **kwargs):
        if self.name == "lever_receipt.json":
            raise OSError("disk full writing receipt")
        return write_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_receipt)
    with pytest.raises(OSError, match="disk full writing receipt"):
        harness.build_lever_grid(sft_dir, rl_dir, methods=["linear"], out_dir=out)
    assert not list(out.iterdir())
    assert sorted(p.name for p in tmp_path.iterdir()) == ["grid", "rl", "sft"]


def test_build_lever_grid_preserves_an_existing_output(tmp_path):
    sft_dir, rl_dir, out = tmp_path / "sft", tmp_path / "rl", tmp_path / "grid"
    for directory in (sft_dir, rl_dir):
        save_adapter_dir({"layer.weight": torch.ones(2, 2)}, directory)
    out.mkdir()
    sentinel = out / "existing-receipt.json"
    sentinel.write_text("original")
    with pytest.raises(ValueError, match="must be a new or empty directory"):
        harness.build_lever_grid(sft_dir, rl_dir, methods=["linear"], out_dir=out)
    assert list(out.iterdir()) == [sentinel]
    assert sentinel.read_text() == "original"


def test_build_lever_grid_success_writes_manifest_last(tmp_path):
    sft = {"model.layers.3.self_attn.q_proj.weight": torch.ones(4, 4)}
    rl = {"model.layers.3.self_attn.q_proj.weight": torch.full((4, 4), 2.0)}
    sft_dir, rl_dir, out = tmp_path / "sft", tmp_path / "rl", tmp_path / "grid"
    save_adapter_dir(sft, sft_dir)
    save_adapter_dir(rl, rl_dir)
    receipt = harness.build_lever_grid(sft_dir, rl_dir, methods=["linear"], out_dir=out)
    assert receipt["candidates"] == 1
    manifest = json.loads((out / "sweep_manifest.json").read_text())
    assert manifest[0]["adapter_dir"] == str(out / "linear")
    assert (out / "linear" / "adapter_model.safetensors").is_file()
    assert (out / "lever_receipt.json").is_file()
    assert [p.name for p in out.iterdir() if p.name.startswith(".")] == []
