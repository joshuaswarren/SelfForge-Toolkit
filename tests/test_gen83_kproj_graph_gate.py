"""Tests for Goal G44: Gen-8.3 no-k_proj config checks and r=6 model graph load gate."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
sys.path.insert(0, str(ROOT))

from scripts import gen83_kproj_graph_gate as gate  # noqa: E402


def _copy_gen83_configs(dst: Path) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    for src in sorted(CONFIGS.glob("gen83-*.json")):
        (dst / src.name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    return dst


def test_committed_gen83_configs_contain_no_kproj_and_12b_is_r6():
    summary = gate.validate_gen83_configs(CONFIGS, repo_root=ROOT)
    assert set(gate.REQUIRED_GEN83_CONFIGS).issubset(summary["configs_checked"])
    r6 = summary["r6_config"]
    assert r6["lora_r"] == 6
    assert r6["lora_alpha"] == 12
    assert r6["matched_canonical_modules"] == [
        "model.language_model.layers.0.self_attn.q_proj",
        "model.language_model.layers.0.self_attn.o_proj",
    ]
    for path in sorted(CONFIGS.glob("gen83-*.json")):
        raw = path.read_text(encoding="utf-8")
        assert "k_proj" not in raw, f"{path.name} still mentions k_proj"
        assert "q/k/v/o" not in raw, f"{path.name} still mentions q/k/v/o"


def test_negative_controls_all_hold():
    controls = gate.run_negative_controls(CONFIGS)
    assert len(controls) >= 8


def test_reintroducing_kproj_into_any_gen83_config_fails(tmp_path):
    cfg_dir = _copy_gen83_configs(tmp_path / "configs")
    p = cfg_dir / "gen83-30b-dense-run.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    data["training"]["target_modules"] = (
        r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
    )
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="k_proj"):
        gate.validate_gen83_configs(cfg_dir)


def test_30b_late_layer_48_51_kproj_is_rejected(tmp_path):
    """Muse-Glimmer-1.5-30B has 52 layers (0..51); k_proj on layers 48..51 must fail closed."""
    cfg_dir = _copy_gen83_configs(tmp_path / "configs")
    p = cfg_dir / "gen83-30b-dense-run.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    data["training"]["target_modules"] = (
        r".*language_model.*\.(q_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
        r"|.*language_model\.layers\.(?:4[89]|5[01])\.self_attn\.[k]_proj$"
    )
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="k_proj"):
        gate.validate_gen83_configs(cfg_dir)


def test_30b_vision_tower_kproj_is_rejected_by_config_and_meta_graph(tmp_path):
    """Muse-Glimmer vision_tower layers.*.attn k_proj must fail closed in config and real-PEFT meta graph."""
    cfg_dir = _copy_gen83_configs(tmp_path / "configs")
    p = cfg_dir / "gen83-30b-dense-run.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    data["training"]["target_modules"] = (
        r".*language_model.*\.(q_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
        r"|.*\.layers\.\d+\.attn\.[qkv]_proj$"
    )
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="vision"):
        gate.validate_gen83_configs(cfg_dir)

    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    if os.environ.get("GEN83_REQUIRE_PEFT") == "1":
        import peft  # noqa: F401
    else:
        pytest.importorskip("peft")

    summary = gate.validate_30b_meta_graph(CONFIGS / "gen83-30b-dense-run.json")
    assert summary["k_proj_tensors"] == 0
    assert summary["adapted_module_count"] == 364
    assert summary["adapter_tensor_count"] == 728

    with pytest.raises(ValueError, match="k_proj"):
        gate.validate_30b_meta_graph(p)


def test_12b_config_rank_drift_from_r6_fails(tmp_path):
    cfg_dir = _copy_gen83_configs(tmp_path / "configs")
    p = cfg_dir / "gen83-12b-dense-run.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    data["training"]["lora_r"] = 64
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="lora_r must be 6"):
        gate.validate_gen83_configs(cfg_dir)


def test_adapter_tensor_validator_rejects_kproj_and_wrong_rank():
    torch = pytest.importorskip("torch")
    good = {
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(6, 64),
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight": torch.zeros(64, 6),
        "base_model.model.model.language_model.layers.0.self_attn.o_proj.lora_A.weight": torch.zeros(6, 64),
        "base_model.model.model.language_model.layers.0.self_attn.o_proj.lora_B.weight": torch.zeros(64, 6),
    }
    res = gate.validate_adapter_tensors(good, expected_rank=6)
    assert res["rank"] == 6 and res["tensor_count"] == 4

    with_k = {
        **good,
        "base_model.model.model.language_model.layers.0.self_attn.k_proj.lora_A.weight": torch.zeros(6, 64),
        "base_model.model.model.language_model.layers.0.self_attn.k_proj.lora_B.weight": torch.zeros(32, 6),
    }
    with pytest.raises(ValueError, match="k_proj"):
        gate.validate_adapter_tensors(with_k, expected_rank=6)

    wrong_rank = {
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(8, 64),
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight": torch.zeros(64, 8),
        "base_model.model.model.language_model.layers.0.self_attn.o_proj.lora_A.weight": torch.zeros(8, 64),
        "base_model.model.model.language_model.layers.0.self_attn.o_proj.lora_B.weight": torch.zeros(64, 8),
    }
    with pytest.raises(ValueError, match="expected rank 6"):
        gate.validate_adapter_tensors(wrong_rank, expected_rank=6)

    with_v = {
        **good,
        "base_model.model.model.language_model.layers.0.self_attn.v_proj.lora_A.weight": torch.zeros(6, 64),
        "base_model.model.model.language_model.layers.0.self_attn.v_proj.lora_B.weight": torch.zeros(32, 6),
    }
    with pytest.raises(ValueError, match="disallowed modules"):
        gate.validate_adapter_tensors(with_v, expected_rank=6)

    with_visual = {
        **good,
        "base_model.model.model.visual.blocks.0.attn.q_proj.lora_A.weight": torch.zeros(6, 32),
        "base_model.model.model.visual.blocks.0.attn.q_proj.lora_B.weight": torch.zeros(32, 6),
    }
    with pytest.raises(ValueError, match="disallowed modules"):
        gate.validate_adapter_tensors(with_visual, expected_rank=6)


def test_real_tiny_gemma4_unified_module_tree_matches_only_q_and_o_proj():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    cfg = json.loads((CONFIGS / "gen83-12b-dense-run.json").read_text(encoding="utf-8"))
    pattern = re.compile(cfg["training"]["target_modules"])
    model = gate.build_tiny_gemma4_unified(seed=44)
    matched = [
        name for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear) and pattern.fullmatch(name)
    ]
    assert matched == [
        "model.language_model.layers.0.self_attn.q_proj",
        "model.language_model.layers.0.self_attn.o_proj",
        "model.language_model.layers.1.self_attn.q_proj",
        "model.language_model.layers.1.self_attn.o_proj",
    ]
    assert not any("k_proj" in name for name in matched)
    out = model(input_ids=torch.randint(0, 256, (1, 8)))
    assert tuple(out.logits.shape) == (1, 8, 256)
    assert bool(torch.isfinite(out.logits).all())


def test_validate_r6_model_graph_end_to_end_with_peft():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    if os.environ.get("GEN83_REQUIRE_PEFT") == "1":
        import peft  # noqa: F401
    else:
        pytest.importorskip("peft")
    summary = gate.validate_r6_model_graph(CONFIGS / "gen83-12b-dense-run.json")
    assert summary["lora_r"] == 6
    assert summary["lora_alpha"] == 12
    assert summary["k_proj_tensors"] == 0
    assert summary["meta_48layer_adapted_module_count"] == 96
    assert summary["meta_48layer_tensor_count"] == 192
    assert summary["adapted_module_count"] == 4
    assert summary["adapted_modules"] == [
        "base_model.model.model.language_model.layers.0.self_attn.o_proj",
        "base_model.model.model.language_model.layers.0.self_attn.q_proj",
        "base_model.model.model.language_model.layers.1.self_attn.o_proj",
        "base_model.model.model.language_model.layers.1.self_attn.q_proj",
    ]
    assert summary["reloaded_bit_exact"] is True
    assert summary["merged_forward_finite"] is True


def test_validate_r6_model_graph_fails_when_kproj_reintroduced_with_peft(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    if os.environ.get("GEN83_REQUIRE_PEFT") == "1":
        import peft  # noqa: F401
    else:
        pytest.importorskip("peft")
    cfg = json.loads((CONFIGS / "gen83-12b-dense-run.json").read_text(encoding="utf-8"))
    cfg["training"]["target_modules"] = r".*language_model.*\.(q_proj|k_proj|o_proj)$"
    bad_cfg = tmp_path / "gen83-12b-dense-run.json"
    bad_cfg.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="k_proj"):
        gate.validate_r6_model_graph(bad_cfg)


@pytest.mark.parametrize("bad_rank", [8, 64, 6.5, "6"])
def test_validate_r6_model_graph_rejects_incorrect_rank_with_peft(tmp_path, bad_rank):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    if os.environ.get("GEN83_REQUIRE_PEFT") == "1":
        import peft  # noqa: F401
    else:
        pytest.importorskip("peft")
    cfg = json.loads((CONFIGS / "gen83-12b-dense-run.json").read_text(encoding="utf-8"))
    cfg["training"]["lora_r"] = bad_rank
    bad_cfg = tmp_path / "gen83-12b-dense-run.json"
    bad_cfg.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="expected lora_r == 6"):
        gate.validate_r6_model_graph(bad_cfg)


def test_validate_r6_model_graph_rejects_partial_layer_targeting_with_peft(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    if os.environ.get("GEN83_REQUIRE_PEFT") == "1":
        import peft  # noqa: F401
    else:
        pytest.importorskip("peft")
    cfg = json.loads((CONFIGS / "gen83-12b-dense-run.json").read_text(encoding="utf-8"))
    cfg["training"]["target_modules"] = r".*language_model\.layers\.0\.self_attn\.(q_proj|o_proj)$"
    bad_cfg = tmp_path / "gen83-12b-dense-run.json"
    bad_cfg.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="adapted modules"):
        gate.validate_r6_model_graph(bad_cfg)


def test_validate_r6_model_graph_rejects_late_layer_kproj_and_dropped_layers_with_peft(tmp_path):
    """Regressions for 48-layer 12B architecture: layers 10..47 must neither admit k_proj nor be omitted."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    if os.environ.get("GEN83_REQUIRE_PEFT") == "1":
        import peft  # noqa: F401
    else:
        pytest.importorskip("peft")
    cfg = json.loads((CONFIGS / "gen83-12b-dense-run.json").read_text(encoding="utf-8"))
    cfg["training"]["target_modules"] = (
        r".*language_model\.layers\.(?:\d+\.self_attn\.[qo]|\d{2}\.self_attn\.[qko])_proj$"
    )
    late_k = tmp_path / "late-kproj.json"
    late_k.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="k_proj"):
        gate.validate_r6_model_graph(late_k)

    cfg["training"]["target_modules"] = r".*language_model\.layers\.\d\.self_attn\.(q_proj|o_proj)$"
    single_digit = tmp_path / "single-digit-layers.json"
    single_digit.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="adapted modules"):
        gate.validate_r6_model_graph(single_digit)


def test_validate_r6_model_graph_rejects_kproj_in_fake_peft(monkeypatch, tmp_path):
    """Exercise validate_r6_model_graph save/reload/k_proj-guard even when peft is absent."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from safetensors.torch import load_file, save_file

    class FakeLoraConfig:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class FakePeftModel:
        def __init__(self, base, lora_cfg, state=None):
            self.base = base
            self.lora_cfg = lora_cfg
            rx = re.compile(str(lora_cfg.target_modules))
            self._state: dict[str, torch.Tensor] = {}
            if state is not None:
                self._state = {k: v.clone() for k, v in state.items()}
            else:
                r = int(lora_cfg.r)
                for name, mod in base.named_modules():
                    if isinstance(mod, torch.nn.Linear) and rx.fullmatch(name):
                        self._state[f"base_model.model.{name}.lora_A.weight"] = torch.zeros(r, mod.in_features, requires_grad=True)
                        self._state[f"base_model.model.{name}.lora_B.weight"] = torch.zeros(mod.out_features, r, requires_grad=True)

        def eval(self):
            self.base.eval()
            return self

        def __call__(self, **kwargs):
            out = self.base(**kwargs)
            # Apply a deterministic delta proportional to lora_B norm so non-zero adapters move logits.
            delta = sum(float(t.abs().sum()) for k, t in self._state.items() if ".lora_B." in k)
            return SimpleNamespace(logits=out.logits + (delta * 1e-4))

        def named_parameters(self):
            for name, p in self.base.named_parameters():
                yield f"base_model.model.{name}", SimpleNamespace(requires_grad=False, shape=p.shape)
            for name, t in self._state.items():
                yield name.replace(".weight", ".default.weight"), t

        def save_pretrained(self, out_dir):
            out = Path(out_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "adapter_config.json").write_text(
                json.dumps({"r": self.lora_cfg.r, "lora_alpha": self.lora_cfg.lora_alpha,
                            "target_modules": self.lora_cfg.target_modules}),
                encoding="utf-8",
            )
            save_file(self._state, str(out / "adapter_model.safetensors"))

        @classmethod
        def from_pretrained(cls, base, adapter_dir, local_files_only=True):
            assert local_files_only is True
            ad = Path(adapter_dir)
            cfg = json.loads((ad / "adapter_config.json").read_text(encoding="utf-8"))
            state = load_file(str(ad / "adapter_model.safetensors"))
            for t in state.values():
                t.requires_grad_(True)
            return cls(base, FakeLoraConfig(**cfg), state=state)

        def merge_and_unload(self, safe_merge=True):
            assert safe_merge is True
            return self

    fake_peft = SimpleNamespace(
        LoraConfig=FakeLoraConfig,
        PeftModel=FakePeftModel,
        get_peft_model=lambda base, cfg: FakePeftModel(base, cfg),
        get_peft_model_state_dict=lambda pm: dict(pm._state),
    )
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    summary = gate.validate_r6_model_graph(CONFIGS / "gen83-12b-dense-run.json")
    assert summary["lora_r"] == 6
    assert summary["k_proj_tensors"] == 0
    assert summary["adapted_module_count"] == 4
    assert summary["adapted_modules"] == [
        "base_model.model.model.language_model.layers.0.self_attn.o_proj",
        "base_model.model.model.language_model.layers.0.self_attn.q_proj",
        "base_model.model.model.language_model.layers.1.self_attn.o_proj",
        "base_model.model.model.language_model.layers.1.self_attn.q_proj",
    ]
    assert summary["reloaded_bit_exact"] is True
    assert summary["merged_forward_finite"] is True

    # Negative controls: adding k_proj or v_proj back must fail validate_r6_model_graph.
    cfg = json.loads((CONFIGS / "gen83-12b-dense-run.json").read_text(encoding="utf-8"))
    cfg["training"]["target_modules"] = r".*language_model.*\.(q_proj|k_proj|o_proj)$"
    with_k = tmp_path / "with-kproj.json"
    with_k.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="k_proj"):
        gate.validate_r6_model_graph(with_k)

    cfg["training"]["target_modules"] = r".*language_model.*\.(q_proj|v_proj|o_proj)$"
    with_v = tmp_path / "with-vproj.json"
    with_v.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="disallowed modules"):
        gate.validate_r6_model_graph(with_v)

    # Incorrect rank and partial-layer targeting must also fail validate_r6_model_graph.
    bad_rank = json.loads((CONFIGS / "gen83-12b-dense-run.json").read_text(encoding="utf-8"))
    bad_rank["training"]["lora_r"] = 8
    bad_rank_path = tmp_path / "bad-rank.json"
    bad_rank_path.write_text(json.dumps(bad_rank, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="expected lora_r == 6"):
        gate.validate_r6_model_graph(bad_rank_path)

    partial = json.loads((CONFIGS / "gen83-12b-dense-run.json").read_text(encoding="utf-8"))
    partial["training"]["target_modules"] = r".*language_model\.layers\.0\.self_attn\.(q_proj|o_proj)$"
    partial_path = tmp_path / "partial-layers.json"
    partial_path.write_text(json.dumps(partial, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="adapted modules"):
        gate.validate_r6_model_graph(partial_path)

    late_k = json.loads((CONFIGS / "gen83-12b-dense-run.json").read_text(encoding="utf-8"))
    late_k["training"]["target_modules"] = (
        r".*language_model\.layers\.(?:\d+\.self_attn\.[qo]|\d{2}\.self_attn\.[qko])_proj$"
    )
    late_k_path = tmp_path / "late-kproj.json"
    late_k_path.write_text(json.dumps(late_k, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="k_proj"):
        gate.validate_r6_model_graph(late_k_path)

    single_digit = json.loads((CONFIGS / "gen83-12b-dense-run.json").read_text(encoding="utf-8"))
    single_digit["training"]["target_modules"] = r".*language_model\.layers\.\d\.self_attn\.(q_proj|o_proj)$"
    single_digit_path = tmp_path / "single-digit-layers.json"
    single_digit_path.write_text(json.dumps(single_digit, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="adapted modules"):
        gate.validate_r6_model_graph(single_digit_path)


def test_ci_workflow_runs_gen83_kproj_and_r6_graph_gate():
    text = WORKFLOW.read_text(encoding="utf-8")
    py_start = text.index("\n  python:\n")
    next_job = text.find("\n  g27-kv-sizer:\n", py_start)
    python_job = text[py_start:] if next_job == -1 else text[py_start:next_job]
    assert "scripts/gen83_kproj_graph_gate.py negative-control" in python_job
    assert "scripts/gen83_kproj_graph_gate.py check" in python_job
    assert "tests/test_gen83_kproj_graph_gate.py" in python_job
