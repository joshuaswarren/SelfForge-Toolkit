"""Tests for scripts/router_bias_reload_guard.py (Halo T1-11).

Synthetic, deterministic, CPU-only: tiny safetensors / npz / GGUF files are
written by hand in tmp_path; no model weights, no torch, no network.
"""
from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import router_bias_reload_guard as g  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic checkpoint writers
# ---------------------------------------------------------------------------

def f32_bytes(values) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def write_safetensors(path: Path, tensors: dict) -> Path:
    """tensors: {name: (dtype, shape, raw_bytes)}"""
    header = {}
    data = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        begin = len(data)
        data.extend(raw)
        header[name] = {"dtype": dtype, "shape": list(shape),
                        "data_offsets": [begin, len(data)]}
    header_raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header_raw)) + header_raw + bytes(data))
    return path


def model_dir(tmp_path: Path, name: str = "model", **tensors) -> Path:
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    write_safetensors(d / "model.safetensors", tensors)
    return d


def _pack_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(path: Path, tensors: list, *, arch: str = "deepseek2",
               alignment: int = 32) -> Path:
    """tensors: list of (name, dims, ggml_type, raw_bytes)."""
    kv = []
    if arch is not None:
        kv.append((_pack_str("general.architecture") + struct.pack("<I", 8)
                   + _pack_str(arch)))
    kv.append(_pack_str("general.alignment") + struct.pack("<I", 4)
              + struct.pack("<I", alignment))
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)
    buf += struct.pack("<QQ", len(tensors), len(kv))
    for item in kv:
        buf += item
    offsets = []
    cur = 0
    for _, _, _, raw in tensors:
        offsets.append(cur)
        cur += len(raw)
        pad = (-cur) % alignment
        cur += pad
    for (name, dims, ggml_type, _), off in zip(tensors, offsets):
        buf += _pack_str(name)
        buf += struct.pack("<I", len(dims))
        if dims:
            buf += struct.pack("<" + "Q" * len(dims), *dims)
        buf += struct.pack("<I", ggml_type)
        buf += struct.pack("<Q", off)
    data_start = len(buf)
    data_start += (-data_start) % alignment
    buf += b"\x00" * (data_start - len(buf))
    for (_, _, _, raw), off in zip(tensors, offsets):
        target = data_start + off
        buf += b"\x00" * (target - len(buf))
        buf += raw
    path.write_bytes(bytes(buf))
    return path


def write_npz(path: Path, arrays: dict) -> Path:
    np.savez(path, **arrays)
    return path


GOOD = [0.25, -0.5, 0.75, -1.0]
N_EXPERTS = len(GOOD)


# ---------------------------------------------------------------------------
# Classification / layer parsing
# ---------------------------------------------------------------------------

class TestClassification:
    @pytest.mark.parametrize("name,variant", [
        ("model.layers.3.mlp.gate.e_score_correction_bias", "e_score_correction_bias"),
        ("model.layers.0.mlp.router.e_score_correction_bias", "e_score_correction_bias"),
        ("blk.3.exp_probs_b.bias", "exp_probs_b"),
        ("blk.3.ffn_gate_inp_bias", "ffn_gate_inp_bias"),
        ("blk.3.ffn_gate_inp.bias", "ffn_gate_inp_bias"),
        ("blk.3.ffn_gate_inp_b", "ffn_gate_inp_bias"),
        ("model.layers.1.mlp.router.bias", "router_bias"),
        ("model.layers.1.mlp.router_bias", "router_bias"),
        ("model.layers.1.mlp.router_gate.bias", "router_bias"),
        ("model.layers.2.mlp.gate.bias", "gate_bias"),
        ("model.layers.2.block_sparse_moe.gate.bias", "gate_bias"),
        ("model.layers.2.feed_forward.gate.bias", "gate_bias"),
        ("layers.7.router.load_balance_bias", "load_balance_bias"),
    ])
    def test_router_bias_spellings(self, name, variant):
        assert g.classify_router_bias(name) == variant

    @pytest.mark.parametrize("name", [
        "model.layers.2.mlp.gate.weight",
        "model.layers.2.mlp.shared_expert_gate.bias",
        "model.layers.2.mlp.gate_proj.bias",
        "model.layers.2.mlp.down_proj.bias",
        "model.embed_tokens.weight",
        "lm_head.bias",
        "blk.2.ffn_gate_inp.weight",
        "blk.2.attn_q.bias",
        "model.norm.weight",
    ])
    def test_non_router_biases_are_ignored(self, name):
        assert g.classify_router_bias(name) is None

    def test_layer_index_formats(self):
        assert g.layer_index("model.layers.12.mlp.gate.bias") == 12
        assert g.layer_index("blk.7.ffn_gate_inp_bias") == 7
        assert g.layer_index("transformer.h.4.router.bias") == 4
        assert g.layer_index("model.layers.0.mlp.gate.bias") == 0
        assert g.layer_index("router.bias") is None


# ---------------------------------------------------------------------------
# Checkpoint scanning + check
# ---------------------------------------------------------------------------

class TestCheckSafetensors:
    def test_good_checkpoint_passes(self, tmp_path):
        d = model_dir(tmp_path, "m",
                      **{"model.layers.0.mlp.gate.e_score_correction_bias":
                         ("F32", [N_EXPERTS], f32_bytes(GOOD)),
                         "model.layers.0.mlp.gate.weight": ("F32", [2, 2], b"\x01\x00\x00\x00" * 4)})
        receipt = g.check_checkpoint(d)
        assert receipt["ok"] is True
        assert receipt["checkpoint"]["router_bias_tensors"] == 1
        assert receipt["checkpoint"]["total_tensors"] == 2
        assert receipt["tensors"][0]["variant"] == "e_score_correction_bias"
        assert receipt["tensors"][0]["zeroed"] is False

    def test_zeroed_router_bias_is_refused(self, tmp_path):
        d = model_dir(tmp_path, "m",
                      **{"model.layers.0.mlp.gate.e_score_correction_bias":
                         ("F32", [N_EXPERTS], b"\x00" * (4 * N_EXPERTS))})
        receipt = g.check_checkpoint(d)
        assert receipt["ok"] is False
        assert any("ZEROED" in f for f in receipt["failures"])
        assert receipt["tensors"][0]["zeroed"] is True

    def test_sharded_directory_unions_tensors_and_catches_zero_in_shard_two(self, tmp_path):
        d = tmp_path / "sharded"
        d.mkdir()
        write_safetensors(d / "model-00001-of-00002.safetensors", {
            "model.layers.0.mlp.gate.e_score_correction_bias":
                ("F32", [N_EXPERTS], f32_bytes(GOOD)),
            "model.embed_tokens.weight": ("F32", [2], f32_bytes([1.0, 2.0])),
        })
        write_safetensors(d / "model-00002-of-00002.safetensors", {
            "model.layers.1.mlp.gate.e_score_correction_bias":
                ("F32", [N_EXPERTS], b"\x00" * (4 * N_EXPERTS)),
        })
        receipt = g.check_checkpoint(d)
        assert receipt["ok"] is False
        assert receipt["checkpoint"]["router_bias_tensors"] == 2
        assert receipt["checkpoint"]["total_tensors"] == 3
        zeroed = [t["name"] for t in receipt["tensors"] if t["zeroed"]]
        assert zeroed == ["model.layers.1.mlp.gate.e_score_correction_bias"]

    def test_duplicate_tensor_across_shards_is_an_error(self, tmp_path):
        d = tmp_path / "dup"
        d.mkdir()
        for i in (1, 2):
            write_safetensors(d / f"model-0000{i}-of-00002.safetensors", {
                "model.layers.0.mlp.gate.e_score_correction_bias":
                    ("F32", [N_EXPERTS], f32_bytes(GOOD)),
            })
        with pytest.raises(g.CheckpointError):
            g.scan_checkpoint(d)

    def test_malformed_safetensors_is_refused_not_crashed(self, tmp_path, capsys):
        d = tmp_path / "bad"
        d.mkdir()
        (d / "model.safetensors").write_bytes(b"\xff" * 16)
        with pytest.raises(g.CheckpointError):
            g.scan_checkpoint(d)
        rc = g.main(["check", str(d), "--json"])
        assert rc == g.REFUSE
        payload = json.loads(capsys.readouterr().out)
        assert payload["ok"] is False
        assert payload["failures"]

    def test_bad_shape_router_bias_is_refused(self, tmp_path):
        d = model_dir(tmp_path, "m",
                      **{"model.layers.0.mlp.gate.bias": ("F32", [2, 2], f32_bytes([1, 2, 3, 4]))})
        receipt = g.check_checkpoint(d)
        assert receipt["ok"] is False
        assert any("BAD SHAPE" in f for f in receipt["failures"])

    def test_config_declaring_aux_free_requires_router_bias(self, tmp_path):
        d = tmp_path / "cfg"
        d.mkdir()
        write_safetensors(d / "model.safetensors",
                          {"model.embed_tokens.weight": ("F32", [2], f32_bytes([1.0, 2.0]))})
        assert g.check_checkpoint(d)["ok"] is True  # dense / unknown: warning only
        (d / "config.json").write_text(json.dumps({"topk_method": "noaux_tc"}))
        receipt = g.check_checkpoint(d)
        assert receipt["ok"] is False
        assert any("aux-free" in f for f in receipt["failures"])
        assert g.check_checkpoint(d, require_router_bias=True)["ok"] is False


class TestCheckMlxAndGguf:
    def test_npz_mlx_export_checked(self, tmp_path):
        path = write_npz(tmp_path / "weights.npz", {
            "model.layers.0.mlp.gate.e_score_correction_bias": np.array(GOOD, dtype=np.float32),
            "model.embed_tokens.weight": np.array([[1.0, 2.0]], dtype=np.float32),
        })
        receipt = g.check_checkpoint(path)
        assert receipt["ok"] is True
        assert receipt["checkpoint"]["format"] == "npz"
        assert receipt["tensors"][0]["dtype"] == "F32"
        zeroed = write_npz(tmp_path / "zero.npz", {
            "model.layers.0.mlp.gate.e_score_correction_bias":
                np.zeros(N_EXPERTS, dtype=np.float32),
        })
        assert g.check_checkpoint(zeroed)["ok"] is False

    def test_gguf_router_bias_checked(self, tmp_path):
        path = write_gguf(tmp_path / "model.gguf", [
            ("blk.0.ffn_gate_inp.weight", [4, 4], 0, f32_bytes([1.0] * 16)),
            ("blk.0.ffn_gate_inp_bias", [N_EXPERTS], 0, f32_bytes(GOOD)),
            ("blk.1.exp_probs_b.bias", [N_EXPERTS], 0, f32_bytes(GOOD)),
        ])
        receipt = g.check_checkpoint(path)
        assert receipt["ok"] is True
        assert receipt["checkpoint"]["format"] == "gguf"
        assert receipt["checkpoint"]["router_bias_tensors"] == 2
        assert {t["variant"] for t in receipt["tensors"]} == {"ffn_gate_inp_bias", "exp_probs_b"}

    def test_gguf_zeroed_router_bias_is_refused(self, tmp_path):
        path = write_gguf(tmp_path / "model.gguf", [
            ("blk.0.exp_probs_b.bias", [N_EXPERTS], 0, b"\x00" * (4 * N_EXPERTS)),
        ])
        receipt = g.check_checkpoint(path)
        assert receipt["ok"] is False
        assert receipt["tensors"][0]["zeroed"] is True

    def test_non_gguf_magic_is_refused(self, tmp_path):
        path = tmp_path / "x.gguf"
        path.write_bytes(b"NOTGGUF" + b"\x00" * 64)
        with pytest.raises(g.CheckpointError):
            g.scan_checkpoint(path)


# ---------------------------------------------------------------------------
# Diff (LoRA merge + GGUF/MLX export)
# ---------------------------------------------------------------------------

class TestDiff:
    def test_identical_loras_merge_passes(self, tmp_path):
        src = model_dir(tmp_path, "base",
                        **{"model.layers.0.mlp.gate.e_score_correction_bias":
                           ("F32", [N_EXPERTS], f32_bytes(GOOD))})
        tgt = model_dir(tmp_path, "merged",
                        **{"model.layers.0.mlp.gate.e_score_correction_bias":
                           ("F32", [N_EXPERTS], f32_bytes(GOOD))})
        receipt = g.diff_checkpoints(src, tgt)
        assert receipt["ok"] is True
        assert len(receipt["pairs"]) == 1
        pair = receipt["pairs"][0]
        assert pair["value_check"] == "floats"
        assert pair["max_abs_diff"] == 0.0
        assert pair["changed"] is False

    def test_missing_router_bias_after_merge_is_refused(self, tmp_path):
        src = model_dir(tmp_path, "base",
                        **{"model.layers.0.mlp.gate.e_score_correction_bias":
                           ("F32", [N_EXPERTS], f32_bytes(GOOD))})
        tgt = model_dir(tmp_path, "merged",
                        **{"model.embed_tokens.weight": ("F32", [2], f32_bytes([1.0, 2.0]))})
        receipt = g.diff_checkpoints(src, tgt)
        assert receipt["ok"] is False
        assert any("MISSING" in f for f in receipt["failures"])

    def test_zeroed_router_bias_after_merge_is_refused(self, tmp_path):
        src = model_dir(tmp_path, "base",
                        **{"model.layers.0.mlp.gate.e_score_correction_bias":
                           ("F32", [N_EXPERTS], f32_bytes(GOOD))})
        tgt = model_dir(tmp_path, "merged",
                        **{"model.layers.0.mlp.gate.e_score_correction_bias":
                           ("F32", [N_EXPERTS], b"\x00" * (4 * N_EXPERTS))})
        receipt = g.diff_checkpoints(src, tgt)
        assert receipt["ok"] is False
        assert any("ZEROED" in f for f in receipt["failures"])

    def test_changed_values_are_refused_unless_allowed(self, tmp_path):
        src = model_dir(tmp_path, "base",
                        **{"model.layers.0.mlp.gate.e_score_correction_bias":
                           ("F32", [N_EXPERTS], f32_bytes(GOOD))})
        changed = [v + 0.25 for v in GOOD]
        tgt = model_dir(tmp_path, "merged",
                        **{"model.layers.0.mlp.gate.e_score_correction_bias":
                           ("F32", [N_EXPERTS], f32_bytes(changed))})
        receipt = g.diff_checkpoints(src, tgt)
        assert receipt["ok"] is False
        assert any("CHANGED" in f for f in receipt["failures"])
        assert receipt["pairs"][0]["max_abs_diff"] == pytest.approx(0.25)
        allowed = g.diff_checkpoints(src, tgt, allow_changed=True)
        assert allowed["ok"] is True
        assert any("allowed" in w for w in allowed["warnings"])

    def test_tiny_float_drift_within_tolerance_passes(self, tmp_path):
        src = model_dir(tmp_path, "base",
                        **{"model.layers.0.mlp.gate.bias":
                           ("F32", [N_EXPERTS], f32_bytes(GOOD))})
        nearly = [v + 1e-8 for v in GOOD]
        tgt = model_dir(tmp_path, "merged",
                        **{"model.layers.0.mlp.gate.bias":
                           ("F32", [N_EXPERTS], f32_bytes(nearly))})
        assert g.diff_checkpoints(src, tgt)["ok"] is True

    def test_shape_change_is_refused(self, tmp_path):
        src = model_dir(tmp_path, "base",
                        **{"model.layers.0.mlp.gate.bias":
                           ("F32", [N_EXPERTS], f32_bytes(GOOD))})
        tgt = model_dir(tmp_path, "merged",
                        **{"model.layers.0.mlp.gate.bias":
                           ("F32", [2, 2], f32_bytes(GOOD))})
        receipt = g.diff_checkpoints(src, tgt)
        assert receipt["ok"] is False
        assert any("SHAPE" in f for f in receipt["failures"])

    def test_cross_format_gguf_export_matches_by_layer(self, tmp_path):
        src = model_dir(tmp_path, "base", **{
            "model.layers.0.mlp.gate.e_score_correction_bias":
                ("F32", [N_EXPERTS], f32_bytes(GOOD)),
            "model.layers.1.mlp.gate.e_score_correction_bias":
                ("F32", [N_EXPERTS], f32_bytes(GOOD)),
        })
        gguf = write_gguf(tmp_path / "export.gguf", [
            ("blk.0.exp_probs_b.bias", [N_EXPERTS], 0, f32_bytes(GOOD)),
            ("blk.1.ffn_gate_inp_bias", [N_EXPERTS], 0, f32_bytes(GOOD)),
        ])
        receipt = g.diff_checkpoints(src, gguf)
        assert receipt["ok"] is True
        assert [(p["layer"], p["source"], p["target"]) for p in receipt["pairs"]] == [
            (0, "model.layers.0.mlp.gate.e_score_correction_bias", "blk.0.exp_probs_b.bias"),
            (1, "model.layers.1.mlp.gate.e_score_correction_bias", "blk.1.ffn_gate_inp_bias"),
        ]
        assert all(p["value_check"] == "floats" for p in receipt["pairs"])

    def test_gguf_export_missing_one_layer_is_refused(self, tmp_path):
        src = model_dir(tmp_path, "base", **{
            "model.layers.0.mlp.gate.e_score_correction_bias":
                ("F32", [N_EXPERTS], f32_bytes(GOOD)),
            "model.layers.1.mlp.gate.e_score_correction_bias":
                ("F32", [N_EXPERTS], f32_bytes(GOOD)),
        })
        gguf = write_gguf(tmp_path / "export.gguf", [
            ("blk.0.exp_probs_b.bias", [N_EXPERTS], 0, f32_bytes(GOOD)),
        ])
        receipt = g.diff_checkpoints(src, gguf)
        assert receipt["ok"] is False
        assert any("MISSING" in f and "layer" in f for f in receipt["failures"])

    def test_mlx_npz_export_diff(self, tmp_path):
        src = model_dir(tmp_path, "base",
                        **{"model.layers.0.mlp.gate.e_score_correction_bias":
                           ("F32", [N_EXPERTS], f32_bytes(GOOD))})
        good = write_npz(tmp_path / "good.npz", {
            "model.layers.0.mlp.gate.e_score_correction_bias": np.array(GOOD, dtype=np.float32)})
        bad = write_npz(tmp_path / "bad.npz", {
            "model.layers.0.mlp.gate.e_score_correction_bias": np.zeros(N_EXPERTS, dtype=np.float32)})
        assert g.diff_checkpoints(src, good)["ok"] is True
        receipt = g.diff_checkpoints(src, bad)
        assert receipt["ok"] is False
        assert any("ZEROED" in f for f in receipt["failures"])

    def test_extra_zeroed_router_bias_in_target_is_refused(self, tmp_path):
        src = model_dir(tmp_path, "base",
                        **{"model.layers.0.mlp.gate.e_score_correction_bias":
                           ("F32", [N_EXPERTS], f32_bytes(GOOD))})
        tgt = model_dir(tmp_path, "merged", **{
            "model.layers.0.mlp.gate.e_score_correction_bias":
                ("F32", [N_EXPERTS], f32_bytes(GOOD)),
            "model.layers.5.mlp.gate.bias": ("F32", [N_EXPERTS], b"\x00" * (4 * N_EXPERTS)),
        })
        receipt = g.diff_checkpoints(src, tgt)
        assert receipt["ok"] is False
        assert any("EXTRA ZEROED" in f for f in receipt["failures"])

    def test_dense_model_diff_passes_with_warning(self, tmp_path):
        src = model_dir(tmp_path, "dense",
                        **{"model.embed_tokens.weight": ("F32", [2], f32_bytes([1.0, 2.0]))})
        tgt = model_dir(tmp_path, "dense2",
                        **{"model.embed_tokens.weight": ("F32", [2], f32_bytes([1.0, 2.0]))})
        receipt = g.diff_checkpoints(src, tgt)
        assert receipt["ok"] is True
        assert receipt["pairs"] == []
        assert any("neither checkpoint" in w for w in receipt["warnings"])

    def test_nonfinite_values_do_not_emit_nan_json(self, tmp_path):
        src = model_dir(tmp_path, "base",
                        **{"model.layers.0.mlp.gate.bias":
                           ("F32", [2], f32_bytes([float("nan"), 1.0]))})
        tgt = model_dir(tmp_path, "merged",
                        **{"model.layers.0.mlp.gate.bias":
                           ("F32", [2], f32_bytes([0.5, 1.0]))})
        receipt = g.diff_checkpoints(src, tgt)
        assert receipt["ok"] is False
        assert receipt["pairs"][0]["max_abs_diff"] is None
        assert all(not (isinstance(v, float) and not math.isfinite(v))
                   for v in receipt["pairs"][0].values())

    def test_assert_router_bias_preserved_raises_before_export(self, tmp_path):
        src = model_dir(tmp_path, "base",
                        **{"model.layers.0.mlp.gate.e_score_correction_bias":
                           ("F32", [N_EXPERTS], f32_bytes(GOOD))})
        tgt = model_dir(tmp_path, "merged",
                        **{"model.layer.0.other": ("F32", [1], f32_bytes([1.0]))})
        with pytest.raises(g.RouterBiasError):
            g.assert_router_bias_preserved(src, tgt)
        good = model_dir(tmp_path, "good",
                         **{"model.layers.0.mlp.gate.e_score_correction_bias":
                            ("F32", [N_EXPERTS], f32_bytes(GOOD))})
        assert g.assert_router_bias_preserved(src, good)["ok"] is True

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1e-6, "0.1", True])
    def test_non_finite_or_negative_tolerances_are_refused(self, tmp_path, bad):
        src = model_dir(tmp_path, "base",
                        **{"model.layers.0.mlp.gate.bias":
                           ("F32", [N_EXPERTS], f32_bytes(GOOD))})
        tgt = model_dir(tmp_path, "merged",
                        **{"model.layers.0.mlp.gate.bias":
                           ("F32", [N_EXPERTS], f32_bytes(GOOD))})
        with pytest.raises(ValueError):
            g.diff_checkpoints(src, tgt, atol=bad)
        with pytest.raises(ValueError):
            g.diff_checkpoints(src, tgt, rtol=bad)
        with pytest.raises(ValueError):
            g.check_checkpoint(tgt, atol=bad)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

class TestCli:
    def test_check_cli_exit_codes_and_json(self, tmp_path, capsys):
        good = model_dir(tmp_path, "good",
                         **{"model.layers.0.mlp.gate.e_score_correction_bias":
                            ("F32", [N_EXPERTS], f32_bytes(GOOD))})
        assert g.main(["check", str(good), "--json"]) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["ok"] is True and out["check"] == "router_bias_check"
        bad = model_dir(tmp_path, "bad",
                        **{"model.layers.0.mlp.gate.e_score_correction_bias":
                           ("F32", [N_EXPERTS], b"\x00" * (4 * N_EXPERTS))})
        assert g.main(["check", str(bad), "--json"]) == g.REFUSE
        out = json.loads(capsys.readouterr().out)
        assert out["ok"] is False

    def test_check_cli_baseline_combines_diff(self, tmp_path, capsys):
        base = model_dir(tmp_path, "base",
                         **{"model.layers.0.mlp.gate.bias":
                            ("F32", [N_EXPERTS], f32_bytes(GOOD))})
        merged = model_dir(tmp_path, "merged",
                           **{"model.layers.0.mlp.gate.bias":
                              ("F32", [N_EXPERTS], f32_bytes([v + 1 for v in GOOD]))})
        assert g.main(["check", str(merged), "--baseline", str(base), "--json"]) == g.REFUSE
        out = json.loads(capsys.readouterr().out)
        assert out["ok"] is False and "baseline_diff" in out

    def test_diff_cli(self, tmp_path, capsys):
        src = model_dir(tmp_path, "base",
                        **{"model.layers.0.mlp.gate.e_score_correction_bias":
                           ("F32", [N_EXPERTS], f32_bytes(GOOD))})
        tgt = model_dir(tmp_path, "merged",
                        **{"model.layers.0.mlp.gate.e_score_correction_bias":
                           ("F32", [N_EXPERTS], f32_bytes(GOOD))})
        assert g.main(["diff", str(src), str(tgt), "--json"]) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["ok"] is True and out["check"] == "router_bias_diff"
        assert g.main(["diff", str(src), str(tmp_path / "missing"), "--json"]) == g.REFUSE
        out = json.loads(capsys.readouterr().out)
        assert out["ok"] is False

    def test_text_output_mentions_refuse(self, tmp_path, capsys):
        bad = model_dir(tmp_path, "bad",
                        **{"model.layers.0.mlp.gate.bias":
                           ("F32", [N_EXPERTS], b"\x00" * (4 * N_EXPERTS))})
        assert g.main(["check", str(bad)]) == g.REFUSE
        assert "REFUSE" in capsys.readouterr().out

    def test_cli_nan_tolerance_refuses_json(self, tmp_path, capsys):
        src = model_dir(tmp_path, "base",
                        **{"model.layers.0.mlp.gate.bias":
                           ("F32", [N_EXPERTS], f32_bytes(GOOD))})
        tgt = model_dir(tmp_path, "merged",
                        **{"model.layers.0.mlp.gate.bias":
                           ("F32", [N_EXPERTS], f32_bytes(GOOD))})
        assert g.main(["diff", str(src), str(tgt), "--atol", "nan", "--json"]) == g.REFUSE
        out = json.loads(capsys.readouterr().out)
        assert out["ok"] is False and any("atol" in f for f in out["failures"])
        assert g.main(["check", str(tgt), "--rtol", "-1", "--json"]) == g.REFUSE
        out = json.loads(capsys.readouterr().out)
        assert out["ok"] is False and any("rtol" in f for f in out["failures"])


# ---------------------------------------------------------------------------
# Corrupt values, spans and headers
# ---------------------------------------------------------------------------

BIAS = "model.layers.0.mlp.gate.bias"


def bias_dir(tmp_path, name, values, shape=None):
    return model_dir(tmp_path, name,
                     **{BIAS: ("F32", shape or [len(values)], f32_bytes(values))})


class TestCorruption:
    @pytest.mark.parametrize("values", [
        [1.0, float("nan")], [float("nan"), 2.0], [1.0, float("inf")]])
    def test_non_finite_target_is_refused(self, tmp_path, values):
        src = bias_dir(tmp_path, "src", [1.0, 2.0])
        tgt = bias_dir(tmp_path, "tgt", values)
        for allow_changed in (False, True):
            receipt = g.diff_checkpoints(src, tgt, allow_changed=allow_changed)
            assert receipt["ok"] is False
            json.dumps(receipt, allow_nan=False)
        assert g.check_checkpoint(tgt)["ok"] is False

    @pytest.mark.parametrize("extra", [
        "model.layers.0.mlp.router.bias", "model.layers.5.mlp.gate.bias"])
    @pytest.mark.parametrize("bad", [float("nan"), float("-inf")])
    def test_non_finite_unpaired_target_is_refused(self, tmp_path, extra, bad):
        src = bias_dir(tmp_path, "src", GOOD)
        tgt = model_dir(tmp_path, "tgt", **{
            BIAS: ("F32", [N_EXPERTS], f32_bytes(GOOD)),
            extra: ("F32", [2], f32_bytes([1.0, bad]))})
        receipt = g.diff_checkpoints(src, tgt, allow_changed=True)
        assert receipt["ok"] is False
        assert any("EXTRA NON-FINITE" in f for f in receipt["failures"])

    def test_non_finite_target_is_refused_when_source_is_not_float(self, tmp_path):
        src = model_dir(tmp_path, "src", **{BIAS: ("I32", [2], struct.pack("<2i", 1, 2))})
        tgt = bias_dir(tmp_path, "tgt", [1.0, float("nan")])
        assert g.diff_checkpoints(src, tgt)["ok"] is False

    def test_finite_values_whose_difference_overflows_are_changed(self, tmp_path):
        src, tgt = (model_dir(tmp_path, name, **{BIAS: ("F64", [2], struct.pack("<2d", 1.0, v))})
                    for name, v in (("src", 1.7e308), ("tgt", -1.7e308)))
        receipt = g.diff_checkpoints(src, tgt)
        assert receipt["ok"] is False
        json.dumps(receipt, allow_nan=False)

    @pytest.mark.parametrize("dtype,raw", [
        ("F32", struct.pack("<2f", -0.0, 0.0)), ("F16", struct.pack("<2e", -0.0, 0.0)),
        ("F64", struct.pack("<2d", -0.0, 0.0)), ("BF16", b"\x00\x80\x00\x00")])
    def test_signed_zeros_count_as_zeroed(self, tmp_path, dtype, raw):
        receipt = g.check_checkpoint(model_dir(tmp_path, "m", **{BIAS: (dtype, [2], raw)}))
        assert receipt["ok"] is False
        assert any("ZEROED" in f for f in receipt["failures"])

    def test_0x80_outside_a_float_sign_byte_is_not_zero(self, tmp_path):
        d = model_dir(tmp_path, "f", **{BIAS: ("F32", [1], b"\x80\x00\x00\x00")})
        assert g.check_checkpoint(d)["ok"] is True
        d = model_dir(tmp_path, "i", **{BIAS: ("I32", [1], b"\x00\x00\x00\x80")})
        assert g.check_checkpoint(d)["ok"] is True

    def test_unmatched_zeroed_tensor_on_a_matched_layer_is_refused(self, tmp_path):
        src = bias_dir(tmp_path, "src", GOOD)
        tgt = model_dir(tmp_path, "tgt", **{
            BIAS: ("F32", [N_EXPERTS], f32_bytes(GOOD)),
            "model.layers.0.mlp.router.bias":
                ("F32", [N_EXPERTS], b"\x00" * (4 * N_EXPERTS))})
        receipt = g.diff_checkpoints(src, tgt)
        assert receipt["ok"] is False
        assert any("EXTRA ZEROED" in f for f in receipt["failures"])

    @pytest.mark.parametrize("descr", [">f2", ">f4", ">f8"])
    def test_big_endian_npz_matches_little_endian_source(self, tmp_path, descr):
        src = bias_dir(tmp_path, "src", GOOD)
        same = write_npz(tmp_path / "same.npz", {BIAS: np.array(GOOD, dtype=descr)})
        assert g.diff_checkpoints(src, same)["ok"] is True
        changed = write_npz(tmp_path / "changed.npz",
                            {BIAS: np.array([*GOOD[:3], 5.0], dtype=descr)})
        assert g.diff_checkpoints(src, changed)["ok"] is False
        zeros = write_npz(tmp_path / "zeros.npz", {BIAS: np.array([-0.0, 0.0], dtype=descr)})
        assert g.check_checkpoint(zeros)["ok"] is False

    def test_span_shorter_than_shape_is_refused(self, tmp_path, capsys):
        d = bias_dir(tmp_path, "short", [1.0], shape=[2])
        assert g.main(["check", str(d), "--json"]) == g.REFUSE
        assert "span" in json.loads(capsys.readouterr().out)["failures"][0]

    def test_gguf_tensor_overlapping_the_next_is_refused(self, tmp_path):
        path = write_gguf(tmp_path / "m.gguf", [
            ("blk.0.exp_probs_b.bias", (16,), 0, f32_bytes([1.0])),
            ("other", (8,), 0, f32_bytes([1.0] * 8))])
        with pytest.raises(g.CheckpointError, match="overlap"):
            g.scan_checkpoint(path)

    def test_every_gguf_truncation_is_a_refusal(self, tmp_path, capsys):
        full = write_gguf(tmp_path / "full.gguf", [
            ("blk.0.exp_probs_b.bias", (N_EXPERTS,), 0, f32_bytes(GOOD))]).read_bytes()
        short = tmp_path / "short.gguf"
        for size in range(len(full)):
            short.write_bytes(full[:size])
            assert g.main(["check", str(short), "--json"]) == g.REFUSE, size
            assert json.loads(capsys.readouterr().out)["ok"] is False
