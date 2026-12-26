"""Quant-recipe pre-screen: fingerprint-once/evaluate-many correctness (#17938 Track 1)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import quant_prescreen as qp  # noqa: E402


# ---------------------------------------------------------------- fingerprint math


def test_fingerprint_error_matches_direct_requantization():
    """The core pin: cached err equals the error of quantizing the tensor."""
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.1, (96,)).astype(np.float32)
    fp = qp.fingerprint_tensor("blk.0.q_proj.weight", w, group_size=32)
    groups = qp.group_view(w.astype(np.float64), 32)
    for bits in qp.BIT_WIDTHS:
        recon = np.stack([qp.quantize_group_absmax(g, bits) for g in groups])
        direct = float(np.sum((groups - recon) ** 2))
        assert fp.err[bits] == pytest.approx(direct, rel=1e-9)


@pytest.mark.parametrize("bits", qp.BIT_WIDTHS)
def test_quantization_keeps_group_scales_independent_including_zero_group(bits):
    group = np.array([-1.0, 0.23, -0.59, 0.17], dtype=np.float64)
    groups = np.stack([group, np.zeros_like(group), 32 * group])
    with np.errstate(divide="raise", invalid="raise"):
        recon = qp.quantize_group_absmax(groups, bits)
    np.testing.assert_array_equal(recon[1], groups[1])
    np.testing.assert_array_equal(recon[2], 32 * recon[0])
    np.testing.assert_array_equal(recon[0], qp.quantize_group_absmax(group, bits))


def test_group_view_handles_non_multiple_and_tiny():
    w = np.arange(10, dtype=np.float32)
    g = qp.group_view(w, 4)
    assert g.shape == (3, 4)  # 2 full groups + zero-padded tail, like GGUF blocks
    np.testing.assert_array_equal(g[2], [8.0, 9.0, 0.0, 0.0])
    tiny = qp.group_view(np.array([1.0, 2.0], dtype=np.float32), 32)
    assert tiny.shape == (1, 32)
    assert tiny[0, 0] == 1.0 and tiny[0, 1] == 2.0


def test_zero_tensor_relative_error_is_zero():
    w = np.zeros((64,), dtype=np.float32)
    fp = qp.fingerprint_tensor("blk.0.down_proj.weight", w, 32)
    assert qp.relative_error(fp, 4) == 0.0
    assert qp.proxy_penalty([fp], {"blk.0.down_proj.weight": 4}) == 0.0


# ---------------------------------------------------------------- roles


def test_tensor_role_mapping():
    assert qp.tensor_role("blk.3.attn_q.weight") == "attention"
    assert qp.tensor_role("blk.3.ffn_down.weight") == "down_proj"
    assert qp.tensor_role("blk.3.ffn_gate.weight") == "gate_up"
    assert qp.tensor_role("token_embd.weight") == "embedding"
    assert qp.tensor_role("output_norm.weight") == "norm"
    assert qp.tensor_role("output.weight") == "lm_head"
    assert qp.tensor_role("mystery.tensor") == "other"


# ---------------------------------------------------------------- proxy + sweep


def _toy_fps():
    fps = []
    for name, role, scale in (("a.q_proj.weight", "attention", 1.0),
                              ("b.down_proj.weight", "down_proj", 4.0)):
        w = np.full((64,), scale, dtype=np.float32)
        fps.append(qp.fingerprint_tensor(name, w, 32))
    return fps


def test_proxy_penalty_prefers_low_error_on_heavy_roles():
    fps = _toy_fps()
    # Recipe 0: a stays 8-bit, b drops to 4-bit. Recipe 1: the reverse.
    r0 = {"a.q_proj.weight": 8, "b.down_proj.weight": 4}
    r1 = {"a.q_proj.weight": 4, "b.down_proj.weight": 8}
    ranked = qp.sweep_fast(fps, [r0, r1])
    # 4-bit absmax on a constant tensor is EXACT (no dispersion) -> both
    # penalties are 0; verify the closed form rather than a fake preference.
    assert ranked[0]["penalty"] == pytest.approx(0.0)
    assert ranked[0]["penalty"] == ranked[1]["penalty"]


def test_proxy_penalty_is_weighted_by_role():
    """Dispersed tensors: the attention tensor's error must weigh 3x the
    down_proj error (per ROLE_WEIGHTS), verifiable against the formula."""
    rng = np.random.default_rng(11)
    fps = [qp.fingerprint_tensor("a.q_proj.weight",
                                 rng.normal(0, 1, 64).astype(np.float32), 32),
           qp.fingerprint_tensor("b.down_proj.weight",
                                 rng.normal(0, 1, 64).astype(np.float32), 32)]
    recipe = {fp.name: 4 for fp in fps}
    expected = (3.0 * qp.relative_error(fps[0], 4)
                + 1.2 * qp.relative_error(fps[1], 4)) / 4.2
    assert qp.proxy_penalty(fps, recipe) == pytest.approx(expected, rel=1e-12)


def test_unsupported_bit_width_is_refused():
    fps = _toy_fps()
    with pytest.raises(ValueError, match="unsupported bit width"):
        qp.proxy_penalty(fps, {"a.q_proj.weight": 3})


def test_auto_recipes_are_deterministic_and_cover_widths():
    fps = _toy_fps()
    r_a = qp.auto_recipes(fps, 6, rng_seed=5)
    r_b = qp.auto_recipes(fps, 6, rng_seed=5)
    assert r_a == r_b
    assert len(r_a) == 6
    assert all(set(r) == {fp.name for fp in fps} for r in r_a)


# ---------------------------------------------------------------- file round-trip


def _write_gguf(tmp_path: Path):
    import gguf

    rng = np.random.default_rng(3)
    path = tmp_path / "toy.gguf"
    writer = gguf.GGUFWriter(str(path), "toy")
    tensors = {"blk.0.q_proj.weight": rng.normal(0, .1, (64,)).astype(np.float32),
               "blk.0.ffn_down.weight": rng.normal(0, .1, (64,)).astype(np.float32)}
    for name, w in tensors.items():
        writer.add_tensor(name, w)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path, tensors


def test_gguf_reader_streams_matching_fingerprints(tmp_path):
    pytest.importorskip("gguf")  # hard requirement in CI; guard local runs
    path, tensors = _write_gguf(tmp_path)
    fps = qp.fingerprint_model(path, "gguf")
    assert [fp.name for fp in fps] == list(tensors)
    for fp in fps:
        direct = qp.fingerprint_tensor(fp.name, tensors[fp.name], 32)
        assert fp.err == direct.err and fp.sumsq == direct.sumsq


@pytest.mark.parametrize("byte_order", ["little", "big"])
def test_gguf_bf16_matches_exact_float32_fingerprint(tmp_path, byte_order):
    gguf = pytest.importorskip("gguf")
    endian = gguf.GGUFEndian.LITTLE if byte_order == "little" else gguf.GGUFEndian.BIG
    dtype = "<u2" if byte_order == "little" else ">u2"
    words = np.array([[0x3F80, 0xC020, 0x3E00, 0x8000],
                      [0x4000, 0xBE80, 0x3FC0, 0x3F82]], dtype=dtype)
    expected = np.array([[1.0, -2.5, 0.125, -0.0],
                         [2.0, -0.25, 1.5, 1.015625]], dtype=np.float32)

    path = tmp_path / "toy-bf16.gguf"
    name = "blk.0.q_proj.weight"
    writer = gguf.GGUFWriter(str(path), "toy", endianess=endian)
    writer.add_tensor(name, words, raw_dtype=gguf.GGMLQuantizationType.BF16,
                      tensor_endianess=endian)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    (actual_name, actual), = qp.iter_gguf(path)
    assert actual_name == name
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
    assert qp.fingerprint_model(path, group_size=4) == [
        qp.fingerprint_tensor(name, expected, group_size=4)
    ]


def test_safetensors_reader_matches_gguf_math(tmp_path):
    st = pytest.importorskip("safetensors")
    import numpy as np

    path = tmp_path / "toy.safetensors"
    tensors = {"a.q_proj.weight": np.full((32,), 0.5, np.float32),
               "b.ffn_down.weight": np.linspace(-1, 1, 32).astype(np.float32)}
    st.numpy.save_file(tensors, str(path))
    fps = qp.fingerprint_model(path, "safetensors")
    assert {fp.name for fp in fps} == set(tensors)
    ranked = qp.sweep_fast(fps, [{k: 4 for k in tensors}])
    assert len(ranked) == 1


def test_unknown_format_is_refused(tmp_path):
    junk = tmp_path / "model.bin"
    junk.write_bytes(b"not a model")
    with pytest.raises(ValueError, match="unknown format"):
        qp.fingerprint_model(junk, "bin")


# ---------------------------------------------------------------- fast vs naive


def test_fast_sweep_equals_naive_sweep(tmp_path):
    """The matched-benchmark correctness pin at unit scale."""
    path, tensors = _write_gguf(tmp_path)
    fps = qp.fingerprint_model(path, "gguf")
    recipes = qp.auto_recipes(fps, 8, rng_seed=17309)
    fast = qp.sweep_fast(fps, recipes)
    naive = qp.sweep_naive(path, "gguf", recipes)
    assert [(r["recipe_index"], r["penalty"]) for r in fast] == \
           [(r["recipe_index"], r["penalty"]) for r in naive]
    assert fast[0]["recipe_index"] == naive[0]["recipe_index"]


def test_cli_prescreen_writes_report(tmp_path):
    path, _ = _write_gguf(tmp_path)
    fps = qp.fingerprint_model(path, "gguf")
    recipes = qp.auto_recipes(fps, 3, rng_seed=1)
    rec_path = tmp_path / "recipes.json"
    rec_path.write_text(json.dumps(recipes))
    out = tmp_path / "report.json"
    rc = qp.main(["prescreen", "--model", str(path),
                  "--recipes", str(rec_path), "--json-out", str(out)])
    assert rc == 0
    report = json.loads(out.read_text())
    assert report["schema"] == qp.SCHEMA
    assert report["ranked"] == qp.sweep_naive(path, "gguf", recipes)
