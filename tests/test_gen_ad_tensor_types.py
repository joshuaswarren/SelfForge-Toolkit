"""Unit tests for gen_ad_tensor_types: the AD-25.49 donor allocation must
transplant onto a qwen4exp source with every protection honored and every
tensor covered. The source header is synthetic (packed GGUF v3 bytes), so the
tests run headless in milliseconds."""

import importlib.util
import json
import struct
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "gen_ad_tensor_types", ROOT / "scripts" / "gen_ad_tensor_types.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)

RECIPE = json.load(open(ROOT / "configs" / "atomic-dynamic2-ad25-recipe.json"))


def pack_str(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def pack_val(t, v):
    if t == 8:
        return struct.pack("<I", 8) + pack_str(v)
    return struct.pack("<I", t) + struct.pack(g.FMT[t], v)


def pack_header(tensors, arch="qwen4exp"):
    """tensors: [(name, type_str_or_int, dims)] -> GGUF v3 header bytes."""
    head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", len(tensors), 1)
    head += pack_str("general.architecture")
    head += pack_val(8, arch)
    rqt = {v: k for k, v in g.QT.items()}
    for name, qt, dims in tensors:
        t = rqt.get(qt, qt) if isinstance(qt, str) else qt
        head += pack_str(name)
        head += struct.pack("<I", len(dims)) + struct.pack("<" + "Q" * len(dims), *dims)
        head += struct.pack("<I", t)
        head += struct.pack("<Q", 0)
    return head


def src_tensors(layers=3, with_ple=True):
    ts = [
        ("token_embd.weight", "F16", (2048, 100)),
        ("output.weight", "F16", (2048, 100)),
        ("output_hc_norm.weight", "F32", (64,)),
    ]
    for i in range(layers):
        ts += [
            (f"blk.{i}.attn_q.weight", "F16", (64, 64)),
            (f"blk.{i}.attn_k.weight", "F16", (64, 64)),
            (f"blk.{i}.attn_v.weight", "F16", (64, 64)),
            (f"blk.{i}.attn_output.weight", "F16", (64, 64)),
            (f"blk.{i}.attn_q_norm.weight", "F32", (64,)),
            (f"blk.{i}.attn_k_norm.weight", "F32", (64,)),
            (f"blk.{i}.ffn_gate_inp.weight", "F32", (64,)),
            (f"blk.{i}.ffn_gate_inp_shexp.weight", "F32", (64,)),
            (f"blk.{i}.ffn_gate_shexp.weight", "F16", (64, 64)),
            (f"blk.{i}.ffn_up_shexp.weight", "F16", (64, 64)),
            (f"blk.{i}.ffn_down_shexp.weight", "F16", (64, 64)),
            (f"blk.{i}.ffn_gate_exps.weight", "F16", (8, 64, 64)),
            (f"blk.{i}.ffn_up_exps.weight", "F16", (8, 64, 64)),
            (f"blk.{i}.ffn_down_exps.weight", "F16", (64, 8, 64)),
            (f"blk.{i}.ssm_a", "F32", (64,)),
            (f"blk.{i}.ssm_beta_alpha.weight", "F16", (64, 64)),
            (f"blk.{i}.ssm_conv1d.weight", "F32", (64,)),
            (f"blk.{i}.ssm_dt.bias", "F32", (64,)),
            (f"blk.{i}.ssm_norm.weight", "F32", (64,)),
            (f"blk.{i}.ssm_out.weight", "F16", (64, 64)),
            (f"blk.{i}.hc_attn_up.weight", "F16", (64, 64)),
            (f"blk.{i}.hc_attn_down_inject.weight", "F16", (64, 64)),
            (f"blk.{i}.hc_ffn_up.weight", "F16", (64, 64)),
            (f"blk.{i}.hc_ffn_down_inject.weight", "F16", (64, 64)),
            (f"blk.{i}.hc_attn_norm.weight", "F32", (64,)),
            (f"blk.{i}.hc_ffn_norm.weight", "F32", (64,)),
            (f"blk.{i}.indexer.q_proj.weight", "BF16", (64, 64)),
            (f"blk.{i}.indexer.k_proj.weight", "BF16", (64, 64)),
            (f"blk.{i}.indexer.q_norm.weight", "F32", (64,)),
            (f"blk.{i}.indexer.k_norm.weight", "F32", (64,)),
        ]
    ts += [
        ("output_hc_up.weight", "F16", (64, 64)),
        ("output_hc_down.weight", "F16", (64, 64)),
        ("ple_conv1d.weight", "BF16", (64,)),
        ("ple_key.weight", "BF16", (64, 64)),
        ("ple_value.weight", "BF16", (64, 64)),
        ("ple_norm_conv.weight", "F32", (64,)),
        ("ple_norm_key.weight", "F32", (64,)),
        ("ple_norm_query.weight", "F32", (64,)),
    ]
    if with_ple:
        ts.append(("per_layer_token_embd.weight", 42, (128, 4096)))
    return ts


def run_assign(tmp_path, tensors, recipe=None):
    p = tmp_path / "src.gguf"
    p.write_bytes(pack_header(tensors))
    _ver, _kv, parsed = g.load_source(str(p), (recipe or RECIPE)["target"]["arch"])
    return g.assign(parsed, recipe or RECIPE)


def as_dict(assignments):
    return {name: qt for name, qt, _ in assignments}


def test_protections_win_over_default(tmp_path):
    got = as_dict(run_assign(tmp_path, src_tensors()))
    assert got["blk.0.ffn_gate_inp.weight"] == "F32"
    assert got["blk.0.ffn_gate_inp_shexp.weight"] == "F32"
    assert got["blk.0.ffn_gate_shexp.weight"] == "Q5_0"
    assert got["blk.0.attn_q.weight"] == "Q5_0"
    assert got["blk.0.attn_q_norm.weight"] == "F32"
    assert got["blk.0.ssm_a"] == "F32"
    assert got["blk.0.ssm_out.weight"] == "Q5_0"
    assert got["blk.0.hc_attn_norm.weight"] == "F32"
    assert got["blk.0.indexer.q_proj.weight"] == "BF16"
    assert got["token_embd.weight"] == "IQ2_XS"
    assert got["output.weight"] == "Q5_0"


def test_ple_buffer_stays_protected_at_bf16(tmp_path):
    got = as_dict(run_assign(tmp_path, src_tensors()))
    assert got["per_layer_token_embd.weight"] == "BF16", (
        "the PLE buffer must stay at native BF16 (protection directive); "
        "the donor's custom PLE quant is the documented size lever")


def test_declared_integer_keep_is_excluded_and_enforced(tmp_path):
    # a source that ships the buffer as a native integer type (the donor's
    # type 42): with the tensor declared keep-integer it drops out of the
    # map and a float source with the same declaration is fatal
    recipe = dict(RECIPE)
    recipe["target"] = dict(RECIPE["target"],
                            keep_integer_tensors=["per_layer_token_embd.weight"])
    ts = [t for t in src_tensors() if t[0] != "per_layer_token_embd.weight"]
    ts.append(("per_layer_token_embd.weight", 42, (128, 4096)))
    got = as_dict(run_assign(tmp_path, ts, recipe))
    assert "per_layer_token_embd.weight" not in got
    ts_float = [t for t in src_tensors() if t[0] != "per_layer_token_embd.weight"]
    ts_float.append(("per_layer_token_embd.weight", "F16", (128, 4096)))
    with pytest.raises(SystemExit, match="integer-keep"):
        run_assign(tmp_path, ts_float, recipe)


def test_expert_bands_follow_the_donor_exactly(tmp_path):
    got = as_dict(run_assign(tmp_path, src_tensors(layers=40)))
    assert got["blk.0.ffn_gate_exps.weight"] == "Q3_K_M"
    assert got["blk.17.ffn_gate_exps.weight"] == "Q3_K_XXS"
    assert got["blk.36.ffn_gate_exps.weight"] == "IQ4_NL"
    assert got["blk.39.ffn_gate_exps.weight"] == "Q3_K_L"
    assert got["blk.10.ffn_up_exps.weight"] == "Q3_K_M"
    assert got["blk.30.ffn_up_exps.weight"] == "Q3_K_XXS"
    assert got["blk.35.ffn_up_exps.weight"] == "IQ4_NL"
    assert got["blk.0.ffn_down_exps.weight"] == "Q3_K_L"
    assert got["blk.10.ffn_down_exps.weight"] == "IQ4_NL"
    assert got["blk.39.ffn_down_exps.weight"] == "Q3_K_L"


def test_unmatched_tensor_falls_back_to_donor_floor(tmp_path):
    ts = src_tensors() + [("weird_new_tensor.weight", "F16", (8, 8))]
    got = as_dict(run_assign(tmp_path, ts))
    assert got["weird_new_tensor.weight"] == RECIPE["target"]["default_type"]


def test_wrong_arch_is_fatal(tmp_path):
    p = tmp_path / "src.gguf"
    p.write_bytes(pack_header(src_tensors(), arch="llama"))
    with pytest.raises(SystemExit, match="arch mismatch"):
        g.load_source(str(p), RECIPE["target"]["arch"])


def test_every_tensor_is_covered(tmp_path):
    assignments = run_assign(tmp_path, src_tensors())
    assigned = {n for n, _, _ in assignments}
    assert assigned == {n for n, _, _ in src_tensors()}
