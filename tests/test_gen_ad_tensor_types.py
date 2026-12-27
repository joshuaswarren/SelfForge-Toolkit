"""Unit tests for gen_ad_tensor_types: the AD-25.49 donor allocation must
transplant onto a qwen4exp source with every protection honored and every
tensor covered. The source header is synthetic (packed GGUF v3 bytes), so the
tests run headless in milliseconds."""

import importlib.util
import json
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "scripts" / "gen_ad_tensor_types.py"
RECIPE_PATH = ROOT / "configs" / "atomic-dynamic2-ad25-recipe.json"
spec = importlib.util.spec_from_file_location(
    "gen_ad_tensor_types", GEN)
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


def test_mixed_precision_only_compresses_routed_experts_below_eight_bits(tmp_path):
    recipe = json.loads((ROOT / "configs/mixed-precision-q3e.json").read_text())
    tensors = src_tensors(layers=40, with_ple=False) + [
        (name, "BF16", (256, 256)) for name in (
            "per_layer_token_embd.weight", "blk.0.engram.weight", "lm_head.weight",
            "blk.0.unknown.weight", "blk.40.ffn_up_exps.weight",
        )]
    got = as_dict(run_assign(tmp_path, tensors, recipe))
    expected = {
        f"blk.{i}.ffn_{proj}_exps.weight": qt
        for i in range(40)
        for proj, qt in (("gate", "Q3_K"), ("up", "Q3_K"), ("down", "Q4_K"))
    }
    assert got.keys() == {name for name, _, _ in tensors}
    assert {n: t for n, t in got.items() if t not in {"BF16", "F32", "Q8_0"}} == expected
    for gate in ("ffn_gate_inp", "ffn_gate_inp_shexp"):
        assert got[f"blk.0.{gate}.weight"] == "F32"
    for name in ("token_embd", "output", "per_layer_token_embd", "ple_key", "ple_value",
                 "blk.0.engram", "lm_head"):
        assert got[f"{name}.weight"] == "BF16"


def test_native_integer_hash_buffers_never_get_quantizer_overrides(tmp_path):
    ts = src_tensors() + [("ple.hash_primes", "I64", (8,))]
    assert "ple.hash_primes" not in as_dict(run_assign(tmp_path, ts))


def test_protections_win_over_default(tmp_path):
    got = as_dict(run_assign(tmp_path, src_tensors()))
    assert got["blk.0.ffn_gate_inp.weight"] == "F32"
    assert got["blk.0.ffn_gate_inp_shexp.weight"] == "F32"
    assert got["blk.0.ffn_gate_shexp.weight"] == "Q8_0"
    assert got["blk.0.attn_q.weight"] == "Q8_0"
    assert got["blk.0.attn_q_norm.weight"] == "F32"
    assert got["blk.0.ssm_a"] == "F32"
    assert got["blk.0.ssm_out.weight"] == "Q8_0"
    assert got["blk.0.hc_attn_norm.weight"] == "F32"
    assert got["blk.0.indexer.q_proj.weight"] == "BF16"
    assert got["token_embd.weight"] == "IQ4_NL"
    assert got["output.weight"] == "Q8_0"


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
    assert got["blk.0.ffn_gate_exps.weight"] == "Q4_K"
    assert got["blk.17.ffn_gate_exps.weight"] == "IQ3_S"
    assert got["blk.36.ffn_gate_exps.weight"] == "IQ4_XS"
    assert got["blk.39.ffn_gate_exps.weight"] == "Q5_K"
    assert got["blk.10.ffn_up_exps.weight"] == "Q4_K"
    assert got["blk.30.ffn_up_exps.weight"] == "IQ3_S"
    assert got["blk.35.ffn_up_exps.weight"] == "IQ4_XS"
    assert got["blk.0.ffn_down_exps.weight"] == "Q5_K"
    assert got["blk.10.ffn_down_exps.weight"] == "IQ4_XS"
    assert got["blk.39.ffn_down_exps.weight"] == "Q5_K"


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


def test_qt_table_pins_the_real_ids():
    # w71 review: the v1 table was a stale 2023-era enum and mislabeled the
    # whole donor allocation. Pin the load-bearing ids against ggml.h.
    assert g.QT[6] == "Q5_0"
    assert g.QT[8] == "Q8_0"
    assert g.QT[11] == "Q3_K"
    assert g.QT[12] == "Q4_K"
    assert g.QT[13] == "Q5_K"
    assert g.QT[20] == "IQ4_NL"
    assert g.QT[21] == "IQ3_S"
    assert g.QT[23] == "IQ4_XS"
    assert g.QT[27] == "I64"
    assert g.QT[30] == "BF16"


def test_qt_table_matches_installed_gguf_package():
    gguf = pytest.importorskip("gguf")
    real = {m.value: m.name for m in gguf.GGMLQuantizationType}
    for value, name in g.QT.items():
        assert real.get(value) == name, (
            f"QT[{value}]={name!r} disagrees with the installed gguf "
            f"package ({real.get(value)!r}) - re-derive the table")


def test_fixed_rules_anchor_on_basename(tmp_path):
    # minimal recipe: only the two competing rules, so the "matched nothing"
    # guard stays silent and the anchoring itself is what is under test
    recipe = json.loads(json.dumps(RECIPE))
    recipe["fixed_rules"] = [
        {"match": "per_layer_token_embd", "type": "BF16", "why": "PLE"},
        {"match": "token_embd.weight", "type": "IQ4_NL", "why": "embedding"},
    ]
    ts = [("token_embd.weight", "F16", (128, 4096)),
          ("per_layer_token_embd.weight", "BF16", (128, 4096))]
    got = as_dict(run_assign(tmp_path, ts, recipe))
    assert got["token_embd.weight"] == "IQ4_NL"
    assert got["per_layer_token_embd.weight"] == "BF16"


FIXTURE = ROOT / "tests" / "fixtures" / "atomic-donor-header.gguf.gz"


def test_assign_matches_the_real_donor_header():
    """Fidelity against the real bytes (w71 re-review): our recipe must
    reproduce the donor's own per-tensor types for every tensor except the
    one documented divergence (per_layer_token_embd kept BF16 per directive
    #13381 where the donor squeezed it to a custom vendor quant)."""
    import gzip

    assert FIXTURE.exists(), "donor header fixture missing"
    ver, kv, donor = g.parse_gguf_header(gzip.open(FIXTURE, "rb").read())
    ours = as_dict(run_assign_tmp(donor))
    diverged = [(n, qt, ours[n]) for n, qt, _ in donor if ours.get(n) != qt]
    allowed = {"per_layer_token_embd.weight"}
    unexpected = [(n, d, o) for n, d, o in diverged if n not in allowed]
    assert not unexpected, f"{len(unexpected)} tensors disagree with the donor: {unexpected[:5]}"
    assert diverged, "PLE divergence vanished - check the recipe still keeps it BF16"
    for n, dqt, oqt in diverged:
        assert oqt == "BF16" and dqt == "42", (n, dqt, oqt)


def run_assign_tmp(donor_tensors):
    # assign() is pure over the parsed tensors - no header file needed
    recipe = json.loads(RECIPE_PATH.read_text(encoding="utf-8"))
    return g.assign(donor_tensors, recipe)


def test_dump_types_reports_true_names(tmp_path):
    ts = [("token_embd.weight", 20, (128, 4096)),
          ("blk.0.attn_q.weight", 8, (4096, 4096)),
          ("blk.0.ffn_gate_exps.weight", 12, (8, 4096, 512)),
          ("per_layer_token_embd.weight", 42, (128, 4096))]
    p = tmp_path / "src.gguf"
    p.write_bytes(pack_header(ts))
    import subprocess
    out = subprocess.run(
        [sys.executable, str(GEN), "--gguf", str(p), "--recipe",
         str(RECIPE_PATH), "--dump-types"], capture_output=True, text=True)
    assert "1  IQ4_NL" in out.stdout
    assert "1  Q8_0" in out.stdout
    assert "1  Q4_K" in out.stdout
    assert "1  type-42" in out.stdout


def mtp_tensors(layers=40, draft_layers=3):
    """Full-coverage trunk + a 31-tensor MTP draft head (3*9 + 4 heads)."""
    ts = src_tensors(layers=layers)
    for i in range(draft_layers):
        base = layers + i
        ts += [(f"blk.{base}.attn_norm.weight", "F32", (64,)),
               (f"blk.{base}.attn_q.weight", "F16", (64, 64)),
               (f"blk.{base}.attn_k.weight", "F16", (64, 64)),
               (f"blk.{base}.attn_v.weight", "F16", (64, 64)),
               (f"blk.{base}.attn_output.weight", "F16", (64, 64)),
               (f"blk.{base}.ffn_norm.weight", "F32", (64,)),
               (f"blk.{base}.ffn_gate.weight", "F16", (64, 64)),
               (f"blk.{base}.ffn_up.weight", "F16", (64, 64)),
               (f"blk.{base}.ffn_down.weight", "F16", (64, 64))]
    ts += [("mtp.hidden_norm.weight", "F32", (64,)),
           ("mtp.hidden_projection.weight", "BF16", (64, 64)),
           ("mtp.token_embd.weight", "F16", (2048, 100)),
           ("mtp.output.weight", "F16", (2048, 100))]
    return ts


def mtp_recipe(count=31):
    r = json.loads(RECIPE_PATH.read_text(encoding="utf-8"))
    r["mtp"]["expected_count"] = count
    return r


def test_mtp_head_routes_to_mtp_rules_not_trunk_bands(tmp_path):
    got = as_dict(run_assign(tmp_path, mtp_tensors(), recipe=mtp_recipe()))
    # draft projections take the protective MTP default, never an expert band
    assert got["blk.40.attn_q.weight"] == "Q8_0"
    assert got["blk.42.ffn_down.weight"] == "Q8_0"
    # draft norms stay full-rank via the mtp rules
    assert got["blk.40.attn_norm.weight"] == "F32"
    assert got["blk.41.ffn_norm.weight"] == "F32"
    # pattern-matched head modules hit their dedicated rules
    assert got["mtp.hidden_projection.weight"] == "BF16"
    assert got["mtp.hidden_norm.weight"] == "F32"
    # trunk tensors unaffected
    assert got["blk.0.ffn_gate_inp.weight"] == "F32"
    assert got["blk.0.attn_q.weight"] == "Q8_0"


def test_mtp_expected_count_enforced(tmp_path):
    # recipe declares 31, source carries exactly 31 -> ok
    run_assign(tmp_path, mtp_tensors(), recipe=mtp_recipe(31))


def test_mtp_expected_count_mismatch_fails(tmp_path):
    with pytest.raises(SystemExit, match="MTP/draft tensors"):
        run_assign(tmp_path, mtp_tensors(), recipe=mtp_recipe(30))


def test_mtp_attached_source_fails_nomtp_recipe(tmp_path):
    # shipping recipe declares expected_count 0: an MTP source must fail loud
    with pytest.raises(SystemExit, match="MTP/draft tensors"):
        run_assign(tmp_path, mtp_tensors())


def test_mtp_draft_inventory_is_31_tensors():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "d2_inv", ROOT / "scripts" / "dflash2_speculator_recipe.py")
    try:
        d2 = importlib.util.module_from_spec(spec)
        sys.modules["d2_inv"] = d2  # dataclass __module__ lookup needs this
        spec.loader.exec_module(d2)
    except ModuleNotFoundError:
        pytest.skip("torch not installed")
    names = d2.mtp_draft_tensor_names()
    assert len(names) == d2.MTP_DRAFT_TENSOR_COUNT == 31
    assert len(set(names)) == 31
    assert "mtp.hidden_projection.weight" in names
    assert "mtp.0.attn_q.weight" in names
    assert "mtp.2.ffn_down.weight" in names
