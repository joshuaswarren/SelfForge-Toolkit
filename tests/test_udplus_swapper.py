"""Tests for scripts/udplus_swapper.py — Workbook #171c UD-PLUS tensor swapper.

Covers the pure parsing layer, the `inspect` census subcommand, shard
identity/linking helpers, and an end-to-end swap that verifies donor bytes
land in the output and the `udplus.swap.*` provenance stamp is written.

Run: python3 -m pytest tests/test_udplus_swapper.py   (needs gguf + numpy)
"""
import sys
from pathlib import Path

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")   # CI venv has no gguf; the swapper needs it
from gguf import GGUFReader, GGUFValueType, GGUFWriter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import udplus_swapper as u


# --------------------------------------------------------------------- fixtures
def make_shard(path: Path, arch="qwen35moe", no=0, cnt=2, blocks=4, tensors=()):
    """Write a minimal GGUF shard the reader contract accepts."""
    w = GGUFWriter(str(path), arch, use_temp_file=False)
    w.add_block_count(blocks)
    w.add_key_value("split.no", no, GGUFValueType.UINT32)
    w.add_key_value("split.count", cnt, GGUFValueType.UINT32)
    for name, arr in tensors:
        w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for _, arr in tensors:
        w.write_tensor_data(arr)
    w.close()
    return path


def f32(fill, shape=(4, 4)):
    return np.full(shape, fill, dtype=np.float32)


@pytest.fixture
def shards(tmp_path):
    """2-shard base + 2-shard donor; donor attn_qkv is all-9s."""
    base1 = make_shard(tmp_path / "b-00001-of-00002.gguf", no=0, tensors=[
        ("token_embd.weight", f32(1)),
        ("blk.0.attn_qkv.weight", f32(2)),
        ("blk.0.ffn_gate_shexp.weight", f32(3)),
    ])
    base2 = make_shard(tmp_path / "b-00002-of-00002.gguf", no=1, tensors=[
        ("blk.1.attn_qkv.weight", f32(2)),
        ("output.weight", f32(4)),
    ])
    donor1 = make_shard(tmp_path / "d-00001-of-00002.gguf", no=0, tensors=[
        ("token_embd.weight", f32(8)),
        ("blk.0.attn_qkv.weight", f32(9)),
        ("blk.0.ffn_gate_shexp.weight", f32(7)),
    ])
    donor2 = make_shard(tmp_path / "d-00002-of-00002.gguf", no=1, tensors=[
        ("blk.1.attn_qkv.weight", f32(9)),
        ("output.weight", f32(6)),
    ])
    return {"base": [base1, base2], "donor": [donor1, donor2], "dir": tmp_path}


# ------------------------------------------------------------------ pure parse
def test_bool_arg_accepts_true_false_spellings():
    for v in ("1", "true", "T", "yes", "on", True):
        assert u.bool_arg(v) is True
    for v in ("0", "false", "no", "off", False):
        assert u.bool_arg(v) is False
    with pytest.raises(Exception):
        u.bool_arg("maybe")


def test_parse_layers_ranges_and_lists():
    assert u.parse_layers("4-36:4") == {4, 8, 12, 16, 20, 24, 28, 32, 36}
    assert u.parse_layers("0-19,30") == set(range(20)) | {30}
    assert u.parse_layers("3,7,11") == {3, 7, 11}


def test_parse_rule_groups_and_layers():
    label, pats, lyr = u.parse_rule("layers=0,1,38 tensors=attn_qkv_gate,shexp", 1)
    assert label == "rule 1"
    assert lyr == {0, 1, 38}
    assert "blk.*.attn_qkv_gate.weight" in pats
    assert "blk.*.ffn_gate_shexp.weight" in pats
    assert "blk.*.ffn_down_shexp.weight" in pats


def test_parse_rule_rejects_unknown_group():
    with pytest.raises(SystemExit):
        u.parse_rule("tensors=not_a_group", 1)


def test_parse_rule_raw_glob_ok():
    _l, pats, lyr = u.parse_rule("tensors=blk.*.custom.weight", 2)
    assert pats == ["blk.*.custom.weight"]
    assert lyr is None


def test_build_rules_rejects_rule_plus_flags():
    args = u.parse_args([
        "--base", "b.gguf", "--donor", "d.gguf", "--out-dir", "o",
        "--rule", "tensors=output", "--swap-exps", "true"])
    with pytest.raises(SystemExit):
        u.build_rules(args)


def test_resolve_patterns_group_shortcut_and_override():
    args = u.parse_args([
        "--base", "b", "--donor", "d", "--out-dir", "o",
        "--swap-shexp", "true", "--swap-shexp-gate", "false"])
    pats = u.resolve_patterns(args)
    # group on, one member explicitly off
    assert "blk.*.ffn_gate_shexp.weight" not in pats
    assert "blk.*.ffn_up_shexp.weight" in pats
    assert "blk.*.ffn_down_shexp.weight" in pats


def test_parse_args_bare_flags_route_to_swap():
    args = u.parse_args(["--base", "b", "--donor", "d", "--out-dir", "o",
                         "--swap-exps", "true"])
    assert args.cmd == "swap"
    assert args.swap_exps is True


def test_parse_args_inspect_subcommand():
    args = u.parse_args(["inspect", "a.gguf", "b.gguf", "--tensors", "--json"])
    assert args.cmd == "inspect"
    assert args.files == ["a.gguf", "b.gguf"]
    assert args.tensors and args.json


# -------------------------------------------------------------------- inspect
def test_inspect_file_census(shards):
    rep = u.inspect_file(str(shards["base"][0]))
    assert rep["arch"] == "qwen35moe"
    assert rep["block_count"] == 4
    assert rep["kinds"]["token_embd.weight"]["count"] == 1
    assert rep["kinds"]["blk.*.attn_qkv.weight"]["count"] == 1
    kinds = {t["name"] for t in rep["tensors"]}
    assert kinds == {"token_embd.weight", "blk.0.attn_qkv.weight",
                     "blk.0.ffn_gate_shexp.weight"}


def test_inspect_layers_filter(shards):
    rep = u.inspect_file(str(shards["base"][1]), layers={1})
    names = {t["name"] for t in rep["tensors"]}
    assert "blk.1.attn_qkv.weight" in names
    assert "output.weight" in names  # non-blk tensors always kept


def test_inspect_json_output(shards, capsys):
    args = u.parse_args(["inspect", str(shards["base"][0]), "--json"])
    assert u.inspect_shards(args) == 0
    import json
    out = json.loads(capsys.readouterr().out)
    assert out[0]["arch"] == "qwen35moe"
    assert "blk.*.attn_qkv.weight" in out[0]["kinds"]


def test_inspect_shows_provenance(shards, capsys):
    # stamp a shard by hand, then inspect surfaces it
    out_dir = shards["dir"] / "out"
    args = u.parse_args([
        "--base", str(shards["base"][0]), str(shards["base"][1]),
        "--donor", str(shards["donor"][0]), str(shards["donor"][1]),
        "--out-dir", str(out_dir),
        "--rule", "tensors=attn_qkv"])
    u.swap_main(args)
    stamped = out_dir / "b-00001-of-00002.gguf"
    rep = u.inspect_file(str(stamped))
    assert rep["provenance"]["tool"].startswith("udplus_swapper.py")
    assert rep["provenance"]["tensors"] == "2"


# ----------------------------------------------------------------- io helpers
def test_shard_identity_names_output(tmp_path):
    p = make_shard(tmp_path / "m-00001-of-00003.gguf", no=0, cnt=3,
                   tensors=[("token_embd.weight", f32(0))])
    prefix, no, cnt, out = u.shard_identity(str(p), GGUFReader(str(p), "r"))
    assert (prefix, no, cnt, out) == ("m", 0, 3, "m-00001-of-00003.gguf")


def test_shard_identity_nonsplit(tmp_path):
    p = tmp_path / "plain.gguf"
    w = GGUFWriter(str(p), "qwen35moe")
    w.add_block_count(1)
    w.add_tensor("token_embd.weight", f32(0))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    w.write_tensor_data(f32(0))
    w.close()
    prefix, no, cnt, out = u.shard_identity(str(p), GGUFReader(str(p), "r"))
    assert (prefix, no, cnt) == (None, None, None)
    assert out == "plain.gguf"


def test_link_or_copy_hardlink(tmp_path):
    src = tmp_path / "a.gguf"
    src.write_bytes(b"payload")
    dst = tmp_path / "b.gguf"
    u.link_or_copy(str(src), str(dst))
    assert dst.read_bytes() == b"payload"
    assert dst.stat().st_ino == src.stat().st_ino


def test_link_or_copy_same_file_noop(tmp_path):
    src = tmp_path / "a.gguf"
    src.write_bytes(b"payload")
    u.link_or_copy(str(src), str(src))   # must not remove itself
    assert src.read_bytes() == b"payload"


# ------------------------------------------------------------------- swap e2e
def test_dry_run_writes_nothing(shards, capsys):
    out_dir = shards["dir"] / "out"
    args = u.parse_args([
        "--base", str(shards["base"][0]), str(shards["base"][1]),
        "--donor", str(shards["donor"][0]), str(shards["donor"][1]),
        "--out-dir", str(out_dir),
        "--rule", "tensors=attn_qkv", "--dry-run"])
    u.swap_main(args)
    assert not out_dir.exists()
    assert "[dry-run]" in capsys.readouterr().out


def test_swap_replaces_donor_bytes_and_stamps_provenance(shards):
    out_dir = shards["dir"] / "out"
    args = u.parse_args([
        "--base", str(shards["base"][0]), str(shards["base"][1]),
        "--donor", str(shards["donor"][0]), str(shards["donor"][1]),
        "--out-dir", str(out_dir),
        "--rule", "tensors=attn_qkv"])
    u.swap_main(args)

    out1 = GGUFReader(str(out_dir / "b-00001-of-00002.gguf"), "r")
    by_name = {t.name: t for t in out1.tensors}
    assert np.array_equal(by_name["blk.0.attn_qkv.weight"].data, f32(9))
    # untouched tensors keep base bytes
    assert np.array_equal(by_name["blk.0.ffn_gate_shexp.weight"].data, f32(3))
    assert np.array_equal(by_name["token_embd.weight"].data, f32(1))

    # provenance stamp on every rewritten shard
    for k in ("tool", "utc", "base", "donor", "tensors", "rules"):
        f = out1.fields.get(f"{u.PROV_PREFIX}.{k}")
        assert f is not None, k
    assert out1.fields[f"{u.PROV_PREFIX}.tensors"].contents() == "2"
    assert "d-00001" in out1.fields[f"{u.PROV_PREFIX}.donor"].contents()

    out2 = GGUFReader(str(out_dir / "b-00002-of-00002.gguf"), "r")
    assert np.array_equal(
        {t.name: t for t in out2.tensors}["blk.1.attn_qkv.weight"].data, f32(9))


def test_swap_layers_restricts_rewrite(shards):
    out_dir = shards["dir"] / "out"
    args = u.parse_args([
        "--base", str(shards["base"][0]), str(shards["base"][1]),
        "--donor", str(shards["donor"][0]), str(shards["donor"][1]),
        "--out-dir", str(out_dir),
        "--rule", "layers=0 tensors=attn_qkv"])
    u.swap_main(args)
    out1 = {t.name: t for t in
            GGUFReader(str(out_dir / "b-00001-of-00002.gguf"), "r").tensors}
    out2 = {t.name: t for t in
            GGUFReader(str(out_dir / "b-00002-of-00002.gguf"), "r").tensors}
    assert np.array_equal(out1["blk.0.attn_qkv.weight"].data, f32(9))  # swapped
    assert np.array_equal(out2["blk.1.attn_qkv.weight"].data, f32(2))  # kept


def test_swap_shape_mismatch_refuses(shards, tmp_path):
    bad_donor = make_shard(tmp_path / "bad-00001-of-00002.gguf", no=0, tensors=[
        ("blk.0.attn_qkv.weight", f32(9, (2, 8)))])  # wrong shape
    args = u.parse_args([
        "--base", str(shards["base"][0]),
        "--donor", str(bad_donor),
        "--out-dir", str(tmp_path / "o"),
        "--rule", "tensors=attn_qkv"])
    with pytest.raises(SystemExit):
        u.swap_main(args)


def test_missing_donor_tensor_refuses(shards, tmp_path):
    args = u.parse_args([
        "--base", str(shards["base"][0]),
        "--donor", str(shards["donor"][1]),   # only shard 2: lacks blk.0.* + token_embd
        "--out-dir", str(tmp_path / "o"),
        "--rule", "tensors=attn_qkv"])
    with pytest.raises(SystemExit):
        u.swap_main(args)


def test_unpassed_sibling_is_linked(shards):
    # pass only shard 1 of the base; shard 2 must be hard-linked into out-dir
    out_dir = shards["dir"] / "out"
    args = u.parse_args([
        "--base", str(shards["base"][0]),
        "--donor", str(shards["donor"][0]),
        "--out-dir", str(out_dir),
        "--rule", "tensors=attn_qkv"])
    u.swap_main(args)
    linked = out_dir / "b-00002-of-00002.gguf"
    assert linked.exists()
    assert linked.stat().st_ino == shards["base"][1].stat().st_ino


def test_main_routes_inspect(shards, capsys):
    rc = u.main(["inspect", str(shards["base"][0]), "--json"])
    assert rc == 0
    import json
    assert json.loads(capsys.readouterr().out)[0]["arch"] == "qwen35moe"
