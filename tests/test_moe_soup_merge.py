"""Tests for scripts/moe_soup_merge.py (shard-wise HF-dir implementation of the moe_soup recipe)."""
import json
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from safetensors.torch import save_file, load_file

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import moe_soup_merge as msm


def _model_dir(root: Path, name: str, tensors: dict, extra: list[str] | None = None) -> Path:
    d = root / name
    d.mkdir()
    save_file(tensors, str(d / "model.safetensors"), metadata={"format": "pt"})
    (d / "config.json").write_text(json.dumps({"arch": "fake"}))
    for rel in extra or []:
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("payload")
    return d

def _sharded_model_dir(root: Path, name: str, shards: dict) -> Path:
    """A model dir split over named shards with an index.json weight map."""
    d = root / name
    d.mkdir(parents=True)
    for fname, tensors in shards.items():
        save_file(tensors, str(d / fname), metadata={"format": "pt"})
    (d / "config.json").write_text(json.dumps({"arch": "fake"}))
    (d / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {k: f for f, ts in shards.items() for k in ts}}))
    return d


def _invoke(hq: Path, broad: Path, out: Path, w: float) -> int:
    argv = sys.argv
    sys.argv = ["moe_soup_merge.py", "--hq", str(hq), "--broad", str(broad), "--w", str(w), "--out", str(out)]
    try:
        return msm.main()
    finally:
        sys.argv = argv


def test_soup_is_the_weighted_interpolation(tmp_path):
    hq = _model_dir(tmp_path, "hq", {"w": torch.full((2, 2), 1.0), "step": torch.tensor(7)})
    broad = _model_dir(tmp_path, "broad", {"w": torch.full((2, 2), 2.0), "step": torch.tensor(7)})
    out = tmp_path / "out"
    assert _invoke(hq, broad, out, w=0.80) == 0
    sd = load_file(str(out / "model.safetensors"))
    assert torch.allclose(sd["w"], torch.full((2, 2), 0.8 * 1.0 + 0.2 * 2.0))
    assert sd["step"].item() == 7  # identical non-float buffer passes through
    receipt = json.loads((out / "soup_receipt.json").read_text())
    assert receipt["w_hq"] == 0.80 and receipt["souped_tensors"] == 1


def test_soup_copies_non_safetensors_files_and_directories(tmp_path):
    """tokenizer-compat/ is a directory in SelfForge HF dirs; the copy loop must handle it."""
    hq = _model_dir(tmp_path, "hq", {"w": torch.ones(1)}, extra=["tokenizer-compat/spm.model"])
    broad = _model_dir(tmp_path, "broad", {"w": torch.ones(1)})
    out = tmp_path / "out"
    assert _invoke(hq, broad, out, 0.5) == 0
    assert (out / "tokenizer-compat" / "spm.model").read_text() == "payload"
    assert (out / "config.json").read_text() == json.dumps({"arch": "fake"})


def test_soup_refuses_mismatched_key_sets(tmp_path):
    hq = _model_dir(tmp_path, "hq", {"w": torch.ones(1), "extra": torch.ones(1)})
    broad = _model_dir(tmp_path, "broad", {"w": torch.ones(1)})
    with pytest.raises(SystemExit, match="key sets differ"):
        _invoke(hq, broad, tmp_path / "out", 0.5)


def test_soup_refuses_differing_nonfloat_buffers(tmp_path):
    hq = _model_dir(tmp_path, "hq", {"w": torch.ones(1), "step": torch.tensor(7)})
    broad = _model_dir(tmp_path, "broad", {"w": torch.ones(1), "step": torch.tensor(8)})
    with pytest.raises(SystemExit, match="non-float tensor differs"):
        _invoke(hq, broad, tmp_path / "out", 0.5)


def test_soup_refuses_dtype_mismatch(tmp_path):
    hq = _model_dir(tmp_path, "hq", {"w": torch.ones(1, dtype=torch.float32)})
    broad = _model_dir(tmp_path, "broad", {"w": torch.ones(1, dtype=torch.float64)})
    with pytest.raises(SystemExit, match="dtype"):
        _invoke(hq, broad, tmp_path / "out", 0.5)


def test_soup_uses_the_index_weight_map(tmp_path):
    hq = _model_dir(tmp_path, "hq", {"w": torch.ones(1)})
    broad = _model_dir(tmp_path, "broad", {"w": torch.ones(1)})
    (hq / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "model.safetensors"}}))
    (broad / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "model.safetensors"}}))
    out = tmp_path / "out"
    assert _invoke(hq, broad, out, 1.0) == 0
    # index.json is copied like any other non-safetensors file
    assert (out / "model.safetensors.index.json").exists()


def test_indexed_shard_missing_a_named_tensor_fails_cleanly(tmp_path):
    """An index naming a tensor its shard does not hold must fail, not write
    an output index that points into a hole plus a success receipt."""
    hq = _model_dir(tmp_path, "hq", {"w": torch.ones(1)})
    broad = _model_dir(tmp_path, "broad", {"w": torch.ones(1)})
    idx = {"weight_map": {"w": "model.safetensors", "ghost": "model.safetensors"}}
    (hq / "model.safetensors.index.json").write_text(json.dumps(idx))
    (broad / "model.safetensors.index.json").write_text(json.dumps(idx))
    with pytest.raises(SystemExit, match="index names .* shard holds"):
        _invoke(hq, broad, tmp_path / "out", 0.5)
    assert not (tmp_path / "out" / "soup_receipt.json").exists()
    assert not (tmp_path / "out" / "model.safetensors.index.json").exists()


def test_indexed_shard_holding_an_unindexed_tensor_fails_cleanly(tmp_path):
    hq = _model_dir(tmp_path, "hq", {"w": torch.ones(1), "ghost": torch.ones(1)})
    broad = _model_dir(tmp_path, "broad", {"w": torch.ones(1), "ghost": torch.ones(1)})
    idx = {"weight_map": {"w": "model.safetensors", "ghost": "model.safetensors"}}
    (hq / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model.safetensors"}}))
    (broad / "model.safetensors.index.json").write_text(json.dumps(idx))
    with pytest.raises(SystemExit, match="key sets differ|index names"):
        _invoke(hq, broad, tmp_path / "out", 0.5)


def test_broad_indexed_shard_missing_a_named_tensor_fails_cleanly(tmp_path):
    hq = _model_dir(tmp_path, "hq", {"w": torch.ones(1), "ghost": torch.ones(1)})
    broad = _model_dir(tmp_path, "broad", {"w": torch.ones(1), "ghost": torch.ones(1)})
    idx = {"weight_map": {"w": "model.safetensors", "ghost": "model.safetensors"}}
    (hq / "model.safetensors.index.json").write_text(json.dumps(idx))
    # broad's index names "ghost" in its shard, but the shard does not hold it
    save_file({"w": torch.ones(1)}, str(broad / "model.safetensors"), metadata={"format": "pt"})
    (broad / "model.safetensors.index.json").write_text(json.dumps(idx))
    with pytest.raises(SystemExit, match="does not hold it"):
        _invoke(hq, broad, tmp_path / "out", 0.5)


def test_failed_second_shard_leaves_no_partial_export(tmp_path):
    """A shape mismatch discovered on shard 2 must not leave shard 1 exported:
    the soup dir appears at --out only after every shard validated."""
    hq = _sharded_model_dir(tmp_path, "hq", {
        "shard-0.safetensors": {"a": torch.ones(2)},
        "shard-1.safetensors": {"b": torch.ones(3)},
    })
    broad = _sharded_model_dir(tmp_path, "broad", {
        "shard-0.safetensors": {"a": torch.full((2,), 3.0)},
        "shard-1.safetensors": {"b": torch.ones(2)},  # wrong shape, late shard
    })
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="shape"):
        _invoke(hq, broad, out, 0.5)
    assert not out.exists()
    # no staging leftovers beside the (never-created) output
    assert [p for p in tmp_path.iterdir() if p.name.startswith(".")] == []


def test_nonfinite_value_in_second_shard_leaves_no_partial_export(tmp_path):
    hq = _sharded_model_dir(tmp_path, "hq", {
        "shard-0.safetensors": {"a": torch.ones(2)},
        "shard-1.safetensors": {"b": torch.full((2,), float("nan"))},
    })
    broad = _sharded_model_dir(tmp_path, "broad", {
        "shard-0.safetensors": {"a": torch.full((2,), 3.0)},
        "shard-1.safetensors": {"b": torch.ones(2)},
    })
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="non-finite"):
        _invoke(hq, broad, out, 0.5)
    assert not out.exists()
    assert [p for p in tmp_path.iterdir() if p.name.startswith(".")] == []


def test_successful_merge_leaves_no_staging_leftovers(tmp_path):
    hq = _sharded_model_dir(tmp_path, "hq", {
        "shard-0.safetensors": {"a": torch.ones(2)},
        "shard-1.safetensors": {"b": torch.ones(3)},
    })
    broad = _sharded_model_dir(tmp_path, "broad", {
        "shard-0.safetensors": {"a": torch.full((2,), 3.0)},
        "shard-1.safetensors": {"b": torch.full((3,), 2.0)},
    })
    out = tmp_path / "out"
    assert _invoke(hq, broad, out, 0.5) == 0
    assert sorted(p.name for p in out.glob("*.safetensors")) == [
        "shard-0.safetensors", "shard-1.safetensors"]
    sd = load_file(str(out / "shard-0.safetensors"))
    assert torch.allclose(sd["a"], torch.full((2,), 2.0))
    assert json.loads((out / "soup_receipt.json").read_text())["shards"] == 2
    assert (out / "config.json").is_file()
    # the staging dir was renamed into place, not left behind
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []


def test_refuses_existing_out_dir(tmp_path):
    hq = _model_dir(tmp_path, "hq", {"w": torch.ones(1)})
    broad = _model_dir(tmp_path, "broad", {"w": torch.ones(1)})
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(SystemExit, match="already exists"):
        _invoke(hq, broad, out, 0.5)


def test_index_shard_path_traversal_is_rejected(tmp_path):
    hq = _model_dir(tmp_path, "hq", {"w": torch.ones(1)})
    broad = _model_dir(tmp_path, "broad", {"w": torch.ones(1)})
    evil = {"weight_map": {"w": "../broad/model.safetensors"}}
    (hq / "model.safetensors.index.json").write_text(json.dumps(evil))
    (broad / "model.safetensors.index.json").write_text(json.dumps(evil))
    with pytest.raises(SystemExit, match="escapes the model root"):
        _invoke(hq, broad, tmp_path / "out", 0.5)


def test_index_shard_path_must_be_a_safetensors_basename(tmp_path):
    hq = _model_dir(tmp_path, "hq", {"w": torch.ones(1)})
    broad = _model_dir(tmp_path, "broad", {"w": torch.ones(1)})
    odd = {"weight_map": {"w": "nested/model.safetensors"}}
    (hq / "model.safetensors.index.json").write_text(json.dumps(odd))
    (broad / "model.safetensors.index.json").write_text(json.dumps(odd))
    with pytest.raises(SystemExit, match="escapes the model root"):
        _invoke(hq, broad, tmp_path / "out", 0.5)


def test_merged_model_dir_respects_the_umask(tmp_path):
    """w15: mkdtemp makes the staging dir 0700 and the rename kept that mode —
    the finished model folder must read like a normal makedirs dir."""
    old_umask = os.umask(0o022)
    try:
        hq = _model_dir(tmp_path, "hq", {"w": torch.ones(2)})
        broad = _model_dir(tmp_path, "broad", {"w": torch.zeros(2)})
        out = tmp_path / "out"
        assert _invoke(hq, broad, out, w=0.5) == 0
    finally:
        os.umask(old_umask)
    assert out.stat().st_mode & 0o777 == 0o755


@pytest.mark.parametrize("w", [0.0, 1.0, 0.5, 0.8, 0.3333333333333333, 1e-40])
def test_tiled_bf16_matches_dense_arithmetic_bit_for_bit(w):
    # Exercise every finite encoding (both signed zeros, subnormals, and the
    # BF16 extrema), plus a short last tile and deliberate midpoint ties.
    bits = torch.arange(1 << 16, dtype=torch.int32)
    finite_bits = bits[(bits & 0x7F80) != 0x7F80].to(torch.int16)
    size = 3 * msm._BF16_TILE + 37
    x = finite_bits.repeat(2)[:size].view(torch.bfloat16)
    y = finite_bits.flip((0,)).roll(71).repeat(2)[:size].view(torch.bfloat16)
    x[:6] = torch.tensor([1.0, 1.0078125, -0.0, 0.0, 0.0, -0.0])
    y[:6] = torch.tensor([1.0078125, 1.015625, -0.0, 0.0, -0.0, 0.0])
    x[-1] = y[-1] = torch.finfo(torch.bfloat16).max
    expected = (x.float() * w + y.float() * (1.0 - w)).bfloat16()
    got = msm._merge_float(x, y, w, "weight")
    assert torch.equal(got.view(torch.int16), expected.view(torch.int16))


def test_tiled_bf16_weight_roundtrips_through_indexed_safetensors(tmp_path):
    rng = torch.Generator().manual_seed(42)
    x, y = [torch.randn((129, 513), generator=rng, dtype=torch.bfloat16) for _ in range(2)]
    x64, y64 = [torch.randn(3, generator=rng, dtype=torch.float64) for _ in range(2)]
    hq = _sharded_model_dir(tmp_path, "hq", {
        "first.safetensors": {"step": torch.tensor(7), "w": x},
        "second.safetensors": {"w64": x64},
    })
    broad = _sharded_model_dir(tmp_path, "broad", {
        "other.safetensors": {"step": torch.tensor(7), "w": y, "w64": y64},
    })
    out = tmp_path / "out"
    assert _invoke(hq, broad, out, 0.8) == 0
    assert (out / "model.safetensors.index.json").read_bytes() == (
        hq / "model.safetensors.index.json").read_bytes()
    got = load_file(str(out / "first.safetensors"))
    expected = (x.float() * 0.8 + y.float() * (1.0 - 0.8)).bfloat16()
    assert torch.equal(got["w"].view(torch.int16), expected.view(torch.int16))
    assert got["step"].item() == 7
    got64 = load_file(str(out / "second.safetensors"))["w64"]
    assert torch.equal(got64, x64 * 0.8 + y64 * (1.0 - 0.8))


@pytest.mark.parametrize(("w", "bad_branch", "bad_value"), [
    (0.0, "hq", float("inf")),
    (1.0, "broad", -float("inf")),
    (0.5, "broad", float("nan")),
    (0.5, "hq", float("inf")),
])
def test_tiled_bf16_refuses_nonfinite_tail_without_publishing(tmp_path, w, bad_branch, bad_value):
    dirs = {}
    for branch in ("hq", "broad"):
        weight = torch.ones(2 * msm._BF16_TILE + 1, dtype=torch.bfloat16)
        if branch == bad_branch:
            weight[-1] = bad_value
        dirs[branch] = _sharded_model_dir(tmp_path, branch, {
            "first.safetensors": {"step": torch.tensor(7)},
            "last.safetensors": {"weight": weight},
        })
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="weight: non-finite values"):
        _invoke(dirs["hq"], dirs["broad"], out, w)
    assert not out.exists()
    assert not list(tmp_path.glob(".out.staging-*"))
