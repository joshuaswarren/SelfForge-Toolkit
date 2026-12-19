"""Tests for scripts/moe_soup_merge.py (shard-wise HF-dir implementation of the moe_soup recipe)."""
import json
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
