"""Exact storage and receipt parity for sparse curvature edits."""
from __future__ import annotations

import json

import numpy as np
import pytest
from safetensors import safe_open
from safetensors.numpy import save_file

from scripts import dwm_checkpoint as checkpoint

TARGETS = ("model.layers.13.mlp.down_proj.weight", "model.layers.21.self_attn.o_proj.weight")
KEEP = "model.layers.41.mlp.experts.0.up_proj.weight"
METADATA = {"format": "pt", "tag": "spaced header and exact tensor payloads"}


def fixture(root, *, torch_codec):
    root.mkdir()
    w = np.array([[1, 2, -3, 4], [2.5, -3, 4, 0.25], [-3, 0.5, -1.5, -6]], dtype=np.float32)
    tensors = {TARGETS[0]: w, TARGETS[1]: w * 1.25, KEEP: np.arange(33, dtype=np.uint8),
               "aux.empty": np.empty((0, 3), dtype=np.float16),
               "aux.scalar": np.asarray(np.float32(-0.0))}
    path = root / "model.safetensors"
    if torch_codec:
        torch = pytest.importorskip("torch")
        safe_pt = pytest.importorskip("safetensors.torch")
        tensors = {name: torch.from_numpy(value) for name, value in tensors.items()}
        tensors[TARGETS[0]] = tensors[TARGETS[0]].to(torch.bfloat16)
        tensors[TARGETS[1]] = tensors[TARGETS[1]].to(torch.float16)
        safe_pt.save_file(tensors, path, metadata=METADATA)
    else:
        tensors[TARGETS[1]] = tensors[TARGETS[1]].astype(np.float16)
        save_file(tensors, path, metadata=METADATA)
    (root / "directions.json").write_text(json.dumps({name: [1.0, -0.5, 0.25] for name in TARGETS}))
    (root / "hessian.json").write_text(json.dumps({name: [2.0, 0.5, 8.0, 1.0] for name in TARGETS}))
    return path


def bake(root, dest):
    return checkpoint.bake_checkpoint(root, dest, alpha=2, rho=1, cap_pct=1.5,
                                      norm_restore="row", layer_window=None,
                                      backend="numpy", directions_json=None, hessian_json=None)


@pytest.mark.parametrize("torch_codec", [False, True], ids=["numpy", "torch-bf16"])
def test_sparse_shard_matches_full_serialize_exactly(tmp_path, monkeypatch, torch_codec):
    source = fixture(tmp_path / "input", torch_codec=torch_codec)
    if not torch_codec:
        monkeypatch.setattr(checkpoint.dwm, "torch", None)
    base, streamed = tmp_path / "base", tmp_path / "streamed"
    with monkeypatch.context() as m:
        m.setattr(checkpoint, "_can_patch_safetensors", lambda *_args: False)
        before = bake(source.parent, base)

    api = checkpoint._safetensors()
    open_safetensor = api.safe_open
    reads = []

    class Tracked:
        def __init__(self, *args, **kwargs):
            self.context = open_safetensor(*args, **kwargs)

        def __enter__(self):
            self.shard = self.context.__enter__()
            return self

        def __exit__(self, *args):
            return self.context.__exit__(*args)

        def keys(self):
            return self.shard.keys()

        def get_tensor(self, name):
            reads.append(name)
            return self.shard.get_tensor(name)

    source_bytes = source.read_bytes()
    with monkeypatch.context() as m:
        m.setattr(api, "safe_open", Tracked)
        assert bake(source.parent, streamed) == before
    assert reads == list(TARGETS)
    assert before["changed_tensors"] == 2
    assert source.read_bytes() == source_bytes

    result = streamed / source.name
    data_start = 8 + int.from_bytes(source_bytes[:8], "little")
    result_bytes = result.read_bytes()
    assert result_bytes[:data_start] == source_bytes[:data_start]
    entries = json.loads(source_bytes[8:data_start])
    for name in entries.keys() - {"__metadata__", *TARGETS}:
        lo, hi = entries[name]["data_offsets"]
        span = slice(data_start + lo, data_start + hi)
        assert result_bytes[span] == source_bytes[span]

    codec = "torch" if torch_codec else "numpy"
    with safe_open(str(base / source.name), framework="pt" if torch_codec else "np") as old, \
            safe_open(str(result), framework="pt" if torch_codec else "np") as new:
        assert old.keys() == new.keys() and old.metadata() == new.metadata() == METADATA
        for name in (*TARGETS, KEEP):
            assert checkpoint._storage_bytes(old.get_tensor(name), codec) == checkpoint._storage_bytes(
                new.get_tensor(name), codec)


def test_second_edit_failure_does_not_publish_first(tmp_path, monkeypatch):
    source = fixture(tmp_path / "input", torch_codec=False)
    monkeypatch.setattr(checkpoint.dwm, "torch", None)
    monkeypatch.setattr(checkpoint, "_read_shard", lambda *_: pytest.fail("expected the sparse path"))
    original = source.read_bytes()
    (source.parent / "directions.json").write_text(json.dumps({TARGETS[0]: [1, 0, 0], TARGETS[1]: [1, 0]}))
    dest = tmp_path / "failed"
    with pytest.raises(ValueError, match="layer.*21.*direction must have shape"):
        bake(source.parent, dest)
    assert source.read_bytes() == original
    assert not dest.exists() and not list(tmp_path.glob(".curvature-dwm-*"))
