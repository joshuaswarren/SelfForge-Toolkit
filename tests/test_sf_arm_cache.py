"""Armed-GGUF staging cache: one rewrite per distinct edit, byte-identical."""
from __future__ import annotations

import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import sf_rewrite_backends as backends

gguf = pytest.importorskip("gguf")  # hard requirement in CI; guard local runs


def _write_gguf(tmp_path: Path, n_tensors: int = 3, width: int = 64):
    path = tmp_path / "base.gguf"
    rng = np.random.default_rng(5)
    writer = gguf.GGUFWriter(str(path), "toy")
    tensors = {}
    for i in range(n_tensors):
        name = f"blk.{i}.ffn_down.weight"
        w = rng.normal(0.0, 0.1, (width, width)).astype(np.float32)
        tensors[name] = w
        writer.add_tensor(name, w)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path, tensors


def _backend(path: Path, scratch: Path):
    """Backend without __init__: no llama_cpp import, fake runtime factory."""
    scratch.mkdir()
    seen = []

    class FakeRuntime:
        def close(self):
            pass

    def fake_llama(model_path, n_ctx, n_gpu_layers, verbose):
        seen.append(str(model_path))
        return FakeRuntime()

    b = backends.LlamaCppBackend.__new__(backends.LlamaCppBackend)
    b.gguf, b.llama = gguf, fake_llama
    b.path, b.gpu_layers, b.scratch = path, 0, scratch
    b.reader = gguf.GGUFReader(str(path))
    b.rows = {row.name: row for row in b.reader.tensors}
    b.arch = "toy"
    b.context = 2048
    b.runtime = None
    b._armed = OrderedDict()
    return b, seen


def _edit(tensors, name, value):
    return {name: torch.from_numpy(np.full(tensors[name].shape, value, np.float32))}


def test_arm_key_is_content_addressed(tmp_path):
    path, tensors = _write_gguf(tmp_path)
    name = next(iter(tensors))
    a = _edit(tensors, name, 0.5)
    b = _edit(tensors, name, 0.5)  # equal content, different objects
    assert backends.arm_key(path, a) == backends.arm_key(path, b)
    assert backends.arm_key(path, _edit(tensors, name, 0.6)) != backends.arm_key(path, a)
    other = next(n for n in tensors if n != name)
    assert backends.arm_key(path, _edit(tensors, other, 0.5)) != backends.arm_key(path, a)


def test_identical_edit_stages_once_and_reuses(tmp_path):
    path, tensors = _write_gguf(tmp_path)
    b, seen = _backend(path, tmp_path / "scratch")
    edit = _edit(tensors, next(iter(tensors)), 0.5)
    staged = []

    real_stage = b._stage
    b._stage = lambda p, r: (staged.append(p), real_stage(p, r))[1]

    p1 = b._staged_path(edit)
    p2 = b._staged_path(_edit(tensors, next(iter(tensors)), 0.5))  # same content
    assert p1 == p2 and len(staged) == 1
    fresh = tmp_path / "fresh.gguf"
    real_stage(fresh, edit)
    assert p1.read_bytes() == fresh.read_bytes()  # cached copy is exact


def test_distinct_edits_stage_distinct_files(tmp_path):
    path, tensors = _write_gguf(tmp_path)
    b, _ = _backend(path, tmp_path / "scratch")
    name = next(iter(tensors))
    p_a = b._staged_path(_edit(tensors, name, 0.1))
    p_b = b._staged_path(_edit(tensors, name, 0.9))
    assert p_a != p_b and p_a.exists() and p_b.exists()


def test_cache_is_lru_bounded(tmp_path):
    path, tensors = _write_gguf(tmp_path)
    b, _ = _backend(path, tmp_path / "scratch")
    name = next(iter(tensors))
    paths = [b._staged_path(_edit(tensors, name, float(v)))
             for v in range(backends.ARM_CACHE_LIMIT + 1)]
    assert not paths[0].exists()  # oldest evicted and deleted
    assert all(p.exists() for p in paths[1:])
    assert len(b._armed) == backends.ARM_CACHE_LIMIT
    # A hit refreshes recency: re-arming the newest key keeps it alive.
    b._staged_path(_edit(tensors, name, float(backends.ARM_CACHE_LIMIT)))
    b._staged_path(_edit(tensors, name, 99.0))
    assert len(b._armed) == backends.ARM_CACHE_LIMIT
    assert paths[-1].exists()


def test_arm_reuses_staged_path_across_calls(tmp_path):
    path, tensors = _write_gguf(tmp_path)
    b, seen = _backend(path, tmp_path / "scratch")
    edit = _edit(tensors, next(iter(tensors)), 0.5)
    with b.arm(edit):
        assert b.runtime is not None
    with b.arm(_edit(tensors, next(iter(tensors)), 0.5)):
        pass
    assert seen[0] == seen[1] != str(path)  # same staged file, not the base

    with b.arm({}):
        pass
    assert seen[2] == str(path)  # empty arm never stages


def test_arm_overlap_still_refused(tmp_path):
    path, tensors = _write_gguf(tmp_path)
    b, _ = _backend(path, tmp_path / "scratch")
    edit = _edit(tensors, next(iter(tensors)), 0.5)
    with b.arm(edit):
        with pytest.raises(backends.Refused, match="may not overlap"):
            with b.arm(edit):
                pass


def test_failed_stage_leaves_no_cache_entry(tmp_path):
    path, tensors = _write_gguf(tmp_path)
    b, _ = _backend(path, tmp_path / "scratch")
    name = next(iter(tensors))
    edit = _edit(tensors, name, 0.5)

    def boom(p, r):
        p.write_bytes(b"partial GGUF")
        raise OSError("disk full")

    b._stage = boom
    with pytest.raises(OSError, match="disk full"):
        b._staged_path(edit)
    assert not b._armed
    assert not list(b.scratch.iterdir())  # no half-staged file or directory survives
