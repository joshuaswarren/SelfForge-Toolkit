"""Checkpoint artifacts take precedence over tokenizer metadata filename rules."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from safetensors import safe_open
from safetensors.numpy import load_file, save_file

from scripts.dwm_curvature_lib import abliterate_checkpoint

CLI = Path(__file__).resolve().parents[1] / "scripts" / "bake_curvature_dwm.py"
TARGET = "model.layers.13.self_attn.o_proj.weight"
PASSTHROUGH = "model.layers.49.self_attn.o_proj.weight"
WEIGHT = np.array([[1, 2], [3, 4]], dtype=np.float32)


def _write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def _fixture(root):
    root.mkdir()
    _write_json(root / "config.json", {"model_type": "fixture"})
    _write_json(root / "tokenizer.json", {"vocab": {"toy": 0}})
    _write_json(root / "directions.json", {TARGET: [1, 0]})
    _write_json(root / "hessian.json", {TARGET: [2, 1]})


def _assert_deployed_update(report, baked):
    pct = 100 * np.linalg.norm(baked.astype(np.float64) - WEIGHT) / np.linalg.norm(WEIGHT.astype(np.float64))
    assert 0 < pct <= 7.0
    assert report["changed_tensors"] == 1
    assert report["tensors"][TARGET]["deployed_fro_pct"] == pytest.approx(pct)


@pytest.mark.parametrize("filename", ["tokenizer.weights.npz", "vocab.weights.safetensors"])
def test_single_checkpoint_is_not_overwritten_by_the_metadata_pass(tmp_path, filename):
    root = tmp_path / "base"
    out = tmp_path / "output"
    _fixture(root)
    weights = root / filename
    if weights.suffix == ".npz":
        np.savez(weights, **{TARGET: WEIGHT})
    else:
        save_file({TARGET: WEIGHT}, weights)
    original = weights.read_bytes()

    report = abliterate_checkpoint(weights, out, backend="numpy")
    if weights.suffix == ".npz":
        with np.load(out / filename, allow_pickle=False) as archive:
            baked = archive[TARGET]
    else:
        baked = load_file(out / filename)[TARGET]

    _assert_deployed_update(report, baked)
    assert report["weights"] == [filename]
    assert report["metadata_files"] == ["config.json", "tokenizer.json"]
    assert (out / "tokenizer.json").read_bytes() == (root / "tokenizer.json").read_bytes()
    assert weights.read_bytes() == original


def test_sharded_cli_keeps_published_update_and_excludes_index_from_metadata(tmp_path):
    root = tmp_path / "base"
    out = tmp_path / "output"
    _fixture(root)
    first, second = "tokenizer.00001.safetensors", "sentencepiece.00002.safetensors"
    save_file({TARGET: WEIGHT}, root / first, metadata={"format": "pt", "note": "fixture"})
    save_file({PASSTHROUGH: WEIGHT}, root / second)
    index = root / "tokenizer.safetensors.index.json"
    _write_json(index, {"weight_map": {TARGET: first, PASSTHROUGH: second}})

    proc = subprocess.run(
        [sys.executable, str(CLI), "--base-model", str(index), "--output", str(out), "--backend", "numpy"],
        capture_output=True, text=True, check=False, timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads((out / "curvature_dwm_receipt.json").read_text(encoding="utf-8"))
    _assert_deployed_update(report, load_file(out / first)[TARGET])
    assert report["weights"] == sorted([first, second])
    assert report["index"] == index.name
    assert report["metadata_files"] == ["config.json", "tokenizer.json"]
    assert (out / index.name).read_bytes() == index.read_bytes()
    assert (out / second).read_bytes() == (root / second).read_bytes()
    assert (out / "config.json").read_bytes() == (root / "config.json").read_bytes()
    with safe_open(str(out / first), framework="np") as baked_shard:
        assert baked_shard.metadata() == {"format": "pt", "note": "fixture"}
