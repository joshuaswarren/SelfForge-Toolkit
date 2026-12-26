"""Small offline fixtures for the runnable curvature-DWM checkpoint driver."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from safetensors import safe_open
from safetensors.numpy import load_file, save_file

from scripts import dwm_curvature_lib as dwm

CLI = Path(__file__).resolve().parents[1] / "scripts" / "bake_curvature_dwm.py"
TARGET = "model.layers.13.self_attn.o_proj.weight"
NEXT = "model.layers.14.mlp.down_proj.weight"
TAP = "model.layers.49.self_attn.o_proj.weight"
WEIGHT = np.array([[1, 2, 4], [2, -1, 3], [-2, 4, 1]], dtype=np.float32)
Q = [2.0, 1.0, 0.0]
H = [[8.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 0.1]]


def _write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _calibrate(base, qs=None, hs=None):
    return (_write(base / "directions.json", {TARGET: Q} if qs is None else qs),
            _write(base / "hessian.json", {TARGET: H} if hs is None else hs))


def _run(base, out, *args):
    return subprocess.run([sys.executable, str(CLI), "--base-model", str(base), "--output", str(out), *args],
                          capture_output=True, text=True, timeout=55)


def _receipt(out):
    return json.loads((out / "curvature_dwm_receipt.json").read_text(encoding="utf-8"))


def _pct(original, baked):
    original, baked = original.astype(np.float64), baked.astype(np.float64)
    return 100 * np.linalg.norm(baked - original) / np.linalg.norm(original)


@pytest.fixture
def model(tmp_path):
    root = tmp_path / "input"
    root.mkdir()
    save_file({TARGET: WEIGHT, NEXT: WEIGHT.copy(), TAP: WEIGHT.copy(),
               "lm_head.weight": WEIGHT.copy(), "packed": np.array([0, 254, 1], dtype=np.uint8)},
              root / "model.safetensors", metadata={"format": "pt", "fixture": "preserve me"})
    _write(root / "config.json", {"model_type": "fixture", "num_hidden_layers": 52})
    _write(root / "tokenizer.json", {"vocab": {"hi": 0}})
    _write(root / "tokenizer_config.json", {"name": "fixture"})
    _calibrate(root)
    return root


def test_single_checkpoint_cli_default_calibration_cap_and_metadata(model, tmp_path):
    out = tmp_path / "output"
    out.mkdir()  # the wrapper may prepare an empty destination
    ran = _run(model, out)
    assert ran.returncode == 0, ran.stderr
    original = load_file(model / "model.safetensors")
    baked = load_file(out / "model.safetensors")
    assert set(baked) == set(original)
    assert 6.9 < _pct(original[TARGET], baked[TARGET]) <= 7.0
    for name in original.keys() - {TARGET}:
        assert baked[name].dtype == original[name].dtype
        assert baked[name].tobytes() == original[name].tobytes()
    with safe_open(str(out / "model.safetensors"), framework="np") as weights:
        assert weights.metadata() == {"format": "pt", "fixture": "preserve me"}
    report = _receipt(out)
    assert report["schema"] == "selfforge-curvature-dwm/1"
    assert (report["alpha"], report["rho"], report["cap_pct"], report["norm_restore"]) == (2, 10, 7, "none")
    assert report["changed_tensors"] == 1
    assert set(report["tensors"]) == {TARGET}
    assert report["tensors"][TARGET]["capped"]
    assert report["tensors"][TARGET]["deployed_fro_pct"] == pytest.approx(_pct(original[TARGET], baked[TARGET]))
    assert report["metadata_files"] == ["config.json", "tokenizer.json", "tokenizer_config.json"]
    for name in report["metadata_files"]:
        assert (out / name).read_bytes() == (model / name).read_bytes()
    assert (model / "model.safetensors").is_file() and not (model / "curvature_dwm_receipt.json").exists()
    assert not (out / "directions.json").exists()


def test_sharded_cli_preserves_index_unedited_shard_and_tap(tmp_path):
    root = tmp_path / "sharded"
    root.mkdir()
    out = tmp_path / "output"
    a, b = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    save_file({TARGET: WEIGHT, NEXT: WEIGHT.copy()}, root / a, metadata={"format": "pt"})
    save_file({TAP: WEIGHT}, root / b)
    index = _write(root / "model.safetensors.index.json", {
        "weight_map": {TARGET: a, NEXT: a, TAP: b}, "metadata": {"total_size": 3 * WEIGHT.nbytes},
    })
    q = _write(tmp_path / "named-dirs.json", {TARGET: Q, NEXT: Q, TAP: Q})
    h = _write(tmp_path / "named-hessians.json", {TARGET: [8, 2, 0.1], NEXT: H, TAP: H})
    ran = _run(index, out, "--directions-json", str(q), "--hessian-json", str(h), "--layer-window", "13:13",
               "--backend", "numpy", "--alpha", "2.5", "--rho", "2", "--norm-restore", "row", "--cap-pct", "3")
    assert ran.returncode == 0, ran.stderr
    report = _receipt(out)
    assert report["layer_window"] == [13, 13] and report["norm_restore"] == "row"
    assert report["backend"] == "numpy" and report["solver"] == "numpy-fp64"
    assert report["weights"] == [a, b] and report["index"] == index.name
    assert (out / index.name).read_bytes() == index.read_bytes()
    assert (out / b).read_bytes() == (root / b).read_bytes()
    baked = load_file(out / a)
    np.testing.assert_array_equal(baked[NEXT], WEIGHT)
    assert 0 < _pct(WEIGHT, baked[TARGET]) <= 3
    np.testing.assert_allclose(np.linalg.norm(baked[TARGET], axis=1), np.linalg.norm(WEIGHT, axis=1), rtol=2e-7)


def test_npz_numpy_uses_full_hessian_and_keeps_protected_layer(tmp_path, model):
    root = tmp_path / "npz"
    root.mkdir()
    base = root / "model.npz"
    np.savez(base, **{TARGET: WEIGHT.astype(np.float64), TAP: WEIGHT, "packed": np.arange(6, dtype=np.int16)})
    _calibrate(root, {TARGET: Q, TAP: Q}, {TARGET: H, TAP: H})
    out = tmp_path / "output"
    assert dwm.run_curvature_dwm is dwm.abliterate_checkpoint
    report = dwm.run_curvature_dwm(base, out, alpha=0.75, rho=0.5, cap_pct=0, backend="numpy", layer_window=(0, 60))
    assert set(report["tensors"]) == {TARGET}
    tensor = np.asarray(WEIGHT, dtype=np.float64)
    q = np.asarray(Q)[:, None] / np.linalg.norm(Q)
    h = np.asarray(H)
    u = tensor.T @ q
    z = np.linalg.solve(h + 0.5 * np.mean(np.diag(h)) * np.eye(3), u)
    expected = tensor - 0.75 * q @ ((u.T @ u) / (u.T @ z)) @ z.T
    with np.load(out / base.name, allow_pickle=False) as baked:
        np.testing.assert_allclose(baked[TARGET], expected, rtol=1e-14, atol=1e-14)
        np.testing.assert_array_equal(baked[TAP], WEIGHT)
        np.testing.assert_array_equal(baked["packed"], np.arange(6, dtype=np.int16))
    if dwm.torch is not None:
        torch_report = dwm.abliterate_checkpoint(base, tmp_path / "torch_npz", alpha=0.75, rho=0.5, cap_pct=0,
                                                 backend="torch")
        assert torch_report["solver"] == "torch-fp64"
        with np.load(tmp_path / "torch_npz" / base.name, allow_pickle=False) as baked:
            np.testing.assert_allclose(baked[TARGET], expected, rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("dense", [False, True], ids=["diagonal", "dense"])
@pytest.mark.parametrize("epsilon", [0.0, 1e-10], ids=["dependent", "nearly-dependent"])
def test_bake_solves_on_projected_input_span(tmp_path, backend, dense, epsilon):
    if backend == "torch":
        pytest.importorskip("torch")
    # Q itself has full rank. Its projections onto the input space are
    # identical when epsilon=0, and resolvable in FP64 (but not in U's
    # normal equations) when epsilon is small but nonzero.
    weight = np.array([[1.0, 1.0, 0.0], [1 + epsilon, 1 - epsilon, 0.0], [0.0, 2.0, 3.0]])
    q = np.eye(3)[:, :2]
    h = np.array([[8.0, 1.0, 2.0], [1.0, 2.0, 0.5], [2.0, 0.5, 3.0]])
    if not dense:
        h = np.diag(np.diag(h))
    source = tmp_path / "model.npz"
    output = tmp_path / "output"
    np.savez(source, **{TARGET: weight})
    _calibrate(tmp_path, {TARGET: q.tolist()}, {TARGET: (h if dense else np.diag(h)).tolist()})

    alpha, rho = 0.5, 0.75
    report = dwm.abliterate_checkpoint(source, output, backend=backend, alpha=alpha, rho=rho, cap_pct=0)
    with np.load(output / source.name, allow_pickle=False) as baked:
        result = baked[TARGET]

    # The input span is known from the fixture, independently of the SVD.
    # The minimum-curvature objective has solution Z.T left-multiplied by
    # the factor that matches the prescribed change on that span.
    p = np.eye(3)[:, :2] if epsilon else np.array([[1.0], [1.0], [0.0]]) / np.sqrt(2)
    metric = h + rho * np.diag(h).mean() * np.eye(3)
    z = np.linalg.solve(metric, p)
    expected = weight[:2] - alpha * (weight[:2] @ p) @ np.linalg.solve(p.T @ z, z.T)
    np.testing.assert_allclose(result[:2], expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(result[:2] @ p, (1 - alpha) * weight[:2] @ p, atol=1e-12, rtol=1e-12)
    np.testing.assert_array_equal(result[2], weight[2])
    assert report["changed_tensors"] == 1
    assert report["tensors"][TARGET]["deployed_fro_pct"] == pytest.approx(_pct(weight, result))


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_bake_with_zero_projected_span_is_unchanged(tmp_path, backend):
    if backend == "torch":
        pytest.importorskip("torch")
    weight = np.zeros((3, 3))
    weight[2] = [2.0, 4.0, 1.0]
    source = tmp_path / "model.npz"
    output = tmp_path / "output"
    np.savez(source, **{TARGET: weight})
    _calibrate(tmp_path, {TARGET: np.eye(3)[:, :2].tolist()})
    report = dwm.abliterate_checkpoint(source, output, backend=backend, cap_pct=0)
    with np.load(output / source.name, allow_pickle=False) as baked:
        assert baked[TARGET].tobytes() == weight.tobytes()
    assert report["changed_tensors"] == 0
    assert report["tensors"][TARGET]["deployed_fro_pct"] == 0


def test_bf16_cap_is_checked_after_row_restore_and_cast(model, tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file as load_pt, save_file as save_pt

    source = torch.from_numpy(WEIGHT).to(torch.bfloat16)
    save_pt({TARGET: source, NEXT: source.clone()}, model / "model.safetensors")
    out = tmp_path / "output"
    report = dwm.abliterate_checkpoint(model, out, norm_restore="row", cap_pct=1.1, backend="torch")
    tensors = load_pt(out / "model.safetensors")
    assert tensors[TARGET].dtype == torch.bfloat16 and torch.equal(tensors[NEXT], source)
    pct = _pct(source.double().numpy(), tensors[TARGET].double().numpy())
    assert 0 < pct <= 1.1
    assert report["tensors"][TARGET]["deployed_fro_pct"] == pytest.approx(pct)


@pytest.mark.parametrize(("kwargs", "diagnostic"), [
    ({"alpha": float("nan")}, "alpha"), ({"alpha": -1}, "alpha"),
    ({"rho": 0}, "rho"), ({"cap_pct": float("inf")}, "cap_pct"),
    ({"norm_restore": "bad"}, "norm_restore"), ({"backend": "bad"}, "backend"),
    ({"layer_window": (1, 0)}, "layer_window"), ({"layer_window": (True, 5)}, "layer_window"),
])
def test_invalid_api_arguments_leave_no_output(model, tmp_path, kwargs, diagnostic):
    output = tmp_path / "output"
    with pytest.raises(ValueError, match=diagnostic):
        dwm.abliterate_checkpoint(model, output, **kwargs)
    assert not output.exists()


@pytest.mark.parametrize(("args", "diagnostic"), [
    (("--alpha", "nan"), "alpha"), (("--layer-window", "9:4"), "START:END"),
    (("--backend", "invalid"), "invalid choice"),
])
def test_invalid_cli_does_not_publish(model, tmp_path, args, diagnostic):
    out = tmp_path / "output"
    ran = _run(model, out, *args)
    assert ran.returncode != 0 and diagnostic in ran.stderr and not out.exists()


def test_missing_checkpoint_and_missing_calibration_are_distinct(model, tmp_path):
    out = tmp_path / "output"
    ran = _run(tmp_path / "missing", out)
    assert ran.returncode != 0 and "base model" in ran.stderr and not out.exists()
    (model / "directions.json").unlink()
    with pytest.raises(ValueError, match="nonzero alpha requires directions.json"):
        dwm.abliterate_checkpoint(model, out)
    assert not out.exists()


def test_alpha_zero_copies_bytes_without_calibration(model, tmp_path):
    (model / "directions.json").unlink()
    (model / "hessian.json").unlink()
    out = tmp_path / "output"
    report = dwm.abliterate_checkpoint(model, out, alpha=0)
    assert report["tensors"] == {} and report["changed_tensors"] == 0
    assert (out / "model.safetensors").read_bytes() == (model / "model.safetensors").read_bytes()


@pytest.mark.parametrize(("q", "h", "diagnostic"), [
    ([1, 0], H, "direction must have shape"),
    ([[1, 2], [0, 0], [0, 0]], H, "rank-deficient"),
    (Q, [1, 2], "Hessian must have shape"),
    (Q, [1, -2, 2], "diagonal must be nonnegative"),
    (Q, [[1, 2, 3], [0, 1, 4], [0, 0, 1]], "must be symmetric"),
    (Q, [1, float("inf"), 2], "non-finite JSON number"),
])
def test_bad_calibration_rolls_back(model, tmp_path, q, h, diagnostic):
    _calibrate(model, {TARGET: q}, {TARGET: h})
    out = tmp_path / "output"
    out.mkdir()
    with pytest.raises(ValueError, match=diagnostic):
        dwm.abliterate_checkpoint(model, out)
    assert not list(out.iterdir()) and not list(tmp_path.glob(".curvature-dwm-*"))


def test_index_disagreement_and_missing_shards_fail_closed(model, tmp_path):
    out = tmp_path / "output"
    index = model / "model.safetensors.index.json"
    _write(index, {"weight_map": {TARGET: "missing.safetensors"}})
    with pytest.raises(ValueError, match="missing shard"):
        dwm.abliterate_checkpoint(model, out)
    _write(index, {"weight_map": {TARGET: "model.safetensors"}})
    with pytest.raises(ValueError, match="disagrees with shard"):
        dwm.abliterate_checkpoint(model, out)
    assert not out.exists()


def test_preexisting_output_never_changes(model, tmp_path):
    out = tmp_path / "output"
    out.mkdir()
    sentinel = out / "config.json"
    sentinel.write_bytes(b"existing")
    with pytest.raises(ValueError, match="output must be new or an empty directory"):
        dwm.abliterate_checkpoint(model, out)
    assert sentinel.read_bytes() == b"existing" and sorted(out.iterdir()) == [sentinel]
