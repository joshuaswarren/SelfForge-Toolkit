"""Checkpoint I/O and deployed-weight validation for the curvature-DWM bake."""
from __future__ import annotations

import importlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

if __package__:
    from . import dwm_curvature_lib as dwm
else:
    import dwm_curvature_lib as dwm

SCHEMA = "selfforge-curvature-dwm/1"
RECEIPT = "curvature_dwm_receipt.json"
INDEX = "model.safetensors.index.json"
_LAYER = re.compile(r"(?:^|\.)(?:layers?|blocks?|h)\.(\d+)(?=\.)")


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _not_json_number(value):
    raise ValueError(f"non-finite JSON number {value}")


def _json_object(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object,
                           parse_constant=_not_json_number)
        if not isinstance(value, dict):
            raise ValueError("expected a JSON object")
        return value
    except (ValueError, OSError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def _weight_path(base):
    if base.is_file() and (base.suffix in {".safetensors", ".npz"}
                           or base.name.endswith(".safetensors.index.json")):
        return base
    if not base.is_dir():
        raise ValueError(f"base model is not a checkpoint directory or weight file: {base}")
    if (base / INDEX).is_file():
        return base / INDEX
    candidates = sorted(p for p in base.iterdir() if p.suffix in {".safetensors", ".npz"}
                        and p.is_file())
    if len(candidates) != 1:
        raise ValueError(f"{base}: expected one weight file or a {INDEX} for sharded weights")
    return candidates[0]


def _safetensors():
    try:
        return importlib.import_module("safetensors")
    except ImportError as exc:
        raise ValueError("safetensors checkpoints require the safetensors package") from exc


def _shard_keys(path):
    if path.suffix == ".npz":
        try:
            with np.load(path, allow_pickle=False) as archive:
                names = archive.files
        except (AttributeError, BadZipFile, ValueError) as exc:
            raise ValueError(f"{path}: invalid NPZ checkpoint: {exc}") from exc
    else:
        # Key inventory does not decode payloads (including BF16/packed tensors).
        safe = _safetensors()
        try:
            with safe.safe_open(str(path), framework="np") as shard:
                names = shard.keys()
        except safe.SafetensorError as exc:
            raise ValueError(f"{path}: invalid safetensors checkpoint: {exc}") from exc
    if not names or len(set(names)) != len(names):
        raise ValueError(f"{path}: expected nonempty, unique tensor names")
    return set(names)


def _inventory(weights):
    if not weights.name.endswith(".safetensors.index.json"):
        return {Path(weights.name): _shard_keys(weights)}, None
    index = _json_object(weights)
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"{weights}: expected a nonempty weight_map")
    shards = {}
    for tensor, filename in weight_map.items():
        if not tensor or not isinstance(filename, str) or "\\" in filename:
            raise ValueError(f"{weights}: invalid tensor or shard in weight_map")
        rel = Path(filename)
        if rel.is_absolute() or ".." in rel.parts or rel.suffix != ".safetensors":
            raise ValueError(f"{weights}: invalid shard path {filename!r}")
        shards.setdefault(rel, set()).add(tensor)
    for rel, expected in shards.items():
        path = weights.parent / rel
        if not path.is_file():
            raise ValueError(f"{weights}: missing shard {rel}")
        actual = _shard_keys(path)
        if expected != actual:
            mismatch = sorted(expected ^ actual)
            raise ValueError(f"{weights}: weight_map disagrees with shard {rel}: {mismatch[:4]}")
    return shards, weights


def _calibration_path(root, explicit, name, alpha):
    if explicit is not None:
        return Path(explicit)
    path = root / name
    if path.is_file():
        return path
    if alpha:
        raise ValueError(f"nonzero alpha requires {name} next to the checkpoint or an explicit path")
    return None


def _selected(directions, hessians, inventory, window, alpha):
    selected = {}
    for name, raw in directions.items():
        if name not in inventory:
            raise ValueError(f"direction names an unknown tensor: {name}")
        match = _LAYER.search(name)
        if match is None or not name.endswith(".weight"):
            raise ValueError(f"direction must name a numbered layer weight: {name}")
        layer = int(match.group(1))
        # Keep the structural tap and head-tail exclusions even in a wide window.
        if not dwm.dwm_layer_allowed(layer, window=window or (0, layer)):
            continue
        if alpha and name not in hessians:
            raise ValueError(f"missing Hessian for {name}")
        selected[name] = (layer, raw, hessians.get(name))
    if alpha and not selected:
        raise ValueError("no calibrated layer weights in the requested window")
    return selected


def _parameter(name, value, *, positive=False):
    try:
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and value == 0):
            raise ValueError
    except (OverflowError, ValueError):
        bound = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be finite and {bound}") from None
    return float(value)


def _resolve_backend(backend, weights):
    if backend == "auto":
        if weights.suffix != ".npz" and dwm.torch is not None:
            backend = "torch"
        else:
            backend = "numpy"
    if backend not in {"numpy", "torch", "mlx"}:
        raise ValueError(f"unsupported backend {backend!r}")
    if backend == "torch" and dwm.torch is None:
        raise ValueError("the torch backend requires PyTorch")
    mlx = None
    if backend == "mlx":
        try:
            mlx = importlib.import_module("mlx.core")
        except (ImportError, OSError) as exc:
            raise ValueError("the mlx backend requires MLX") from exc
    # MLX does not expose float64. Use its checkpoint codec, not lower-precision math.
    codec = ("numpy" if weights.suffix == ".npz" else "mlx" if mlx is not None
             else "torch" if dwm.torch is not None else "numpy")
    return backend, codec, mlx


def _read_shard(path, codec, mlx):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            return {key: archive[key] for key in archive.files}, None
    if codec == "mlx":
        return mlx.load(str(path), return_metadata=True)
    framework = "pt" if codec == "torch" else "np"
    with _safetensors().safe_open(str(path), framework=framework, device="cpu") as shard:
        return {key: shard.get_tensor(key) for key in shard.keys()}, shard.metadata()


def _write_shard(path, tensors, metadata, codec, mlx):
    if path.suffix == ".npz":
        # Tensor names are arbitrary strings, including np.savez's argument names.
        with ZipFile(path, "w") as archive:
            for key, value in tensors.items():
                with archive.open(f"{key}.npy", "w", force_zip64=True) as entry:
                    np.lib.format.write_array(entry, value, allow_pickle=False)
    elif codec == "mlx":
        mlx.save_safetensors(str(path), tensors, metadata=metadata or {})
    else:
        impl = importlib.import_module(f"safetensors.{codec}")
        impl.save_file(tensors, str(path), metadata=metadata)


def _can_patch_safetensors(path, codec):
    return path.suffix == ".safetensors" and codec in {"numpy", "torch"} and sys.byteorder == "little"


def _storage_bytes(value, codec):
    if codec == "torch":
        # NumPy does not need to understand torch.bfloat16; expose its bytes
        # without widening to float32 or serializing the whole tensor.
        value = value.contiguous().view(dwm.torch.uint8).numpy()
    return memoryview(np.ascontiguousarray(value)).cast("B")


def _patch_safetensors(source, dest, targets, codec, edit):
    """Stage a byte copy, then materialize and replace only selected tensors.

    The safetensors reader validates the staged layout before we use the
    header's ranges. It maps storage on demand; the untouched payload never
    enters a tensor dict or a serializer. Both the original header and every
    unedited byte survive the bake. The caller publishes the stage atomically.
    """
    shutil.copyfile(source, dest)
    framework = "pt" if codec == "torch" else "np"
    with _safetensors().safe_open(str(dest), framework=framework, device="cpu") as shard, dest.open("r+b") as out:
        header_len = int.from_bytes(out.read(8), "little")
        header = json.loads(out.read(header_len), object_pairs_hook=_unique_object)
        data_start = 8 + header_len
        for name in targets:
            original = shard.get_tensor(name)
            replacement = edit(name, original)
            if replacement is not original:
                start, end = header[name]["data_offsets"]
                payload = _storage_bytes(replacement, codec)
                if (replacement.shape != original.shape or replacement.dtype != original.dtype
                        or payload.nbytes != end - start):
                    raise ValueError(f"{name}: replacement must fit the original tensor layout")
                out.seek(data_start + start)
                if out.write(payload) != payload.nbytes:
                    raise OSError(f"{name}: short write in staged checkpoint")
                del payload
            # Keep at most one edited tensor and its projection live.
            del original, replacement


def _fp64_codec(value, mlx):
    """Return a lossless FP64 read and an original-dtype write for dense floats."""
    if isinstance(value, np.ndarray) and value.dtype.kind == "f" and value.dtype.itemsize <= 8:
        return lambda src: src.astype(np.float64), lambda src: src.astype(value.dtype)
    torch = dwm.torch
    if torch is not None and isinstance(value, torch.Tensor) and value.dtype in {
        torch.float64, torch.float32, torch.float16, torch.bfloat16,
    }:
        return (lambda src: src.to(torch.float64).numpy(),
                lambda src: torch.from_numpy(np.ascontiguousarray(src)).to(dtype=value.dtype))
    if mlx is not None and value.dtype in {mlx.float32, mlx.float16, mlx.bfloat16}:
        return (lambda src: np.asarray(src.astype(mlx.float32)).astype(np.float64),
                lambda src: mlx.array(src.astype(np.float32)).astype(value.dtype))
    raise ValueError(f"target is not a supported dense floating-point weight ({value.dtype})")


def _numeric_array(raw, label):
    array = np.asarray(raw)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{label} must be a numeric array")
    array = array.astype(np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{label} must be finite")
    return array


def _basis_and_hessian(weight, raw_q, raw_h):
    q = _numeric_array(raw_q, "direction")
    if q.ndim == 1:
        q = q[:, None]
    if q.ndim != 2 or q.shape[0] != weight.shape[0] or not 0 < q.shape[1] <= q.shape[0]:
        raise ValueError("direction must have shape [d_out] or [d_out, rank]")
    # Scale first so LAPACK gets a well-scaled basis even for tiny/huge inputs.
    scale = np.max(np.abs(q))
    if scale == 0:
        raise ValueError("direction basis is zero")
    q, singulars, _ = np.linalg.svd(q / scale, full_matrices=False)
    if singulars[-1] <= np.finfo(np.float64).eps * max(q.shape) * singulars[0]:
        raise ValueError("direction basis is rank-deficient")

    h = _numeric_array(raw_h, "Hessian")
    size = weight.shape[1]
    if h.shape == (size,):
        diag = h
    elif h.shape == (size, size):
        if not np.allclose(h, h.T, rtol=1e-10, atol=1e-12):
            raise ValueError("dense Hessian must be symmetric")
        h = 0.5 * h + 0.5 * h.T
        diag = np.diag(h)
    else:
        raise ValueError("Hessian must have shape [d_in] or [d_in, d_in]")
    if np.any(diag < 0):
        raise ValueError("Hessian diagonal must be nonnegative")
    return q, h


def _numpy_step(w, q, h, rho):
    u = w.T @ q
    if not np.any(u):
        return np.zeros_like(w)

    # Q can be full rank even when W.T @ Q is not. Solve on the supported
    # input subspace before forming a Gram matrix; using U directly would
    # square its condition number. For U = P S V.T the constraint on the
    # update factors is F @ P = V @ S.
    p, s, vt = np.linalg.svd(u, full_matrices=False)
    keep = s > np.finfo(s.dtype).eps * max(u.shape) * s[0]
    p, svt = p[:, keep], s[keep, None] * vt[keep]

    diag = h if h.ndim == 1 else np.diag(h)
    damp = max(rho * float(diag.mean()), 1e-8)
    if not math.isfinite(damp):
        raise ValueError("Hessian damping is non-finite")
    if h.ndim == 1:
        z = p / (h + damp)[:, None]
    else:
        # Same damping retry schedule as dwm.solve_damped_cholesky.
        for mult in (1.0, 2.0, 4.0, 9.0):
            a = h.copy()
            a.flat[::len(a) + 1] += damp * mult
            try:
                chol = np.linalg.cholesky(a)
                break
            except np.linalg.LinAlgError:
                continue
        else:
            raise ValueError("FP64 Cholesky failed for Hessian")
        z = np.linalg.solve(chol.T, np.linalg.solve(chol, p))
    correction = np.linalg.solve((p.T @ z).T, svt).T
    return q @ (correction @ z.T)


def _step(w, q, h, rho, backend):
    if backend != "torch":
        return _numpy_step(w, q, h, rho)
    torch = dwm.torch
    wt, qt, ht = (torch.from_numpy(np.ascontiguousarray(a)) for a in (w, q, h))
    _, factors = dwm._torch_curvature_factors(wt, qt, ht, rho)
    return (qt @ factors).numpy()


def _weight_update(src, raw_q, raw_h, *, alpha, rho, cap_pct, norm_restore, backend, mlx):
    to_fp64, from_fp64 = _fp64_codec(src, mlx)
    w = to_fp64(src)
    if w.ndim != 2 or not all(w.shape) or not np.isfinite(w).all():
        raise ValueError("target weight must be a finite nonempty matrix")
    q, h = _basis_and_hessian(w, raw_q, raw_h)
    step = _step(w, q, h, rho, backend)
    wfro = float(np.linalg.norm(w))
    step_pct = 100 * float(np.linalg.norm(step)) / max(wfro, np.finfo(np.float64).tiny)
    uncapped = alpha * step_pct
    if not all(map(math.isfinite, (wfro, uncapped))):
        raise ValueError("non-finite curvature update")
    effective = cap_pct / step_pct if cap_pct and uncapped > cap_pct else alpha
    row_norm = np.linalg.norm(w, axis=1, keepdims=True) if norm_restore == "row" else None

    def trial(amount):
        with np.errstate(over="ignore", invalid="ignore"):
            candidate = w - amount * step
            if row_norm is not None:
                new_norm = np.linalg.norm(candidate, axis=1, keepdims=True)
                candidate = np.where(new_norm > 0,
                                     candidate * np.divide(row_norm, new_norm, out=np.zeros_like(row_norm),
                                                           where=new_norm > 0), w)
            encoded = from_fp64(candidate)
            pct = 100 * float(np.linalg.norm(to_fp64(encoded) - w)) / max(wfro, np.finfo(np.float64).tiny)
        return encoded, pct

    result, deployed = trial(effective)
    if cap_pct and (not math.isfinite(deployed) or deployed > cap_pct):
        # Row restoration and the final dtype cast can move the deployed delta
        # beyond the FP64 pre-cast cap. Only retain candidates checked in storage dtype.
        lo, hi = 0.0, effective
        result, deployed = src, 0.0
        for _ in range(16):
            mid = (lo + hi) / 2
            candidate, pct = trial(mid)
            if math.isfinite(pct) and pct <= cap_pct:
                result, deployed, lo = candidate, pct, mid
            else:
                hi = mid
        effective = lo
    if not math.isfinite(deployed):
        raise ValueError("curvature update is not representable in the source dtype")
    return result, {
        "shape": list(w.shape), "dtype": str(src.dtype), "alpha_eff": effective,
        "capped": effective < alpha, "uncapped_fro_pct": uncapped, "deployed_fro_pct": deployed,
        "changed": deployed != 0,
    }


def _metadata(root, excluded):
    for path in sorted(root.iterdir()):
        name = path.name
        if path in excluded or not path.is_file():
            continue
        if (name == "config.json" or name.endswith("_config.json")
                or name in {"added_tokens.json", "special_tokens_map.json", "merges.txt",
                            "chat_template.jinja", "chat_template.json", "spiece.model", "tekken.json"}
                or name.startswith(("tokenizer.", "vocab.", "sentencepiece."))):
            yield path


def _check_destination(output):
    if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise ValueError(f"output must be new or an empty directory: {output}")


def bake_checkpoint(base_model, output, *, alpha, rho, cap_pct, norm_restore, layer_window,
                    backend, directions_json, hessian_json):
    alpha = _parameter("alpha", alpha)
    rho = _parameter("rho", rho, positive=True)
    cap_pct = _parameter("cap_pct", cap_pct)
    if norm_restore not in {"none", "row"}:
        raise ValueError("norm_restore must be none or row")
    if layer_window is not None and (not isinstance(layer_window, (tuple, list)) or len(layer_window) != 2
                                     or any(type(i) is not int for i in layer_window)
                                     or not 0 <= layer_window[0] <= layer_window[1]):
        raise ValueError("layer_window must be an inclusive nonnegative START:END")

    base, output = Path(base_model).absolute(), Path(output).absolute()
    weights = _weight_path(base)
    _check_destination(output)
    shards, index = _inventory(weights)
    backend, codec, mlx = _resolve_backend(backend, weights)
    root = weights.parent
    q_file = _calibration_path(root, directions_json, "directions.json", alpha)
    h_file = _calibration_path(root, hessian_json, "hessian.json", alpha)
    directions = _json_object(q_file) if q_file is not None else {}
    hessians = _json_object(h_file) if h_file is not None else {}
    selected = _selected(directions, hessians, set().union(*shards.values()), layer_window, alpha)
    options = dict(alpha=alpha, rho=rho, cap_pct=cap_pct, norm_restore=norm_restore,
                   backend=backend, mlx=mlx)
    report = {
        "schema": SCHEMA, "base_model": str(base), "format": "npz" if weights.suffix == ".npz" else "safetensors",
        "backend": backend, "codec": codec, "solver": "torch-fp64" if backend == "torch" else "numpy-fp64",
        "alpha": alpha, "rho": rho, "cap_pct": cap_pct, "norm_restore": norm_restore,
        "layer_window": list(layer_window) if layer_window is not None else None,
        "directions_json": str(q_file) if q_file is not None else None,
        "hessian_json": str(h_file) if h_file is not None else None,
        "weights": sorted(p.as_posix() for p in shards), "index": index.name if index else None,
        "metadata_files": [], "tensors": {},
    }

    def edit(name, weight):
        layer, q, h = selected[name]
        try:
            replacement, receipt = _weight_update(weight, q, h, **options)
        except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
            raise ValueError(f"{name}: {exc}") from exc
        report["tensors"][name] = {"layer": layer, **receipt}
        return replacement

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".curvature-dwm-", dir=output.parent) as temp:
        stage = Path(temp) / "checkpoint"
        stage.mkdir()
        for rel, names in sorted(shards.items()):
            source, dest = root / rel, stage / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            targets = sorted(names & selected.keys()) if alpha else []
            if not targets:
                shutil.copyfile(source, dest)
                continue
            if _can_patch_safetensors(source, codec):
                _patch_safetensors(source, dest, targets, codec, edit)
            else:
                tensors, metadata = _read_shard(source, codec, mlx)
                for name in targets:
                    tensors[name] = edit(name, tensors[name])
                _write_shard(dest, tensors, metadata, codec, mlx)
                del tensors
        if index is not None:
            shutil.copyfile(index, stage / index.name)
        # Inventory is authoritative: a tokenizer-like basename must not
        # let the metadata pass overwrite a baked shard with its source.
        weight_paths = {root / rel for rel in shards}
        for path in _metadata(root, weight_paths | {index, q_file, h_file}):
            shutil.copyfile(path, stage / path.name)
            report["metadata_files"].append(path.name)
        report["changed_tensors"] = sum(entry["changed"] for entry in report["tensors"].values())
        (stage / RECEIPT).write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                                     encoding="utf-8")
        _check_destination(output)
        os.replace(stage, output)
    return report
