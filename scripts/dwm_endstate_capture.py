"""Capture named DWM tensors, including raw MLX packed weights and scales.

Pass the same stable tensor names before and after a bake, including auxiliary
scale tensors and all scopes that should be preserved. Quantized tensors are
never dequantized. Only one device tensor is copied to the host at a time.
"""
from __future__ import annotations

import hashlib
import importlib
import json
from collections.abc import Collection, Mapping
from pathlib import Path

import numpy as np


def capture_end_state(tensors: Mapping, *, mlx_core=None) -> dict:
    """Snapshot a flat name→array mapping; NumPy arrays need no MLX install.

    For MLX models with nested parameter trees, pass
    ``dict(mlx.utils.tree_flatten(model.parameters()))``. The byte view avoids
    conversion of BF16 or other dtypes that NumPy cannot represent directly.
    ``mlx_core`` is an optional backend injection for the offline fixture.
    """
    if not tensors:
        raise ValueError("no tensors to capture")
    manifest = {}
    for name, value in sorted(tensors.items()):
        if not isinstance(name, str) or not name:
            raise ValueError("tensor names must be nonempty strings")
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject or value.dtype.fields:
                raise ValueError(f"unsupported dtype for tensor {name!r}")
            raw = np.ascontiguousarray(value.reshape(-1)).view(np.uint8)
        else:
            if mlx_core is None:
                mlx_core = importlib.import_module("mlx.core")
            raw_tensor = mlx_core.contiguous(value.reshape(-1)).view(mlx_core.uint8)
            mlx_core.eval(raw_tensor)
            raw = np.asarray(raw_tensor)
            if raw.dtype != np.uint8 or raw.ndim != 1:
                raise ValueError(f"MLX returned an invalid byte view for {name!r}")
        manifest[name] = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "nbytes": raw.nbytes,
        }
    return {"schema": 1, "tensors": manifest}


def save_end_state(report: dict, path: Path | str) -> None:
    Path(path).write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def assert_preserved(before: dict, after: dict, preserved: Collection[str]) -> dict:
    """Reject changes to bytes *or* descriptor, including missing tensors."""
    names = set(preserved)
    if not names:
        raise ValueError("no preserved tensor names supplied")
    if before.get("schema") != 1 or after.get("schema") != 1:
        raise ValueError("unsupported end-state schema")
    b, a = before["tensors"], after["tensors"]
    missing = sorted(names - (b.keys() & a.keys()))
    drifted = sorted(name for name in names & b.keys() & a.keys() if b[name] != a[name])
    if missing or drifted:
        raise ValueError(f"DWM end-state preservation failed: missing={missing[:8]}, drifted={drifted[:8]}")
    return {"verified": len(names)}
