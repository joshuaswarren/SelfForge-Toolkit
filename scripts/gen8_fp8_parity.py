"""Compare paired M6 and Blackwell FP8 traces without executing either implementation."""
from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path

from quant_bilateral_codecs import BLOCK


def _shape(shape: list[int]) -> tuple[int, ...]:
    if (not isinstance(shape, list) or len(shape) not in (1, 2)
            or any(type(d) is not int or d <= 0 for d in shape) or shape[-1] % BLOCK):
        raise ValueError("invalid FP8 shape")
    return tuple(shape)


def _validate_scales(fmt: str, shape: tuple[int, ...], scales: bytes) -> None:
    blocks = math.prod(shape) // BLOCK
    if fmt == "mxfp8":
        if len(scales) != blocks or b"\xff" in scales:
            raise ValueError("invalid MXFP8 scales")
    elif fmt == "block_fp8":
        if len(shape) != 2 or shape[0] % BLOCK or len(scales) != 4 * (blocks // BLOCK):
            raise ValueError("invalid block FP8 tiles")
        if not all(math.isfinite(x) and x >= 0 for x, in struct.iter_unpack("<f", scales)):
            raise ValueError("invalid block FP8 scales")
    else:
        raise ValueError("expected mxfp8 or block_fp8")


def _payload(row: dict) -> tuple:
    shape = _shape(row["shape"])
    digest = row["input_sha256"]
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("expected a lowercase input_sha256")
    codes = bytes.fromhex(row["codes_hex"])
    if len(codes) != math.prod(shape) or b"\x7f" in codes or b"\xff" in codes:
        raise ValueError("invalid E4M3FN codes")
    scales = bytes.fromhex(row["scales_hex"])
    _validate_scales(row["format"], shape, scales)
    return digest, row["format"], shape, codes, scales


def _load(path: Path, device: str) -> dict[str, tuple]:
    cases = {}
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                task = row["task_id"].strip().lower()
                if not task or task in cases or row["device"].lower() != device:
                    raise ValueError(f"expected a unique {device} task_id")
                payload = _payload(row)
                del row["codes_hex"], row["scales_hex"]
                cases[task] = payload, row
            except (AttributeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{number}: {error}") from error
    if not cases:
        raise ValueError(f"{path}: no FP8 cases")
    return cases


def paired_rows(m6: Path, blackwell: Path) -> list[dict]:
    """Only admit complete pairs. Both sides' task text belongs to the holdout."""
    left, right = _load(m6, "m6"), _load(blackwell, "blackwell")
    if left.keys() != right.keys():
        raise ValueError("M6 and Blackwell FP8 task sets differ")
    for task in left:
        if left[task][0] != right[task][0]:
            raise ValueError(f"{task}: FP8 inputs, format, shape, codes or scales differ")
    return [row for cases in (left, right) for _, row in cases.values()]
