"""Pure-NumPy HTTP byte-range tensor diffing, spectral surgery forensics, and thin-QR LoRA SVD.

Builds on ``selfforge.tensor_xray``'s strict HTTP 206 Range contract (zero
fallback to full GETs) and adds:

1. Pure-NumPy Safetensors dtype decoding (``F64``, ``F32``, ``F16``, ``BF16``,
   ``F8_E4M3`` with optional float or UE8M0 block scales, ``F8_E5M2``, and
   integer/bool types) with zero PyTorch or C-extension dependency.
2. Coalesced byte-range fetching for selected anchor tensors (or bounded row
   slices): spans within 64 KiB of each other are merged into one request, so
   bytes between two nearby selected tensors may also be fetched. Works across
   remote Hugging Face revisions (single-file or sharded via
   ``model.safetensors.index.json``) and local ``.safetensors`` files via
   ``seek()``.
3. Exact smaller-dimension Gram SVD spectrum analysis, Baik-Ben Arous-Peche
   (BBP) spike detection, closed-form orthogonal-projection surgery recovery
   (``alpha_hat``, ``r2_projection``), and 5-class provenance classification.
4. Exact thin-QR PEFT LoRA singular spectra (``svd(scale * B @ A)`` in
   ``O(r^2 (m + n))`` without materializing dense ``[m, n]`` matrices).

Adapts the pure-NumPy spectral forensics, FP8 codecs, surgery operator
decomposition, and thin-QR LoRA SVD designs from tensor-xray
(jacksonjp0311-gif/tensor-xray, MIT License).
Report schema: ``selfforge/tensor-xray-diff/v1``.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import http.client
import json
import math
import re
import struct
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import tensor_xray as tx

SCHEMA = "selfforge/tensor-xray-diff/v1"
DEFAULT_MAX_TENSOR_BYTES = 32 << 20
DEFAULT_MAX_TOTAL_BYTES = 128 << 20
DEFAULT_COALESCE_GAP = 64 << 10

_ANCHOR_PROJECTION_TOKENS = (
    "o_proj", "down_proj", "q_proj", "v_proj", "k_proj", "gate_proj", "up_proj",
    "c_proj", "c_fc", "wo", "w2", "fc2", "out_proj",
)
_SCALE_SUFFIXES = (".weight_scale_inv", ".scale_inv", ".weight_scale", ".scales")
_LAYER_PATTERNS = (
    re.compile(r"(?:^|\.)layers\.(\d+)\."),
    re.compile(r"(?:^|\.)h\.(\d+)\."),
    re.compile(r"(?:^|\.)blocks\.(\d+)\."),
)

_NUMPY_DTYPE_MAP = {
    "F64": "<f8",
    "F32": "<f4",
    "F16": "<f2",
    "I64": "<i8",
    "I32": "<i4",
    "I16": "<i2",
    "I8": "<i1",
    "U64": "<u8",
    "U32": "<u4",
    "U16": "<u2",
    "U8": "<u1",
    "BOOL": "?",
}


# ---------------------------------------------------------------------------
# Pure-NumPy Safetensors dtype codecs
# ---------------------------------------------------------------------------

def _build_e4m3fn_codebook() -> np.ndarray:
    vals = np.empty(256, dtype=np.float32)
    for code in range(256):
        sign = np.float32(-1.0 if (code & 0x80) else 1.0)
        exp = (code >> 3) & 0x0F
        mant = code & 0x07
        if exp == 0:
            mag = np.float32(mant) * np.float32(2.0 ** -9)
        elif exp == 0x0F and mant == 0x07:
            mag = np.float32(np.nan)
        else:
            mag = np.float32(1.0 + mant / 8.0) * np.float32(2.0 ** (exp - 7))
        vals[code] = sign * mag
    return vals


def _build_e5m2_codebook() -> np.ndarray:
    vals = np.empty(256, dtype=np.float32)
    for code in range(256):
        sign = np.float32(-1.0 if (code & 0x80) else 1.0)
        exp = (code >> 2) & 0x1F
        mant = code & 0x03
        if exp == 0:
            mag = np.float32(mant) * np.float32(2.0 ** -16)
        elif exp == 0x1F:
            mag = np.float32(np.inf if mant == 0 else np.nan)
        else:
            mag = np.float32(1.0 + mant / 4.0) * np.float32(2.0 ** (exp - 15))
        vals[code] = sign * mag
    return vals


E4M3FN_CODEBOOK = _build_e4m3fn_codebook()
E5M2_CODEBOOK = _build_e5m2_codebook()


def decode_bf16_bytes(raw: bytes | memoryview, shape: Sequence[int]) -> np.ndarray:
    """Decode raw little-endian IEEE-754 bfloat16 bytes to float32."""
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view("<f4").reshape(tuple(shape))


def ue8m0_to_float32(scales: np.ndarray) -> np.ndarray:
    """Convert raw uint8 UE8M0 power-of-two exponent scales to float32."""
    raw = np.ascontiguousarray(scales).view(np.uint8)
    return np.exp2(raw.astype(np.float32) - np.float32(127.0))


def _apply_scale(
    arr: np.ndarray,
    scale: np.ndarray,
    *,
    scale_is_ue8m0: bool = False,
    block_size: int | tuple[int, int] | None = None,
) -> np.ndarray:
    sv = ue8m0_to_float32(scale) if scale_is_ue8m0 else np.asarray(scale, dtype=np.float32)
    if sv.ndim == 0 or sv.size == 1:
        return arr * sv.reshape(())
    if arr.ndim == 2 and sv.ndim == 2:
        rows, cols = arr.shape
        sr, sc = sv.shape
        if sr == rows and sc == cols:
            return arr * sv
        if block_size is not None:
            br, bc = (block_size, block_size) if isinstance(block_size, int) else block_size
        else:
            br = math.ceil(rows / sr)
            bc = math.ceil(cols / sc)
        expanded = np.repeat(np.repeat(sv, br, axis=0), bc, axis=1)[:rows, :cols]
        return arr * expanded
    return arr * sv


def decode_tensor_bytes(
    raw: bytes | memoryview,
    dtype: str,
    shape: Sequence[int],
    *,
    out_dtype: np.dtype | type = np.float32,
    scale: np.ndarray | None = None,
    scale_is_ue8m0: bool = False,
    block_size: int | tuple[int, int] | None = None,
) -> np.ndarray:
    """Decode raw Safetensors payload bytes into a NumPy array without PyTorch."""
    dt = dtype.upper()
    if dt not in tx.DTYPE_SIZES:
        raise tx.FormatError(f"unsupported safetensors dtype {dtype!r}")
    shape_t = tuple(int(d) for d in shape)
    expected = math.prod(shape_t) * tx.DTYPE_SIZES[dt]
    if len(raw) != expected:
        raise tx.FormatError(
            f"byte length mismatch for {dt}{list(shape_t)}: got {len(raw)}, expected {expected}"
        )
    if dt == "BF16":
        arr = decode_bf16_bytes(raw, shape_t)
    elif dt == "F8_E4M3":
        arr = E4M3FN_CODEBOOK[np.frombuffer(raw, dtype=np.uint8)].reshape(shape_t)
    elif dt == "F8_E5M2":
        arr = E5M2_CODEBOOK[np.frombuffer(raw, dtype=np.uint8)].reshape(shape_t)
    else:
        arr = np.frombuffer(raw, dtype=_NUMPY_DTYPE_MAP[dt]).reshape(shape_t)
    if scale is not None:
        arr = _apply_scale(
            np.asarray(arr, dtype=np.float32),
            scale,
            scale_is_ue8m0=scale_is_ue8m0,
            block_size=block_size,
        )
    if out_dtype is not None:
        arr = np.asarray(arr, dtype=out_dtype)
    return arr


# ---------------------------------------------------------------------------
# Strict byte-range sources (remote HF HTTP 206 + local seek())
# ---------------------------------------------------------------------------

class LocalSafetensorsFile:
    """Local ``.safetensors`` reader mirroring ``HubClient`` byte-range receipts."""

    def __init__(self, path: str | Path, *, max_header: int = tx.MAX_SFT_HEADER):
        self.path = Path(path)
        if not self.path.is_file():
            raise tx.HubError(f"local safetensors file not found: {self.path}")
        self.file_size = self.path.stat().st_size
        self.range_requests = 0
        self.bytes_fetched = 0
        self.max_range_end = 0
        self.header = self._read_header(max_header)

    def fetch_range(self, start: int, stop_excl: int) -> tuple[bytes, int]:
        span = stop_excl - start
        if span <= 0:
            raise tx.RangeError(f"empty range {start}..{stop_excl} refused")
        if span > tx.MAX_RANGE_BYTES:
            raise tx.RangeError(f"{self.path}: {span}-byte range exceeds {tx.MAX_RANGE_BYTES}")
        if start < 0 or stop_excl > self.file_size:
            raise tx.RangeError(f"{self.path}: range {start}..{stop_excl} exceeds EOF {self.file_size}")
        with self.path.open("rb") as fh:
            fh.seek(start)
            body = fh.read(span)
        if len(body) != span:
            raise tx.RangeError(f"{self.path}: short read {len(body)} of {span} bytes")
        self.range_requests += 1
        self.bytes_fetched += span
        self.max_range_end = max(self.max_range_end, stop_excl)
        return body, self.file_size

    def _read_header(self, max_header: int) -> dict[str, Any]:
        prologue, total = self.fetch_range(0, 8)
        (header_len,) = struct.unpack("<Q", prologue)
        if header_len <= 0 or header_len > max_header or 8 + header_len > total:
            raise tx.FormatError(f"{self.path}: invalid safetensors header length {header_len}")
        raw, _ = self.fetch_range(8, 8 + header_len)
        try:
            doc = json.loads(raw.decode("utf-8", "replace"))
        except json.JSONDecodeError as exc:
            raise tx.FormatError(f"{self.path}: header JSON does not parse: {exc}") from None
        tensors, metadata, anomalies = tx._validate_st_header(doc, str(self.path))
        payload_start = 8 + header_len
        return {
            "path": str(self.path),
            "file_size": total,
            "header_len": header_len,
            "payload_start": payload_start,
            "tensor_count": len(tensors),
            "tensors": tensors,
            "metadata": metadata,
            "anomalies": anomalies,
            "read_window": [0, payload_start],
            "tree_entry": None,
        }


class RemoteSafetensorsFile:
    """Remote HF ``.safetensors`` file accessed strictly through ``HubClient.fetch_range``."""

    def __init__(
        self,
        client: tx.HubClient,
        repo: str,
        rev: str,
        path: str,
        *,
        tree_entry: dict[str, Any] | None = None,
        max_header: int = tx.MAX_SFT_HEADER,
    ):
        self.client = client
        self.repo = repo
        self.rev = rev
        self.path = path
        self.url = client.resolve_url(repo, rev, path)
        self.header = tx.fetch_safetensors(
            client, repo, rev, path, tree_entry=tree_entry, max_header=max_header
        )
        self.file_size = self.header["file_size"]

    def fetch_range(self, start: int, stop_excl: int) -> tuple[bytes, int | None]:
        return self.client.fetch_range(self.url, start, stop_excl)


def coalesce_spans(
    named_spans: Sequence[tuple[str, int, int]],
    *,
    max_gap: int = DEFAULT_COALESCE_GAP,
    max_chunk: int = tx.MAX_RANGE_BYTES,
) -> list[tuple[int, int, list[tuple[str, int, int]]]]:
    """Merge nearby ``(key, start, stop)`` spans into bounded coalesced range reads.

    Spans larger than ``max_chunk`` are split into contiguous ``<= max_chunk``
    pieces keyed by the same name so callers can reassemble them verbatim.
    """
    ordered = sorted(named_spans, key=lambda item: (item[1], item[2], item[0]))
    chunks: list[tuple[int, int, list[tuple[str, int, int]]]] = []
    cur_start: int | None = None
    cur_stop = 0
    cur_items: list[tuple[str, int, int]] = []

    def _flush() -> None:
        nonlocal cur_start, cur_stop, cur_items
        if cur_start is not None:
            chunks.append((cur_start, cur_stop, cur_items))
            cur_start = None
            cur_stop = 0
            cur_items = []

    for key, start, stop in ordered:
        if stop <= start:
            continue
        if stop - start > max_chunk:
            _flush()
            pos = start
            while pos < stop:
                end = min(pos + max_chunk, stop)
                chunks.append((pos, end, [(key, 0, end - pos)]))
                pos = end
            continue
        if cur_start is None:
            cur_start, cur_stop = start, stop
            cur_items = [(key, 0, stop - start)]
        elif start - cur_stop <= max_gap and max(cur_stop, stop) - cur_start <= max_chunk:
            cur_items.append((key, start - cur_start, stop - cur_start))
            cur_stop = max(cur_stop, stop)
        else:
            _flush()
            cur_start, cur_stop = start, stop
            cur_items = [(key, 0, stop - start)]
    _flush()
    return chunks


def _tensor_slice_spec(
    entry: dict[str, Any],
    *,
    max_rows: int | None = None,
) -> tuple[int, int, list[int], bool]:
    shape = list(entry["shape"])
    begin, end = int(entry["begin"]), int(entry["end"])
    if max_rows is not None and len(shape) >= 2 and shape[0] > max_rows:
        dt = entry["dtype"].upper()
        if dt not in tx.DTYPE_SIZES:
            raise tx.FormatError(f"{entry['name']}: unsupported dtype {entry['dtype']!r}")
        row_bytes = math.prod(shape[1:]) * tx.DTYPE_SIZES[dt]
        sliced_end = begin + max_rows * row_bytes
        if sliced_end > end:
            raise tx.FormatError(f"{entry['name']}: sliced bytes exceed data_offsets")
        return begin, sliced_end, [max_rows, *shape[1:]], True
    return begin, end, shape, False


def _companion_scale_name(name: str, by_name: dict[str, dict[str, Any]]) -> str | None:
    if name.endswith(".weight"):
        stem = name[:-len(".weight")]
        candidates = (
            f"{name}_scale_inv",
            f"{stem}.weight_scale_inv",
            f"{stem}.scale_inv",
            f"{name}_scale",
            f"{stem}.scales",
        )
    else:
        candidates = (f"{name}_scale_inv", f"{name}.scale_inv", f"{name}_scale")
    for cand in candidates:
        if cand in by_name:
            return cand
    return None


def fetch_tensors_decoded(
    source: RemoteSafetensorsFile | LocalSafetensorsFile,
    tensor_names: Sequence[str],
    *,
    max_tensor_bytes: int = DEFAULT_MAX_TENSOR_BYTES,
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
    max_rows: int | None = None,
    coalesce_gap: int = DEFAULT_COALESCE_GAP,
    out_dtype: np.dtype | type = np.float32,
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Fetch the byte ranges of ``tensor_names`` (spans within ``coalesce_gap`` are merged) and decode in pure NumPy."""
    by_name = {t["name"]: t for t in source.header["tensors"]}
    payload_start = int(source.header["payload_start"])

    specs: dict[str, tuple[dict[str, Any], int, int, list[int], bool, str | None]] = {}
    named_spans: list[tuple[str, int, int]] = []
    raw_bytes_planned = 0

    for name in dict.fromkeys(tensor_names):
        if name not in by_name:
            raise tx.FormatError(f"{source.header['path']}: tensor {name!r} not in header")
        entry = by_name[name]
        begin, end, eff_shape, sliced = _tensor_slice_spec(entry, max_rows=max_rows)
        nbytes = end - begin
        if nbytes > max_tensor_bytes:
            raise tx.RangeError(
                f"{name}: {nbytes} bytes exceeds --max-tensor-bytes ({max_tensor_bytes}); "
                "pass --max-rows or increase --max-tensor-bytes"
            )
        raw_bytes_planned += nbytes
        scale_name: str | None = None
        if entry["dtype"].upper() == "F8_E4M3":
            scale_name = _companion_scale_name(name, by_name)
        specs[name] = (entry, begin, end, eff_shape, sliced, scale_name)
        named_spans.append((name, payload_start + begin, payload_start + end))

        if scale_name is not None and scale_name not in specs:
            s_entry = by_name[scale_name]
            s_begin, s_end = int(s_entry["begin"]), int(s_entry["end"])
            s_shape = list(s_entry["shape"])
            if sliced and len(entry["shape"]) == 2 and len(s_shape) == 2 and s_shape[0] > 0:
                br = math.ceil(entry["shape"][0] / s_shape[0])
                s_rows = min(s_shape[0], math.ceil(eff_shape[0] / br))
                s_dt = s_entry["dtype"].upper()
                s_row_bytes = s_shape[1] * tx.DTYPE_SIZES[s_dt]
                s_end = s_begin + s_rows * s_row_bytes
                s_shape = [s_rows, s_shape[1]]
            s_nbytes = s_end - s_begin
            raw_bytes_planned += s_nbytes
            specs[scale_name] = (s_entry, s_begin, s_end, s_shape, sliced, None)
            named_spans.append((scale_name, payload_start + s_begin, payload_start + s_end))

    if raw_bytes_planned > max_total_bytes:
        raise tx.RangeError(
            f"selected tensors need {raw_bytes_planned} bytes, exceeding "
            f"--max-total-bytes ({max_total_bytes})"
        )

    chunks = coalesce_spans(named_spans, max_gap=coalesce_gap)
    chunk_bytes = sum(stop - start for start, stop, _ in chunks)
    if chunk_bytes > max_total_bytes:
        chunks = coalesce_spans(named_spans, max_gap=0)
        chunk_bytes = sum(stop - start for start, stop, _ in chunks)

    raw_parts: dict[str, list[bytes]] = {}
    for c_start, c_stop, items in chunks:
        blob, _ = source.fetch_range(c_start, c_stop)
        mv = memoryview(blob)
        for key, rel_a, rel_b in items:
            raw_parts.setdefault(key, []).append(bytes(mv[rel_a:rel_b]))

    raw_by_name = {
        key: (parts[0] if len(parts) == 1 else b"".join(parts))
        for key, parts in raw_parts.items()
    }

    decoded: dict[str, dict[str, Any]] = {}
    for name in dict.fromkeys(tensor_names):
        entry, begin, end, eff_shape, sliced, scale_name = specs[name]
        raw = raw_by_name.get(name, b"")
        scale_arr = None
        scale_is_ue8m0 = False
        scale_sha = None
        if scale_name is not None:
            s_entry, _, _, s_shape, _, _ = specs[scale_name]
            s_raw = raw_by_name.get(scale_name, b"")
            scale_sha = hashlib.sha256(s_raw).hexdigest()
            s_dt = s_entry["dtype"].upper()
            scale_is_ue8m0 = s_dt == "U8"
            scale_arr = decode_tensor_bytes(
                s_raw, s_dt, s_shape, out_dtype=np.uint8 if scale_is_ue8m0 else np.float32
            )
        array = decode_tensor_bytes(
            raw,
            entry["dtype"],
            eff_shape,
            out_dtype=out_dtype,
            scale=scale_arr,
            scale_is_ue8m0=scale_is_ue8m0,
        )
        decoded[name] = {
            "array": array,
            "dtype": entry["dtype"],
            "original_shape": list(entry["shape"]),
            "shape": eff_shape,
            "sliced": sliced,
            "bytes": len(raw),
            "offset_range": [payload_start + begin, payload_start + end],
            "raw_sha256": hashlib.sha256(raw).hexdigest(),
            "scale_name": scale_name,
            "scale_sha256": scale_sha,
        }

    stats = {
        "tensors_fetched": len(decoded),
        "raw_tensor_bytes": raw_bytes_planned,
        "coalesced_chunks": len(chunks),
        "coalesced_bytes_fetched": chunk_bytes,
    }
    return decoded, stats


# ---------------------------------------------------------------------------
# Anchor tensor selection
# ---------------------------------------------------------------------------

def _layer_index(name: str) -> int:
    for pat in _LAYER_PATTERNS:
        m = pat.search(name)
        if m:
            return int(m.group(1))
    return -1


def _is_scale_tensor(name: str) -> bool:
    return name.endswith(_SCALE_SUFFIXES)


def _is_anchor_projection(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in _ANCHOR_PROJECTION_TOKENS)


def _evenly_spaced(items: Sequence[Any], k: int) -> list[Any]:
    if k <= 0 or not items:
        return []
    if len(items) <= k:
        return list(items)
    if k == 1:
        return [items[len(items) // 2]]
    idxs = [round(i * (len(items) - 1) / (k - 1)) for i in range(k)]
    return [items[i] for i in dict.fromkeys(idxs)]


def select_anchor_tensors(
    common_entries: Sequence[dict[str, Any]],
    *,
    patterns: Sequence[str] | None = None,
    max_anchors: int = 6,
    max_tensor_bytes: int = DEFAULT_MAX_TENSOR_BYTES,
    max_rows: int | None = None,
) -> list[str]:
    """Select target tensors by explicit glob patterns or evenly spaced 2D anchors."""
    candidates = [e for e in common_entries if not _is_scale_tensor(e["name"])]
    candidates.sort(key=lambda e: (_layer_index(e["name"]), e["name"]))

    def _fits(entry: dict[str, Any]) -> bool:
        begin, end, _, _ = _tensor_slice_spec(entry, max_rows=max_rows)
        return 0 < (end - begin) <= max_tensor_bytes

    if patterns:
        matched = [
            e["name"] for e in candidates
            if any(fnmatch.fnmatchcase(e["name"], pat) for pat in patterns) and _fits(e)
        ]
        if max_anchors > 0:
            matched = matched[:max_anchors]
        return matched

    two_d = [e for e in candidates if len(e["shape"]) == 2 and _fits(e)]
    preferred = [e for e in two_d if _is_anchor_projection(e["name"])]
    pool = preferred or two_d or [e for e in candidates if _fits(e)]
    return [e["name"] for e in _evenly_spaced(pool, max_anchors)]


# ---------------------------------------------------------------------------
# Pure-NumPy spectral diff, BBP spike test, surgery decomposition, provenance
# ---------------------------------------------------------------------------

def svd_spectrum_summary(
    mat: np.ndarray,
    *,
    n_top: int = 8,
    return_left_k: int = 0,
) -> dict[str, Any] | tuple[dict[str, Any], np.ndarray]:
    """Exact singular value spectrum via smaller-dimension FP64 Gram eigendecomposition."""
    x = np.asarray(mat, dtype=np.float64)
    if x.ndim == 1:
        f = float(np.linalg.norm(x))
        summary = {
            "frob_norm": round(f, 6),
            "min_dim": 1,
            "top1_energy_frac": 1.0 if f > 0.0 else 0.0,
            "top4_energy_frac": 1.0 if f > 0.0 else 0.0,
            "participation_ratio": 1.0 if f > 0.0 else 0.0,
            "pr_over_dim": 1.0 if f > 0.0 else 0.0,
            "k50": 1 if f > 0.0 else 0,
            "k90": 1 if f > 0.0 else 0,
            "k95": 1 if f > 0.0 else 0,
            "top_svals": [round(f, 6)] if f > 0.0 else [],
        }
        if return_left_k > 0:
            u = (x / f)[:, None] if f > 0.0 else np.zeros((x.shape[0], 0), dtype=np.float64)
            return summary, u
        return summary

    if x.ndim != 2:
        x = x.reshape(x.shape[0], -1)
    m, n = x.shape
    min_dim = min(m, n)
    if min_dim == 0:
        empty = {
            "frob_norm": 0.0, "min_dim": 0, "top1_energy_frac": 0.0,
            "top4_energy_frac": 0.0, "participation_ratio": 0.0, "pr_over_dim": 0.0,
            "k50": 0, "k90": 0, "k95": 0, "top_svals": [],
        }
        return (empty, np.zeros((m, 0), dtype=np.float64)) if return_left_k > 0 else empty

    gram_left = m <= n
    gram = (x @ x.T) if gram_left else (x.T @ x)
    if return_left_k > 0:
        evals_asc, evecs_asc = np.linalg.eigh(gram)
        evals = np.maximum(evals_asc[::-1], 0.0)
        evecs = evecs_asc[:, ::-1]
    else:
        evals = np.maximum(np.linalg.eigvalsh(gram)[::-1], 0.0)
        evecs = None

    total = float(np.sum(evals))
    if total <= 1e-24:
        zero = {
            "frob_norm": 0.0, "min_dim": int(min_dim), "top1_energy_frac": 0.0,
            "top4_energy_frac": 0.0, "participation_ratio": 0.0, "pr_over_dim": 0.0,
            "k50": 0, "k90": 0, "k95": 0, "top_svals": [],
        }
        return (zero, np.zeros((m, 0), dtype=np.float64)) if return_left_k > 0 else zero

    probs = evals / total
    pr = float((total * total) / max(float(np.sum(evals * evals)), 1e-30))
    csum = np.cumsum(probs)
    svals = np.sqrt(evals)
    summary = {
        "frob_norm": round(math.sqrt(total), 6),
        "min_dim": int(min_dim),
        "top1_energy_frac": round(float(probs[0]), 6),
        "top4_energy_frac": round(float(np.sum(probs[:4])), 6),
        "participation_ratio": round(pr, 3),
        "pr_over_dim": round(pr / max(min_dim, 1), 6),
        "k50": int(np.searchsorted(csum, 0.50) + 1),
        "k90": int(np.searchsorted(csum, 0.90) + 1),
        "k95": int(np.searchsorted(csum, 0.95) + 1),
        "top_svals": [round(float(v), 6) for v in svals[:n_top]],
    }
    if return_left_k <= 0:
        return summary

    k = min(return_left_k, min_dim)
    assert evecs is not None
    if gram_left:
        u_top = evecs[:, :k]
    else:
        sig = svals[:k]
        keep = sig > 1e-15 * max(float(sig[0]), 1.0)
        if np.any(keep):
            u_top = (x @ evecs[:, :k][:, keep]) / sig[keep]
        else:
            u_top = np.zeros((m, 0), dtype=np.float64)
    return summary, u_top


def compute_bbp_spike_metrics(
    svd_delta: dict[str, Any] | None,
    *,
    s1_s2_thresh: float = 2.2,
    s1_bulk_thresh: float = 2.5,
    min_top1_energy: float = 0.01,
) -> dict[str, Any]:
    """Baik-Ben Arous-Peche spiked-matrix outlier test for low-rank edits over bulk noise."""
    if not isinstance(svd_delta, dict):
        return {"s1_over_s2": 0.0, "s1_over_bulk": 0.0, "bulk_edge_sval": 0.0, "spike_detected": False}
    svals = [float(v) for v in (svd_delta.get("top_svals") or []) if float(v) > 0.0]
    top1 = float(svd_delta.get("top1_energy_frac", 0.0))
    if len(svals) < 2:
        return {
            "s1_over_s2": float("inf") if len(svals) == 1 else 0.0,
            "s1_over_bulk": float("inf") if len(svals) == 1 else 0.0,
            "bulk_edge_sval": 0.0,
            "spike_detected": bool(len(svals) == 1 and top1 >= min_top1_energy),
        }
    s1_s2 = svals[0] / max(svals[1], 1e-12)
    bulk_slice = svals[4:8] if len(svals) >= 5 else svals[1:]
    bulk_edge = float(np.median(bulk_slice))
    s1_bulk = svals[0] / max(bulk_edge, 1e-12)
    detected = (top1 >= min_top1_energy) and (s1_s2 >= s1_s2_thresh or s1_bulk >= s1_bulk_thresh)
    return {
        "s1_over_s2": round(s1_s2, 4),
        "s1_over_bulk": round(s1_bulk, 4),
        "bulk_edge_sval": round(bulk_edge, 6),
        "spike_detected": bool(detected),
    }


def decompose_surgery_operator(
    w_base: np.ndarray,
    w_target: np.ndarray,
    *,
    n_dirs: int = 8,
    svd_and_u: tuple[dict[str, Any], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Separate orthogonal projection surgery ``(I - alpha P) W`` from additive updates ``W + BA``."""
    b64 = np.asarray(w_base, dtype=np.float64)
    t64 = np.asarray(w_target, dtype=np.float64)
    dw = t64 - b64
    if float(np.linalg.norm(dw)) <= 1e-12:
        return {
            "operator_class": "ZERO_DELTA",
            "active_signal_dirs": 0,
            "signal_r2_projection": 0.0,
            "signal_alpha": 0.0,
            "per_direction": [],
        }

    if svd_and_u is None:
        svd_info, u_top = svd_spectrum_summary(dw, n_top=max(n_dirs, 8), return_left_k=n_dirs)
    else:
        svd_info, u_top = svd_and_u
    svals = svd_info.get("top_svals", [])

    per_dir: list[dict[str, Any]] = []
    for j in range(min(n_dirs, u_top.shape[1], len(svals))):
        uj = u_top[:, j]
        c_base = uj @ b64
        c_delta = uj @ dw
        nb2 = float(np.dot(c_base, c_base))
        nd2 = float(np.dot(c_delta, c_delta))
        dot = float(np.dot(c_delta, c_base))
        alpha_j = -dot / max(nb2, 1e-24)
        r2_j = (dot * dot) / max(nb2 * nd2, 1e-24)
        c_targ = uj @ t64
        rem_ratio = math.sqrt(float(np.dot(c_targ, c_targ)) / max(nb2, 1e-24))
        per_dir.append({
            "dir_index": j + 1,
            "sval": float(svals[j]),
            "alpha_hat": round(alpha_j, 5),
            "r2_projection": round(r2_j, 5),
            "surviving_norm_ratio": round(rem_ratio, 5),
        })

    top_s0_sq = (float(per_dir[0]["sval"]) ** 2) if per_dir else 0.0
    active = [
        d for d in per_dir[:8]
        if top_s0_sq > 0.0 and (float(d["sval"]) ** 2) >= 0.01 * top_s0_sq
    ]
    if not active and per_dir:
        active = [per_dir[0]]

    w_sq = np.array([float(d["sval"]) ** 2 for d in active], dtype=np.float64)
    w_sum = float(np.sum(w_sq))
    if w_sum > 0.0:
        sig_r2 = float(np.sum(w_sq * np.array([d["r2_projection"] for d in active])) / w_sum)
        sig_alpha = float(np.sum(w_sq * np.array([d["alpha_hat"] for d in active])) / w_sum)
    else:
        sig_r2, sig_alpha = 0.0, 0.0

    if sig_r2 >= 0.85:
        if sig_alpha >= 1.5:
            op_class = "HOUSEHOLDER_REFLECTION_OR_OVERPROJECTION"
        elif sig_alpha >= 0.80:
            op_class = "EXACT_ORTHOGONAL_PROJECTION"
        elif sig_alpha >= 0.30:
            op_class = "PARTIAL_OR_BLENDED_ORTHOGONAL_PROJECTION"
        else:
            op_class = "WEAK_PROJECTION_DAMPING"
    elif sig_r2 >= 0.40:
        op_class = "HYBRID_PROJECTION_PLUS_ADDITIVE"
    else:
        op_class = "ADDITIVE_LORA_OR_SFT_UPDATE"

    return {
        "operator_class": op_class,
        "active_signal_dirs": len(active),
        "signal_r2_projection": round(sig_r2, 5),
        "signal_alpha": round(sig_alpha, 5),
        "per_direction": per_dir,
    }


def compute_tensor_delta(
    w_base: np.ndarray,
    w_target: np.ndarray,
    *,
    raw_sha_a: str | None = None,
    raw_sha_b: str | None = None,
    scale_sha_a: str | None = None,
    scale_sha_b: str | None = None,
    compute_svd: bool = True,
    compute_surgery: bool = True,
    n_dirs: int = 8,
) -> dict[str, Any]:
    """Compare two decoded tensors in FP64 with exact norms, spectral summary, and surgery test."""
    b64 = np.asarray(w_base, dtype=np.float64)
    t64 = np.asarray(w_target, dtype=np.float64)
    if b64.shape != t64.shape:
        raise tx.FormatError(f"tensor shape mismatch: {b64.shape} vs {t64.shape}")
    dw = t64 - b64
    b_norm = float(np.linalg.norm(b64))
    t_norm = float(np.linalg.norm(t64))
    d_norm = float(np.linalg.norm(dw))
    cos = float(np.sum(b64 * t64) / max(b_norm * t_norm, 1e-24)) if (b_norm > 0 and t_norm > 0) else 1.0
    abs_dw = np.abs(dw)
    max_abs = float(np.max(abs_dw)) if dw.size else 0.0
    mean_abs = float(np.mean(abs_dw)) if dw.size else 0.0
    rmse = math.sqrt(float(np.mean(dw * dw))) if dw.size else 0.0
    changed_frac = float(np.mean(dw != 0.0)) if dw.size else 0.0
    byte_ident = bool(
        raw_sha_a is not None
        and raw_sha_a == raw_sha_b
        and scale_sha_a == scale_sha_b
    )

    out: dict[str, Any] = {
        "shape": list(b64.shape),
        "byte_identical": byte_ident,
        "base_frob": round(b_norm, 6),
        "target_frob": round(t_norm, 6),
        "delta_frob": round(d_norm, 6),
        "rel_l2_delta": round(d_norm / max(b_norm, 1e-24), 6),
        "cosine": round(cos, 6),
        "max_abs_delta": round(max_abs, 6),
        "mean_abs_delta": round(mean_abs, 6),
        "rmse": round(rmse, 6),
        "changed_fraction": round(changed_frac, 6),
    }
    if compute_svd and b64.ndim == 2 and d_norm > 1e-12:
        if compute_surgery:
            svd_info, u_top = svd_spectrum_summary(dw, n_top=max(n_dirs, 8), return_left_k=n_dirs)
            out["svd"] = svd_info
            out["bbp"] = compute_bbp_spike_metrics(svd_info)
            out["surgery"] = decompose_surgery_operator(
                b64, t64, n_dirs=n_dirs, svd_and_u=(svd_info, u_top)
            )
        else:
            svd_info = svd_spectrum_summary(dw, n_top=max(n_dirs, 8), return_left_k=0)
            out["svd"] = svd_info
            out["bbp"] = compute_bbp_spike_metrics(svd_info)
    return out


def classify_delta_provenance(
    tensor_rows: Sequence[dict[str, Any]],
    *,
    any_weight_shard_changed: bool | None = None,
    any_non_weight_changed: bool | None = None,
) -> dict[str, Any]:
    """Classify checkpoint diff into 5 spectral provenance classes."""
    changed = [r for r in tensor_rows if float(r.get("delta_frob", 0.0)) > 1e-12]
    if not changed:
        if any_weight_shard_changed:
            return {
                "verdict": "UNCHANGED_SAMPLED_ANCHORS",
                "summary": "All sampled anchor tensors matched numerically, but tree OIDs show weight shard differences elsewhere.",
            }
        if any_non_weight_changed:
            return {
                "verdict": "WRAPPER_OR_TEMPLATE_ONLY",
                "summary": "Sampled weights are identical; only metadata/config/template files changed.",
            }
        return {
            "verdict": "IDENTICAL_MIRROR",
            "summary": "All sampled tensors are numerically identical with no weight-shard divergence.",
        }

    svd_rows = [r["svd"] for r in changed if isinstance(r.get("svd"), dict)]
    if not svd_rows:
        med_rel = float(np.median([r["rel_l2_delta"] for r in changed]))
        return {
            "verdict": "WEIGHTS_CHANGED_NO_SVD",
            "summary": f"{len(changed)}/{len(tensor_rows)} sampled tensors changed (median rel_l2={med_rel:.4%}).",
        }

    med_pr_ratio = float(np.median([s["pr_over_dim"] for s in svd_rows]))
    med_top1 = float(np.median([s["top1_energy_frac"] for s in svd_rows]))
    med_k95 = float(np.median([s["k95"] for s in svd_rows]))
    med_min_dim = float(np.median([s["min_dim"] for s in svd_rows]))
    med_rel_l2 = float(np.median([r["rel_l2_delta"] for r in changed]))
    med_cos = float(np.median([r["cosine"] for r in changed]))

    surg_rows = [r["surgery"] for r in changed if isinstance(r.get("surgery"), dict)]
    med_r2 = float(np.median([s["signal_r2_projection"] for s in surg_rows])) if surg_rows else 0.0
    med_alpha = float(np.median([s["signal_alpha"] for s in surg_rows])) if surg_rows else 0.0
    spikes = [bool(r["bbp"]["spike_detected"]) for r in changed if isinstance(r.get("bbp"), dict)]
    spike_majority = bool(spikes) and sum(spikes) * 2 >= len(spikes)

    metrics = {
        "changed_tensors": len(changed),
        "total_sampled": len(tensor_rows),
        "median_rel_l2": round(med_rel_l2, 6),
        "median_cosine": round(med_cos, 6),
        "median_pr_over_dim": round(med_pr_ratio, 6),
        "median_top1_energy": round(med_top1, 6),
        "median_k95": round(med_k95, 2),
        "median_signal_r2_projection": round(med_r2, 5),
        "median_signal_alpha": round(med_alpha, 5),
        "bbp_spike_fraction": round(sum(spikes) / len(spikes), 4) if spikes else 0.0,
    }

    if med_r2 >= 0.70 and (med_pr_ratio <= 0.15 or med_top1 >= 0.35 or spike_majority):
        verdict = "SURGICAL_LOW_RANK_EDIT"
        summary = (
            f"Low-rank projection surgery detected (median R2_proj={med_r2:.3f}, "
            f"alpha={med_alpha:.3f}, top1={med_top1:.1%}, PR/dim={med_pr_ratio:.4f})."
        )
    elif (med_top1 >= 0.50 and med_k95 <= 4.0) or (spike_majority and med_pr_ratio <= 0.10):
        verdict = "SURGICAL_LOW_RANK_EDIT"
        summary = (
            f"Ultra-low-rank edit detected (top1={med_top1:.1%}, k95={med_k95:.1f}, "
            f"PR/dim={med_pr_ratio:.4f})."
        )
    elif med_pr_ratio <= 0.25 and med_k95 <= max(32.0, 0.25 * med_min_dim):
        verdict = "LORA_OR_ADAPTER_MERGE"
        summary = (
            f"Low-to-medium rank additive update (k95={med_k95:.1f}, "
            f"PR/dim={med_pr_ratio:.4f}, R2_proj={med_r2:.3f})."
        )
    else:
        verdict = "FULL_RANK_CONTINUAL_TRAINING"
        summary = (
            f"Full-rank weight shift across dimensions (PR/dim={med_pr_ratio:.4f}, "
            f"k95={med_k95:.1f}, median rel_l2={med_rel_l2:.4%})."
        )
    return {"verdict": verdict, "summary": summary, "metrics": metrics}


# ---------------------------------------------------------------------------
# Exact Thin-QR PEFT LoRA spectral audit
# ---------------------------------------------------------------------------

def exact_factored_svd_metrics(
    B: np.ndarray,
    A: np.ndarray,
    scale: float = 1.0,
) -> dict[str, Any]:
    """Exact singular spectrum of ``scale * (B @ A)`` in ``O(r^2 (m + n))`` via thin QR."""
    b64 = np.asarray(B, dtype=np.float64)
    a64 = np.asarray(A, dtype=np.float64)
    if b64.ndim != 2 or a64.ndim != 2 or b64.shape[1] != a64.shape[0]:
        raise tx.FormatError(f"incompatible LoRA shapes: B={b64.shape}, A={a64.shape}")
    out_dim, rank = b64.shape
    in_dim = a64.shape[1]
    if rank == 0:
        return {
            "nominal_rank": 0, "out_features": out_dim, "in_features": in_dim,
            "scale": float(scale), "frobenius_norm": 0.0, "spectral_norm": 0.0,
            "top1_energy_share": 0.0, "top4_energy_share": 0.0,
            "effective_shannon_rank": 0.0, "rank_utilization_pct": 0.0,
            "top_singular_values": [],
        }
    _, r_b = np.linalg.qr(b64, mode="reduced")
    _, r_a = np.linalg.qr(a64.T, mode="reduced")
    core = float(scale) * (r_b @ r_a.T)
    sv = np.linalg.svd(core, compute_uv=False)
    sv_sq = sv * sv
    tot_energy = float(np.sum(sv_sq))
    frob = math.sqrt(max(tot_energy, 0.0))
    spec = float(sv[0]) if len(sv) else 0.0
    if tot_energy <= 1e-30:
        top1_share = top4_share = eff_rank = 0.0
    else:
        probs = sv_sq / tot_energy
        top1_share = float(probs[0])
        top4_share = float(np.sum(probs[:4]))
        nz = probs[probs > 1e-15]
        eff_rank = float(math.exp(float(-np.sum(nz * np.log(nz)))))
    return {
        "nominal_rank": int(rank),
        "out_features": int(out_dim),
        "in_features": int(in_dim),
        "scale": round(float(scale), 6),
        "frobenius_norm": round(frob, 6),
        "spectral_norm": round(spec, 6),
        "top1_energy_share": round(top1_share, 6),
        "top4_energy_share": round(top4_share, 6),
        "effective_shannon_rank": round(eff_rank, 4),
        "rank_utilization_pct": round(100.0 * eff_rank / max(rank, 1), 2),
        "top_singular_values": [round(float(x), 6) for x in sv[:8]],
    }


# ---------------------------------------------------------------------------
# Source resolution & sharded index handling
# ---------------------------------------------------------------------------

def is_local_spec(spec: str) -> bool:
    """True when ``spec`` points to a local file/directory rather than OWNER/REPO[@rev]."""
    p = Path(spec).expanduser()
    if p.exists():
        return True
    if spec.endswith(".safetensors") or spec.startswith(("/", "./", "../", "~")):
        return True
    return False


def _resolve_local_checkpoint(
    spec: str,
    file: str | None = None,
) -> dict[str, Any]:
    p = Path(spec).expanduser()
    if p.is_file():
        return {"mode": "local", "label": str(p), "single_file": p, "root": p.parent, "weight_map": None}
    if not p.is_dir():
        raise tx.HubError(f"local path does not exist: {spec}")
    if file:
        target = p / file
        return {"mode": "local", "label": str(p), "single_file": target, "root": p, "weight_map": None}
    index_path = p / "model.safetensors.index.json"
    if index_path.is_file():
        doc = json.loads(index_path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            raise tx.FormatError(f"{index_path}: not a JSON object")
        wmap = doc.get("weight_map")
        if not isinstance(wmap, dict) or not wmap or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in wmap.items()
        ):
            raise tx.FormatError(f"{index_path}: missing weight_map")
        return {"mode": "local", "label": str(p), "single_file": None, "root": p, "weight_map": wmap}
    for cand in ("model.safetensors", "adapter_model.safetensors"):
        if (p / cand).is_file():
            return {"mode": "local", "label": str(p), "single_file": p / cand, "root": p, "weight_map": None}
    shards = sorted(p.glob("*.safetensors"))
    if len(shards) == 1:
        return {"mode": "local", "label": str(p), "single_file": shards[0], "root": p, "weight_map": None}
    raise tx.HubError(f"{p}: cannot auto-select safetensors file (found {[s.name for s in shards[:8]]}); pass --file")


def _fetch_index_json(client: tx.HubClient, repo: str, rev: str, path: str) -> str:
    """Bounded full GET strictly for ``model.safetensors.index.json``."""
    if path.rsplit("/", 1)[-1] != "model.safetensors.index.json":
        raise tx.SidecarError(f"{path}: only model.safetensors.index.json is allowed")
    url = client.resolve_url(repo, rev, path)
    resp = client._request(url)
    status = getattr(resp, "status", 200)
    if status != 200:
        client._close(resp)
        raise tx.HubError(f"{path}: HTTP {status}")
    cap = tx.MAX_SIDECAR
    length = resp.headers.get("Content-Length")
    if length is not None and length.isdigit() and int(length) > cap:
        client._close(resp)
        raise tx.SidecarError(f"{path}: {length} bytes exceeds the {cap}-byte cap")
    try:
        body = tx._read_bounded(resp, cap + 1)
    finally:
        client._close(resp)
    if len(body) > cap:
        raise tx.SidecarError(f"{path}: exceeds the {cap}-byte cap")
    client.full_gets.append(url)
    client.bytes_fetched += len(body)
    return body.decode("utf-8", "replace")


def _resolve_remote_checkpoint(
    client: tx.HubClient,
    spec: str,
    file: str | None = None,
) -> dict[str, Any]:
    repo, rev = tx.parse_spec(spec)
    rev = rev or "main"
    tree = client.tree(repo, rev)
    label = f"{repo}@{rev}"
    if file:
        if file not in tree:
            raise tx.HubError(f"{label}: {file} not in repo tree")
        return {
            "mode": "remote", "label": label, "repo": repo, "rev": rev, "tree": tree,
            "single_file": file, "weight_map": None,
        }
    if "model.safetensors.index.json" in tree:
        raw = _fetch_index_json(client, repo, rev, "model.safetensors.index.json")
        try:
            doc = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise tx.FormatError(f"{label}: model.safetensors.index.json invalid JSON: {exc}") from None
        if not isinstance(doc, dict):
            raise tx.FormatError(f"{label}: model.safetensors.index.json is not a JSON object")
        wmap = doc.get("weight_map")
        if not isinstance(wmap, dict) or not wmap or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in wmap.items()
        ):
            raise tx.FormatError(f"{label}: model.safetensors.index.json missing weight_map")
        return {
            "mode": "remote", "label": label, "repo": repo, "rev": rev, "tree": tree,
            "single_file": None, "weight_map": wmap,
        }
    for cand in ("model.safetensors", "adapter_model.safetensors"):
        if cand in tree:
            return {
                "mode": "remote", "label": label, "repo": repo, "rev": rev, "tree": tree,
                "single_file": cand, "weight_map": None,
            }
    shards = sorted(p for p in tree if p.endswith(".safetensors"))
    if len(shards) == 1:
        return {
            "mode": "remote", "label": label, "repo": repo, "rev": rev, "tree": tree,
            "single_file": shards[0], "weight_map": None,
        }
    raise tx.HubError(f"{label}: several safetensors shards {shards[:8]}; pass --file")


def _open_shard(
    client: tx.HubClient | None,
    resolved: dict[str, Any],
    shard_path: str | Path,
    max_header: int,
) -> LocalSafetensorsFile | RemoteSafetensorsFile:
    if resolved["mode"] == "local":
        full = shard_path if isinstance(shard_path, Path) else resolved["root"] / str(shard_path)
        if resolved["root"].resolve() not in full.resolve().parents:
            raise tx.FormatError(f"{resolved['label']}: shard path escapes root: {shard_path}")
        return LocalSafetensorsFile(full, max_header=max_header)
    assert client is not None
    if not isinstance(shard_path, str):
        raise tx.FormatError(f"{resolved['label']}: shard name is not a string: {shard_path!r}")
    if shard_path not in resolved["tree"]:
        raise tx.HubError(f"{resolved['label']}: shard not in repo tree: {shard_path}")
    sp = shard_path
    return RemoteSafetensorsFile(
        client, resolved["repo"], resolved["rev"], sp,
        tree_entry=resolved["tree"].get(sp), max_header=max_header,
    )


def _total_checkpoint_bytes(resolved: dict[str, Any], opened: Sequence[LocalSafetensorsFile | RemoteSafetensorsFile]) -> int:
    if resolved["mode"] == "remote":
        return sum(
            int(e.get("size") or 0)
            for p, e in resolved["tree"].items()
            if p.endswith(".safetensors")
        )
    if resolved["weight_map"]:
        shards = sorted(set(resolved["weight_map"].values()))
        total = 0
        for s in shards:
            p = resolved["root"] / s
            if p.is_file():
                total += p.stat().st_size
        return total
    return sum(int(src.file_size or 0) for src in opened)


# ---------------------------------------------------------------------------
# High-level commands: diff-weights & lora-svd
# ---------------------------------------------------------------------------

def cmd_diff_weights(
    client: tx.HubClient | None,
    spec_a: str,
    spec_b: str,
    *,
    file: str | None = None,
    patterns: Sequence[str] | None = None,
    max_anchors: int = 6,
    max_tensor_bytes: int = DEFAULT_MAX_TENSOR_BYTES,
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
    max_rows: int | None = None,
    coalesce_gap: int = DEFAULT_COALESCE_GAP,
    compute_svd: bool = True,
    compute_surgery: bool = True,
    max_header: int = tx.MAX_SFT_HEADER,
) -> dict[str, Any]:
    """Diff selected tensors between two HF revisions or local safetensors via byte ranges."""
    res_a = _resolve_local_checkpoint(spec_a, file=file) if is_local_spec(spec_a) else _resolve_remote_checkpoint(client, spec_a, file=file)
    res_b = _resolve_local_checkpoint(spec_b, file=file) if is_local_spec(spec_b) else _resolve_remote_checkpoint(client, spec_b, file=file)

    sources_a: dict[str, LocalSafetensorsFile | RemoteSafetensorsFile] = {}
    sources_b: dict[str, LocalSafetensorsFile | RemoteSafetensorsFile] = {}

    if res_a["weight_map"] is not None or res_b["weight_map"] is not None:
        wmap_a = res_a["weight_map"]
        wmap_b = res_b["weight_map"]
        if wmap_a is None:
            src_a0 = _open_shard(client, res_a, res_a["single_file"], max_header)
            s_key_a = str(res_a["single_file"])
            sources_a[s_key_a] = src_a0
            wmap_a = {t["name"]: s_key_a for t in src_a0.header["tensors"]}
        if wmap_b is None:
            src_b0 = _open_shard(client, res_b, res_b["single_file"], max_header)
            s_key_b = str(res_b["single_file"])
            sources_b[s_key_b] = src_b0
            wmap_b = {t["name"]: s_key_b for t in src_b0.header["tensors"]}

        common_names = sorted(
            n for n in (set(wmap_a) & set(wmap_b)) if not _is_scale_tensor(n)
        )
        common_names.sort(key=lambda n: (_layer_index(n), n))
        if patterns:
            picked = [n for n in common_names if any(fnmatch.fnmatchcase(n, pat) for pat in patterns)]
            if max_anchors > 0:
                picked = picked[:max_anchors]
        else:
            preferred = [n for n in common_names if _is_anchor_projection(n)]
            picked = _evenly_spaced(preferred or common_names, max_anchors)

        if not picked:
            raise tx.FormatError("no common tensors matched selection")

        for name in picked:
            sa, sb = wmap_a[name], wmap_b[name]
            if sa not in sources_a:
                sources_a[sa] = _open_shard(client, res_a, sa, max_header)
            if sb not in sources_b:
                sources_b[sb] = _open_shard(client, res_b, sb, max_header)

        grouped_a: dict[str, list[str]] = {}
        grouped_b: dict[str, list[str]] = {}
        for name in picked:
            grouped_a.setdefault(wmap_a[name], []).append(name)
            grouped_b.setdefault(wmap_b[name], []).append(name)
    else:
        sa = str(res_a["single_file"])
        sb = str(res_b["single_file"])
        src_a = _open_shard(client, res_a, res_a["single_file"], max_header)
        src_b = _open_shard(client, res_b, res_b["single_file"], max_header)
        sources_a[sa] = src_a
        sources_b[sb] = src_b
        tb_map = {t["name"]: t for t in src_b.header["tensors"]}
        common_entries = [
            t for t in src_a.header["tensors"]
            if t["name"] in tb_map and t["shape"] == tb_map[t["name"]]["shape"]
        ]
        picked = select_anchor_tensors(
            common_entries,
            patterns=patterns,
            max_anchors=max_anchors,
            max_tensor_bytes=max_tensor_bytes,
            max_rows=max_rows,
        )
        if not picked:
            raise tx.FormatError("no common tensors matched selection within byte budget")
        grouped_a = {sa: picked}
        grouped_b = {sb: picked}

    decoded_a: dict[str, dict[str, Any]] = {}
    decoded_b: dict[str, dict[str, Any]] = {}
    payload_stats = {"a_chunks": 0, "b_chunks": 0, "a_payload_bytes": 0, "b_payload_bytes": 0}
    remaining_a, remaining_b = max_total_bytes, max_total_bytes

    for shard, names in grouped_a.items():
        part, st = fetch_tensors_decoded(
            sources_a[shard], names,
            max_tensor_bytes=max_tensor_bytes, max_total_bytes=remaining_a,
            max_rows=max_rows, coalesce_gap=coalesce_gap, out_dtype=None,
        )
        decoded_a.update(part)
        remaining_a -= st["coalesced_bytes_fetched"]
        payload_stats["a_chunks"] += st["coalesced_chunks"]
        payload_stats["a_payload_bytes"] += st["coalesced_bytes_fetched"]

    for shard, names in grouped_b.items():
        part, st = fetch_tensors_decoded(
            sources_b[shard], names,
            max_tensor_bytes=max_tensor_bytes, max_total_bytes=remaining_b,
            max_rows=max_rows, coalesce_gap=coalesce_gap, out_dtype=None,
        )
        decoded_b.update(part)
        remaining_b -= st["coalesced_bytes_fetched"]
        payload_stats["b_chunks"] += st["coalesced_chunks"]
        payload_stats["b_payload_bytes"] += st["coalesced_bytes_fetched"]

    rows: list[dict[str, Any]] = []
    for name in picked:
        da, db = decoded_a[name], decoded_b[name]
        delta = compute_tensor_delta(
            da["array"], db["array"],
            raw_sha_a=da["raw_sha256"], raw_sha_b=db["raw_sha256"],
            scale_sha_a=da["scale_sha256"], scale_sha_b=db["scale_sha256"],
            compute_svd=compute_svd, compute_surgery=compute_surgery,
        )
        rows.append({
            "name": name,
            "dtype_a": da["dtype"],
            "dtype_b": db["dtype"],
            "sliced": bool(da["sliced"] or db["sliced"]),
            "original_shape": da["original_shape"],
            "bytes_a": da["bytes"],
            "bytes_b": db["bytes"],
            **delta,
        })

    any_weight_changed: bool | None = None
    any_non_weight_changed: bool | None = None
    payload_identity = None
    if res_a["mode"] == "remote" and res_b["mode"] == "remote":
        payload_identity = tx.weight_identity(res_a["tree"], res_b["tree"])
        any_weight_changed = any(r["status"] in ("different", "only-in-a", "only-in-b") for r in payload_identity)
        sidecar_changes = tx.compare_tree_sizes(res_a["tree"], res_b["tree"])
        any_non_weight_changed = any(r["status"] == "different" for r in sidecar_changes)

    provenance = classify_delta_provenance(
        rows,
        any_weight_shard_changed=any_weight_changed,
        any_non_weight_changed=any_non_weight_changed,
    )

    total_bytes_a = _total_checkpoint_bytes(res_a, list(sources_a.values()))
    total_bytes_b = _total_checkpoint_bytes(res_b, list(sources_b.values()))
    local_bytes = sum(
        s.bytes_fetched for s in (*sources_a.values(), *sources_b.values())
        if isinstance(s, LocalSafetensorsFile)
    )
    local_reqs = sum(
        s.range_requests for s in (*sources_a.values(), *sources_b.values())
        if isinstance(s, LocalSafetensorsFile)
    )
    http_receipt = client.receipt() if (client is not None and (res_a["mode"] == "remote" or res_b["mode"] == "remote")) else None
    bytes_transferred = local_bytes + (http_receipt["bytes_fetched"] if http_receipt else 0)
    combined_checkpoint_bytes = total_bytes_a + total_bytes_b

    return {
        "schema": SCHEMA,
        "command": "diff-weights",
        "a": res_a["label"],
        "b": res_b["label"],
        "provenance": provenance,
        "tensors": rows,
        "payload_identity": payload_identity,
        "transfer": {
            "bytes_fetched": bytes_transferred,
            "total_checkpoint_bytes": combined_checkpoint_bytes,
            "transfer_ratio": round(bytes_transferred / max(combined_checkpoint_bytes, 1), 6),
            "local_range_requests": local_reqs,
            **payload_stats,
        },
        "http": http_receipt,
    }


def _lora_scale(module: str, rank: int, config: dict[str, Any] | None) -> float:
    if not config:
        return 1.0
    base_alpha = config.get("lora_alpha", rank)
    alpha, _ = tx._pattern_rank(module, config.get("alpha_pattern"), base_alpha)
    alpha_f = float(alpha if alpha is not None else rank)
    if config.get("use_rslora"):
        return alpha_f / math.sqrt(max(rank, 1))
    return alpha_f / max(rank, 1)


def cmd_lora_svd(
    client: tx.HubClient | None,
    spec: str,
    *,
    file: str | None = None,
    patterns: Sequence[str] | None = None,
    max_modules: int = 64,
    max_tensor_bytes: int = DEFAULT_MAX_TENSOR_BYTES,
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
    coalesce_gap: int = DEFAULT_COALESCE_GAP,
    max_header: int = tx.MAX_SFT_HEADER,
) -> dict[str, Any]:
    """Compute exact thin-QR singular spectra of PEFT LoRA modules over byte-range reads."""
    config: dict[str, Any] | None = None
    if is_local_spec(spec):
        p = Path(spec).expanduser()
        if p.is_file():
            weights_path = p
            cfg_path = p.parent / "adapter_config.json"
            label = str(p)
        else:
            weights_path = p / (file or "adapter_model.safetensors")
            cfg_path = p / "adapter_config.json"
            label = str(p)
        if cfg_path.is_file():
            config = json.loads(cfg_path.read_text(encoding="utf-8"))
            if not isinstance(config, dict):
                raise tx.FormatError(f"{cfg_path}: not a JSON object")
        source: LocalSafetensorsFile | RemoteSafetensorsFile = LocalSafetensorsFile(
            weights_path, max_header=max_header
        )
        http_used = False
    else:
        assert client is not None
        repo, rev = tx.parse_spec(spec)
        rev = rev or "main"
        tree = client.tree(repo, rev)
        label = f"{repo}@{rev}"
        weights_name = file if (file and file.endswith(".safetensors")) else "adapter_model.safetensors"
        if weights_name not in tree:
            raise tx.HubError(f"{label}: {weights_name} not in repo tree")
        if "adapter_config.json" in tree:
            raw_cfg = client.fetch_sidecar(repo, rev, "adapter_config.json")
            try:
                config = json.loads(raw_cfg)
            except json.JSONDecodeError as exc:
                raise tx.FormatError(f"{label}: adapter_config.json invalid JSON: {exc}") from None
            if not isinstance(config, dict):
                raise tx.FormatError(f"{label}: adapter_config.json is not a JSON object")
        source = RemoteSafetensorsFile(
            client, repo, rev, weights_name,
            tree_entry=tree.get(weights_name), max_header=max_header,
        )
        http_used = True

    # Group tensor names into (A, B) pairs
    pair_names: dict[str, dict[str, str]] = {}
    for entry in source.header["tensors"]:
        m = tx.ST_TENSOR_KEY.fullmatch(entry["name"])
        if not m:
            continue
        side = m.group("side")
        key = "A" if side.endswith("_A") or side == "A" else "B"
        pair_names.setdefault(m.group("module"), {})[key] = entry["name"]

    complete = [
        mod for mod in sorted(pair_names, key=lambda name: (_layer_index(name), name))
        if "A" in pair_names[mod] and "B" in pair_names[mod]
    ]
    if patterns:
        complete = [
            mod for mod in complete
            if any(fnmatch.fnmatchcase(mod, pat) for pat in patterns)
        ]
    if max_modules > 0:
        complete = complete[:max_modules]
    if not complete:
        raise tx.FormatError(f"{label}: no complete LoRA (A, B) tensor pairs matched")

    tensor_list = [pair_names[mod][side] for mod in complete for side in ("A", "B")]
    decoded, fetch_stats = fetch_tensors_decoded(
        source, tensor_list,
        max_tensor_bytes=max_tensor_bytes,
        max_total_bytes=max_total_bytes,
        coalesce_gap=coalesce_gap,
        out_dtype=np.float64,
    )

    modules: list[dict[str, Any]] = []
    for mod in complete:
        a_arr = decoded[pair_names[mod]["A"]]["array"]
        b_arr = decoded[pair_names[mod]["B"]]["array"]
        rank = int(b_arr.shape[1]) if b_arr.ndim == 2 else 0
        scale = _lora_scale(mod, rank, config)
        metrics = exact_factored_svd_metrics(b_arr, a_arr, scale=scale)
        modules.append({"module": mod, **metrics})

    utils = [m["rank_utilization_pct"] for m in modules]
    top1s = [m["top1_energy_share"] for m in modules]
    frobs = [m["frobenius_norm"] for m in modules]
    http_receipt = client.receipt() if (http_used and client is not None) else None
    bytes_fetched = http_receipt["bytes_fetched"] if http_receipt else source.bytes_fetched
    file_size = int(source.file_size or 0)

    return {
        "schema": SCHEMA,
        "command": "lora-svd",
        "target": label,
        "config": {
            "r": config.get("r"),
            "lora_alpha": config.get("lora_alpha"),
            "use_rslora": bool(config.get("use_rslora", False)),
        } if config else None,
        "summary": {
            "module_count": len(modules),
            "total_frobenius_norm": round(math.sqrt(sum(f * f for f in frobs)), 6),
            "median_rank_utilization_pct": round(float(np.median(utils)), 2),
            "mean_rank_utilization_pct": round(float(np.mean(utils)), 2),
            "max_top1_energy_share": round(float(max(top1s)), 6),
        },
        "modules": modules,
        "transfer": {
            "bytes_fetched": bytes_fetched,
            "file_size": file_size,
            "transfer_ratio": round(bytes_fetched / max(file_size, 1), 6),
            **fetch_stats,
        },
        "http": http_receipt,
    }


# ---------------------------------------------------------------------------
# Text rendering
# ---------------------------------------------------------------------------

def render_diff_weights(report: dict[str, Any]) -> str:
    prov = report["provenance"]
    tr = report["transfer"]
    lines = [
        f"tensor-xray diff-weights | {report['a']} -> {report['b']}",
        f"  verdict: {prov['verdict']}",
        f"  summary: {prov['summary']}",
        f"  transfer: {tx._fmt_bytes(tr['bytes_fetched'])} / "
        f"{tx._fmt_bytes(tr['total_checkpoint_bytes'])} "
        f"({tr['transfer_ratio']:.2%}), chunks: {tr['a_chunks']}+{tr['b_chunks']}",
    ]
    for row in report["tensors"]:
        parts = [
            f"rel_l2={row['rel_l2_delta']:.4%}",
            f"cos={row['cosine']:.5f}",
            f"max={row['max_abs_delta']:.5g}",
        ]
        if "svd" in row:
            svd = row["svd"]
            parts.append(f"PR={svd['participation_ratio']:.2f}")
            parts.append(f"top1={svd['top1_energy_frac']:.1%}")
            parts.append(f"k95={svd['k95']}")
        if "surgery" in row:
            surg = row["surgery"]
            parts.append(f"alpha={surg['signal_alpha']:.3f}")
            parts.append(f"R2={surg['signal_r2_projection']:.3f}")
            parts.append(surg["operator_class"])
        lines.append(f"  {row['name']} ({row['dtype_a']}->{row['dtype_b']} {row['shape']}) | " + " ".join(parts))
    return "\n".join(lines)


def render_lora_svd(report: dict[str, Any]) -> str:
    s = report["summary"]
    tr = report["transfer"]
    lines = [
        f"tensor-xray lora-svd | {report['target']}",
        f"  modules: {s['module_count']}, total_frob={s['total_frobenius_norm']:.4f}, "
        f"median_rank_util={s['median_rank_utilization_pct']:.1f}%, "
        f"max_top1={s['max_top1_energy_share']:.1%}",
        f"  transfer: {tx._fmt_bytes(tr['bytes_fetched'])} / {tx._fmt_bytes(tr['file_size'])} "
        f"({tr['transfer_ratio']:.2%}), chunks: {tr['coalesced_chunks']}",
    ]
    for m in report["modules"]:
        lines.append(
            f"  {m['module']} [{m['out_features']}x{m['in_features']} r={m['nominal_rank']} s={m['scale']:.3g}] | "
            f"frob={m['frobenius_norm']:.4f} spec={m['spectral_norm']:.4f} "
            f"eff_r={m['effective_shannon_rank']:.2f} ({m['rank_utilization_pct']:.1f}%) "
            f"top1={m['top1_energy_share']:.1%}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Standalone CLI: python -m selfforge.tensor_xray_diff diff-weights|lora-svd
# ---------------------------------------------------------------------------

def _add_shared_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--api", default=tx.DEFAULT_API,
                        help=f"Hub API base (default {tx.DEFAULT_API})")
    parser.add_argument("--token", default=None,
                        help="bearer token; default $HF_TOKEN / $HUGGING_FACE_HUB_TOKEN")
    parser.add_argument("--timeout", type=float, default=30.0,
                        help="per-request timeout seconds")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--file", default=None,
                        help="explicit safetensors shard path")
    parser.add_argument("--tensors", action="append", default=None,
                        help="repeatable glob pattern selecting tensors/modules")
    parser.add_argument("--max-tensor-bytes", type=int, default=DEFAULT_MAX_TENSOR_BYTES,
                        help="per-tensor byte cap (default 32 MiB)")
    parser.add_argument("--max-total-bytes", type=int, default=DEFAULT_MAX_TOTAL_BYTES,
                        help="per-side total byte cap (default 128 MiB)")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="selfforge.tensor_xray_diff",
        description="Pure-NumPy HTTP byte-range tensor diffing, spectral surgery forensics, and thin-QR LoRA SVD.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dw = sub.add_parser("diff-weights", help="diff selected tensors between two HF revisions or local files")
    p_dw.add_argument("spec_a", help="OWNER/NAME[@rev] or local .safetensors/dir")
    p_dw.add_argument("spec_b", help="OWNER/NAME[@rev] or local .safetensors/dir")
    _add_shared_args(p_dw)
    p_dw.add_argument("--max-anchors", type=int, default=6,
                      help="maximum number of tensors to sample (default 6)")
    p_dw.add_argument("--max-rows", type=int, default=None,
                      help="optional leading-dimension row cap for byte-range slicing")
    p_dw.add_argument("--no-svd", action="store_true",
                      help="skip spectral SVD and surgery operator decomposition")

    p_ls = sub.add_parser("lora-svd", help="exact thin-QR PEFT LoRA singular spectra over byte ranges")
    p_ls.add_argument("target", help="OWNER/NAME[@rev] or local adapter dir/.safetensors")
    _add_shared_args(p_ls)
    p_ls.add_argument("--max-modules", type=int, default=64,
                      help="maximum number of LoRA modules to audit (default 64)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    client = tx.HubClient(
        api=args.api,
        token=args.token or (tx._env_token() if args.api == tx.DEFAULT_API else None),
        timeout=args.timeout,
    )
    try:
        if args.command == "diff-weights":
            report = cmd_diff_weights(
                client, args.spec_a, args.spec_b,
                file=args.file, patterns=args.tensors,
                max_anchors=args.max_anchors,
                max_tensor_bytes=args.max_tensor_bytes,
                max_total_bytes=args.max_total_bytes,
                max_rows=args.max_rows,
                compute_svd=not args.no_svd,
                compute_surgery=not args.no_svd,
            )
        else:
            report = cmd_lora_svd(
                client, args.target,
                file=args.file, patterns=args.tensors,
                max_modules=args.max_modules,
                max_tensor_bytes=args.max_tensor_bytes,
                max_total_bytes=args.max_total_bytes,
            )
    except (tx.TensorXrayError, http.client.HTTPException, OSError, ValueError) as exc:
        print(f"tensor-xray-diff: {exc}", file=sys.stderr)
        return 1
    if args.format == "json":
        print(json.dumps(report, indent=2, default=str))
    else:
        print(render_diff_weights(report) if report["command"] == "diff-weights"
              else render_lora_svd(report))
    return 0


__all__ = [
    "DEFAULT_COALESCE_GAP",
    "DEFAULT_MAX_TENSOR_BYTES",
    "DEFAULT_MAX_TOTAL_BYTES",
    "E4M3FN_CODEBOOK",
    "E5M2_CODEBOOK",
    "LocalSafetensorsFile",
    "RemoteSafetensorsFile",
    "SCHEMA",
    "classify_delta_provenance",
    "cmd_diff_weights",
    "cmd_lora_svd",
    "coalesce_spans",
    "compute_bbp_spike_metrics",
    "compute_tensor_delta",
    "decode_bf16_bytes",
    "decode_tensor_bytes",
    "decompose_surgery_operator",
    "exact_factored_svd_metrics",
    "fetch_tensors_decoded",
    "is_local_spec",
    "main",
    "render_diff_weights",
    "render_lora_svd",
    "select_anchor_tensors",
    "svd_spectrum_summary",
    "ue8m0_to_float32",
]


if __name__ == "__main__":
    raise SystemExit(main())
