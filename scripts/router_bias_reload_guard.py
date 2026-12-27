#!/usr/bin/env python3
"""Router-bias / aux-free load-balance reload guard (Halo T1-11).

MoE routers trained with aux-free load balancing (DeepSeek-V3 ``noaux_tc``,
Qwen3.5-MoE, gpt-oss, Kimi-K2, ...) store a small per-expert bias vector
separate from the router weight. It is tiny (``[num_experts]``) and easy to
lose silently: a safetensors key gets renamed or filtered during a LoRA
merge, a converter drops it, or an fp16/bf16 cast zeroes it. The model still
loads, still runs, and every eval quietly drops several points because the
load-balance correction is gone.

This guard finds those tensors across safetensors checkpoints (single file
or sharded directory), MLX ``.npz`` exports and GGUF exports, checks they are
not zeroed, and diffs a source checkpoint against a merged / exported target
for missing, zeroed, reshaped or silently changed router bias. It exits 44
(REFUSE) before an export or eval can run.

Recognised tensor spellings (HF safetensors, MLX, llama.cpp GGUF):

  * ``e_score_correction_bias`` — DeepSeek-V3 / Qwen3.5-MoE / Kimi-K2
    (``model.layers.N.mlp.gate.e_score_correction_bias``)
  * ``exp_probs_b`` — llama.cpp's DeepSeek-V3 ``noaux_tc`` GGUF spelling
    (``blk.N.exp_probs_b.bias``)
  * ``ffn_gate_inp_bias`` / ``ffn_gate_inp.bias`` / ``ffn_gate_inp_b`` —
    llama.cpp router-gate bias
  * ``router_bias`` / ``router.bias`` / ``router_gate.bias``
  * MoE ``gate.bias`` (``...mlp.gate.bias``, ``...block_sparse_moe.gate.bias``,
    ``...feed_forward.gate.bias``) — but NOT ``shared_expert_gate.bias`` or a
    ``gate_proj.bias`` projection
  * ``load_balance_bias`` / ``load_balancing_bias``

Pure stdlib + ``mmap``: safetensors headers are parsed directly (no torch /
safetensors import), GGUF headers are parsed directly (no gguf import), and
tensor data is only read for the small router-bias tensors.

Usage:
    python3 scripts/router_bias_reload_guard.py check merged_ckpt/
    python3 scripts/router_bias_reload_guard.py check merged_ckpt/ --baseline base_ckpt/
    python3 scripts/router_bias_reload_guard.py check model.gguf --json
    python3 scripts/router_bias_reload_guard.py diff base_ckpt/ export.gguf
    python3 scripts/router_bias_reload_guard.py diff base_ckpt/ lora_merged_ckpt/

Exit codes: 0 pass, 44 refuse (same convention as sft_overfit_guard /
gen8_data_template_hygiene).
"""
from __future__ import annotations

import argparse
import array
import ast
import hashlib
import json
import math
import mmap
import re
import struct
import sys
import threading
import zipfile
from contextlib import contextmanager, nullcontext
from pathlib import Path

SCHEMA = "selfforge-router-bias-reload-guard/1"
REFUSE = 44

SAFETENSORS_SUFFIX = ".safetensors"
NPZ_SUFFIX = ".npz"
GGUF_SUFFIX = ".gguf"

# ggml_type -> (name, block_size, bytes_per_block). Large/unknown ids are
# reported as GGML_<id>; their byte length is taken from the next tensor
# offset instead. Router biases are normally F32/F16/BF16.
GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8),
    28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36), 41: ("Q1_0", 128, 18),
}

GGUF_FIXED = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
              6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}
GGUF_STRING = 8
GGUF_ARRAY = 9

# big-endian descriptors are mapped to these after a byte swap
_NUMPY_DESCR = {
    "<f4": "F32", "<f2": "F16", "<f8": "F64",
    "<i8": "I64", "<i4": "I32", "<i2": "I16", "<i1": "I8", "|i1": "I8",
    "<u1": "U8", "|u1": "U8", "<u2": "U16", "<u4": "U32", "<u8": "U64",
    "|b1": "BOOL", "<c8": "C64", "<c16": "C128",
}

FLOAT_DTYPES = ("F32", "F16", "F64", "BF16")
DTYPE_BYTES = {"BOOL": 1, "I8": 1, "U8": 1, "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
               "I32": 4, "U32": 4, "F32": 4, "I64": 8, "U64": 8, "F64": 8,
               "C64": 8, "C128": 16}
_SWAP_CODES = {2: "H", 4: "I", 8: "Q"}


class CheckpointError(RuntimeError):
    """Malformed or unreadable checkpoint / unsupported format."""


# ---------------------------------------------------------------------------
# Router-bias tensor classification
# ---------------------------------------------------------------------------

_LAYER_PATTERNS = (
    re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)"),
    re.compile(r"(?:^|\.)blk\.(\d+)(?:\.|$)"),
    re.compile(r"(?:^|\.)layer\.(\d+)(?:\.|$)"),
    re.compile(r"(?:^|\.)h\.(\d+)(?:\.|$)"),
    re.compile(r"(?:^|\.)blocks\.(\d+)(?:\.|$)"),
)


def layer_index(name: str) -> int | None:
    """Layer number from an HF/MLX/GGUF tensor name, else None."""
    for pattern in _LAYER_PATTERNS:
        match = pattern.search(name)
        if match:
            return int(match.group(1))
    return None


def classify_router_bias(name: str) -> str | None:
    """Return the variant label when ``name`` is a router-bias /
    aux-free load-balance bias tensor, else None."""
    n = name.lower()
    leaf = n.rsplit(".", 1)[-1]
    if "e_score_correction_bias" in n:
        return "e_score_correction_bias"
    if "exp_probs_b" in n:
        return "exp_probs_b"
    if "load_balance_bias" in n or "load_balancing_bias" in n:
        return "load_balance_bias"
    if (re.search(r"(^|[._])ffn_gate_inp([._]?(?:bias|b))$", n)
            or leaf in {"ffn_gate_inp_bias", "ffn_gate_inp_b",
                        "gate_inp_bias", "gate_inp_b"}):
        return "ffn_gate_inp_bias"
    if (re.search(r"(^|[._])router([._]gate)?([._]bias|_bias)$", n)
            or leaf in {"router_bias", "router_gate_bias"}):
        return "router_bias"
    if leaf == "bias" and (n.endswith(".gate.bias") or n.endswith("_gate.bias")):
        if any(tok in n for tok in ("shared_expert_gate", "shared_gate", "shexp",
                                    "gate_proj")):
            return None
        if any(tok in n for tok in ("mlp.", ".mlp", "moe", "ffn", "feed_forward",
                                    "block_sparse_moe", "expert", "mixer")):
            return "gate_bias"
    return None


# ---------------------------------------------------------------------------
# Tensor refs and zero/value readers
# ---------------------------------------------------------------------------

class TensorRef:
    """A tensor located inside a checkpoint file (never its data)."""

    __slots__ = ("name", "variant", "layer", "shape", "dtype", "nbytes",
                 "file", "data_offset", "format", "zip_member", "zip_data_offset",
                 "swap_width")

    def __init__(self, *, name: str, variant: str, layer: int | None,
                 shape: tuple[int, ...], dtype: str, nbytes: int, file: Path,
                 data_offset: int, format: str, zip_member: str | None = None,
                 zip_data_offset: int = 0, swap_width: int = 0):
        self.name = name
        self.variant = variant
        self.layer = layer
        self.shape = tuple(int(d) for d in shape)
        self.dtype = dtype
        self.nbytes = int(nbytes)
        self.file = file
        self.data_offset = int(data_offset)
        self.format = format
        self.zip_member = zip_member
        self.zip_data_offset = int(zip_data_offset)
        self.swap_width = swap_width  # item width of big-endian data, else 0

    def match_key(self) -> tuple:
        """Cross-format matching key: (layer, router-bias family). Tensor
        names differ between HF/MLX and GGUF, but the layer index does not."""
        if self.layer is not None:
            return ("layer", self.layer)
        return ("global", self.variant)

    def describe(self) -> str:
        return (f"{self.name} [{self.format} {self.dtype} "
                f"shape={list(self.shape)} {self.nbytes}B]")


class Checkpoint:
    __slots__ = ("path", "format", "files", "router_tensors", "total_tensors")

    def __init__(self, path: Path, format: str, files: list[Path],
                 router_tensors: list[TensorRef], total_tensors: int):
        self.path = path
        self.format = format
        self.files = files
        self.router_tensors = router_tensors
        self.total_tensors = total_tensors


def _check_span(file: Path, name: str, dtype: str, shape, nbytes: int) -> None:
    """Refuse a tensor whose byte span does not match dtype x shape."""
    if any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape):
        raise CheckpointError(f"{file}: tensor {name!r} has an invalid shape {shape!r}")
    width = DTYPE_BYTES.get(dtype.upper())
    if width is not None and nbytes != math.prod(shape) * width:
        raise CheckpointError(
            f"{file}: tensor {name!r} span is {nbytes} bytes but {dtype} "
            f"{list(shape)} needs {math.prod(shape) * width}")


_NPZ = threading.local()


def _npz_for(file: Path):
    """Borrow the invocation's archive, or open one that the reader owns."""
    handles = getattr(_NPZ, "handles", None)
    if handles is None:
        return zipfile.ZipFile(file)
    st = file.stat()
    sig = (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)
    cached = handles.get(file)
    if cached is not None and cached[0] == sig:
        return nullcontext(cached[1])
    zf = zipfile.ZipFile(file)
    if cached is not None:
        cached[1].close()
    handles[file] = (sig, zf)
    return nullcontext(zf)


@contextmanager
def _npz_owned():
    """Nested calls reuse archives; independent threads never share them."""
    if hasattr(_NPZ, "handles"):
        yield
        return
    handles = _NPZ.handles = {}
    try:
        yield
    finally:
        del _NPZ.handles
        for _, zf in handles.values():
            zf.close()


def _iter_tensor_bytes(tensor: TensorRef, chunk_size: int = 1 << 20):
    """Yield the tensor's little-endian bytes in chunks, never reading it all at once."""
    if tensor.format == "npz":
        with _npz_for(tensor.file) as zf, zf.open(tensor.zip_member) as fh:
            skip = tensor.zip_data_offset
            while skip > 0:
                chunk = fh.read(min(skip, chunk_size))
                if not chunk:
                    raise CheckpointError(f"{tensor.file}: truncated npy header")
                skip -= len(chunk)
            remaining = tensor.nbytes
            while remaining > 0:
                want = min(remaining, chunk_size)
                chunk = fh.read(want)
                if len(chunk) != want:
                    raise CheckpointError(f"{tensor.file}: truncated tensor {tensor.name}")
                remaining -= want
                if tensor.swap_width:
                    items = array.array(_SWAP_CODES[tensor.swap_width], chunk)
                    items.byteswap()
                    chunk = items.tobytes()
                yield chunk
        return
    with open(tensor.file, "rb") as fh:
        fh.seek(tensor.data_offset)
        remaining = tensor.nbytes
        while remaining > 0:
            chunk = fh.read(min(remaining, chunk_size))
            if not chunk:
                raise CheckpointError(f"{tensor.file}: truncated tensor {tensor.name}")
            remaining -= len(chunk)
            yield chunk


def tensor_is_zero(tensor: TensorRef) -> bool:
    """True when every value is zero (a zeroed bias vector, -0.0 included) or
    the tensor is empty. Byte-level check: exact for every float/int dtype."""
    if tensor.nbytes <= 0:
        return True
    dtype = tensor.dtype.upper()
    width = DTYPE_BYTES[dtype] if dtype in FLOAT_DTYPES else 0
    pos = 0
    for chunk in _iter_tensor_bytes(tensor):
        # -0.0 is all zero bytes except 0x80 in the last (sign) byte
        signs = chunk[(width - 1 - pos) % width::width].count(0x80) if width else 0
        if chunk.count(0) + signs != len(chunk):
            return False
        pos += len(chunk)
    return True


def tensor_sha256(tensor: TensorRef) -> str:
    digest = hashlib.sha256()
    for chunk in _iter_tensor_bytes(tensor):
        digest.update(chunk)
    return digest.hexdigest()


def decode_float_values(tensor: TensorRef, max_bytes: int = 16 * 1024 * 1024) -> list[float] | None:
    """Decode a small F32/F16/F64/BF16 tensor into a flat list of floats, or
    None when the dtype is not a decodable float type / the tensor is large."""
    dtype = tensor.dtype.upper()
    if dtype not in FLOAT_DTYPES or tensor.nbytes > max_bytes:
        return None
    raw = b"".join(_iter_tensor_bytes(tensor))
    if dtype == "F32":
        if tensor.nbytes % 4:
            return None
        return list(struct.unpack(f"<{tensor.nbytes // 4}f", raw))
    if dtype == "F64":
        if tensor.nbytes % 8:
            return None
        return list(struct.unpack(f"<{tensor.nbytes // 8}d", raw))
    if dtype == "F16":
        if tensor.nbytes % 2:
            return None
        return list(struct.unpack(f"<{tensor.nbytes // 2}e", raw))
    # BF16: top 16 bits of an IEEE-754 float32
    if tensor.nbytes % 2:
        return None
    halves = struct.unpack(f"<{tensor.nbytes // 2}H", raw)
    return [struct.unpack("<f", struct.pack("<I", h << 16))[0] for h in halves]


def _has_non_finite(values: list[float] | None) -> bool:
    return values is not None and not all(map(math.isfinite, values))


# ---------------------------------------------------------------------------
# Checkpoint scanners
# ---------------------------------------------------------------------------

def _scan_safetensors(files: list[Path]) -> tuple[list[TensorRef], int]:
    tensors: list[TensorRef] = []
    seen: dict[str, Path] = {}
    total = 0
    for file in files:
        size = file.stat().st_size
        if size < 8:
            raise CheckpointError(f"{file}: too small to be a safetensors file")
        with open(file, "rb") as fh:
            header_len, = struct.unpack("<Q", fh.read(8))
            if header_len > size - 8 or header_len == 0:
                raise CheckpointError(f"{file}: invalid safetensors header length {header_len}")
            header_bytes = fh.read(header_len)
        try:
            header = json.loads(header_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise CheckpointError(f"{file}: malformed safetensors header: {exc}") from exc
        if not isinstance(header, dict):
            raise CheckpointError(f"{file}: safetensors header is not an object")
        data_start = 8 + header_len
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(meta, dict):
                raise CheckpointError(f"{file}: bad tensor entry {name!r}")
            dtype = meta.get("dtype")
            shape = meta.get("shape")
            offsets = meta.get("data_offsets")
            if (not isinstance(dtype, str) or not isinstance(shape, list)
                    or not isinstance(offsets, list) or len(offsets) != 2):
                raise CheckpointError(f"{file}: bad tensor entry {name!r}: {meta!r}")
            begin, end = int(offsets[0]), int(offsets[1])
            if begin < 0 or end < begin or data_start + end > size:
                raise CheckpointError(f"{file}: tensor {name!r} data offsets out of range")
            total += 1
            variant = classify_router_bias(name)
            if variant is None:
                continue
            if name in seen:
                raise CheckpointError(f"duplicate tensor {name!r} in {seen[name]} and {file}")
            seen[name] = file
            _check_span(file, name, dtype, shape, end - begin)
            tensors.append(TensorRef(
                name=name, variant=variant, layer=layer_index(name),
                shape=tuple(shape), dtype=dtype, nbytes=end - begin, file=file,
                data_offset=data_start + begin, format="safetensors"))
    return tensors, total


class _BoundedMember:
    """Raw member bytes read off the shared archive file, clamped to the
    member's declared data region so a truncated or lying local header
    cannot slide the npy-header read into the next member (or past EOF)."""

    __slots__ = ("_fp", "_left")

    def __init__(self, fp, offset, size):
        self._fp = fp
        fp.seek(offset)
        self._left = size

    def read(self, n=-1):
        if self._left <= 0:
            return b""
        if n is None or n < 0 or n > self._left:
            n = self._left
        data = self._fp.read(n)
        self._left -= len(data)
        return data

    def close(self):
        pass


def _npy_header_info(file: Path, zf: zipfile.ZipFile, info: zipfile.ZipInfo
                     ) -> tuple[str, tuple[int, ...], int, int, int]:
    """Return (dtype, shape, data_offset_in_member, nbytes, swap_width) for a .npy member."""
    # Read the local file header straight off the archive: zf.open() builds a
    # decompressor stream per member just to fetch a ~100-byte npy header.
    fp = zf.fp
    local = b""
    if info.compress_type == zipfile.ZIP_STORED:
        fp.seek(info.header_offset)
        local = fp.read(30)
    if len(local) == 30 and local[:4] == b"PK\x03\x04":
        name_len, extra_len = struct.unpack_from("<HH", local, 26)
        fh = _BoundedMember(fp, info.header_offset + 30 + name_len + extra_len,
                            info.compress_size)
    else:
        fh = zf.open(info)  # compressed or exotic layout: the decompressor path still works
    try:
        magic = fh.read(6)
        if magic != b"\x93NUMPY":
            raise CheckpointError(f"{file}:{info.filename}: not a .npy member")
        version = fh.read(2)
        if len(version) != 2:
            raise CheckpointError(f"{file}:{info.filename}: truncated npy header")
        major = version[0]
        if major == 1:
            raw_hlen = fh.read(2)
            prefix = 10
        elif major in (2, 3):
            raw_hlen = fh.read(4)
            prefix = 12
        else:
            raise CheckpointError(f"{file}:{info.filename}: unsupported npy version {major}")
        if len(raw_hlen) != (2 if major == 1 else 4):
            raise CheckpointError(f"{file}:{info.filename}: truncated npy header")
        hlen, = struct.unpack("<H" if major == 1 else "<I", raw_hlen)
        header_raw = fh.read(hlen)
        if len(header_raw) != hlen:
            raise CheckpointError(f"{file}:{info.filename}: truncated npy header")
    finally:
        fh.close()
    try:
        header = ast.literal_eval(header_raw.decode("latin1"))
    except (SyntaxError, ValueError) as exc:
        raise CheckpointError(f"{file}:{info.filename}: malformed npy header: {exc}") from exc
    if not isinstance(header, dict) or "descr" not in header or "shape" not in header:
        raise CheckpointError(f"{file}:{info.filename}: bad npy header")
    descr = str(header["descr"])
    swap_width = 0
    if re.fullmatch(r">[fiu][248]", descr):
        swap_width = int(descr[2])
        descr = "<" + descr[1:]
    dtype = _NUMPY_DESCR.get(descr.lower(), descr)
    shape = tuple(int(d) for d in header["shape"])
    data_offset = prefix + hlen
    nbytes = info.file_size - data_offset
    if nbytes < 0:
        raise CheckpointError(f"{file}:{info.filename}: truncated npy data")
    return dtype, shape, data_offset, nbytes, swap_width


def _scan_npz(files: list[Path]) -> tuple[list[TensorRef], int]:
    tensors: list[TensorRef] = []
    total = 0
    for file in files:
        try:
            zf = zipfile.ZipFile(file)
        except zipfile.BadZipFile as exc:
            raise CheckpointError(f"{file}: not a valid .npz archive") from exc
        with zf:
            for info in sorted(zf.infolist(), key=lambda i: i.filename):
                if not info.filename.endswith(".npy"):
                    continue
                name = info.filename[:-4].replace("/", ".")
                dtype, shape, data_offset, nbytes, swap_width = _npy_header_info(file, zf, info)
                total += 1
                variant = classify_router_bias(name)
                if variant is None:
                    continue
                _check_span(file, name, dtype, shape, nbytes)
                tensors.append(TensorRef(
                    name=name, variant=variant, layer=layer_index(name),
                    shape=shape, dtype=dtype, nbytes=nbytes, file=file,
                    data_offset=0, format="npz", zip_member=info.filename,
                    zip_data_offset=data_offset, swap_width=swap_width))
    return tensors, total


def _read_gguf_str(buf, off: int, *, decode: bool = True) -> tuple[str | None, int]:
    size, = struct.unpack_from("<Q", buf, off)
    off += 8
    if off + size > len(buf):
        raise CheckpointError("truncated GGUF string")
    if not decode:
        return None, off + size
    return bytes(buf[off:off + size]).decode("utf-8", "replace"), off + size


def _gguf_read_value(buf, vtype: int, off: int):
    """Read or skip one GGUF metadata value; arrays are skipped, not stored."""
    if vtype == GGUF_STRING:
        return _read_gguf_str(buf, off)
    if vtype == GGUF_ARRAY:
        etype, = struct.unpack_from("<I", buf, off)
        off += 4
        count, = struct.unpack_from("<Q", buf, off)
        off += 8
        if etype == GGUF_STRING:
            for _ in range(count):
                _, off = _read_gguf_str(buf, off, decode=False)
            return None, off
        if etype in GGUF_FIXED:
            elem = struct.calcsize(GGUF_FIXED[etype])
            return None, off + elem * count
        raise CheckpointError(f"unsupported GGUF array element type {etype}")
    if vtype in GGUF_FIXED:
        fmt = GGUF_FIXED[vtype]
        return struct.unpack_from(fmt, buf, off)[0], off + struct.calcsize(fmt)
    raise CheckpointError(f"unknown GGUF metadata value type {vtype}")


def _scan_gguf(file: Path) -> tuple[list[TensorRef], int]:
    size = file.stat().st_size
    if size < 24:
        raise CheckpointError(f"{file}: too small to be a GGUF file")
    with open(file, "rb") as fh:
        with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf:
            if bytes(buf[:4]) != b"GGUF":
                raise CheckpointError(f"{file}: not a GGUF file (bad magic)")
            off = 4
            version, = struct.unpack_from("<I", buf, off)
            off += 4
            if version not in (2, 3):
                raise CheckpointError(f"{file}: unsupported GGUF version {version}")
            n_tensors, n_kv = struct.unpack_from("<QQ", buf, off)
            off += 16
            kv: dict = {}
            for _ in range(n_kv):
                key, off = _read_gguf_str(buf, off)
                vtype, = struct.unpack_from("<I", buf, off)
                off += 4
                value, off = _gguf_read_value(buf, vtype, off)
                kv[key] = value
            infos = []
            for _ in range(n_tensors):
                name, off = _read_gguf_str(buf, off)
                ndim, = struct.unpack_from("<I", buf, off)
                off += 4
                if 8 * ndim > size - off:
                    raise CheckpointError(f"{file}: truncated GGUF tensor table")
                dims = struct.unpack_from("<" + "Q" * ndim, buf, off) if ndim else ()
                off += 8 * ndim
                ggml_type, = struct.unpack_from("<I", buf, off)
                off += 4
                rel_offset, = struct.unpack_from("<Q", buf, off)
                off += 8
                infos.append((name, dims, ggml_type, rel_offset))
            alignment = kv.get("general.alignment")
            if not isinstance(alignment, int) or alignment <= 0:
                alignment = 32
            data_start = off + ((alignment - off % alignment) % alignment)
            if data_start > size:
                raise CheckpointError(f"{file}: GGUF header exceeds file size")
            rel_offsets = sorted({info[3] for info in infos})
            tensors: list[TensorRef] = []
            for name, dims, ggml_type, rel_offset in infos:
                info = GGML_TYPES.get(ggml_type)
                dtype = info[0] if info else f"GGML_{ggml_type}"
                nelem = math.prod(dims) if dims else 1
                nbytes = None
                if info is not None:
                    _, block, type_size = info
                    if nelem % block == 0:
                        nbytes = (nelem // block) * type_size
                if nbytes is None:
                    next_offsets = [o for o in rel_offsets if o > rel_offset]
                    end_rel = next_offsets[0] if next_offsets else (size - data_start)
                    nbytes = max(0, end_rel - rel_offset)
                if data_start + rel_offset + nbytes > size:
                    raise CheckpointError(f"{file}: tensor {name!r} data out of range")
                variant = classify_router_bias(name)
                if variant is None:
                    continue
                if any(rel_offset < o < rel_offset + nbytes for o in rel_offsets):
                    raise CheckpointError(f"{file}: tensor {name!r} overlaps the next tensor")
                tensors.append(TensorRef(
                    name=name, variant=variant, layer=layer_index(name),
                    shape=tuple(dims), dtype=dtype, nbytes=nbytes, file=file,
                    data_offset=data_start + rel_offset, format="gguf"))
            return tensors, n_tensors


def _discover(path: Path) -> tuple[str, list[Path]]:
    if not path.exists():
        raise CheckpointError(f"checkpoint not found: {path}")
    if path.is_dir():
        children = sorted(p for p in path.iterdir() if p.is_file())
        for fmt, suffix in (("safetensors", SAFETENSORS_SUFFIX),
                            ("npz", NPZ_SUFFIX), ("gguf", GGUF_SUFFIX)):
            found = [p for p in children if p.suffix.lower() == suffix]
            if found:
                return fmt, found
        raise CheckpointError(
            f"no *{SAFETENSORS_SUFFIX} / *{NPZ_SUFFIX} / *{GGUF_SUFFIX} files in {path}")
    suffix = path.suffix.lower()
    if suffix == SAFETENSORS_SUFFIX:
        return "safetensors", [path]
    if suffix == NPZ_SUFFIX:
        return "npz", [path]
    if suffix == GGUF_SUFFIX:
        return "gguf", [path]
    raise CheckpointError(f"unsupported checkpoint file (want safetensors/.npz/.gguf): {path}")


def scan_checkpoint(path: Path) -> Checkpoint:
    """Scan a checkpoint for router-bias tensors without loading the model."""
    path = Path(path)
    fmt, files = _discover(path)
    try:
        if fmt == "safetensors":
            tensors, total = _scan_safetensors(files)
        elif fmt == "npz":
            tensors, total = _scan_npz(files)
        else:
            tensors, total = [], 0
            for file in files:
                file_tensors, file_total = _scan_gguf(file)
                tensors.extend(file_tensors)
                total += file_total
    except (struct.error, OverflowError) as exc:
        raise CheckpointError(f"{path}: truncated or malformed header: {exc}") from exc
    tensors.sort(key=lambda t: (t.layer if t.layer is not None else -1, t.name))
    return Checkpoint(path, fmt, files, tensors, total)


# ---------------------------------------------------------------------------
# Guard checks
# ---------------------------------------------------------------------------

def _config_expects_router_bias(path: Path) -> bool:
    """True when a sibling/parent config.json declares aux-free balancing
    (DeepSeek-V3 ``noaux_tc`` or an explicit aux-free / router-bias flag)."""
    if path.is_dir():
        cfg = path / "config.json"
    else:
        cfg = path.parent / "config.json"
    if not cfg.is_file():
        return False
    try:
        data = json.loads(cfg.read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    if str(data.get("topk_method", "")).lower() in ("noaux_tc", "noaux"):
        return True
    for key in ("aux_free", "aux_free_balancing", "use_aux_free_balancing",
                "router_bias", "use_router_bias", "e_score_correction_bias",
                "use_e_score_correction_bias"):
        if data.get(key) is True:
            return True
    return False


def _tensor_report(tensor: TensorRef, zeroed: bool, **extra) -> dict:
    out = {
        "name": tensor.name,
        "variant": tensor.variant,
        "layer": tensor.layer,
        "shape": list(tensor.shape),
        "dtype": tensor.dtype,
        "nbytes": tensor.nbytes,
        "format": tensor.format,
        "file": str(tensor.file),
        "zeroed": zeroed,
    }
    out.update(extra)
    return out


def _validate_tolerances(atol: float, rtol: float) -> None:
    for name, value in (("atol", atol), ("rtol", rtol)):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0):
            raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")


@_npz_owned()
def check_checkpoint(path: Path, *, require_router_bias: bool = False,
                     baseline: Path | None = None, allow_changed: bool = False,
                     atol: float = 1e-6, rtol: float = 1e-5) -> dict:
    """Scan one checkpoint for zeroed / malformed router-bias tensors and
    (optionally) diff it against ``baseline``."""
    _validate_tolerances(atol, rtol)
    cp = scan_checkpoint(path)
    failures: list[str] = []
    warnings: list[str] = []
    tensors: list[dict] = []
    for tensor in cp.router_tensors:
        zeroed = tensor_is_zero(tensor)
        tensors.append(_tensor_report(tensor, zeroed))
        if zeroed:
            failures.append(
                f"ZEROED router-bias tensor {tensor.describe()} — aux-free MoE load "
                "balancing is silently disabled")
        if _has_non_finite(decode_float_values(tensor)):
            failures.append(f"NON-FINITE router-bias tensor {tensor.describe()}")
        if len(tensor.shape) != 1 or not tensor.shape or tensor.shape[0] <= 0:
            failures.append(
                f"BAD SHAPE router-bias tensor {tensor.describe()} — expected a 1-D "
                "[num_experts] vector")
    expects = require_router_bias or _config_expects_router_bias(cp.path)
    if not cp.router_tensors:
        message = ("no router-bias / aux-free load-balance tensors found "
                   "(e_score_correction_bias, router.bias, gate.bias, exp_probs_b, "
                   "ffn_gate_inp_bias)")
        if expects:
            failures.append(message + " — the model config declares aux-free balancing")
        else:
            warnings.append(message)
    receipt = {
        "schema": SCHEMA,
        "check": "router_bias_check",
        "ok": not failures,
        "checkpoint": {"path": str(cp.path), "format": cp.format,
                       "files": [str(f) for f in cp.files],
                       "total_tensors": cp.total_tensors,
                       "router_bias_tensors": len(cp.router_tensors),
                       "expects_router_bias": expects},
        "tensors": tensors,
        "failures": failures,
        "warnings": warnings,
    }
    if baseline is not None:
        diff = diff_checkpoints(baseline, cp.path, allow_changed=allow_changed,
                                atol=atol, rtol=rtol)
        receipt["baseline_diff"] = diff
        receipt["failures"].extend(f"baseline: {f}" for f in diff["failures"])
        receipt["warnings"].extend(f"baseline: {w}" for w in diff["warnings"])
        receipt["ok"] = not receipt["failures"]
    return receipt


def _group_by_key(tensors: list[TensorRef]) -> dict[tuple, list[TensorRef]]:
    groups: dict[tuple, list[TensorRef]] = {}
    for tensor in tensors:
        groups.setdefault(tensor.match_key(), []).append(tensor)
    for group in groups.values():
        group.sort(key=lambda t: t.name)
    return groups


def _pick_target(source: TensorRef, candidates: list[TensorRef],
                 used: set[str]) -> TensorRef | None:
    free = [t for t in candidates if t.name not in used]
    if not free:
        return None
    for candidate in free:
        if candidate.name == source.name:
            return candidate
    for candidate in free:
        if candidate.variant == source.variant:
            return candidate
    return free[0]


def _compare_pair(source: TensorRef, target: TensorRef, *,
                  allow_changed: bool, atol: float, rtol: float) -> dict:
    src_zero = tensor_is_zero(source)
    tgt_zero = tensor_is_zero(target)
    failures: list[str] = []
    warnings: list[str] = []
    max_abs_diff: float | None = None
    changed: bool | None = None
    value_check = "not_compared"
    if src_zero:
        failures.append(f"SOURCE_ZEROED router-bias tensor {source.describe()} — "
                        "the source checkpoint itself is corrupt")
    if tgt_zero:
        failures.append(f"ZEROED router-bias tensor {target.describe()} — the target "
                        "lost its aux-free load-balance bias")
    if _has_non_finite(decode_float_values(target)):
        failures.append(f"NON-FINITE router-bias tensor {target.describe()}")
    if tuple(source.shape) != tuple(target.shape):
        failures.append(f"SHAPE router-bias tensor {target.name}: "
                        f"{list(source.shape)} -> {list(target.shape)}")
    elif not src_zero and not tgt_zero:
        src_vals = decode_float_values(source)
        tgt_vals = decode_float_values(target)
        if src_vals is not None and tgt_vals is not None and len(src_vals) == len(tgt_vals):
            value_check = "floats"
            if _has_non_finite(src_vals) or _has_non_finite(tgt_vals):
                # max() silently ignores a NaN that is not first
                changed = tensor_sha256(source) != tensor_sha256(target)
            else:
                raw_max = max((abs(a - b) for a, b in zip(src_vals, tgt_vals)), default=0.0)
                scale = max((abs(v) for v in src_vals), default=0.0)
                changed = raw_max > atol + rtol * scale
                # two finite float64 values can still differ by inf
                max_abs_diff = raw_max if math.isfinite(raw_max) else None
        elif source.dtype == target.dtype:
            value_check = "bytes"
            changed = tensor_sha256(source) != tensor_sha256(target)
        else:
            warnings.append(
                f"router-bias values not compared for {source.name} -> {target.name}: "
                f"dtype {source.dtype} -> {target.dtype}")
        if changed:
            detail = (f" (max_abs_diff={max_abs_diff:g})" if max_abs_diff is not None else "")
            message = (f"CHANGED router-bias tensor {source.name} -> {target.name}{detail} — "
                       "a LoRA merge / export must preserve the router bias")
            if allow_changed:
                warnings.append(message + " [allowed]")
            else:
                failures.append(message)
    return {
        "source": source.name,
        "target": target.name,
        "layer": source.layer,
        "variant": source.variant,
        "source_dtype": source.dtype,
        "target_dtype": target.dtype,
        "source_format": source.format,
        "target_format": target.format,
        "source_shape": list(source.shape),
        "target_shape": list(target.shape),
        "source_zeroed": src_zero,
        "target_zeroed": tgt_zero,
        "value_check": value_check,
        "max_abs_diff": max_abs_diff,
        "changed": changed,
        "failures": failures,
        "warnings": warnings,
    }


@_npz_owned()
def diff_checkpoints(source: Path, target: Path, *, allow_changed: bool = False,
                     atol: float = 1e-6, rtol: float = 1e-5) -> dict:
    """Diff router-bias tensors between a source checkpoint and a merged /
    exported target, matching by layer across naming conventions."""
    _validate_tolerances(atol, rtol)
    src = scan_checkpoint(source)
    tgt = scan_checkpoint(target)
    failures: list[str] = []
    warnings: list[str] = []
    pairs: list[dict] = []
    used_target_names: set[str] = set()
    src_groups = _group_by_key(src.router_tensors)
    tgt_groups = _group_by_key(tgt.router_tensors)
    for key in sorted(src_groups, key=lambda k: (str(k[0]), str(k[1]))):
        src_group = src_groups[key]
        candidates = tgt_groups.get(key, [])
        if not candidates:
            names = ", ".join(t.name for t in src_group)
            failures.append(
                f"MISSING router-bias tensor(s) for {key[0]} {key[1]}: source has {names} "
                f"but target ({tgt.format}) has none")
            continue
        for source_tensor in src_group:
            target_tensor = _pick_target(source_tensor, candidates, used_target_names)
            if target_tensor is None:
                failures.append(
                    f"MISSING router-bias tensor {source_tensor.describe()} — target has "
                    f"only {len(candidates)} tensor(s) for {key[0]} {key[1]}")
                continue
            used_target_names.add(target_tensor.name)
            pair = _compare_pair(source_tensor, target_tensor, allow_changed=allow_changed,
                                 atol=atol, rtol=rtol)
            pairs.append(pair)
            failures.extend(pair["failures"])
            warnings.extend(pair["warnings"])
    for key in sorted(tgt_groups, key=lambda k: (str(k[0]), str(k[1]))):
        for extra in tgt_groups[key]:
            if extra.name in used_target_names:
                continue
            zeroed = tensor_is_zero(extra)
            warnings.append(f"EXTRA router-bias tensor in target not present in source: "
                            f"{extra.describe()}")
            if zeroed:
                failures.append(f"EXTRA ZEROED router-bias tensor {extra.describe()}")
            if _has_non_finite(decode_float_values(extra)):
                failures.append(f"EXTRA NON-FINITE router-bias tensor {extra.describe()}")
    if not src.router_tensors and not tgt.router_tensors:
        warnings.append("neither checkpoint contains router-bias tensors "
                        "(dense model or a router without aux-free bias)")
    return {
        "schema": SCHEMA,
        "check": "router_bias_diff",
        "ok": not failures,
        "source": {"path": str(src.path), "format": src.format,
                   "files": [str(f) for f in src.files],
                   "total_tensors": src.total_tensors,
                   "router_bias_tensors": len(src.router_tensors)},
        "target": {"path": str(tgt.path), "format": tgt.format,
                   "files": [str(f) for f in tgt.files],
                   "total_tensors": tgt.total_tensors,
                   "router_bias_tensors": len(tgt.router_tensors)},
        "allow_changed": allow_changed,
        "atol": atol,
        "rtol": rtol,
        "pairs": pairs,
        "failures": failures,
        "warnings": warnings,
    }


class RouterBiasError(RuntimeError):
    """Raised by assert_router_bias_preserved when the guard refuses."""


def assert_router_bias_preserved(source: Path, target: Path, **kwargs) -> dict:
    """Pipeline hook: raise RouterBiasError before an export/eval if the
    target lost or zeroed its router bias; return the receipt when ok."""
    receipt = diff_checkpoints(source, target, **kwargs)
    if not receipt["ok"]:
        raise RouterBiasError("; ".join(receipt["failures"]))
    return receipt


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _refusal(check: str, message: str) -> dict:
    return {"schema": SCHEMA, "check": check, "ok": False, "failures": [message]}


def _text_receipt(receipt: dict) -> str:
    lines = [f"{SCHEMA} {receipt.get('check', '')}: "
             f"{'ok' if receipt.get('ok') else 'REFUSE'}"]
    for section in ("checkpoint", "source", "target"):
        info = receipt.get(section)
        if isinstance(info, dict):
            lines.append(f"  {section}: {info.get('path')} [{info.get('format')}] "
                         f"router_bias={info.get('router_bias_tensors')} "
                         f"total={info.get('total_tensors')}")
    for tensor in receipt.get("tensors") or []:
        state = "zeroed" if tensor.get("zeroed") else "ok"
        lines.append(f"  {state}: {tensor.get('name')} {tensor.get('dtype')} "
                     f"{tensor.get('shape')}")
    for pair in receipt.get("pairs") or []:
        state = "ok" if not pair.get("failures") else "FAIL"
        lines.append(f"  {state}: {pair.get('source')} -> {pair.get('target')} "
                     f"({pair.get('value_check')})")
    for failure in receipt.get("failures") or []:
        lines.append(f"  failure: {failure}")
    for warning in receipt.get("warnings") or []:
        lines.append(f"  warning: {warning}")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    ck = sub.add_parser("check", help="scan a checkpoint for zeroed/missing router bias")
    ck.add_argument("checkpoint", type=Path)
    ck.add_argument("--baseline", type=Path,
                    help="also diff against this source checkpoint")
    ck.add_argument("--require-router-bias", action="store_true",
                    help="refuse when no router-bias tensor is found")
    ck.add_argument("--allow-changed", action="store_true")
    ck.add_argument("--atol", type=float, default=1e-6)
    ck.add_argument("--rtol", type=float, default=1e-5)
    ck.add_argument("--json", action="store_true")

    df = sub.add_parser("diff", help="diff router bias between source and merged/exported target")
    df.add_argument("source", type=Path)
    df.add_argument("target", type=Path)
    df.add_argument("--allow-changed", action="store_true")
    df.add_argument("--atol", type=float, default=1e-6)
    df.add_argument("--rtol", type=float, default=1e-5)
    df.add_argument("--json", action="store_true")

    args = ap.parse_args(argv)
    try:
        if args.cmd == "check":
            receipt = check_checkpoint(
                args.checkpoint, require_router_bias=args.require_router_bias,
                baseline=args.baseline, allow_changed=args.allow_changed,
                atol=args.atol, rtol=args.rtol)
        else:
            receipt = diff_checkpoints(args.source, args.target,
                                       allow_changed=args.allow_changed,
                                       atol=args.atol, rtol=args.rtol)
    except (CheckpointError, OSError, ValueError) as exc:
        receipt = _refusal("router_bias_guard", str(exc))
    if args.json:
        print(json.dumps(receipt, indent=2, allow_nan=False))
    else:
        print(_text_receipt(receipt), end="")
    return 0 if receipt["ok"] else REFUSE


if __name__ == "__main__":
    sys.exit(main())
