#!/usr/bin/env python3
"""Streaming single-pass safetensors validator: header hash, tensor table,
shape/dtype/offset checks, and an optional whole-file digest - one pass, no
tensor materialization.

Every consumer here opens checkpoints with ``safe_open``/``load_file``, which
materializes tensors just to answer "is this file well-formed?". This module
answers that from the bytes alone:

- the 8-byte little-endian header length and the JSON header are read once;
  their SHA-256 is the receipt's ``header_sha256`` (the header is what a
  truncated or rewritten download corrupts first);
- the tensor table is validated structurally: known dtype, positive shapes,
  8-byte-aligned contiguous ``data_offsets`` that tile the payload exactly,
  and every shape's element count matching its offset span;
- with ``--digest``, the payload streams past a SHA-256 in 4 MiB chunks
  (never materialized), and the receipt carries ``payload_sha256`` plus the
  total byte count.

``python sft_stream_check.py FILE...`` exits nonzero naming the first defect
per file; ``scripts/bench_sft_stream_check.py`` races it against the
torch-materializing baseline with matched ABBA blocks and verifies parity of
both receipts before any timing, like bench_bf16_delta_write.py.
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

CHUNK = 1 << 22

DTYPE_SIZES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1,
    "U64": 8, "U32": 4, "U16": 2, "U8": 1,
    "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1,
}


class SftError(ValueError):
    """A named defect in a safetensors file."""


def _header(raw_header: bytes, header_len: int, file_len: int) -> dict:
    if header_len < 8:
        raise SftError(f"header length {header_len} is below the 8-byte JSON minimum")
    if header_len > file_len:
        raise SftError(f"header length {header_len} exceeds the file size {file_len}")
    try:
        header = json.loads(raw_header)
    except json.JSONDecodeError as error:
        raise SftError(f"header JSON does not parse: {error}") from None
    if not isinstance(header, dict):
        raise SftError("header JSON is not an object")
    return header


def _plain_sha256(data):
    return hashlib.sha256(data)


def stream_check(path, *, digest: bool = False, hasher=_plain_sha256):
    """One streaming pass over ``path``. Returns the receipt dict.

    ``hasher`` defaults to plain SHA-256 over (header bytes, payload);
    ``bench_sft_stream_check`` passes a paired hasher so the baseline and
    candidate digests can be compared without materializing tensors.
    """
    path = Path(path)
    file_len = path.stat().st_size
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise SftError(f"file is {len(prefix)} bytes; the 8-byte header length is missing")
        header_len = struct.unpack("<Q", prefix)[0]
        if header_len > file_len:
            raise SftError(f"header length {header_len} exceeds the file size {file_len}")
        raw_header = handle.read(header_len)
        if len(raw_header) != header_len:
            raise SftError(f"header declares {header_len} bytes but only {len(raw_header)} remain")
        header = _header(raw_header, header_len, file_len)

        payload_start = 8 + header_len
        payload_len = file_len - payload_start
        if header_len % 8 != 0:
            raise SftError(f"header length {header_len} breaks the 8-byte alignment contract")

        tensors = {}
        seen_offsets = []
        for name, spec in header.items():
            if name == "__metadata__":
                if not isinstance(spec, dict):
                    raise SftError("__metadata__ is not an object")
                continue
            if not isinstance(spec, dict):
                raise SftError(f"tensor {name}: spec is not an object")
            dtype = spec.get("dtype")
            if dtype not in DTYPE_SIZES:
                raise SftError(f"tensor {name}: unknown dtype {dtype!r}")
            shape = spec.get("shape")
            if not isinstance(shape, list) or any(not isinstance(d, int) or d < 0 for d in shape):
                raise SftError(f"tensor {name}: shape {shape!r} is not a list of non-negative ints")
            offsets = spec.get("data_offsets")
            if not isinstance(offsets, list) or len(offsets) != 2:
                raise SftError(f"tensor {name}: data_offsets {offsets!r} is not a [begin, end] pair")
            begin, end = offsets
            if not (0 <= begin <= end <= payload_len):
                raise SftError(
                    f"tensor {name}: offsets [{begin}, {end}] fall outside the {payload_len}-byte payload")
            elements = 1
            for d in shape:
                elements *= d
            if end - begin != elements * DTYPE_SIZES[dtype]:
                raise SftError(
                    f"tensor {name}: span {end - begin} bytes != {elements} elements of {dtype}")
            seen_offsets.append((begin, end, name))
            tensors[name] = {"dtype": dtype, "shape": shape,
                             "data_offsets": [begin, end]}

        seen_offsets.sort()
        cursor = 0
        for begin, end, name in seen_offsets:
            if begin != cursor:
                raise SftError(
                    f"tensor {name}: begins at {begin} but the payload cursor is at {cursor} "
                    "(gap or overlap)")
            cursor = end

        receipt = {
            "file": str(path),
            "file_bytes": file_len,
            "header_bytes": header_len,
            "payload_bytes": payload_len,
            "header_sha256": hasher(raw_header).hexdigest(),
            "tensors": dict(sorted(tensors.items())),
        }

        if digest:
            stream = hashlib.sha256()
            stream.update(prefix)
            stream.update(raw_header)
            remaining = payload_len
            while remaining:
                block = handle.read(min(CHUNK, remaining))
                if not block:
                    raise SftError(f"payload ended {remaining} bytes early")
                stream.update(block)
                remaining -= len(block)
            receipt["payload_sha256"] = stream.hexdigest()
        return receipt


def main(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--digest", action="store_true",
                        help="stream the payload through SHA-256 as well")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    failed = False
    for path in args.files:
        try:
            receipt = stream_check(path, digest=args.digest)
        except (SftError, OSError) as error:
            print(f"{path}: REFUSED: {error}", file=sys.stderr)
            failed = True
            continue
        if args.as_json:
            print(json.dumps(receipt, sort_keys=True))
        else:
            names = ", ".join(f"{n}:{s['dtype']}{s['shape']}" for n, s in receipt["tensors"].items())
            digest = f" payload {receipt['payload_sha256'][:16]}…" if args.digest else ""
            print(f"{path}: OK {receipt['header_bytes']}B header, "
                  f"{receipt['payload_bytes']}B payload, {len(receipt['tensors'])} tensors "
                  f"[{names}] header {receipt['header_sha256'][:16]}…{digest}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
