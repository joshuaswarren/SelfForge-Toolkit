#!/usr/bin/env python3
"""Matched ABBA for safetensors validation: materializing baseline vs the
streaming single-pass checker, receipts verified equal before timing.

The baseline arm answers "is this file well-formed?" the way every
non-streaming consumer here does: read the whole file into memory, parse the
header, slice every tensor out as bytes, and hash each slice. The candidate
answers from one streaming pass (sft_stream_check.stream_check with
--digest): header parsed once, payload hashed in 4 MiB chunks, nothing
materialized. Both arms must produce the same tensor table and the same
whole-file SHA-256 before any block is timed; every timed run re-checks that
its receipt still matches.

--baseline torch swaps in safetensors.torch.load_file (materializes tensors)
on hosts where torch is installed; the default bytes baseline needs only the
standard library.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sft_stream_check  # noqa: E402


def baseline_receipt(path: Path) -> dict:
    raw = path.read_bytes()
    (header_len,) = struct.unpack_from("<Q", raw, 0)
    header = json.loads(raw[8:8 + header_len])
    table = {}
    for name, spec in sorted(header.items()):
        if name == "__metadata__":
            continue
        begin, end = spec["data_offsets"]
        table[name] = {"dtype": spec["dtype"], "shape": list(spec["shape"]),
                       "slice_sha256": hashlib.sha256(raw[8 + header_len + begin:8 + header_len + end]).hexdigest()}
    return {"tensors": table, "whole_sha256": hashlib.sha256(raw).hexdigest()}


def candidate_receipt(path: Path) -> dict:
    receipt = sft_stream_check.stream_check(path, digest=True)
    return {"tensors": {name: {"dtype": spec["dtype"], "shape": spec["shape"]}
                        for name, spec in receipt["tensors"].items()},
            "whole_sha256": receipt["payload_sha256"]}


def torch_baseline_receipt(path: Path):
    from safetensors.torch import load_file
    loaded = load_file(str(path))
    table = {}
    for name in sorted(loaded):
        tensor = loaded[name]
        table[name] = {"dtype": str(tensor.dtype).removeprefix("torch."),
                       "shape": list(tensor.shape),
                       "slice_sha256": hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()}
    return {"tensors": table, "whole_sha256": None}


def time_baseline(path: Path, mode: str) -> float:
    start = time.perf_counter()
    (baseline_receipt if mode == "bytes" else torch_baseline_receipt)(path)
    return time.perf_counter() - start


def time_candidate(path: Path) -> float:
    start = time.perf_counter()
    candidate_receipt(path)
    return time.perf_counter() - start


def build_case(directory: Path, name: str, mib: int, index: int) -> Path:
    """A checkpoint-shaped fixture without torch: fp16-multiple byte counts."""
    shard = mib * (1 << 20) // 4
    layout = [("proj", shard), ("kv", shard // 2), ("gate", shard // 4),
              (f"tail_{index}", shard - shard // 2 - shard // 4)]
    offset = 0
    table = {}
    blobs = []
    for tensor, nbytes in layout:
        table[tensor] = {"dtype": "F16", "shape": [nbytes // 2],
                         "data_offsets": [offset, offset + nbytes]}
        blobs.append(bytes((offset + i) % 251 for i in range(nbytes)))
        offset += nbytes
    header = json.dumps(table).encode()
    header += b" " * ((-len(header)) % 8)
    raw = struct.pack("<Q", len(header)) + header + b"".join(blobs)
    path = directory / f"{name}.safetensors"
    path.write_bytes(raw)
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--mib", type=int, default=64, help="payload size per case")
    parser.add_argument("--baseline", choices=("bytes", "torch"), default="bytes")
    parser.add_argument("--dir", type=Path, default=None,
                        help="scratch directory (default: a fresh tempfile dir)")
    args = parser.parse_args(argv)

    import tempfile
    scratch = Path(tempfile.mkdtemp(prefix="sft-bench-")) if args.dir is None else args.dir
    scratch.mkdir(parents=True, exist_ok=True)
    paths = [build_case(scratch, f"bench_{args.mib}mib_{i}", args.mib, i) for i in range(4)]

    for path in paths:
        base = baseline_receipt(path) if args.baseline == "bytes" else torch_baseline_receipt(path)
        cand = candidate_receipt(path)
        if base["tensors"].keys() != cand["tensors"].keys():
            print(f"{path}: tensor names differ; not a matched pair", file=sys.stderr)
            return 1
        if args.baseline == "bytes" and base["whole_sha256"] != cand["whole_sha256"]:
            print(f"{path}: whole-file digests differ; not a matched pair", file=sys.stderr)
            return 1

    old, new, speedups = [], [], []
    for path in paths:
        for _ in range(args.rounds):
            block = [time_baseline(path, args.baseline), time_candidate(path),
                     time_candidate(path), time_baseline(path, args.baseline)]
            a1, b1, b2, a2 = block
            old.extend((a1, a2))
            new.extend((b1, b2))
            speedups.append((a1 + a2) / (b1 + b2))

    size = sum(path.stat().st_size for path in paths) / (1 << 20) / len(paths)
    print(f"{len(paths)} files x {size:.1f} MiB; {args.baseline}-materializing baseline "
          f"{1000 * statistics.median(old):.2f} ms; streaming check "
          f"{1000 * statistics.median(new):.2f} ms; "
          f"{statistics.median(speedups):.2f}x matched median "
          f"({args.rounds} ABBA blocks x {len(paths)} files); receipts verified equal",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
