#!/usr/bin/env python3
"""Matched before/after benchmark for the npz path of
``router_bias_reload_guard``.

Builds one deterministic synthetic MLX-style ``.npz`` checkpoint (hundreds
of stored .npy members, a router-bias member every Nth layer), then runs
``check_checkpoint`` under two monkeypatched arms in ABBA order:

* old — the pre-change chain verbatim: ``_scan_npz`` reopened ``ZipFile``
  for every member's header, and every tensor read reopened it again
  (O(members^2) central-directory parses per checkpoint);
* new — the shipped chain: one ``ZipFile`` per archive, local-header reads
  for stored members.

The printed receipts are asserted byte-identical each round.

Usage:
    python3 scripts/bench_router_bias_npz.py --members 600 --rounds 4
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import struct
import sys
import tempfile
import time
import zipfile
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import router_bias_reload_guard as g  # noqa: E402


def _npy_payload(shape: tuple[int, ...], seed: int, dtype: str = "<f4") -> bytes:
    n = 4
    for d in shape:
        n *= d
    data = bytes((seed + i) % 256 for i in range(n))
    hdr = repr({"descr": dtype, "fortran_order": False, "shape": shape}
               ).encode("latin1")
    pad = 64 - ((10 + len(hdr)) % 64)
    hdr += b" " * (pad - 1) + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr)) + hdr + data


def _build_npz(path: Path, members: int, router_every: int) -> None:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        for i in range(members):
            if i % router_every == 0:
                name = (f"model/layers/{i}/mlp/gate/"
                        "e_score_correction_bias.npy")
            else:
                name = f"model/layers/{i}/attn/wq.npy"
            zf.writestr(name, _npy_payload((384,), i))


# ---- pre-change chain, verbatim --------------------------------------------

def _old_iter_tensor_bytes(tensor, chunk_size: int = 1 << 20):
    if tensor.format == "npz":
        with zipfile.ZipFile(tensor.file) as zf:
            with zf.open(tensor.zip_member) as fh:
                skip = tensor.zip_data_offset
                while skip > 0:
                    chunk = fh.read(min(skip, chunk_size))
                    if not chunk:
                        raise g.CheckpointError(f"{tensor.file}: truncated npy header")
                    skip -= len(chunk)
                remaining = tensor.nbytes
                while remaining > 0:
                    want = min(remaining, chunk_size)
                    chunk = fh.read(want)
                    if len(chunk) != want:
                        raise g.CheckpointError(
                            f"{tensor.file}: truncated tensor {tensor.name}")
                    remaining -= want
                    if tensor.swap_width:
                        items = array(g._SWAP_CODES[tensor.swap_width], chunk)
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
                raise g.CheckpointError(f"{tensor.file}: truncated tensor {tensor.name}")
            remaining -= len(chunk)
            yield chunk


def _old_npy_header_info(file, info):
    with zipfile.ZipFile(file) as zf:
        with zf.open(info) as fh:
            magic = fh.read(6)
            if magic != b"\x93NUMPY":
                raise g.CheckpointError(f"{file}:{info.filename}: not a .npy member")
            version = fh.read(2)
            if len(version) != 2:
                raise g.CheckpointError(f"{file}:{info.filename}: truncated npy header")
            major = version[0]
            if major == 1:
                hlen, = struct.unpack("<H", fh.read(2))
                prefix = 10
            elif major in (2, 3):
                hlen, = struct.unpack("<I", fh.read(4))
                prefix = 12
            else:
                raise g.CheckpointError(
                    f"{file}:{info.filename}: unsupported npy version {major}")
            header_raw = fh.read(hlen)
    try:
        header = ast.literal_eval(header_raw.decode("latin1"))
    except (SyntaxError, ValueError) as exc:
        raise g.CheckpointError(f"{file}:{info.filename}: malformed npy header: {exc}") from exc
    if not isinstance(header, dict) or "descr" not in header or "shape" not in header:
        raise g.CheckpointError(f"{file}:{info.filename}: bad npy header")
    descr = str(header["descr"])
    swap_width = 0
    if re.fullmatch(r">[fiu][248]", descr):
        swap_width = int(descr[2])
        descr = "<" + descr[1:]
    dtype = g._NUMPY_DESCR.get(descr.lower(), descr)
    shape = tuple(int(d) for d in header["shape"])
    data_offset = prefix + hlen
    nbytes = info.file_size - data_offset
    if nbytes < 0:
        raise g.CheckpointError(f"{file}:{info.filename}: truncated npy data")
    return dtype, shape, data_offset, nbytes, swap_width


def _old_scan_npz(files):
    tensors = []
    total = 0
    for file in files:
        try:
            zf = zipfile.ZipFile(file)
        except zipfile.BadZipFile as exc:
            raise g.CheckpointError(f"{file}: not a valid .npz archive") from exc
        with zf:
            for info in sorted(zf.infolist(), key=lambda i: i.filename):
                if not info.filename.endswith(".npy"):
                    continue
                name = info.filename[:-4].replace("/", ".")
                dtype, shape, data_offset, nbytes, swap_width = \
                    _old_npy_header_info(file, info)
                total += 1
                variant = g.classify_router_bias(name)
                if variant is None:
                    continue
                g._check_span(file, name, dtype, shape, nbytes)
                tensors.append(g.TensorRef(
                    name=name, variant=variant, layer=g.layer_index(name),
                    shape=shape, dtype=dtype, nbytes=nbytes, file=file,
                    data_offset=0, format="npz", zip_member=info.filename,
                    zip_data_offset=data_offset, swap_width=swap_width))
    return tensors, total


_scan_npz_new = g._scan_npz
_iter_tensor_bytes_new = g._iter_tensor_bytes


def _run(path, old: bool):
    g._NPZ_HANDLES.clear()
    g._scan_npz = _old_scan_npz if old else _scan_npz_new
    g._iter_tensor_bytes = _old_iter_tensor_bytes if old else _iter_tensor_bytes_new
    try:
        return g.check_checkpoint(path)
    finally:
        g._scan_npz = _scan_npz_new
        g._iter_tensor_bytes = _iter_tensor_bytes_new


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", type=int, default=600)
    ap.add_argument("--router-every", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=4)
    a = ap.parse_args(argv)

    with tempfile.TemporaryDirectory() as td:
        npz = Path(td) / "model.npz"
        _build_npz(npz, a.members, a.router_every)
        expected = json.dumps(_run(npz, old=True), sort_keys=True)
        times = {"old": [], "new": []}
        for rnd in range(a.rounds):
            order = (("old", "new"), ("new", "old"))[rnd % 2]
            for arm in order:
                t0 = time.perf_counter()
                receipt = _run(npz, old=(arm == "old"))
                times[arm].append(time.perf_counter() - t0)
                assert json.dumps(receipt, sort_keys=True) == expected, \
                    f"parity break in round {rnd} ({arm})"
            print(f"round {rnd}: old {times['old'][-1]*1000:.0f} ms  "
                  f"new {times['new'][-1]*1000:.0f} ms")
    old_s = sum(times["old"]) / len(times["old"])
    new_s = sum(times["new"]) / len(times["new"])
    print(f"members={a.members}: old {old_s*1000:.0f} ms  "
          f"new {new_s*1000:.0f} ms  speedup {old_s/new_s:.2f}x")


if __name__ == "__main__":
    main()
