"""Tests for scripts/sft_stream_check.py: hand-built safetensors bytes, named
refusals for every corrupt shape, and a digest that covers the whole file."""
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import sft_stream_check as sft  # noqa: E402


def pad8(header):
    return header + b" " * ((-len(header)) % 8)


def build(tensors, metadata=None, payload_pad=0):
    """Hand-write safetensors bytes: u64 header len, aligned JSON header, payload."""
    offset = 0
    table = {}
    blobs = []
    for name, (dtype, shape) in tensors.items():
        nbytes = sft.DTYPE_SIZES[dtype]
        for d in shape:
            nbytes *= d
        table[name] = {"dtype": dtype, "shape": list(shape),
                       "data_offsets": [offset, offset + nbytes]}
        blobs.append(bytes((offset + i) % 251 for i in range(nbytes)))
        offset += nbytes
    if metadata is not None:
        table["__metadata__"] = metadata
    header = json.dumps(table).encode()
    header = pad8(header)
    return struct.pack("<Q", len(header)) + header + b"".join(blobs) + b"\0" * payload_pad


def write_tmp(raw):
    fd, name = tempfile.mkstemp(suffix=".safetensors")
    os.write(fd, raw)
    os.close(fd)
    return name


def test_well_formed_file_receipt():
    name = write_tmp(build({"w": ("F16", [4, 8]), "b": ("F32", [8])},
                           metadata={"source": "unit-test"}))
    try:
        receipt = sft.stream_check(name)
        assert receipt["tensors"]["w"] == {"dtype": "F16", "shape": [4, 8],
                                           "data_offsets": [0, 64]}
        assert receipt["tensors"]["b"]["data_offsets"] == [64, 96]
        assert receipt["payload_bytes"] == 96
        assert "__metadata__" not in receipt["tensors"]
        assert receipt["header_bytes"] % 8 == 0
    finally:
        os.unlink(name)


@pytest.mark.parametrize(
    ("header", "payload", "tensors"),
    [
        (b"{}", b"", {}),
        (
            b'{"x":{"dtype":"U8","shape":[3],"data_offsets":[0,3]}}',
            b"abc",
            {"x": {"dtype": "U8", "shape": [3], "data_offsets": [0, 3]}},
        ),
    ],
)
def test_unpadded_json_header(tmp_path, header, payload, tensors):
    assert len(header) % 8 != 0
    path = tmp_path / "unpadded.safetensors"
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload)
    receipt = sft.stream_check(path)
    assert receipt["header_bytes"] == len(header)
    assert receipt["payload_bytes"] == len(payload)
    assert receipt["tensors"] == tensors


def test_digest_covers_prefix_header_and_payload():
    raw = build({"a": ("U8", [16])})
    name = write_tmp(raw)
    try:
        receipt = sft.stream_check(name, digest=True)
        assert receipt["payload_sha256"] == hashlib.sha256(raw).hexdigest()
    finally:
        os.unlink(name)


def test_short_header_prefix_refused():
    name = write_tmp(b"\x01\x02")
    try:
        with pytest.raises(sft.SftError, match="8-byte header length is missing"):
            sft.stream_check(name)
    finally:
        os.unlink(name)


def test_header_longer_than_file_refused():
    name = write_tmp(struct.pack("<Q", 1 << 20) + b"{}")
    try:
        with pytest.raises(sft.SftError, match="exceeds the file size"):
            sft.stream_check(name)
    finally:
        os.unlink(name)


def test_unparsable_header_json_refused():
    header = b"not json at all..."
    name = write_tmp(struct.pack("<Q", len(header)) + header)
    try:
        with pytest.raises(sft.SftError, match="does not parse"):
            sft.stream_check(name)
    finally:
        os.unlink(name)


def test_unknown_dtype_refused():
    table = {"w": {"dtype": "F8_E7M0", "shape": [2], "data_offsets": [0, 2]}}
    header = pad8(json.dumps(table).encode())
    name = write_tmp(struct.pack("<Q", len(header)) + header + b"\0\0")
    try:
        with pytest.raises(sft.SftError, match="unknown dtype"):
            sft.stream_check(name)
    finally:
        os.unlink(name)


def test_span_mismatch_refused():
    # shape says 4 x I32 (16 bytes) but the span is 8
    table = {"w": {"dtype": "I32", "shape": [4], "data_offsets": [0, 8]}}
    header = pad8(json.dumps(table).encode())
    name = write_tmp(struct.pack("<Q", len(header)) + header + b"\0" * 8)
    try:
        with pytest.raises(sft.SftError, match="span 8 bytes != 4 elements"):
            sft.stream_check(name)
    finally:
        os.unlink(name)


def test_gap_between_tensors_refused():
    table = {
        "a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
        "b": {"dtype": "U8", "shape": [4], "data_offsets": [8, 12]},
    }
    header = pad8(json.dumps(table).encode())
    name = write_tmp(struct.pack("<Q", len(header)) + header + b"\0" * 12)
    try:
        with pytest.raises(sft.SftError, match="gap or overlap"):
            sft.stream_check(name)
    finally:
        os.unlink(name)


@pytest.mark.parametrize("tensors", [{}, {"a": ("U8", [4])}])
def test_unclaimed_trailing_payload_refused(tmp_path, tensors):
    path = tmp_path / "trailing.safetensors"
    path.write_bytes(build(tensors, payload_pad=3))
    with pytest.raises(sft.SftError, match="3 trailing bytes not covered"):
        sft.stream_check(path)


@pytest.mark.parametrize(
    ("shape", "offsets", "error"),
    [
        ([True], [0, 1], "shape .*non-negative ints"),
        ([1], [False, True], "data_offsets .*pair of ints"),
        ([1], [0.0, 1.0], "data_offsets .*pair of ints"),
        ([1], [0, "1"], "data_offsets .*pair of ints"),
    ],
)
def test_shape_and_offsets_require_plain_integers(tmp_path, shape, offsets, error):
    table = {"x": {"dtype": "U8", "shape": shape, "data_offsets": offsets}}
    header = pad8(json.dumps(table).encode())
    path = tmp_path / "invalid-metadata.safetensors"
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"a")
    with pytest.raises(sft.SftError, match=error):
        sft.stream_check(path)


def test_payload_cut_short_refused():
    name = write_tmp(build({"a": ("U8", [32])})[:-8])
    try:
        with pytest.raises(sft.SftError, match="outside the .*-byte payload"):
            sft.stream_check(name)
    finally:
        os.unlink(name)


def test_chunked_digest_survives_multi_chunk_payload():
    big = bytes(range(256)) * ((sft.CHUNK * 2) // 256 + 3)
    table = {"a": {"dtype": "U8", "shape": [len(big)], "data_offsets": [0, len(big)]}}
    header = pad8(json.dumps(table).encode())
    raw = struct.pack("<Q", len(header)) + header + big
    name = write_tmp(raw)
    try:
        receipt = sft.stream_check(name, digest=True)
        assert receipt["payload_sha256"] == hashlib.sha256(raw).hexdigest()
    finally:
        os.unlink(name)


def test_cli_refuses_corrupt_file_with_named_exit():
    name = write_tmp(struct.pack("<Q", 1 << 20) + b"{}")
    try:
        out = subprocess.run([sys.executable, str(Path(sft.__file__)), name],
                             capture_output=True, text=True)
        assert out.returncode == 1
        assert "REFUSED" in out.stderr
    finally:
        os.unlink(name)
