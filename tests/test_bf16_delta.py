import hashlib
import importlib.util
import struct
from pathlib import Path

import numpy as np
import pytest


PATH = Path(__file__).resolve().parents[1] / "scripts" / "bf16_delta.py"


def codec():
    assert PATH.is_file(), "BF16 delta codec has not been implemented"
    spec = importlib.util.spec_from_file_location("bf16_delta", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ord16_is_bijective_for_every_bit_pattern():
    c = codec()
    for word in range(65536):
        ordered = c.ord16(word)
        assert ordered == ((~word & 65535) if word & 32768 else word ^ 32768)
        assert c.unord16(ordered) == word
    assert c.ord16(0x8000) + 1 == c.ord16(0)


@pytest.mark.parametrize("stripes,block_words", [(1, 37), (3, 127), (32, 4096), (256, 65536)])
def test_every_bf16_pattern_round_trips_with_sha256(stripes, block_words):
    c = codec()
    target = np.arange(65536, dtype="<u2").tobytes()
    base = np.arange(65535, -1, -1, dtype="<u2").tobytes()
    patch = c.compress_delta(base, target, stripes=stripes, block_words=block_words)
    restored = c.restore_delta(base, patch)
    assert restored == target
    assert hashlib.sha256(restored).digest() == hashlib.sha256(target).digest()


@pytest.mark.parametrize("count", [0, 1, 31, 32, 33, 4097])
def test_identical_words_and_empty_inputs(count):
    c = codec()
    base = struct.pack("<H", 0xFFC1) * count
    assert c.restore_delta(base, c.compress_delta(base, base, block_words=127)) == base


def test_sparse_signed_ulp_updates_and_zero_runs():
    c = codec()
    rng = np.random.default_rng(19)
    base_words = rng.integers(0, 65536, size=17003, dtype=np.uint16)
    ordered = np.array([c.ord16(int(w)) for w in base_words], dtype=np.int32)
    ordered[::17] = np.clip(ordered[::17] + 1, 0, 65535)
    ordered[3::23] = np.clip(ordered[3::23] - 2, 0, 65535)
    target = np.array([c.unord16(int(w)) for w in ordered], dtype="<u2").tobytes()
    base = base_words.astype("<u2").tobytes()
    patch = c.compress_delta(base, target, stripes=7, block_words=1024)
    assert len(patch) < len(target) // 2
    assert c.restore_delta(base, patch) == target


@pytest.mark.parametrize("stripes,block_words", [(1, 32771), (7, 131101), (256, 65537)])
def test_sparse_writer_matches_canonical_vector_payloads(monkeypatch, stripes, block_words):
    c = codec()
    tail = stripes + 5
    before = np.full(2 * block_words + tail, 0x3F80, dtype="<u2")
    # Cover a sign-zero transition, distinct NaN payloads and the full ordered
    # word range, plus a long zero run and the last rows of ragged stripes.
    at = [0, stripes, 2 * stripes + 1, block_words - 2]
    before[at] = [0x8000, 0x7F81, 0xFFFF, 0x0001]
    after = before.copy()
    after[at] = [0x0000, 0x7FC1, 0x7FFF, 0x8001]
    after[block_words:2 * block_words] ^= 1  # same file also has a dense block
    base, target = before.tobytes(), after.tobytes()
    candidate = c.compress_delta(base, target, stripes=stripes, block_words=block_words)

    used_sparse = []

    def legacy_payloads(old, new, _indices, count):
        used_sparse.append(len(old))
        deltas = c._ordered(new) - c._ordered(old)
        return (c._encode_lane(deltas[lane::count]) for lane in range(min(count, len(deltas))))

    monkeypatch.setattr(c, "_encode_sparse_block", legacy_payloads)
    assert c.compress_delta(base, target, stripes=stripes, block_words=block_words) == candidate
    assert used_sparse == [block_words, tail]
    assert c.restore_delta(base, candidate) == target


def test_streaming_chunks_equal_the_buffer_api():
    c = codec()
    base = b"\x00\x80" * 1001
    target = b"\x00\x00" * 1001
    patch = b"".join(c.iter_compressed(base, target, stripes=3, block_words=43))
    assert patch == c.compress_delta(base, target, stripes=3, block_words=43)
    chunks = list(c.iter_restored(base, patch))
    assert max(map(len, chunks)) <= 86
    assert b"".join(chunks) == target


def test_corruption_wrong_base_truncation_and_trailing_bytes_are_rejected():
    c = codec()
    base, target = b"\x80\x3f" * 65, b"\x81\x3f" * 65
    patch = c.compress_delta(base, target, stripes=3, block_words=32)
    for bad in [patch[:i] for i in range(len(patch))] + [patch + b"\x00"]:
        with pytest.raises(ValueError):
            c.restore_delta(base, bad)
    damaged = bytearray(patch)
    damaged[-1] ^= 1
    with pytest.raises(ValueError):
        c.restore_delta(base, damaged)
    with pytest.raises(ValueError, match="base"):
        c.restore_delta(b"\x81\x3f" * 65, patch)


@pytest.mark.parametrize("kwargs", [{"stripes": 0}, {"stripes": 257}, {"block_words": 0}, {"block_words": 1048577}])
def test_invalid_parameters_are_rejected(kwargs):
    with pytest.raises(ValueError):
        codec().compress_delta(b"\0\0", b"\0\0", **kwargs)


def test_partial_words_and_size_mismatches_are_rejected():
    c = codec()
    for base, target in [(b"x", b"y"), (b"\0\0", b""), (b"", b"\0\0")]:
        with pytest.raises(ValueError):
            c.compress_delta(base, target)
    with pytest.raises(ValueError):
        c.restore_delta(b"x", b"")


def test_cli_streams_and_does_not_publish_corrupt_or_overwrite_existing_files(tmp_path):
    import subprocess
    import sys

    base, target, patch, restored = [tmp_path / name for name in ["base", "target", "patch", "restored"]]
    base.write_bytes(b"\x00\x80" * 10001)
    target.write_bytes(b"\x00\x00" * 10001)
    command = [sys.executable, str(PATH)]
    subprocess.run(command + ["compress", "--base", str(base), "--input", str(target), "--out", str(patch)], check=True)
    subprocess.run(command + ["restore", "--base", str(base), "--input", str(patch), "--out", str(restored)], check=True)
    assert restored.read_bytes() == target.read_bytes()
    result = subprocess.run(command + ["restore", "--base", str(base), "--input", str(patch), "--out", str(restored)], capture_output=True)
    assert result.returncode == 1 and restored.read_bytes() == target.read_bytes()
    corrupt = bytearray(patch.read_bytes())
    corrupt[codec().HEADER.size - 1] ^= 1
    patch.write_bytes(corrupt)
    rejected = tmp_path / "rejected"
    result = subprocess.run(command + ["restore", "--base", str(base), "--input", str(patch), "--out", str(rejected)], capture_output=True)
    assert result.returncode == 1
    assert b"SHA-256" in result.stderr and b"BufferError" not in result.stderr
    assert not rejected.exists()
    assert not list(tmp_path.glob(".bf16-delta-*"))


@pytest.mark.parametrize("word,payload", [(0, b"\x80\x00"), (0, b"\x00"), (0, b"\x00\x00"), (0, b"\x00\x02"), (0, b"\x80\x80\x08"), (65535, b"\x01"), (32767, b"\x02")])
def test_malformed_runs_varints_and_out_of_range_results(word, payload):
    c = codec()
    base = struct.pack("<H", word)
    digest = hashlib.sha256(base).digest()
    header = c.HEADER.pack(c.MAGIC, 1, 1, 1, digest, digest)
    with pytest.raises(ValueError):
        c.restore_delta(base, header + struct.pack("<I", len(payload)) + payload)


@pytest.mark.parametrize("payloads,error", [
    ([b"\x00\x82", b"\x01\x01"], "truncated varint"),
    ([b"\x01\x00", b"\x02\x01"], "missing or empty zero run"),
    ([b"\x00\x01", b"\x00\x03"], "stripe length"),
])
def test_malformed_stripe_cannot_borrow_bytes_or_words_from_the_next(payloads, error):
    c = codec()
    base = b"\x80\x3f" * 4
    digest = hashlib.sha256(base).digest()
    header = c.HEADER.pack(c.MAGIC, 4, 2, 4, digest, digest)
    patch = header + b"".join(c.LENGTH.pack(len(p)) + p for p in payloads)
    with pytest.raises(ValueError, match=error):
        c.restore_delta(base, patch)


def test_benchmark_reports_all_baselines_with_verified_hashes():
    import json
    import subprocess
    import sys

    bench = PATH.with_name("bench_bf16_delta.py")
    assert bench.exists(), "BF16 delta benchmark has not been implemented"
    result = subprocess.run([sys.executable, str(bench), "--words", "128", "--repeats", "1"], capture_output=True, text=True, check=True)
    report = json.loads(result.stdout)
    assert report["synthetic"] is True
    assert len(report["rows"]) == 12
    assert {row["method"] for row in report["rows"]} == {"raw_bf16", "xor_zstd", "ord16_rle"}
    for row in report["rows"]:
        assert row["sha256_verified"] is True
        assert row["input_bytes"] == 256
        assert row["payload_bytes"] > 0 and row["restore_seconds_median"] > 0
