import argparse
import hashlib
import mmap
import os
import struct
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np


HEADER = struct.Struct("<8sQHI32s32s")
LENGTH = struct.Struct("<I")
MAGIC = b"SFBF16D1"


def ord16(word):
    if not 0 <= word <= 65535:
        raise ValueError("word must be an unsigned 16-bit integer")
    return (~word & 65535) if word & 32768 else word ^ 32768


def unord16(word):
    if not 0 <= word <= 65535:
        raise ValueError("ordered word must be an unsigned 16-bit integer")
    return word ^ 32768 if word & 32768 else ~word & 65535


def _ordered(words):
    return np.where(words & 32768, np.bitwise_not(words), words ^ 32768).astype(np.int32)


def _bytes(data):
    result = memoryview(data).cast("B")
    if len(result) % 2:
        raise ValueError("BF16 input contains a partial 16-bit word")
    return result


def _parameters(stripes, block_words):
    if not isinstance(stripes, int) or not 1 <= stripes <= 256:
        raise ValueError("stripes must be between 1 and 256")
    if not isinstance(block_words, int) or not 1 <= block_words <= 1048576:
        raise ValueError("block_words must be between 1 and 1048576")


def _pack(values):
    values = np.asarray(values, dtype=np.uint32)
    sizes = 1 + (values >= 128).astype(np.int64) + (values >= 16384)
    starts = np.cumsum(sizes) - sizes
    output = np.empty(int(sizes.sum()), dtype=np.uint8)
    for part in range(3):
        used = sizes > part
        output[starts[used] + part] = ((values[used] >> (7 * part)) & 127) | ((sizes[used] > part + 1) * 128)
    return output.tobytes()


def _encode_lane(lane):
    positions = np.flatnonzero(lane)
    gaps = np.diff(np.concatenate(([-1], positions))) - 1
    runs = gaps > 0
    tail = len(lane) - int(positions[-1]) - 1 if len(positions) else len(lane)
    codes = np.zeros(len(positions) + 2 * int(runs.sum()) + 2 * bool(tail), dtype=np.uint32)
    slots = np.arange(len(positions)) + 2 * np.cumsum(runs)
    values = lane[positions]
    codes[slots] = ((values << 1) ^ (values >> 31)).astype(np.uint32)
    codes[slots[runs] - 1] = gaps[runs]
    if tail:
        codes[-1] = tail
    return _pack(codes)


def _append_varint(out, value):
    # A block is at most 2**20 words and zigzag ULP deltas fit in 17 bits.
    if value >= 128:
        out.append((value & 127) | 128)
        value >>= 7
        if value >= 128:
            out.append((value & 127) | 128)
            value >>= 7
    out.append(value)


def _encode_sparse_block(before, after, indices, stripes):
    """Route only edits to their stripe; untouched words become run lengths."""
    lanes = min(stripes, len(before))
    payloads = [bytearray() for _ in range(lanes)]
    last_row = [-1] * lanes
    deltas = _ordered(after[indices]) - _ordered(before[indices])
    literals = ((deltas << 1) ^ (deltas >> 31)).tolist()
    for index, literal in zip(indices.tolist(), literals):
        row, lane = divmod(index, stripes)
        payload = payloads[lane]
        gap = row - last_row[lane] - 1
        if gap:
            payload.append(0)
            _append_varint(payload, gap)
        _append_varint(payload, literal)
        last_row[lane] = row

    rows, extra = divmod(len(before), stripes)
    for lane, payload in enumerate(payloads):
        tail = rows + (lane < extra) - last_row[lane] - 1
        if tail:
            payload.append(0)
            _append_varint(payload, tail)
        yield bytes(payload)


def _restore_block(before, payloads, stripes):
    raw = np.frombuffer(b"".join(payloads), dtype=np.uint8)
    lane_bytes = np.cumsum([len(payload) for payload in payloads]) - 1
    if np.any(raw[lane_bytes] >= 128):
        raise ValueError("missing or truncated varint")

    ends = np.flatnonzero(raw < 128)
    lane_tokens = np.searchsorted(ends, lane_bytes)
    sizes = np.diff(ends, prepend=-1)
    tokens = raw[ends].astype(np.int32)
    wide = sizes > 1
    if np.any(sizes > 3) or np.any(wide & (tokens == 0)):
        raise ValueError("invalid or noncanonical varint")
    tokens[wide] = (tokens[wide] << 7) | (raw[ends[wide] - 1] & 127)
    wide = sizes == 3
    tokens[wide] = (tokens[wide] << 7) | (raw[ends[wide] - 2] & 127)

    literal = tokens != 0
    runs = np.flatnonzero(~literal) + 1
    if not np.all(literal[lane_tokens]) or not np.all(literal[runs]):
        raise ValueError("missing or empty zero run")
    widths = literal.astype(np.int64)
    widths[runs] = tokens[runs]
    literal[runs] = False
    positions = np.cumsum(widths)
    rows, extra = divmod(len(before), stripes)
    lengths = np.full(len(payloads), rows, dtype=np.intp)
    lengths[:extra] += 1
    lane_ends = np.cumsum(lengths)
    if np.any(positions[lane_tokens] != lane_ends):
        raise ValueError("zero runs do not match the stripe length")

    values = tokens[literal]
    if not len(values):
        return before.tobytes()
    if np.any(values > 131070):
        raise ValueError("signed ULP delta exceeds the BF16 word range")
    positions = positions[literal] - 1
    lanes = np.searchsorted(lane_ends, positions, side="right")
    indices = (positions - (lane_ends - lengths)[lanes]) * stripes + lanes
    ordered = _ordered(before[indices]) + ((values >> 1) ^ -(values & 1))
    if np.any(ordered < 0) or np.any(ordered > 65535):
        raise ValueError("restored ordered word is out of range")
    words = before.copy()
    words[indices] = np.where(ordered & 32768, ordered ^ 32768, ~ordered & 65535)
    return words.tobytes()


def iter_compressed(base, target, *, stripes=32, block_words=65536):
    _parameters(stripes, block_words)
    base, target = _bytes(base), _bytes(target)
    if len(base) != len(target):
        raise ValueError("base and target must contain the same number of BF16 words")
    yield HEADER.pack(MAGIC, len(base) // 2, stripes, block_words,
                      hashlib.sha256(base).digest(), hashlib.sha256(target).digest())
    for offset in range(0, len(base), 2 * block_words):
        before = np.frombuffer(base[offset:offset + 2 * block_words], dtype="<u2")
        after = np.frombuffer(target[offset:offset + 2 * block_words], dtype="<u2")
        changed = before != after
        # Sparse checkpoint updates pay per edit rather than setting up all
        # of the lane-wise NumPy index/varint arrays. Keep the vectorized
        # encoder when the number of edits would make scalar routing costly.
        if np.count_nonzero(changed) <= min(len(before) // 32, 64 * stripes):
            payloads = _encode_sparse_block(before, after, np.flatnonzero(changed), stripes)
        else:
            deltas = _ordered(after) - _ordered(before)
            payloads = (_encode_lane(deltas[lane::stripes]) for lane in range(min(stripes, len(deltas))))
        for payload in payloads:
            yield LENGTH.pack(len(payload))
            yield payload


def compress_delta(base, target, *, stripes=32, block_words=65536):
    return b"".join(iter_compressed(base, target, stripes=stripes, block_words=block_words))


def iter_restored(base, patch):
    base = _bytes(base)
    patch = memoryview(patch).cast("B")
    if len(patch) < HEADER.size:
        raise ValueError("truncated BF16 delta header")
    magic, count, stripes, block_words, base_hash, target_hash = HEADER.unpack_from(patch)
    if magic != MAGIC:
        raise ValueError("unsupported BF16 delta format")
    _parameters(stripes, block_words)
    if count != len(base) // 2 or hashlib.sha256(base).digest() != base_hash:
        raise ValueError("base length or SHA-256 does not match the delta")
    offset = HEADER.size
    digest = hashlib.sha256()
    for start in range(0, len(base), 2 * block_words):
        before = np.frombuffer(base[start:start + 2 * block_words], dtype="<u2")
        rows, extra = divmod(len(before), stripes)
        payloads = []
        for lane in range(min(stripes, len(before))):
            if offset + LENGTH.size > len(patch):
                raise ValueError("truncated stripe length")
            size = LENGTH.unpack_from(patch, offset)[0]
            offset += LENGTH.size
            lane_count = rows + (lane < extra)
            if not size or size > 3 * lane_count or offset + size > len(patch):
                raise ValueError("invalid or truncated stripe payload")
            payloads.append(patch[offset:offset + size])
            offset += size
        block = _restore_block(before, payloads, stripes)
        digest.update(block)
        yield block
    if offset != len(patch):
        raise ValueError("trailing bytes after the final stripe")
    if digest.digest() != target_hash:
        raise ValueError("restored target SHA-256 does not match")


def restore_delta(base, patch):
    return b"".join(iter_restored(base, patch))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Lossless, base-relative BF16 word compression; little-endian raw tensor data only.")
    parser.add_argument("operation", choices=["compress", "restore"])
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stripes", type=int, default=32)
    parser.add_argument("--block-words", type=int, default=65536)
    args = parser.parse_args(argv)
    temporary = None
    try:
        with ExitStack() as stack:
            buffers = []
            for path in (args.base, args.input):
                handle = stack.enter_context(path.open("rb"))
                buffers.append(stack.enter_context(mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)) if os.fstat(handle.fileno()).st_size else b"")
            with tempfile.NamedTemporaryFile(dir=args.out.parent, prefix=".bf16-delta-", delete=False) as output:
                temporary = Path(output.name)
                chunks = (iter_compressed(*buffers, stripes=args.stripes, block_words=args.block_words)
                          if args.operation == "compress" else iter_restored(*buffers))
                failure = None
                try:
                    for chunk in chunks:
                        output.write(chunk)
                except (OSError, ValueError) as error:
                    failure = str(error)
                finally:
                    chunks.close()
                if failure is not None:
                    raise ValueError(failure)
                output.flush()
                os.fsync(output.fileno())
            os.link(temporary, args.out)
    except (OSError, ValueError) as error:
        parser.exit(1, f"bf16-delta: {error}\n")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
