#!/usr/bin/env python3
"""Fast deterministic streaming JSONL/Parquet trace-shard loader & deduplicator (Halo T2-08).

Training trace corpora arrive as JSONL and Parquet shards (sometimes both
for the same logical rows). This module indexes them without loading the
files into memory and without holding row payloads:

  * **streaming** — JSONL is memory-mapped and scanned for line offsets;
    Parquet is read in bounded batches (pyarrow iter_batches); no shard is
    ever slurped whole into a Python list.
  * **zero-copy index** — the index entry for a row is only
    ``(shard, locator, row_sha256)``: a byte ``(offset, length)`` for JSONL
    or ``(row_group, row_in_group)`` for Parquet. Row data is re-read from
    that locator on demand (``TraceIndex.read_row``).
  * **exact dedup** — every row is hashed with SHA-256 over its canonical
    JSON form (sorted keys, compact separators, typed non-JSON values).
    Duplicate rows are dropped, first occurrence wins in deterministic
    (shard path, row order) order; ``--key a,b`` hashes only those fields.
  * **exact SHA-256 manifest** — one JSON manifest records each shard's
    size, file SHA-256, row / kept / duplicate counts, plus a self-verifying
    ``manifest_sha256`` over the canonical manifest body. ``verify``
    re-hashes every shard and checks the manifest digest; ``dedup`` streams
    the unique rows back out in canonical JSONL.

Usage:
    python3 scripts/trace_shard_loader.py index traces/ [--out manifest.json]
    python3 scripts/trace_shard_loader.py verify manifest.json
    python3 scripts/trace_shard_loader.py dedup traces/ --out clean.jsonl \\
        --manifest manifest.json

Exit codes: 0 pass, 44 refuse (manifest drift / malformed shard).
"""
from __future__ import annotations

import argparse
import array
import base64
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import contextlib
import datetime as dt
import decimal
import hashlib
import json
import math
import multiprocessing
import os
import sys
from pathlib import Path

SCHEMA = "selfforge-trace-shard-manifest/1"
REFUSE = 44
JSONL_SUFFIXES = (".jsonl", ".ndjson")
PARQUET_SUFFIXES = (".parquet", ".pq")
HASH_CHUNK = 1 << 20


def _optional_numpy():
    try:
        import numpy as np
    except ImportError:
        return None
    return np


class TraceShardError(RuntimeError):
    """Unreadable / malformed shard or manifest."""


# ---------------------------------------------------------------------------
# Canonical row representation + hashing
# ---------------------------------------------------------------------------

# Key sets the typed encodings below produce. A literal object with exactly one
# of these shapes is wrapped in $literal so it cannot pass for a typed value.
_TAG_SHAPES = ({"$bytes"}, {"$temporal"}, {"$decimal"}, {"$float"},
               {"$type", "$str"}, {"$literal"})


def _normalize_value(value):
    if isinstance(value, dict):
        out = {str(k): _normalize_value(v) for k, v in value.items()}
        return {"$literal": out} if out.keys() in _TAG_SHAPES else out
    if isinstance(value, (list, tuple)):
        return [_normalize_value(v) for v in value]
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"$bytes": base64.b64encode(bytes(value)).decode("ascii")}
    if isinstance(value, (dt.datetime, dt.date, dt.time)):
        return {"$temporal": value.isoformat()}
    if isinstance(value, decimal.Decimal):
        return {"$decimal": str(value)}
    if isinstance(value, float) and not math.isfinite(value):
        return {"$float": "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")}
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return {"$type": type(value).__name__, "$str": str(value)}


def canonical_row_bytes(row) -> bytes:
    """Deterministic canonical JSON bytes for a trace row."""
    return json.dumps(_normalize_value(row), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def row_digest(row, key_fields: tuple[str, ...] | None = None) -> bytes:
    """SHA-256 digest of the canonical row (or of selected key fields)."""
    if key_fields and isinstance(row, dict):
        payload = {k: row.get(k) for k in key_fields}
    elif key_fields:
        # non-object rows cannot carry key fields: hash them whole rather
        # than collapsing every non-dict row into the same missing-key digest
        payload = {"$row": row, "$key_fields": list(key_fields)}
    else:
        payload = row
    return hashlib.sha256(canonical_row_bytes(payload)).digest()


def _row_payload(row, key_fields: tuple[str, ...] | None):
    if key_fields and isinstance(row, dict):
        return {k: row.get(k) for k in key_fields}
    if key_fields:
        return {"$row": row, "$key_fields": list(key_fields)}
    return row


def _row_digest_fast(row, raw: bytes | None,
                     key_fields: tuple[str, ...] | None) -> bytes:
    """row_digest without the normalize walk when the row is provably canonical.

    A ``json.loads`` product holds only JSON natives, so ``_normalize_value``
    is the identity except for ``$``-shaped literal keys (rewrapped) and
    non-finite floats (``allow_nan=False`` refuses them, so the fallback
    below still produces the canonical bytes). A raw JSON line can rule
    out tag-shaped keys only when it has no dollar-key prefix, Unicode
    escape, or NUL (which can also occur in wide-encoded JSON).
    """
    payload = _row_payload(row, key_fields)
    if (raw is not None and b'"$' not in raw and b'\\u' not in raw
            and b'\\U' not in raw and b'\0' not in raw
            and (not isinstance(payload, dict) or payload.keys() not in _TAG_SHAPES)):
        try:
            return hashlib.sha256(json.dumps(
                payload, sort_keys=True, separators=(",", ":"),
                ensure_ascii=False, allow_nan=False).encode("utf-8")).digest()
        except (TypeError, ValueError):
            pass
    return hashlib.sha256(canonical_row_bytes(payload)).digest()


def file_sha256(path: Path, chunk_size: int = HASH_CHUNK) -> tuple[str, int]:
    """(hex sha256, byte size) of a file streamed in chunks."""
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def file_sha256_and_jsonl_rows(path: Path,
                               chunk_size: int = HASH_CHUNK) -> tuple[str, int, int]:
    """(hex sha256, byte size, non-blank row count) of a JSONL shard in one
    streaming pass.

    Row counting rides the hash read: per chunk, numpy vector ops count
    non-blank lines — ``reduceat`` ORs a content-byte mask per line segment,
    so every scan is one released-GIL C pass with no per-line Python. Lines
    split across chunk boundaries join through ``pending_x`` — the count
    matches ``iter_jsonl_locators`` exactly (``{space, tab, CR}`` bytes are
    blank; a trailing line with no newline still counts). Falls back to the
    plain two-pass pipeline when numpy is absent."""
    np = _optional_numpy()
    if np is None:
        digest, size = file_sha256(path)
        return digest, size, count_shard_rows(path)
    digest = hashlib.sha256()
    size = 0
    rows = 0
    pending_x = False
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
            arr = np.frombuffer(chunk, dtype=np.uint8)
            nl_pos = np.flatnonzero(arr == 10)
            content = (arr != 32) & (arr != 9) & (arr != 13) & (arr != 10)
            n_lines = len(nl_pos)
            if n_lines:
                # segments = one per complete line plus the trailing fragment;
                # reduceat ends each segment at the next start index
                tail_start = int(nl_pos[-1]) + 1
                has_tail = tail_start < arr.size
                starts = np.empty(n_lines + has_tail, dtype=np.int64)
                starts[0] = 0
                starts[1:n_lines] = nl_pos[:-1] + 1
                if has_tail:
                    starts[n_lines] = tail_start
                seg = np.logical_or.reduceat(content, starts)
                rows += int(np.count_nonzero(seg[:n_lines]))
                if pending_x and not seg[0]:
                    rows += 1
                pending_x = bool(seg[-1]) if has_tail else False
            else:
                pending_x = pending_x or bool(np.any(content))
    if pending_x:
        rows += 1
    return digest.hexdigest(), size, rows


def shard_format(path: Path) -> str | None:
    suffix = path.suffix.lower()
    if suffix in JSONL_SUFFIXES:
        return "jsonl"
    if suffix in PARQUET_SUFFIXES:
        return "parquet"
    return None


def discover_shards(paths, *, recursive: bool = True) -> list[Path]:
    """Deterministic sorted list of JSONL/Parquet shard files."""
    found: dict[str, Path] = {}
    for raw in paths:
        path = Path(raw)
        if not path.exists():
            raise TraceShardError(f"shard path not found: {path}")
        if path.is_dir():
            iterator = path.rglob("*") if recursive else path.iterdir()
            candidates = sorted((p for p in iterator if p.is_file() and shard_format(p)),
                                key=lambda p: p.as_posix())
            for candidate in candidates:
                found.setdefault(str(candidate.resolve()), candidate)
        elif shard_format(path) is not None:
            found.setdefault(str(path.resolve()), path)
        else:
            raise TraceShardError(f"unsupported shard suffix: {path}")
    if not found:
        raise TraceShardError("no .jsonl/.ndjson/.parquet shards found in the given paths")
    return sorted(found.values(), key=lambda p: p.as_posix())


# ---------------------------------------------------------------------------
# Streaming readers
# ---------------------------------------------------------------------------

def _is_blank(mm, start: int, end: int) -> bool:
    # Early exit on the first non-blank byte: a normal JSONL row answers at
    # byte 0, so the per-byte loop is O(1) on the dominant case. A C-side
    # slice+strip would copy and scan every line instead.
    for i in range(start, end):
        if mm[i] not in (0x20, 0x09, 0x0D):
            return False
    return True


def _iter_jsonl_spans(mm, size: int):
    """Yield ``(offset, length)`` for every non-blank line in an mmap."""
    pos = 0
    while pos < size:
        nl = mm.find(b"\n", pos)
        end = size if nl == -1 else nl
        line_end = end
        if line_end > pos and mm[line_end - 1] == 0x0D:
            line_end -= 1
        if not _is_blank(mm, pos, line_end):
            yield pos, line_end - pos
        if nl == -1:
            break
        pos = nl + 1


def iter_jsonl_locators(path: Path):
    """Yield ``(offset, length)`` for every non-blank line, memory-mapped.

    No line content is retained — the caller parses/hashes one line at a
    time from the mmap slice."""
    import mmap

    size = path.stat().st_size
    if size == 0:
        return
    with open(path, "rb") as fh:
        with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            yield from _iter_jsonl_spans(mm, size)


def iter_jsonl_rows(path: Path):
    """Yield ``(offset, length, row)`` for every non-blank JSONL line while
    holding the shard open once (streaming, one line parsed at a time)."""
    import mmap

    size = path.stat().st_size
    if size == 0:
        return
    with open(path, "rb") as fh:
        with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            for start, length in _iter_jsonl_spans(mm, size):
                raw = mm[start:start + length]
                try:
                    row = json.loads(raw)
                except ValueError as exc:
                    raise TraceShardError(
                        f"{path}: invalid JSON at offset {start}: {exc}") from exc
                yield start, length, row


def read_jsonl_at(path: Path, offset: int, length: int):
    """Parse the JSON row at a JSONL locator (zero-copy index lookup)."""
    with open(path, "rb") as fh:
        fh.seek(offset)
        raw = fh.read(length)
    try:
        return json.loads(raw)
    except ValueError as exc:
        raise TraceShardError(f"{path}: invalid JSON at offset {offset}: {exc}") from exc


def _require_pyarrow():
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - CI installs pyarrow
        raise TraceShardError("pyarrow is required to read .parquet shards") from exc
    return pq


@contextlib.contextmanager
def _open_parquet(path: Path):
    """Open a Parquet shard; any pyarrow failure while it is in use becomes a
    TraceShardError."""
    pq = _require_pyarrow()
    import pyarrow as pa

    try:
        with pq.ParquetFile(str(path)) as pf:
            yield pf
    except (pa.ArrowException, OSError, ValueError, IndexError) as exc:
        raise TraceShardError(f"{path}: unreadable parquet shard: {exc}") from exc


def iter_parquet_rows(path: Path, batch_size: int = 65536):
    """Stream ``((row_group, row_in_group), row)`` from a Parquet shard."""
    with _open_parquet(path) as pf:
        for rg_idx in range(pf.num_row_groups):
            row_in_group = 0
            for batch in pf.iter_batches(batch_size=batch_size, row_groups=[rg_idx]):
                for row in batch.to_pylist():
                    yield (rg_idx, row_in_group), row
                    row_in_group += 1


def read_parquet_at(path: Path, row_group: int, row_in_group: int):
    """Read one Parquet row from a locator (zero-copy index lookup)."""
    with _open_parquet(path) as pf:
        return pf.read_row_group(row_group).slice(row_in_group, 1).to_pylist()[0]


def count_shard_rows(path: Path) -> int:
    """Cheap row count without parsing JSON payloads."""
    fmt = shard_format(path)
    if fmt == "jsonl":
        return sum(1 for _ in iter_jsonl_locators(path))
    if fmt == "parquet":
        with _open_parquet(path) as pf:
            return int(pf.metadata.num_rows)
    raise TraceShardError(f"unsupported shard suffix: {path}")


# ---------------------------------------------------------------------------
# Zero-copy index
# ---------------------------------------------------------------------------

class RowRef:
    """Index entry for one kept row: location + content digests only.

    ``digest`` is the dedup digest (key fields only under ``--key``);
    ``row_sha256`` always covers the whole row and guards later reads."""

    __slots__ = ("shard", "loc1", "loc2", "digest", "row_sha256")

    def __init__(self, shard: int, loc1: int, loc2: int, digest: bytes, row_sha256: bytes):
        self.shard = int(shard)
        self.loc1 = int(loc1)
        self.loc2 = int(loc2)
        self.digest = digest
        self.row_sha256 = row_sha256

    def locator(self) -> list[int]:
        return [self.loc1, self.loc2]


class ShardInfo:
    __slots__ = ("path", "format", "size", "sha256", "rows", "kept_rows",
                 "duplicate_rows")

    def __init__(self, path: Path, fmt: str, size: int, sha256: str, rows: int,
                 kept_rows: int, duplicate_rows: int):
        self.path = path
        self.format = fmt
        self.size = size
        self.sha256 = sha256
        self.rows = rows
        self.kept_rows = kept_rows
        self.duplicate_rows = duplicate_rows


class TraceIndex:
    """Zero-copy index over trace shards: shard metadata + row locators."""

    def __init__(self, shards: list[ShardInfo], refs: list[RowRef], *,
                 total_rows: int, duplicate_rows: int, dedup: bool,
                 key_fields: tuple[str, ...] | None):
        self.shards = shards
        self.refs = refs
        self.total_rows = total_rows
        self.duplicate_rows = duplicate_rows
        self.dedup = dedup
        self.key_fields = key_fields

    @property
    def unique_rows(self) -> int:
        return len(self.refs)

    def _checked(self, ref: RowRef, row):
        if row_digest(row) != ref.row_sha256:
            raise TraceShardError(f"{self.shards[ref.shard].path}: row at {ref.locator()} "
                                  "changed since it was indexed")
        return row

    def read_row(self, ref: RowRef):
        shard = self.shards[ref.shard]
        read = read_jsonl_at if shard.format == "jsonl" else read_parquet_at
        return self._checked(ref, read(shard.path, ref.loc1, ref.loc2))

    def iter_rows(self):
        """Yield kept unique rows in deterministic index order, reading each
        row on demand from its shard locator (one open handle per shard)."""
        i = 0
        n = len(self.refs)
        while i < n:
            shard_idx = self.refs[i].shard
            shard = self.shards[shard_idx]
            j = i
            while j < n and self.refs[j].shard == shard_idx:
                j += 1
            group = self.refs[i:j]
            if shard.format == "jsonl":
                with open(shard.path, "rb") as fh:
                    for ref in group:
                        fh.seek(ref.loc1)
                        raw = fh.read(ref.loc2)
                        try:
                            row = json.loads(raw)
                        except ValueError as exc:
                            raise TraceShardError(
                                f"{shard.path}: invalid JSON at offset {ref.loc1}: {exc}") from exc
                        yield self._checked(ref, row)
            else:
                with _open_parquet(shard.path) as pf:
                    current_rg = None
                    table = None
                    for ref in group:
                        if ref.loc1 != current_rg:
                            table = pf.read_row_group(ref.loc1)
                            current_rg = ref.loc1
                        yield self._checked(ref, table.slice(ref.loc2, 1).to_pylist()[0])
            i = j

    def manifest(self) -> dict:
        body = {
            "schema": SCHEMA,
            "hash": "sha256",
            "dedup": {"enabled": self.dedup,
                      "key_fields": list(self.key_fields) if self.key_fields else None},
            "shards": [{
                "path": shard.path.as_posix(),
                "format": shard.format,
                "size": shard.size,
                "sha256": shard.sha256,
                "rows": shard.rows,
                "kept_rows": shard.kept_rows,
                "duplicate_rows": shard.duplicate_rows,
            } for shard in self.shards],
            "rows": self.total_rows,
            "unique_rows": self.unique_rows,
            "duplicate_rows": self.duplicate_rows,
        }
        body["manifest_sha256"] = manifest_digest(body)
        return body

    def kept_refs(self) -> list[dict]:
        return [{
            "shard": ref.shard,
            "path": self.shards[ref.shard].path.as_posix(),
            "format": self.shards[ref.shard].format,
            "locator": ref.locator(),
            "sha256": ref.digest.hex(),
        } for ref in self.refs]


def manifest_digest(manifest: dict) -> str:
    """SHA-256 over the canonical manifest body (all keys except manifest_sha256)."""
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# Shards scan independently; dedup merges deterministically in
# (shard path, row order) — so per-shard digest work can fan out over a
# fork pool. Workers carry locators + digests back packed, never rows.
_FORK_KEYS: tuple[str, ...] | None = None
_FORK_BATCH = 65536
_INDEX_PARALLEL_MIN = 2  # shards
_RAW_CACHE_BYTES = 2 * 1024 * 1024  # retained raw bytes per shard worker
_RAW_CACHE_ENTRIES = 2048         # also bound the Python-object overhead


def _index_shard(path: Path):
    """(fmt, sha256, size, rows, locators, digests, row_sha256s) for one shard.

    ``locators`` is a packed ``array('q')`` of (loc1, loc2) pairs; ``digests``
    and ``row_sha256s`` are concatenated 32-byte digests (``row_sha256s`` is
    None when it would be identical to ``digests``). No row payloads cross
    the wire.
    """
    import mmap

    keys = _FORK_KEYS
    fmt = shard_format(path)
    locs = array.array("q")
    digests = bytearray()
    rshas = bytearray() if keys else None
    rows = 0
    if fmt == "jsonl":
        size = path.stat().st_size
        if size == 0:
            return fmt, hashlib.sha256(b"").hexdigest(), 0, 0, \
                locs.tobytes(), bytes(digests), None if rshas is None else bytes(rshas)
        loads = json.loads
        digest_row = _row_digest_fast
        raw_seen: OrderedDict[bytes, tuple[bytes, bytes]] = OrderedDict()
        raw_seen_bytes = 0
        with open(path, "rb") as fh:
            with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                file_hash = hashlib.sha256(mm).hexdigest()
                for start, length in _iter_jsonl_spans(mm, size):
                    rows += 1
                    raw = mm[start:start + length]
                    hit = raw_seen.get(raw)
                    locs.extend((start, length))
                    if hit is not None:
                        # A byte-identical repeat line is canonically identical:
                        # emit the first occurrence's digests, skip the
                        # parse + canonicalize + hash entirely.
                        raw_seen.move_to_end(raw)
                        digests += hit[0]
                        if rshas is not None:
                            rshas += hit[1]
                        continue
                    try:
                        row = loads(raw)
                    except ValueError as exc:
                        raise TraceShardError(
                            f"{path}: invalid JSON at offset {start}: {exc}") from exc
                    digest = digest_row(row, raw, keys)
                    row_sha = digest_row(row, raw, None) if rshas is not None else b""
                    digests += digest
                    if rshas is not None:
                        rshas += row_sha
                    # The cache only saves parsing work. A miss or eviction
                    # still emits the same digests, and real dedup is later.
                    if len(raw) <= _RAW_CACHE_BYTES:
                        while (len(raw_seen) >= _RAW_CACHE_ENTRIES
                               or raw_seen_bytes + len(raw) > _RAW_CACHE_BYTES):
                            expired, _ = raw_seen.popitem(last=False)
                            raw_seen_bytes -= len(expired)
                        raw_seen[raw] = (digest, row_sha)
                        raw_seen_bytes += len(raw)
    else:
        file_hash, size = file_sha256(path)
        for (row_group, row_in_group), row in iter_parquet_rows(path, _FORK_BATCH):
            rows += 1
            locs.append(row_group)
            locs.append(row_in_group)
            digests += row_digest(row, keys)
            if rshas is not None:
                rshas += row_digest(row)
    return fmt, file_hash, size, rows, locs.tobytes(), bytes(digests), \
        None if rshas is None else bytes(rshas)


def _index_width(requested: int, n_shards: int) -> int:
    """0 auto-selects a small pool past the shard threshold, 1 forces serial."""
    if requested == 1 or n_shards < _INDEX_PARALLEL_MIN:
        return 1
    if requested == 0:
        return min(8, os.cpu_count() or 1, n_shards)
    return min(requested, n_shards)


def _merge_shards(files, results, dedup: bool):
    """Dedup-merge per-shard scan results in deterministic (shard, row)
    order — consumes ``results`` lazily so a pool iterator merges while
    later shards still scan."""
    shards: list[ShardInfo] = []
    refs: list[RowRef] = []
    seen: set[bytes] = set()
    total_rows = 0
    total_dups = 0
    for shard_idx, (path, res) in enumerate(zip(files, results)):
        fmt, file_hash, size, rows, loc_b, dig_b, rsha_b = res
        locs = array.array("q")
        locs.frombytes(loc_b)
        kept = 0
        dups = 0
        for i in range(rows):
            digest = dig_b[i * 32:(i + 1) * 32]
            if dedup:
                if digest in seen:
                    dups += 1
                    continue
                seen.add(digest)
            refs.append(RowRef(shard_idx, locs[2 * i], locs[2 * i + 1],
                               digest,
                               rsha_b[i * 32:(i + 1) * 32]
                               if rsha_b is not None else digest))
            kept += 1
        shards.append(ShardInfo(path, fmt, size, file_hash, rows, kept, dups))
        total_rows += rows
        total_dups += dups
    return shards, refs, total_rows, total_dups


def build_index(paths, *, key_fields=None, dedup: bool = True,
                batch_size: int = 65536, workers: int = 0) -> TraceIndex:
    """Stream every shard, hash every row, and build the deterministic index."""
    files = discover_shards(paths)
    keys = tuple(key_fields) if key_fields else None
    width = _index_width(workers, len(files))
    global _FORK_KEYS, _FORK_BATCH
    _FORK_KEYS, _FORK_BATCH = keys, batch_size
    try:
        if width > 1:
            try:
                ctx = multiprocessing.get_context("fork")
                with ProcessPoolExecutor(max_workers=width,
                                         mp_context=ctx) as pool:
                    # map yields in shard order as each finishes: the dedup
                    # merge below overlaps the remaining worker scans.
                    merged = _merge_shards(files, pool.map(
                        _index_shard, files, chunksize=1), dedup)
            except (OSError, ValueError, ImportError):
                merged = _merge_shards(
                    files, (_index_shard(p) for p in files), dedup)
        else:
            merged = _merge_shards(
                files, (_index_shard(p) for p in files), dedup)
    finally:
        _FORK_KEYS = None
    shards, refs, total_rows, total_dups = merged
    return TraceIndex(shards, refs, total_rows=total_rows, duplicate_rows=total_dups,
                      dedup=dedup, key_fields=keys)


# ---------------------------------------------------------------------------
# Manifest verification
# ---------------------------------------------------------------------------

def _verify_shard(shard, bases: tuple[Path, Path], check_rows: bool):
    """(report, failures) for one manifest shard entry — the unit of work
    the parallel verify fans out across threads."""
    report = {"path": shard.get("path"), "ok": True, "failures": [],
              "sha256": None, "size": None, "rows": None}
    path = Path(str(shard.get("path", "")))
    if not path.is_absolute() and not path.is_file():
        for base in bases:
            candidate = base / path
            if candidate.is_file():
                path = candidate
                break
    if not path.is_file():
        report["ok"] = False
        report["failures"].append("shard file missing")
    else:
        rows = None
        try:
            if check_rows and shard_format(path) == "jsonl":
                digest, size, rows = file_sha256_and_jsonl_rows(path)
            else:
                digest, size = file_sha256(path)
        except OSError as exc:
            report["ok"] = False
            report["failures"].append(f"cannot hash shard: {exc}")
        else:
            report["sha256"] = digest
            report["size"] = size
            if digest != shard.get("sha256"):
                report["ok"] = False
                report["failures"].append(
                    f"sha256 mismatch: manifest {shard.get('sha256')} != actual {digest}")
            if size != shard.get("size"):
                report["ok"] = False
                report["failures"].append(
                    f"size mismatch: manifest {shard.get('size')} != actual {size}")
            if check_rows and report["ok"]:
                if rows is None:
                    try:
                        rows = count_shard_rows(path)
                    except (TraceShardError, OSError) as exc:
                        report["ok"] = False
                        report["failures"].append(str(exc))
                if rows is not None:
                    report["rows"] = rows
                    if rows != shard.get("rows"):
                        report["ok"] = False
                        report["failures"].append(
                            f"row count mismatch: manifest {shard.get('rows')} != actual {rows}")
    prefixed = [f"{shard.get('path')}: {f}" for f in report["failures"]]
    return report, prefixed


def verify_manifest(manifest_path: Path, *, check_rows: bool = True,
                    workers: int | None = None) -> dict:
    """Re-verify a manifest: self-digest, per-shard SHA-256/size and (optionally)
    a cheap row recount.

    ``workers`` fans per-shard verification across threads (hashlib and the
    numpy row scans release the GIL, so shards verify in parallel); reports
    and failures stay in manifest order. ``None`` -> one worker per shard
    up to cpu_count; ``1`` -> the original serial loop."""
    manifest_path = Path(manifest_path)
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, ValueError) as exc:
        return {"schema": SCHEMA, "check": "manifest_verify", "ok": False,
                "manifest": str(manifest_path),
                "failures": [f"cannot read manifest: {exc}"], "shards": []}
    failures: list[str] = []
    shard_reports: list[dict] = []
    if not isinstance(manifest, dict):
        return {"schema": SCHEMA, "check": "manifest_verify", "ok": False,
                "manifest": str(manifest_path),
                "failures": ["manifest is not a JSON object"], "shards": []}
    if manifest.get("schema") != SCHEMA:
        failures.append(f"unexpected manifest schema {manifest.get('schema')!r}")
    stored_digest = manifest.get("manifest_sha256")
    expected_digest = manifest_digest(manifest)
    if stored_digest != expected_digest:
        failures.append("manifest_sha256 mismatch — the manifest was modified after writing")
    shards = manifest.get("shards")
    if not isinstance(shards, list) or not shards:
        failures.append("manifest has no shards")
        shards = []
    bases = (manifest_path.parent, Path.cwd())
    checked = [s for s in shards if isinstance(s, dict)]
    for i, shard in enumerate(shards):
        if not isinstance(shard, dict):
            failures.append(f"shards[{i}]: not an object")
    n_workers = min(len(checked), (workers or 0) or (os.cpu_count() or 4))
    if n_workers <= 1:
        results = [_verify_shard(shard, bases, check_rows) for shard in checked]
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(
                lambda s: _verify_shard(s, bases, check_rows), checked))
    for report, prefixed in results:
        failures.extend(prefixed)
        shard_reports.append(report)
    return {
        "schema": SCHEMA,
        "check": "manifest_verify",
        "ok": not failures,
        "manifest": str(manifest_path),
        "manifest_sha256": stored_digest,
        "expected_manifest_sha256": expected_digest,
        "shards": shard_reports,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _refusal(check: str, message: str) -> dict:
    return {"schema": SCHEMA, "check": check, "ok": False, "failures": [message]}


def _dump_json(obj) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)


def _text_summary(summary: dict) -> str:
    lines = [f"{SCHEMA} {summary.get('check', '')}: "
             f"{'ok' if summary.get('ok', True) else 'REFUSE'}",
             f"  shards: {summary.get('shards_count')}  rows: {summary.get('rows')}  "
             f"unique: {summary.get('unique_rows')}  duplicates: {summary.get('duplicate_rows')}"]
    for failure in summary.get("failures") or []:
        lines.append(f"  failure: {failure}")
    return "\n".join(lines) + "\n"


def _parse_key_fields(raw: str | None) -> tuple[str, ...] | None:
    if not raw:
        return None
    fields = tuple(part.strip() for part in raw.split(",") if part.strip())
    return fields or None


def _refuse_aliases(inputs: list[Path], outputs: list[Path]) -> None:
    """Refuse an output that is an input or another output, by path or inode."""
    taken = list(inputs)
    for out in outputs:
        for other in taken:
            if out.resolve() == other.resolve() or (
                    out.exists() and other.exists() and out.samefile(other)):
                raise TraceShardError(f"output {out} is the same file as {other}")
        taken.append(out)


def _publish(outputs) -> None:
    """Write every ``(path, chunks)`` to a sibling temp file, then move them all
    into place, so a failed read never destroys an existing output."""
    staged: list[tuple[Path, Path]] = []
    try:
        for path, chunks in outputs:
            path = path.resolve()  # write through a symlink, as open() would
            path.parent.mkdir(parents=True, exist_ok=True)
            special = path.exists() and not path.is_file()  # /dev/stdout and friends
            tmp = path if special else path.with_name(f".{path.name}.{os.getpid()}.tmp")
            with open(tmp, "wb" if special else "xb") as fh:
                if not special:
                    staged.append((tmp, path))
                for chunk in chunks:
                    fh.write(chunk)
            if path.is_file():
                tmp.chmod(path.stat().st_mode & 0o7777)
        for tmp, path in staged:
            os.replace(tmp, path)
    finally:
        for tmp, _ in staged:
            tmp.unlink(missing_ok=True)


def _kept_ref_lines(index: TraceIndex):
    for entry in index.kept_refs():
        yield (json.dumps(entry, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False) + "\n").encode("utf-8")


def _manifest_bytes(manifest: dict) -> bytes:
    return (json.dumps(manifest, indent=2, sort_keys=True,
                       ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _write_manifest(path: Path, manifest: dict) -> None:
    _publish([(path, [_manifest_bytes(manifest)])])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    ix = sub.add_parser("index", help="stream shards, dedup rows, write SHA-256 manifest")
    ix.add_argument("shards", nargs="+", type=Path)
    ix.add_argument("--key", default=None,
                    help="comma-separated fields to hash for dedup (default: full row)")
    ix.add_argument("--no-dedup", action="store_true")
    ix.add_argument("--out", type=Path, default=None, help="write manifest JSON")
    ix.add_argument("--kept", type=Path, default=None,
                    help="write the zero-copy kept-row refs JSONL")
    ix.add_argument("--workers", type=int, default=0,
                    help="per-shard index workers (0 auto past 2 shards; 1 serial)")
    ix.add_argument("--json", action="store_true")

    vf = sub.add_parser("verify", help="verify a manifest's SHA-256s and row counts")
    vf.add_argument("manifest", type=Path)
    vf.add_argument("--no-row-count", action="store_true")
    vf.add_argument("--workers", type=int, default=None,
                    help="per-shard verify threads (default: one per shard up to cpu_count; 1 = serial)")
    vf.add_argument("--json", action="store_true")

    dd = sub.add_parser("dedup", help="stream unique rows out as canonical JSONL")
    dd.add_argument("shards", nargs="+", type=Path)
    dd.add_argument("--out", type=Path, required=True)
    dd.add_argument("--manifest", type=Path, default=None)
    dd.add_argument("--key", default=None)
    dd.add_argument("--workers", type=int, default=0,
                    help="per-shard index workers (0 auto past 2 shards; 1 serial)")
    dd.add_argument("--json", action="store_true")

    args = ap.parse_args(argv)

    if args.cmd == "verify":
        receipt = verify_manifest(args.manifest, check_rows=not args.no_row_count,
                                  workers=args.workers)
        if args.json:
            print(_dump_json(receipt))
        else:
            print(_text_summary({"check": "manifest_verify", "ok": receipt["ok"],
                                 "shards_count": len(receipt.get("shards") or []),
                                 "failures": receipt.get("failures")}), end="")
        return 0 if receipt["ok"] else REFUSE

    try:
        key_fields = _parse_key_fields(args.key)
        manifest_path = args.out if args.cmd == "index" else args.manifest
        rows_path = args.kept if args.cmd == "index" else args.out
        files = discover_shards(args.shards)
        _refuse_aliases(files, [p for p in (rows_path, manifest_path) if p is not None])
        index = build_index(files, key_fields=key_fields,
                            dedup=not getattr(args, "no_dedup", False),
                            workers=args.workers)
        manifest = index.manifest()
        outputs = []
        if rows_path is not None:
            outputs.append((rows_path, _kept_ref_lines(index) if args.cmd == "index" else
                            (canonical_row_bytes(row) + b"\n" for row in index.iter_rows())))
        if manifest_path is not None:
            outputs.append((manifest_path, [_manifest_bytes(manifest)]))
        _publish(outputs)
    except (TraceShardError, OSError) as exc:
        receipt = _refusal(f"trace_shard_{args.cmd}", str(exc))
        print(_dump_json(receipt) if args.json else _text_summary(receipt), end="")
        return REFUSE

    if args.cmd == "index":
        if args.json:
            print(_dump_json(manifest))
        else:
            print(_text_summary({
                "check": "trace_shard_index", "ok": True,
                "shards_count": len(index.shards), "rows": manifest["rows"],
                "unique_rows": manifest["unique_rows"],
                "duplicate_rows": manifest["duplicate_rows"]}), end="")
        return 0

    if args.cmd == "dedup":
        if args.json:
            summary = dict(manifest)
            summary["check"] = "trace_shard_dedup"
            summary["out"] = str(args.out)
            print(_dump_json(summary))
        else:
            print(_text_summary({
                "check": "trace_shard_dedup", "ok": True,
                "shards_count": len(index.shards), "rows": manifest["rows"],
                "unique_rows": manifest["unique_rows"],
                "duplicate_rows": manifest["duplicate_rows"]}), end="")
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
