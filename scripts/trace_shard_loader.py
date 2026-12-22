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
import base64
import datetime as dt
import decimal
import hashlib
import json
import math
import sys
from pathlib import Path

SCHEMA = "selfforge-trace-shard-manifest/1"
REFUSE = 44
JSONL_SUFFIXES = (".jsonl", ".ndjson")
PARQUET_SUFFIXES = (".parquet", ".pq")
HASH_CHUNK = 1 << 20


class TraceShardError(RuntimeError):
    """Unreadable / malformed shard or manifest."""


# ---------------------------------------------------------------------------
# Canonical row representation + hashing
# ---------------------------------------------------------------------------

def _normalize_value(value):
    if isinstance(value, dict):
        return {str(k): _normalize_value(v) for k, v in value.items()}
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


def iter_parquet_rows(path: Path, batch_size: int = 65536):
    """Stream ``((row_group, row_in_group), row)`` from a Parquet shard."""
    pq = _require_pyarrow()
    pf = pq.ParquetFile(str(path))
    for rg_idx in range(pf.num_row_groups):
        row_in_group = 0
        for batch in pf.iter_batches(batch_size=batch_size, row_groups=[rg_idx]):
            for row in batch.to_pylist():
                yield (rg_idx, row_in_group), row
                row_in_group += 1


def read_parquet_at(path: Path, row_group: int, row_in_group: int):
    """Read one Parquet row from a locator (zero-copy index lookup)."""
    pq = _require_pyarrow()
    pf = pq.ParquetFile(str(path))
    table = pf.read_row_group(row_group)
    return table.slice(row_in_group, 1).to_pylist()[0]


def count_shard_rows(path: Path) -> int:
    """Cheap row count without parsing JSON payloads."""
    fmt = shard_format(path)
    if fmt == "jsonl":
        return sum(1 for _ in iter_jsonl_locators(path))
    if fmt == "parquet":
        pq = _require_pyarrow()
        return int(pq.ParquetFile(str(path)).metadata.num_rows)
    raise TraceShardError(f"unsupported shard suffix: {path}")


# ---------------------------------------------------------------------------
# Zero-copy index
# ---------------------------------------------------------------------------

class RowRef:
    """Index entry for one kept row: location + content digest only."""

    __slots__ = ("shard", "loc1", "loc2", "digest")

    def __init__(self, shard: int, loc1: int, loc2: int, digest: bytes):
        self.shard = int(shard)
        self.loc1 = int(loc1)
        self.loc2 = int(loc2)
        self.digest = digest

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

    def read_row(self, ref: RowRef):
        shard = self.shards[ref.shard]
        if shard.format == "jsonl":
            return read_jsonl_at(shard.path, ref.loc1, ref.loc2)
        return read_parquet_at(shard.path, ref.loc1, ref.loc2)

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
                            yield json.loads(raw)
                        except ValueError as exc:
                            raise TraceShardError(
                                f"{shard.path}: invalid JSON at offset {ref.loc1}: {exc}") from exc
            else:
                pq = _require_pyarrow()
                pf = pq.ParquetFile(str(shard.path))
                current_rg = None
                table = None
                for ref in group:
                    if ref.loc1 != current_rg:
                        table = pf.read_row_group(ref.loc1)
                        current_rg = ref.loc1
                    yield table.slice(ref.loc2, 1).to_pylist()[0]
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


def build_index(paths, *, key_fields=None, dedup: bool = True,
                batch_size: int = 65536) -> TraceIndex:
    """Stream every shard, hash every row, and build the deterministic index."""
    files = discover_shards(paths)
    keys = tuple(key_fields) if key_fields else None
    shards: list[ShardInfo] = []
    refs: list[RowRef] = []
    seen: dict[bytes, tuple[int, int]] = {}
    total_rows = 0
    total_dups = 0
    for shard_idx, path in enumerate(files):
        fmt = shard_format(path)
        file_hash, size = file_sha256(path)
        rows = 0
        kept = 0
        dups = 0

        def consider(locator_pair):
            nonlocal rows, kept, dups
            loc1, loc2, row = locator_pair
            rows += 1
            digest = row_digest(row, keys)
            if dedup:
                if digest in seen:
                    dups += 1
                    return
                seen[digest] = (shard_idx, kept)
            refs.append(RowRef(shard_idx, loc1, loc2, digest))
            kept += 1

        if fmt == "jsonl":
            for offset, length, row in iter_jsonl_rows(path):
                consider((offset, length, row))
        else:
            for (row_group, row_in_group), row in iter_parquet_rows(path, batch_size):
                consider((row_group, row_in_group, row))
        shards.append(ShardInfo(path, fmt, size, file_hash, rows, kept, dups))
        total_rows += rows
        total_dups += dups
    return TraceIndex(shards, refs, total_rows=total_rows, duplicate_rows=total_dups,
                      dedup=dedup, key_fields=keys)


# ---------------------------------------------------------------------------
# Manifest verification
# ---------------------------------------------------------------------------

def verify_manifest(manifest_path: Path, *, check_rows: bool = True) -> dict:
    """Re-verify a manifest: self-digest, per-shard SHA-256/size and (optionally)
    a cheap row recount."""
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
    for i, shard in enumerate(shards):
        if not isinstance(shard, dict):
            failures.append(f"shards[{i}]: not an object")
            continue
        path = Path(str(shard.get("path", "")))
        if not path.is_absolute() and not path.is_file():
            for base in (manifest_path.parent, Path.cwd()):
                candidate = base / path
                if candidate.is_file():
                    path = candidate
                    break
        report = {"path": shard.get("path"), "ok": True, "failures": [],
                  "sha256": None, "size": None, "rows": None}
        if not path.is_file():
            report["ok"] = False
            report["failures"].append("shard file missing")
        else:
            try:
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
                if check_rows:
                    try:
                        rows = count_shard_rows(path)
                    except TraceShardError as exc:
                        report["ok"] = False
                        report["failures"].append(str(exc))
                    else:
                        report["rows"] = rows
                        if rows != shard.get("rows"):
                            report["ok"] = False
                            report["failures"].append(
                                f"row count mismatch: manifest {shard.get('rows')} != actual {rows}")
        if not report["ok"]:
            failures.extend(f"{shard.get('path')}: {f}" for f in report["failures"])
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


def _write_kept_refs(path: Path, index: TraceIndex) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for entry in index.kept_refs():
            fh.write(json.dumps(entry, sort_keys=True, separators=(",", ":"),
                                ensure_ascii=False) + "\n")


def _write_manifest(path: Path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True,
                               ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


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
    ix.add_argument("--json", action="store_true")

    vf = sub.add_parser("verify", help="verify a manifest's SHA-256s and row counts")
    vf.add_argument("manifest", type=Path)
    vf.add_argument("--no-row-count", action="store_true")
    vf.add_argument("--json", action="store_true")

    dd = sub.add_parser("dedup", help="stream unique rows out as canonical JSONL")
    dd.add_argument("shards", nargs="+", type=Path)
    dd.add_argument("--out", type=Path, required=True)
    dd.add_argument("--manifest", type=Path, default=None)
    dd.add_argument("--key", default=None)
    dd.add_argument("--json", action="store_true")

    args = ap.parse_args(argv)

    if args.cmd == "verify":
        receipt = verify_manifest(args.manifest, check_rows=not args.no_row_count)
        if args.json:
            print(_dump_json(receipt))
        else:
            print(_text_summary({"check": "manifest_verify", "ok": receipt["ok"],
                                 "shards_count": len(receipt.get("shards") or []),
                                 "failures": receipt.get("failures")}), end="")
        return 0 if receipt["ok"] else REFUSE

    try:
        key_fields = _parse_key_fields(args.key)
        index = build_index(args.shards, key_fields=key_fields,
                            dedup=not getattr(args, "no_dedup", False))
        manifest = index.manifest()
    except TraceShardError as exc:
        receipt = _refusal("trace_shard_index", str(exc))
        print(_dump_json(receipt) if args.json else _text_summary(receipt), end="")
        return REFUSE

    if args.cmd == "index":
        if args.out is not None:
            _write_manifest(args.out, manifest)
        if args.kept is not None:
            _write_kept_refs(args.kept, index)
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
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "wb") as fh:
            for row in index.iter_rows():
                fh.write(canonical_row_bytes(row) + b"\n")
        if args.manifest is not None:
            _write_manifest(args.manifest, manifest)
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
