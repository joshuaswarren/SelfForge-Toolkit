# Streaming JSONL/Parquet trace-shard loader & deduplicator (Halo T2-08)

`scripts/trace_shard_loader.py` indexes JSONL and Parquet trace shards without loading them into
memory, deduplicates rows with an exact SHA-256 content hash, and emits a self-verifying manifest
with per-shard file SHA-256s.

## Design

* **Streaming** — JSONL is memory-mapped and scanned for line offsets (`iter_jsonl_locators`, no
  retained line bytes); Parquet is read through pyarrow `iter_batches` with a bounded batch size.
  No shard is ever loaded whole into Python memory.
* **Zero-copy index** — a `RowRef` is `(shard, loc1, loc2, digest, row_sha256)` only: `(offset, length)` for
  JSONL, `(row_group, row_in_group)` for Parquet. `TraceIndex.read_row(ref)` re-reads one row from
  its locator on demand; `TraceIndex.iter_rows()` streams kept rows in index order. Both refuse a
  row whose content changed since it was indexed.
* **Exact dedup** — each row is hashed with SHA-256 over its canonical JSON form (sorted keys,
  compact separators, typed non-JSON values: bytes, temporals, decimals, non-finite floats).
  A literal object shaped exactly like a typed value (e.g. `{"$bytes": ...}`) is written as
  `{"$literal": {...}}` so the two never compare equal; other `$` keys are untouched.
  Duplicate rows are dropped, the first occurrence wins in deterministic (shard path, row order)
  order. `--key a,b` hashes only the selected fields; `--no-dedup` keeps duplicate rows.
* **Exact SHA-256 manifest** — records every shard's path, format, size, file SHA-256, `rows`,
  `kept_rows`, `duplicate_rows`, totals, and `manifest_sha256` (SHA-256 over the canonical manifest
  body). Output is byte-deterministic for identical inputs.
* **Verify** — `verify` re-hashes each shard, checks sizes and cheap row counts, and checks
  `manifest_sha256`; any drift is a refusal (exit 44). A shard that already failed its hash or size
  is not recounted.
* **Safe outputs** — an output that is an input shard or another output (same path, symlink or hard
  link) is refused before anything is written. Outputs are staged beside their destination and
  moved into place only after every read succeeded.

## Usage

```sh
python3 scripts/trace_shard_loader.py index traces/ --out manifest.json --kept kept-refs.jsonl
python3 scripts/trace_shard_loader.py verify manifest.json
python3 scripts/trace_shard_loader.py dedup traces/ --out clean.jsonl --manifest manifest.json
python3 scripts/trace_shard_loader.py dedup traces/ --out clean.jsonl --key id,task
```

`--json` prints the manifest / verify receipt (`selfforge-trace-shard-manifest/1`, strict JSON).
`dedup` writes kept rows as canonical JSONL (sorted keys, compact) and is byte-identical across
runs.

Python API: `build_index(paths, key_fields=None, dedup=True)` → `TraceIndex` with `.manifest()`,
`.kept_refs()`, `.read_row(ref)`, `.iter_rows()`, `.refs`, `.shards`; `verify_manifest(path)` →
receipt; `canonical_row_bytes(row)` / `row_digest(row, key_fields)`; `file_sha256(path)`.

## Tests

`tests/test_trace_shard_loader.py` — synthetic, deterministic cases: canonical hashing (key
order, typed values, non-finite values never bare NaN JSON, key fields), JSONL streaming index and
cross-shard dedup, deterministic shard ordering, dedup-off, blank/CRLF/no-trailing-newline,
malformed/missing paths, Parquet multi-row-group + mixed JSONL/Parquet dedup, on-demand locator
reads, exact file SHA-256 manifest and byte determinism, tamper/missing-shard/relative-path verify,
kept refs round-trip, `dedup` canonical JSONL determinism, output aliasing, staged writes, typed-tag
collisions, rows changed after indexing, corrupt Parquet, and CLI exit codes.

```sh
python3 -m pytest tests/test_trace_shard_loader.py -q
```

## Limits

Parquet support requires pyarrow at runtime (lazily imported; JSONL paths are stdlib only). The
index stores locators and digests, not rows, so reading rows back costs a shard lookup; `verify`
re-hashes every shard file (streamed) rather than trusting metadata.
