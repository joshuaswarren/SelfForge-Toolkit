#!/usr/bin/env python3
"""ABBA benchmark for trace_shard_loader.build_index.

The serial arm runs the verbatim pre-PR chain: streamed ``file_sha256`` read
plus a second ``iter_jsonl_rows`` mmap pass, per-row ``row_digest`` with the
full normalize walk, dedup merged inline. The pooled arm runs the real
``build_index`` (fused mmap hash, fast canonical digests, per-shard fork
pool + parent-side dedup merge). The produced manifest must be identical
every round.
"""
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trace_shard_loader as t  # noqa: E402


def ref_build_index(paths, key_fields=None, dedup=True, batch_size=65536):
    """Verbatim pre-PR build_index: double read + serial per-row digests."""
    files = t.discover_shards(paths)
    keys = tuple(key_fields) if key_fields else None
    shards = []
    refs = []
    seen = {}
    total_rows = 0
    total_dups = 0
    for shard_idx, path in enumerate(files):
        fmt = t.shard_format(path)
        file_hash, size = t.file_sha256(path)
        rows = kept = dups = 0

        def consider(locator_pair):
            nonlocal rows, kept, dups
            loc1, loc2, row = locator_pair
            rows += 1
            digest = t.row_digest(row, keys)
            if dedup:
                if digest in seen:
                    dups += 1
                    return
                seen[digest] = (shard_idx, kept)
            refs.append(t.RowRef(shard_idx, loc1, loc2, digest,
                                 t.row_digest(row) if keys else digest))
            kept += 1

        if fmt == "jsonl":
            for offset, length, row in t.iter_jsonl_rows(path):
                consider((offset, length, row))
        else:
            for (row_group, row_in_group), row in t.iter_parquet_rows(path, batch_size):
                consider((row_group, row_in_group, row))
        shards.append(t.ShardInfo(path, fmt, size, file_hash, rows, kept, dups))
        total_rows += rows
        total_dups += dups
    return t.TraceIndex(shards, refs, total_rows=total_rows,
                        duplicate_rows=total_dups, dedup=dedup,
                        key_fields=keys)


def _corpus(root: Path, shards: int = 12, rows: int = 14000) -> None:
    for s in range(shards):
        p = root / f"shard{s:02d}.jsonl"
        with open(p, "w") as fh:
            for i in range(rows):
                # ~25% of rows are duplicates of a prior row (retried eval
                # rows carrying an identical trace record)
                rid = i if i % 4 else i - i % 97 - 1
                if rid < 0:
                    rid = i
                fh.write(json.dumps({
                    "trace_id": f"t{s}-{rid}", "op": "kernel_eval",
                    "candidate_source": f"def kernel(x): return x * {rid}",
                    "score": rid * 0.5, "ok": True,
                    "tags": ["eval", "kernel", str(rid)]}) + "\n")


def main() -> int:
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _corpus(root)
        n_rows = sum(1 for p in root.glob("*.jsonl")
                     for _ in open(p, "rb"))
        old_ms = new_ms = 0.0
        ref = ref_build_index([root]).manifest()
        assert t.build_index([root], workers=0).manifest() == ref
        for _ in range(reps):
            t0 = time.perf_counter()
            a = ref_build_index([root])
            old_ms += (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            b = t.build_index([root], workers=0)
            new_ms += (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            c = t.build_index([root], workers=0)
            new_ms += (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            e = ref_build_index([root])
            old_ms += (time.perf_counter() - t0) * 1000
            assert a.manifest() == b.manifest() == c.manifest() == e.manifest() == ref
        old_ms /= reps * 2
        new_ms /= reps * 2
        print(f"serial {old_ms:.1f} ms  pooled {new_ms:.1f} ms  "
              f"speedup {old_ms / new_ms:.2f}x  "
              f"({reps} rounds, {n_rows} rows, manifest asserted identical)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
