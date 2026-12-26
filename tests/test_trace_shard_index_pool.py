"""Parity tests for the fork-pool + fused-hash + fast-canonical
build_index in trace_shard_loader: shard metadata, dedup decisions, refs,
row order and manifests must be identical to the serial double-read
implementation."""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import trace_shard_loader as t  # noqa: E402


# Verbatim pre-PR build_index: streamed file_sha256 + a second
# iter_jsonl_rows mmap pass + serial per-row row_digest.
def _ref_build_index(paths, key_fields=None, dedup=True, batch_size=65536):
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
        if fmt == "jsonl":
            for offset, length, row in t.iter_jsonl_rows(path):
                rows += 1
                digest = t.row_digest(row, keys)
                if dedup:
                    if digest in seen:
                        dups += 1
                        continue
                    seen[digest] = (shard_idx, kept)
                refs.append(t.RowRef(shard_idx, offset, length, digest,
                                     t.row_digest(row) if keys else digest))
                kept += 1
        else:
            for (rg, ri), row in t.iter_parquet_rows(path, batch_size):
                rows += 1
                digest = t.row_digest(row, keys)
                if dedup:
                    if digest in seen:
                        dups += 1
                        continue
                    seen[digest] = (shard_idx, kept)
                refs.append(t.RowRef(shard_idx, rg, ri, digest,
                                     t.row_digest(row) if keys else digest))
                kept += 1
        shards.append(t.ShardInfo(path, fmt, size, file_hash, rows, kept, dups))
        total_rows += rows
        total_dups += dups
    return t.TraceIndex(shards, refs, total_rows=total_rows,
                        duplicate_rows=total_dups, dedup=dedup,
                        key_fields=keys)


def _write_corpus(root: Path, shards=6, rows=800) -> Path:
    for s in range(shards):
        p = root / f"shard{s:02d}.jsonl"
        with open(p, "w") as fh:
            for i in range(rows):
                rid = i if i % 4 else i - i % 97 - 1  # ~25% duplicate rows
                if rid < 0:
                    rid = i
                fh.write(json.dumps({
                    "trace_id": f"t{s}-{rid}", "op": "kernel_eval",
                    "source": f"def k(): return {rid}",
                    "score": rid * 0.5, "ok": True}) + "\n")
    return root


def test_pooled_index_matches_serial():
    with tempfile.TemporaryDirectory() as tmp:
        root = _write_corpus(Path(tmp))
        ref = _ref_build_index([root])
        for workers in (1, 3, 0):
            idx = t.build_index([root], workers=workers)
            assert idx.manifest() == ref.manifest()
            assert idx.kept_refs() == ref.kept_refs()


def test_key_fields_and_no_dedup_parity():
    with tempfile.TemporaryDirectory() as tmp:
        root = _write_corpus(Path(tmp))
        for kw in ({"key_fields": ["trace_id"]}, {"dedup": False},
                   {"key_fields": ["trace_id"], "dedup": False}):
            ref = _ref_build_index([root], **kw)
            new = t.build_index([root], workers=0, **kw)
            assert new.manifest() == ref.manifest()
            assert new.kept_refs() == ref.kept_refs()


def test_dollar_literal_rows_digest_identically():
    # A literal {"$bytes": ...} object is a _TAG_SHAPES keyset: the fast
    # canonical path must defer to the normalize walk for it.
    row = {"a": {"$bytes": "eHk="}, "b": 1}
    assert t._row_digest_fast(row, json.dumps(row).encode(), None) \
        == t.row_digest(row)
    nested = {"outer": [{"$float": "nan"}], "x": "s$"}
    assert t._row_digest_fast(nested, json.dumps(nested).encode(), None) \
        == t.row_digest(nested)


def test_escaped_dollar_keys_have_the_same_digest_and_dedup(tmp_path):
    raw = br'{"a":[{"\u0024bytes":"eHk="}],"b":1}'
    literal = b'{"a":[{"$bytes":"eHk="}],"b":1}'
    row = json.loads(raw)
    assert b'"$' not in raw and row == json.loads(literal)
    for fields in (None, ("a",)):
        assert t._row_digest_fast(row, raw, fields) == t.row_digest(row, fields)
        wide = literal.decode().encode("utf-16")
        assert t._row_digest_fast(json.loads(wide), wide, fields) == t.row_digest(row, fields)
    path = tmp_path / "escaped.jsonl"
    path.write_bytes(raw + b"\n" + literal + b"\n")
    for fields in (None, ("a",)):
        idx = t.build_index([path], workers=1, key_fields=fields)
        ref = _ref_build_index([path], key_fields=fields)
        assert idx.manifest() == ref.manifest()
        assert idx.duplicate_rows == 1 and idx.kept_refs() == ref.kept_refs()


def _cache_misses(monkeypatch, tmp_path, rows, *, byte_limit, entry_limit):
    path = tmp_path / "memo.jsonl"
    path.write_bytes(b"\n".join(rows) + b"\n")
    monkeypatch.setattr(t, "_RAW_CACHE_BYTES", byte_limit)
    monkeypatch.setattr(t, "_RAW_CACHE_ENTRIES", entry_limit)
    original = t._row_digest_fast
    misses = []

    def record(row, raw, key_fields):
        misses.append(raw)
        return original(row, raw, key_fields)

    monkeypatch.setattr(t, "_row_digest_fast", record)
    idx = t.build_index([path], workers=1)
    ref = _ref_build_index([path])
    assert idx.manifest() == ref.manifest()
    assert idx.kept_refs() == ref.kept_refs()
    return misses


def test_raw_memo_bounds_bytes_and_does_not_admit_oversized_rows(monkeypatch, tmp_path):
    a, b = b'{"a":"short"}', b'{"b":"short"}'
    large = b'{"c":"' + b"x" * 1024 + b'"}'
    misses = _cache_misses(monkeypatch, tmp_path, [a, a, b, a, large, large, a],
                           byte_limit=16, entry_limit=10)
    assert misses == [a, b, a, large, large]


def test_raw_memo_bounds_entries_and_keeps_recent_hits(monkeypatch, tmp_path):
    a, b, c = (f'{{"i":{i}}}'.encode() for i in range(3))
    misses = _cache_misses(monkeypatch, tmp_path, [a, b, a, c, b],
                           byte_limit=1024, entry_limit=2)
    assert misses == [a, b, c, b]


def test_fast_digest_equals_row_digest():
    rows = [
        {"trace_id": "t1", "op": "x", "score": 1.5, "tags": ["a", "b"]},
        {"n": 42, "s": "héllo wörld", "nested": {"k": [1, {"z": 2}]}},
        [1, 2, 3], "plain", 7, True, None,
        {"esc": "line\nbreak\ttab"},
        {"mixed": {"list": [True, None, 0.25], "deep": {"deeper": 1}}},
    ]
    for row in rows:
        raw = json.dumps(row, ensure_ascii=False).encode("utf-8")
        assert t._row_digest_fast(row, raw, None) == t.row_digest(row)
        assert t._row_digest_fast(row, raw, ("trace_id", "op")) \
            == t.row_digest(row, ("trace_id", "op"))


def test_merge_order_and_dedup_first_wins():
    # The same row in shard0 and shard2 keeps the shard0 ref; order across
    # shards is preserved.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        row = {"trace_id": "shared", "v": 1}
        (root / "a.jsonl").write_text(json.dumps(row) + "\n"
                                      + json.dumps({"trace_id": "a1"}) + "\n")
        (root / "b.jsonl").write_text(json.dumps({"trace_id": "b1"}) + "\n")
        (root / "c.jsonl").write_text(json.dumps(row) + "\n")
        idx = t.build_index([root], workers=0)
        ref = _ref_build_index([root])
        assert idx.manifest() == ref.manifest()
        kept = [(r.shard, r.loc1) for r in idx.refs]
        assert kept == [(r.shard, r.loc1) for r in ref.refs]
        assert idx.duplicate_rows == 1


def test_edge_rows_roundtrip_through_index():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rows = [
            {"a": {"$bytes": "eHk="}},
            {"x": "héllo"},
            {"n": 1e300},
            {"empty": {}, "list": []},
            {"u": "\\u0041escape"},
        ]
        p = root / "s.jsonl"
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                             for r in rows))
        idx = t.build_index([root], workers=0)
        ref = _ref_build_index([root])
        assert idx.manifest() == ref.manifest()
        for i, r in enumerate(rows):
            assert idx.read_row(idx.refs[i]) == r


def test_blank_lines_and_crlf_skipped_identically():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        p = root / "s.jsonl"
        p.write_bytes(b'{"a": 1}\r\n\n   \n\t\n{"b": 2}\n\r\n{"c": 3}')
        idx = t.build_index([root], workers=0)
        ref = _ref_build_index([root])
        assert idx.manifest() == ref.manifest()
        assert idx.total_rows == 3


def test_iter_rows_unchanged_by_pool():
    with tempfile.TemporaryDirectory() as tmp:
        root = _write_corpus(Path(tmp), shards=3, rows=100)
        rows1 = list(t.build_index([root], workers=1).iter_rows())
        rows2 = list(t.build_index([root], workers=0).iter_rows())
        assert rows1 == rows2


def test_single_shard_stays_serial():
    with tempfile.TemporaryDirectory() as tmp:
        root = _write_corpus(Path(tmp), shards=1, rows=50)
        assert t._index_width(0, 1) == 1
        assert t.build_index([root], workers=0).manifest() \
            == _ref_build_index([root]).manifest()


def test_index_shard_payload_shape():
    with tempfile.TemporaryDirectory() as tmp:
        root = _write_corpus(Path(tmp), shards=1, rows=40)
        path = next(root.glob("*.jsonl"))
        t._FORK_KEYS = None
        fmt, sha, size, rows, loc_b, dig_b, rsha_b = t._index_shard(path)
        assert fmt == "jsonl" and rows == 40
        assert sha == t.file_sha256(path)[0]
        assert size == path.stat().st_size
        assert len(loc_b) == 40 * 16 and len(dig_b) == 40 * 32
        assert rsha_b is None
        t._FORK_KEYS = ("trace_id",)
        res = t._index_shard(path)
        t._FORK_KEYS = None
        assert res[6] is not None and len(res[6]) == 40 * 32
