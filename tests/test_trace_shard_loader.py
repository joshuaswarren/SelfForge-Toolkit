"""Tests for scripts/trace_shard_loader.py (Halo T2-08).

Synthetic, deterministic: JSONL shards and pyarrow-written Parquet shards in
tmp_path; no network, no real trace data.
"""
from __future__ import annotations

import datetime as dt
import decimal
import json
import math
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import trace_shard_loader as t  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def write_jsonl(path: Path, rows, *, crlf: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    newline = "\r\n" if crlf else "\n"
    lines = [r if isinstance(r, str) else json.dumps(r) for r in rows]
    path.write_bytes((newline.join(lines) + newline).encode("utf-8"))
    return path


def write_parquet(path: Path, rows, *, row_group_size: int = 2) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=row_group_size)
    return path


ROWS = [
    {"id": 1, "task": "kernel", "text": "alpha"},
    {"id": 2, "task": "kernel", "text": "beta"},
    {"id": 3, "task": "vision", "text": "gamma"},
]


# ---------------------------------------------------------------------------
# Canonical hashing / digest
# ---------------------------------------------------------------------------

class TestCanonical:
    def test_key_order_does_not_change_the_digest(self):
        a = {"a": 1, "b": {"x": 2, "y": [1, 2, 3]}}
        b = {"b": {"y": [1, 2, 3], "x": 2}, "a": 1}
        assert t.row_digest(a) == t.row_digest(b)
        assert t.canonical_row_bytes(a) == t.canonical_row_bytes(b)

    def test_different_rows_have_different_digests(self):
        assert t.row_digest({"a": 1}) != t.row_digest({"a": 2})
        assert t.row_digest({"a": 1}) != t.row_digest({"a": 1.0})

    def test_non_json_values_are_typed_and_deterministic(self):
        row = {"blob": b"\x00\x01", "when": dt.date(2026, 1, 2),
               "nan": float("nan"), "inf": float("inf")}
        canonical = json.loads(t.canonical_row_bytes(row))
        assert canonical["blob"] == {"$bytes": "AAE="}
        assert canonical["when"] == {"$temporal": "2026-01-02"}
        assert canonical["nan"] == {"$float": "nan"}
        assert canonical["inf"] == {"$float": "inf"}
        assert t.row_digest(row) == t.row_digest(dict(row))
        assert math.isnan(float("nan"))  # sanity

    def test_nonfinite_values_never_emit_bare_nan_json(self):
        raw = t.canonical_row_bytes({"x": float("nan"), "y": float("-inf")})
        assert b"NaN" not in raw and b"Infinity" not in raw
        json.loads(raw)  # valid JSON

    def test_key_fields_hash_only_selected_fields(self):
        a = {"id": 1, "text": "first", "extra": "x"}
        b = {"id": 1, "text": "second", "extra": "x"}
        assert t.row_digest(a, ("id",)) == t.row_digest(b, ("id",))
        assert t.row_digest(a, ("id", "text")) != t.row_digest(b, ("id", "text"))
        missing = {"text": "first"}
        assert t.row_digest(a, ("id",)) != t.row_digest(missing, ("id",))

    def test_non_object_rows_stay_distinct_under_key_fields(self):
        assert t.row_digest([1, 2], ("id",)) != t.row_digest([1, 3], ("id",))
        assert t.row_digest("alpha", ("id",)) != t.row_digest("beta", ("id",))


# ---------------------------------------------------------------------------
# JSONL index + dedup
# ---------------------------------------------------------------------------

class TestJsonlIndex:
    def test_streaming_index_dedups_across_shards_and_keeps_first(self, tmp_path):
        d = tmp_path / "traces"
        write_jsonl(d / "part-1.jsonl", [ROWS[0], ROWS[1], ROWS[0]])
        write_jsonl(d / "part-2.jsonl", [ROWS[1], ROWS[2]])
        index = t.build_index([d])
        assert [(s.path.name, s.rows, s.kept_rows, s.duplicate_rows)
                for s in index.shards] == [
            ("part-1.jsonl", 3, 2, 1), ("part-2.jsonl", 2, 1, 1)]
        assert index.total_rows == 5 and index.unique_rows == 3 and index.duplicate_rows == 2
        assert list(index.iter_rows()) == ROWS
        # locators point into the original files and carry the content digest
        for ref, row in zip(index.refs, ROWS):
            assert ref.digest == t.row_digest(row)
            assert not hasattr(ref, "row")  # zero-copy: no payload on the index
            assert index.read_row(ref) == row

    def test_shards_sorted_deterministically_regardless_of_input_order(self, tmp_path):
        d = tmp_path / "traces"
        a = write_jsonl(d / "a.jsonl", [ROWS[0]])
        b = write_jsonl(d / "b.jsonl", [ROWS[1]])
        one = t.build_index([b, a]).manifest()
        two = t.build_index([a, b]).manifest()
        assert one == two
        assert [s["path"] for s in one["shards"]] == [
            (d / "a.jsonl").as_posix(), (d / "b.jsonl").as_posix()]

    def test_dedup_disabled_keeps_every_row(self, tmp_path):
        d = tmp_path / "traces"
        write_jsonl(d / "a.jsonl", [ROWS[0], ROWS[0], ROWS[1]])
        index = t.build_index([d], dedup=False)
        assert index.total_rows == 3 and index.unique_rows == 3 and index.duplicate_rows == 0
        manifest = index.manifest()
        assert manifest["dedup"]["enabled"] is False
        assert manifest["rows"] == 3 and manifest["unique_rows"] == 3

    def test_key_field_dedup(self, tmp_path):
        d = tmp_path / "traces"
        write_jsonl(d / "a.jsonl", [
            {"id": 1, "text": "v1"}, {"id": 1, "text": "v2"}, {"id": 2, "text": "v3"}])
        index = t.build_index([d], key_fields=("id",))
        assert index.total_rows == 3 and index.unique_rows == 2 and index.duplicate_rows == 1
        assert [row["text"] for row in index.iter_rows()] == ["v1", "v3"]
        manifest = index.manifest()
        assert manifest["dedup"]["key_fields"] == ["id"]

    def test_blank_lines_crlf_and_no_trailing_newline(self, tmp_path):
        d = tmp_path / "traces"
        d.mkdir(parents=True)
        (d / "a.jsonl").write_bytes(
            b'{"id":1}\r\n\r\n  \n{"id":2}\n{"id":3}')
        index = t.build_index([d])
        assert index.total_rows == 3
        assert [r["id"] for r in index.iter_rows()] == [1, 2, 3]

    def test_empty_shard_is_indexed_with_zero_rows(self, tmp_path):
        d = tmp_path / "traces"
        write_jsonl(d / "a.jsonl", [])
        index = t.build_index([d])
        assert index.shards[0].rows == 0
        assert index.manifest()["rows"] == 0

    def test_malformed_json_raises(self, tmp_path):
        d = tmp_path / "traces"
        (d).mkdir()
        (d / "bad.jsonl").write_text('{"id": 1}\n{not json}\n')
        with pytest.raises(t.TraceShardError):
            t.build_index([d])

    def test_unsupported_suffix_and_missing_path_raise(self, tmp_path):
        (tmp_path / "notes.txt").write_text("x")
        with pytest.raises(t.TraceShardError):
            t.discover_shards([tmp_path / "notes.txt"])
        with pytest.raises(t.TraceShardError):
            t.discover_shards([tmp_path / "missing"])


# ---------------------------------------------------------------------------
# Parquet + mixed-format
# ---------------------------------------------------------------------------

class TestParquetIndex:
    def test_parquet_index_with_multiple_row_groups_and_dedup(self, tmp_path):
        d = tmp_path / "traces"
        write_parquet(d / "a.parquet", [ROWS[0], ROWS[1], ROWS[2], ROWS[0]],
                      row_group_size=2)
        index = t.build_index([d])
        assert index.shards[0].format == "parquet"
        assert index.total_rows == 4 and index.unique_rows == 3 and index.duplicate_rows == 1
        assert list(index.iter_rows()) == ROWS
        # row-group locators are read back on demand
        assert index.refs[2].loc1 == 1  # third row lives in row group 1
        assert index.read_row(index.refs[2]) == ROWS[2]

    def test_mixed_jsonl_and_parquet_dedup_across_formats(self, tmp_path):
        d = tmp_path / "traces"
        write_jsonl(d / "a.jsonl", [ROWS[0], ROWS[1]])
        write_parquet(d / "b.parquet", [ROWS[1], ROWS[2]], row_group_size=1)
        index = t.build_index([d])
        assert [(s.path.suffix, s.rows, s.kept_rows, s.duplicate_rows)
                for s in index.shards] == [
            (".jsonl", 2, 2, 0), (".parquet", 2, 1, 1)]
        assert list(index.iter_rows()) == ROWS

    def test_parquet_file_can_be_passed_directly(self, tmp_path):
        path = write_parquet(tmp_path / "only.parquet", ROWS, row_group_size=1)
        index = t.build_index([path])
        assert index.unique_rows == 3
        assert t.count_shard_rows(path) == 3


# ---------------------------------------------------------------------------
# Manifest (exact SHA-256) + verify
# ---------------------------------------------------------------------------

class TestManifest:
    def test_manifest_records_exact_file_hashes_and_verifies(self, tmp_path):
        d = tmp_path / "traces"
        s = write_jsonl(d / "a.jsonl", ROWS + [ROWS[0]])
        index = t.build_index([d])
        manifest = index.manifest()
        digest, size = t.file_sha256(s)
        shard = manifest["shards"][0]
        assert shard["sha256"] == digest and shard["size"] == size
        assert manifest["schema"] == t.SCHEMA
        assert manifest["manifest_sha256"] == t.manifest_digest(manifest)
        mpath = tmp_path / "manifest.json"
        mpath.write_text(json.dumps(manifest))
        receipt = t.verify_manifest(mpath)
        assert receipt["ok"] is True
        assert receipt["shards"][0]["sha256"] == digest
        assert receipt["shards"][0]["rows"] == 4

    def test_manifest_is_byte_deterministic(self, tmp_path):
        d = tmp_path / "traces"
        write_jsonl(d / "a.jsonl", ROWS)
        write_jsonl(d / "b.jsonl", [ROWS[2], {"id": 9, "task": "x", "text": "y"}])
        m1 = t.build_index([d]).manifest()
        m2 = t.build_index([d]).manifest()
        assert m1 == m2
        assert json.dumps(m1, sort_keys=True) == json.dumps(m2, sort_keys=True)

    def test_verify_detects_modified_shard_and_tampered_manifest(self, tmp_path):
        d = tmp_path / "traces"
        s = write_jsonl(d / "a.jsonl", ROWS)
        mpath = tmp_path / "manifest.json"
        t._write_manifest(mpath, t.build_index([d]).manifest())
        assert t.verify_manifest(mpath)["ok"] is True
        # append a row to the shard: file sha256 + row count drift
        write_jsonl(s, ROWS + [{"id": 4, "task": "t", "text": "delta"}])
        receipt = t.verify_manifest(mpath)
        assert receipt["ok"] is False
        assert any("sha256 mismatch" in f for f in receipt["failures"])
        # tamper the manifest body without recomputing manifest_sha256
        manifest = json.loads(mpath.read_text())
        manifest["rows"] = 999
        mpath.write_text(json.dumps(manifest))
        receipt = t.verify_manifest(mpath)
        assert receipt["ok"] is False
        assert any("manifest_sha256 mismatch" in f for f in receipt["failures"])

    def test_verify_detects_missing_shard(self, tmp_path):
        d = tmp_path / "traces"
        s = write_jsonl(d / "a.jsonl", ROWS)
        mpath = tmp_path / "manifest.json"
        t._write_manifest(mpath, t.build_index([d]).manifest())
        s.unlink()
        receipt = t.verify_manifest(mpath)
        assert receipt["ok"] is False
        assert any("missing" in f for f in receipt["failures"])

    def test_verify_from_relative_manifest_paths(self, tmp_path, monkeypatch):
        d = tmp_path / "traces"
        write_jsonl(d / "a.jsonl", ROWS)
        monkeypatch.chdir(tmp_path)
        mpath = tmp_path / "manifest.json"
        t._write_manifest(mpath, t.build_index(["traces"]).manifest())
        assert t.verify_manifest(mpath)["ok"] is True

    def test_verify_parallel_matches_serial_byte_for_byte(self, tmp_path):
        d = tmp_path / "traces"
        write_jsonl(d / "a.jsonl", ROWS)
        write_jsonl(d / "b.jsonl", [ROWS[2], {"id": 9, "task": "x", "text": "y"}])
        write_jsonl(d / "c.jsonl", [{"id": i, "task": "t", "text": "z"} for i in range(5)])
        mpath = tmp_path / "manifest.json"
        t._write_manifest(mpath, t.build_index([d]).manifest())
        serial = t.verify_manifest(mpath, workers=1)
        parallel = t.verify_manifest(mpath, workers=4)
        assert serial["ok"] is True and parallel["ok"] is True
        assert serial == parallel  # reports + failures in manifest order either way

    def test_verify_parallel_flags_the_same_failures(self, tmp_path):
        d = tmp_path / "traces"
        write_jsonl(d / "a.jsonl", ROWS)
        s = write_jsonl(d / "b.jsonl", ROWS[:2])
        write_jsonl(d / "c.jsonl", ROWS)
        mpath = tmp_path / "manifest.json"
        t._write_manifest(mpath, t.build_index([d]).manifest())
        write_jsonl(s, ROWS[:2] + [{"id": 7, "task": "t", "text": "delta"}])
        serial = t.verify_manifest(mpath, workers=1)
        parallel = t.verify_manifest(mpath, workers=4)
        assert serial == parallel
        assert parallel["ok"] is False
        assert any("sha256 mismatch" in f for f in parallel["failures"])

    def test_blank_line_scan_parity(self, tmp_path):
        # _is_blank now strips a C-side slice; pin span parity against a
        # reference per-byte whitespace check over crafted lines
        d = tmp_path / "traces"
        content = (
            b'{"a": 1}\n'
            b'   \t \r\n'          # blank: spaces + tab + CR
            b'\t\r\n'              # blank: tab + CR only
            b'{"b": 2}\n'
            b' \t {"c": 3} \t \n'  # non-blank with ws edges
            b'\r'                  # trailing CR-only line, no newline
        )
        s = write_jsonl(d / "mixed.jsonl", [])
        s.write_bytes(content)
        expected = []
        pos = 0
        raw = content
        while pos < len(raw):
            nl = raw.find(b"\n", pos)
            end = len(raw) if nl == -1 else nl
            line_end = end - 1 if end > pos and raw[end - 1] == 0x0D else end
            if raw[pos:line_end].strip(b" \t\r"):
                expected.append((pos, line_end - pos))
            if nl == -1:
                break
            pos = nl + 1
        assert list(t.iter_jsonl_locators(s)) == expected
        assert t.count_shard_rows(s) == len(expected)

    def test_fused_hash_and_row_count_parity(self, tmp_path):
        # file_sha256_and_jsonl_rows counts non-blank rows in the same pass
        # as the digest; pin its count against iter_jsonl_locators and its
        # digest/size against file_sha256 over the awkward inputs
        d = tmp_path / "traces"
        payloads = {
            "basic.jsonl": b'{"a":1}\n{"b":2}\n',
            "blanks.jsonl": b'{"a":1}\n\n   \n\t\n \r\n{"b":2}\n',
            "run.jsonl": b'{"a":1}\n\n\n\n{"b":2}\n',
            "leading.jsonl": b'\n{"a":1}\n',
            "no-trail.jsonl": b'{"a":1}\n{"b":2}',
            "single.jsonl": b'{"a":1}',
            "empty.jsonl": b'',
            "ws.jsonl": b' \t\r\n\r\n',
            "crlf.jsonl": b'{"a":1}\r\n{"b":2}\r\n',
            "ws-tail.jsonl": b'{"a":1}\n   ',
            "cr-tail.jsonl": b'{"a":1}\r',
            "indented.jsonl": b'{"a":1}\n  {"b":2}\n',
        }
        for name, content in payloads.items():
            s = write_jsonl(d / name, [])
            s.write_bytes(content)
            want_rows = sum(1 for _ in t.iter_jsonl_locators(s))
            want_digest, want_size = t.file_sha256(s)
            digest, size, rows = t.file_sha256_and_jsonl_rows(s)
            assert (digest, size) == (want_digest, want_size), name
            assert rows == want_rows, (name, rows, want_rows)
        # chunk-boundary cases: lines and blank runs straddling HASH_CHUNK
        s = write_jsonl(d / "spans.jsonl", [])
        s.write_bytes(b'x\n' + b' ' * (t.HASH_CHUNK - 3) + b'\r\n' + b'y\n')
        want_rows = sum(1 for _ in t.iter_jsonl_locators(s))
        assert t.file_sha256_and_jsonl_rows(s)[2] == want_rows == 2
        s2 = write_jsonl(d / "many.jsonl", [])
        s2.write_bytes((b'x' * 500 + b'\n\n\n') * 4000 + b'z\n')
        want_rows = sum(1 for _ in t.iter_jsonl_locators(s2))
        assert t.file_sha256_and_jsonl_rows(s2)[2] == want_rows


# ---------------------------------------------------------------------------
# Kept refs + dedup output + CLI
# ---------------------------------------------------------------------------

class TestCli:
    def test_index_cli_writes_manifest_and_kept_refs(self, tmp_path, capsys):
        d = tmp_path / "traces"
        write_jsonl(d / "a.jsonl", [ROWS[0], ROWS[1], ROWS[0]])
        write_parquet(d / "b.parquet", [ROWS[1], ROWS[2]], row_group_size=1)
        mpath = tmp_path / "m" / "manifest.json"
        kpath = tmp_path / "m" / "kept.jsonl"
        rc = t.main(["index", str(d), "--out", str(mpath), "--kept", str(kpath), "--json"])
        assert rc == 0
        manifest = json.loads(capsys.readouterr().out)
        assert manifest["rows"] == 5 and manifest["unique_rows"] == 3
        assert manifest["duplicate_rows"] == 2
        assert json.loads(mpath.read_text()) == manifest
        kept = [json.loads(line) for line in kpath.read_text().splitlines()]
        assert len(kept) == 3
        assert {entry["sha256"] for entry in kept} == {
            t.row_digest(r).hex() for r in ROWS}
        assert all(set(entry) >= {"shard", "path", "locator", "sha256"} for entry in kept)
        # locator from the kept file resolves back to the original row
        jsonl_entry = next(e for e in kept if e["format"] == "jsonl")
        assert t.read_jsonl_at(Path(jsonl_entry["path"]), *jsonl_entry["locator"]) == ROWS[0]
        assert t.verify_manifest(mpath)["ok"] is True

    def test_dedup_cli_streams_unique_rows_deterministically(self, tmp_path, capsys):
        d = tmp_path / "traces"
        write_jsonl(d / "a.jsonl", [ROWS[0], ROWS[1], ROWS[0]])
        write_jsonl(d / "b.jsonl", [ROWS[1], ROWS[2]])
        out = tmp_path / "clean.jsonl"
        mpath = tmp_path / "manifest.json"
        rc = t.main(["dedup", str(d), "--out", str(out), "--manifest", str(mpath), "--json"])
        assert rc == 0
        summary = json.loads(capsys.readouterr().out)
        assert summary["check"] == "trace_shard_dedup"
        assert summary["unique_rows"] == 3 and summary["duplicate_rows"] == 2
        lines = out.read_text().splitlines()
        assert [json.loads(line) for line in lines] == ROWS
        assert lines[0] == '{"id":1,"task":"kernel","text":"alpha"}'  # canonical sorted JSON
        first = out.read_bytes()
        assert t.verify_manifest(mpath)["ok"] is True
        assert t.main(["dedup", str(d), "--out", str(out)]) == 0
        assert out.read_bytes() == first

    def test_index_cli_key_option(self, tmp_path, capsys):
        d = tmp_path / "traces"
        write_jsonl(d / "a.jsonl", [
            {"id": 1, "text": "v1"}, {"id": 1, "text": "v2"}, {"id": 2, "text": "v3"}])
        assert t.main(["index", str(d), "--key", "id", "--json"]) == 0
        manifest = json.loads(capsys.readouterr().out)
        assert manifest["unique_rows"] == 2 and manifest["duplicate_rows"] == 1
        assert manifest["dedup"]["key_fields"] == ["id"]

    def test_index_cli_refuses_malformed_and_missing_paths_as_json(self, tmp_path, capsys):
        (tmp_path / "bad.jsonl").write_text("{nope\n")
        assert t.main(["index", str(tmp_path / "bad.jsonl"), "--json"]) == t.REFUSE
        receipt = json.loads(capsys.readouterr().out)
        assert receipt["ok"] is False and receipt["failures"]
        assert t.main(["index", str(tmp_path / "missing.jsonl"), "--json"]) == t.REFUSE
        receipt = json.loads(capsys.readouterr().out)
        assert receipt["ok"] is False

    def test_verify_cli_exit_codes(self, tmp_path, capsys):
        d = tmp_path / "traces"
        write_jsonl(d / "a.jsonl", ROWS)
        mpath = tmp_path / "manifest.json"
        t._write_manifest(mpath, t.build_index([d]).manifest())
        assert t.main(["verify", str(mpath), "--json"]) == 0
        receipt = json.loads(capsys.readouterr().out)
        assert receipt["ok"] is True and receipt["check"] == "manifest_verify"
        mpath.write_text("{}")
        assert t.main(["verify", str(mpath), "--json"]) == t.REFUSE
        receipt = json.loads(capsys.readouterr().out)
        assert receipt["ok"] is False

    def test_verify_cli_text_output(self, tmp_path, capsys):
        d = tmp_path / "traces"
        write_jsonl(d / "a.jsonl", ROWS)
        mpath = tmp_path / "manifest.json"
        t._write_manifest(mpath, t.build_index([d]).manifest())
        assert t.main(["verify", str(mpath)]) == 0
        assert "ok" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Input safety: aliasing, staged writes, tag collisions, stale indexes
# ---------------------------------------------------------------------------

class TestInputSafety:
    @pytest.mark.parametrize("alias", ["same", "hardlink", "symlink"])
    @pytest.mark.parametrize("argv", [
        ["dedup", "SHARD", "--out", "ALIAS"],
        ["dedup", "SHARD", "--out", "OTHER", "--manifest", "ALIAS"],
        ["index", "SHARD", "--out", "ALIAS"],
        ["index", "SHARD", "--kept", "ALIAS"],
    ])
    def test_output_aliasing_an_input_is_refused(self, tmp_path, capsys, alias, argv):
        shard = write_jsonl(tmp_path / "a.jsonl", [ROWS[0], ROWS[0]])
        before = shard.read_bytes()
        link = tmp_path / "link.out"
        if alias == "same":
            link = shard
        elif alias == "hardlink":
            link.hardlink_to(shard)
        else:
            link.symlink_to(shard)
        other = tmp_path / "other.out"
        names = {"SHARD": str(shard), "ALIAS": str(link), "OTHER": str(other)}
        assert t.main([names.get(a, a) for a in argv] + ["--json"]) == t.REFUSE
        assert json.loads(capsys.readouterr().out)["ok"] is False
        assert shard.read_bytes() == before
        assert not other.exists()

    def test_outputs_aliasing_each_other_are_refused(self, tmp_path):
        shard = write_jsonl(tmp_path / "a.jsonl", ROWS)
        out = tmp_path / "out"
        (tmp_path / "x").mkdir()
        assert t.main(["dedup", str(shard), "--out", str(out),
                       "--manifest", str(tmp_path / "x" / ".." / "out")]) == t.REFUSE
        assert not out.exists()

    def test_failed_read_leaves_existing_outputs_untouched(self, tmp_path, monkeypatch):
        shard = write_jsonl(tmp_path / "in" / "a.jsonl", ROWS)
        out, manifest = tmp_path / "clean.jsonl", tmp_path / "manifest.json"
        out.write_text("old rows\n")
        manifest.write_text("old manifest\n")
        real = t.build_index

        def index_then_mutate(*args, **kwargs):
            index = real(*args, **kwargs)
            write_jsonl(shard, [*ROWS[:2], {**ROWS[2], "id": 9}])
            return index

        monkeypatch.setattr(t, "build_index", index_then_mutate)
        assert t.main(["dedup", str(shard), "--out", str(out),
                       "--manifest", str(manifest)]) == t.REFUSE
        assert out.read_text() == "old rows\n"
        assert manifest.read_text() == "old manifest\n"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["clean.jsonl", "in", "manifest.json"]

    def test_output_overwrite_keeps_file_mode(self, tmp_path):
        shard = write_jsonl(tmp_path / "in" / "a.jsonl", ROWS)
        out = tmp_path / "clean.jsonl"
        out.write_text("old\n")
        out.chmod(0o640)
        assert t.main(["dedup", str(shard), "--out", str(out)]) == 0
        assert len(out.read_text().splitlines()) == 3
        assert out.stat().st_mode & 0o777 == 0o640

    @pytest.mark.parametrize("value", [
        b"a", dt.date(2026, 1, 2), decimal.Decimal("1.5"), float("nan"), dt.timedelta(1)])
    def test_typed_value_differs_from_its_literal_tag(self, value):
        literal = json.loads(t.canonical_row_bytes({"x": value}))
        escaped = t.canonical_row_bytes(literal)
        assert t.canonical_row_bytes({"x": value}) != escaped
        # and the escape itself cannot be forged
        assert escaped != t.canonical_row_bytes(json.loads(escaped))

    def test_parquet_bytes_and_jsonl_tag_literal_are_both_kept(self, tmp_path):
        d = tmp_path / "traces"
        write_parquet(d / "a.parquet", [{"x": b"a"}])
        write_jsonl(d / "b.jsonl", [{"x": {"$bytes": "YQ=="}}])
        out = tmp_path / "clean.jsonl"
        assert t.main(["dedup", str(d), "--out", str(out)]) == 0
        assert len(set(out.read_text().splitlines())) == 2

    def test_ordinary_dollar_keys_are_written_unchanged(self):
        row = {"schema": {"$ref": "#/defs/x"}, "$schema": "s", "m": {"$bytes": "a", "n": 1}}
        assert json.loads(t.canonical_row_bytes(row)) == row

    @pytest.mark.parametrize("key_fields", [None, ("id",)])
    @pytest.mark.parametrize("fmt", ["jsonl", "parquet"])
    def test_row_changed_after_indexing_is_refused(self, tmp_path, fmt, key_fields):
        write = write_jsonl if fmt == "jsonl" else write_parquet
        shard = write(tmp_path / f"a.{fmt}", [{"id": 1, "v": 1}])
        index = t.build_index([shard], key_fields=key_fields)
        write(shard, [{"id": 1, "v": 2}])
        with pytest.raises(t.TraceShardError, match="changed since"):
            index.read_row(index.refs[0])
        with pytest.raises(t.TraceShardError, match="changed since"):
            list(index.iter_rows())

    def test_truncated_parquet_verifies_as_refusal(self, tmp_path, capsys):
        shard = write_parquet(tmp_path / "a.parquet", ROWS)
        mpath = tmp_path / "manifest.json"
        assert t.main(["index", str(shard), "--out", str(mpath)]) == 0
        shard.write_bytes(shard.read_bytes()[:-20])
        capsys.readouterr()
        assert t.main(["verify", str(mpath), "--json"]) == t.REFUSE
        receipt = json.loads(capsys.readouterr().out)
        assert receipt["shards"][0]["rows"] is None  # known-bad shard is not recounted
        assert any("sha256 mismatch" in f for f in receipt["failures"])

    def test_corrupt_parquet_is_a_shard_error_everywhere(self, tmp_path):
        shard = write_parquet(tmp_path / "a.parquet", ROWS)
        index = t.build_index([shard])
        shard.write_bytes(b"not parquet")
        for call in (lambda: t.build_index([shard]), lambda: t.count_shard_rows(shard),
                     lambda: index.read_row(index.refs[0]), lambda: list(index.iter_rows())):
            with pytest.raises(t.TraceShardError):
                call()
