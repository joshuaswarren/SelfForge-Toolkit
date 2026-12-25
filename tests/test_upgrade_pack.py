"""Tests for selfforge/upgrade_pack.py and specs/base_model_upgrade_pack.schema.json (Joshua #17607).

A pack is exported, verified, imported and compared, as a tar and as a directory. Then it is damaged
one way at a time, and each time `verify` must refuse it and say why: in its files, in its tar, in its
manifest (with `manifest_sha256` brought back in line, as someone editing by hand would), and in the
contents of its files (with every hash brought back in line).

Offline, standard library and pytest only. Everything is built under tmp_path.
"""
from __future__ import annotations

import datetime
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from selfforge import upgrade_pack as up  # noqa: E402

WHEN = "2026-12-24T20:00:00Z"
OLD = {"id": "selfforge/gen8", "revision": "a1b2c3d"}
NEW = {"id": "selfforge/gen9", "revision": "e4f5a6b"}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest(value) -> str:
    """The digest the spec gives for JSON values, written out here and not taken from the module."""
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def put_rows(path: Path, values: list) -> None:
    path.write_text("".join(json.dumps(value) + "\n" for value in values))


def edit_json(path: Path, change) -> None:
    value = json.loads(path.read_text())
    change(value)
    path.write_text(json.dumps(value))


def write_inputs(root: Path, results: dict[str, bool] | None = None, model: dict = OLD,
                 memory: dict[str, str] | None = None) -> dict:
    """The files one pack is made from, under `root`, and the export request that names them."""
    results = results or {"c1": True, "c2": True, "c3": False}
    memory = memory or {"facts/2026-12-01/tools.md": "The gen8 adapter drops the last tool call.\n",
                        "IDENTITY.md": "caf\u00e9 notes, kept across base models\n"}
    (root / "suite" / "graders").mkdir(parents=True)
    put_rows(root / "suite" / "cases.jsonl", [{"id": case, "prompt": f"question {case}", "expected": case.upper()}
                                               for case in results])
    (root / "suite" / "graders" / "exact.py").write_text("def grade(out, want):\n    return out.strip() == want\n")
    raw = json.dumps({"schema": up.BASELINE_SCHEMA,
                      "metrics": {"pass_rate": sum(results.values()) / len(results), "cases": len(results)},
                      "cases": [{"id": case, "passed": passed, "output": case.upper() if passed else "?"}
                                for case, passed in results.items()]}, indent=1).encode()
    (root / "results.json").write_bytes(raw)
    put_rows(root / "failures.jsonl", [
        {"id": "f1", "kind": "regression", "suite": "sixcat", "case_id": list(results)[-1], "observed": "?",
         "provenance": {"source": "pack:baselines/sixcat/results.json", "sha256": sha(raw)}},
        {"id": "f2", "kind": "failure", "input": "call two tools", "observed": "one call",
         "provenance": {"source": "runs/gen8/trace-0412.jsonl", "sha256": sha(b"trace 0412")}},
    ])
    listed = sorted(({"path": path, "sha256": sha(text.encode()), "bytes": len(text.encode())}
                     for path, text in memory.items()), key=lambda entry: entry["path"])
    remnic = {"format": "openclaw-engram-export", "schemaVersion": 1, "createdAt": "2026-12-24T19:00:00.000Z",
              "pluginVersion": "9.9.9", "includesTranscripts": False, "files": listed}
    (root / "memory").mkdir()
    (root / "memory" / "manifest.json").write_text(json.dumps(remnic, indent=2))
    (root / "memory" / "bundle.json").write_text(json.dumps(
        {"manifest": remnic, "records": [{"path": path, "content": text} for path, text in memory.items()]}, indent=2))
    (root / "capsule").mkdir()
    (root / "capsule" / "store.capsule.json.gz").write_bytes(b"\x1f\x8b\x08 not opened by the pack")
    return {
        "source_model": OLD, "target_model": NEW, "description": "what gen8 learned, for gen9 (caf\u00e9 notes too)",
        "eval_suites": [{"id": "sixcat", "version": "0.9.0", "root": "suite", "cases": "cases.jsonl"}],
        "baselines": [{"id": "sixcat", "suite": "sixcat", "results": "results.json", "model": model, "frozen_at": WHEN}],
        "failure_datasets": [{"id": "curated", "records": "failures.jsonl", "description": "by hand"}],
        "memory_snapshots": [{"id": "remnic", "root": "memory", "format": up.REMNIC_FORMAT},
                             {"id": "capsule", "root": "capsule", "format": "opaque"}],
    }


@pytest.fixture
def made(tmp_path):
    source = tmp_path / "src"
    source.mkdir()
    request = write_inputs(source)
    up.export_pack(request, tmp_path / "pack.tar", base=source, created_at=WHEN)
    up.export_pack(request, tmp_path / "pack", base=source, created_at=WHEN)
    return SimpleNamespace(tmp=tmp_path, src=source, request=request, tar=tmp_path / "pack.tar", dir=tmp_path / "pack")


def leftovers(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.iterdir() if path.name.startswith(".upgrade-pack-"))


def tree(folder: Path) -> dict[str, bytes]:
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in sorted(folder.rglob("*")) if path.is_file()}


def reseal(pack: Path, edit=None) -> None:
    """Bring the manifest back in line with the files of a directory pack: sizes, hashes, the content
    digest of each component, and what a baseline says of its suite. Then apply `edit`, and last
    `manifest_sha256`. Counts and id digests are left as they were."""
    manifest = json.loads((pack / "manifest.json").read_text())
    names = sorted(name for name in tree(pack) if name != "manifest.json")
    manifest["files"] = [{"path": name, "sha256": sha((pack / name).read_bytes()), "bytes": (pack / name).stat().st_size}
                         for name in names]
    for key, folder in up.KINDS.items():
        for component in manifest[key]:
            root = f"{folder}/{component['id']}/"
            component["content_sha256"] = digest(sorted(
                [entry["path"][len(root):], entry["sha256"], entry["bytes"]]
                for entry in manifest["files"] if entry["path"].startswith(root)))
    suites = {suite["id"]: suite["content_sha256"] for suite in manifest["eval_suites"]}
    for baseline in manifest["baselines"]:
        baseline["suite_content_sha256"] = suites.get(baseline["suite"], baseline["suite_content_sha256"])
    if edit is not None:
        edit(manifest)
    manifest.pop("manifest_sha256", None)
    manifest["manifest_sha256"] = digest(manifest)
    (pack / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))


def refused(path: Path, reason: str) -> None:
    with pytest.raises(up.PackError, match=reason):
        up.verify_pack(path)


# ---- a pack that is whole --------------------------------------------------------

def test_a_pack_verifies_as_a_tar_and_as_a_directory_and_reports_what_it_holds(made):
    for pack in (made.tar, made.dir):
        summary = up.verify_pack(pack).summary()
        assert summary["schema"] == "selfforge/base-model-upgrade-pack/v1"
        assert (summary["source_model"], summary["target_model"], summary["created_at"]) == (OLD, NEW, WHEN)
        assert summary["eval_suites"] == {"sixcat": 3}
        assert summary["baselines"] == {"sixcat": {"suite": "sixcat", "cases": 3, "passed": 2}}
        assert summary["failure_datasets"] == {"curated": 2}
        assert summary["memory_snapshots"] == {"remnic": 2, "capsule": 1}
        # f2 was taken from a trace outside the pack, and the capsule is carried unopened: both are said
        assert summary["not_checked"] == {"provenance_outside_the_pack": 1, "opaque_snapshots": ["capsule"]}
        assert summary["files"] == 7 and summary["bytes"] == sum(
            len(data) for name, data in tree(made.dir).items() if name != "manifest.json")
    assert up.verify_pack(made.tar).manifest == up.verify_pack(made.dir).manifest


def test_the_manifest_holds_the_digests_the_spec_gives(made):
    manifest = json.loads((made.dir / "manifest.json").read_text())
    files = tree(made.dir)
    assert [entry["path"] for entry in manifest["files"]] == sorted(set(files) - {"manifest.json"})
    for entry in manifest["files"]:
        assert (entry["sha256"], entry["bytes"]) == (sha(files[entry["path"]]), len(files[entry["path"]]))
    assert manifest["manifest_sha256"] == digest({key: value for key, value in manifest.items() if key != "manifest_sha256"})
    suite, baseline = manifest["eval_suites"][0], manifest["baselines"][0]
    assert suite["case_ids_sha256"] == digest(["c1", "c2", "c3"]) and suite["cases"] == 3
    assert suite["content_sha256"] == digest(sorted(
        [name[len("evals/sixcat/"):], sha(data), len(data)] for name, data in files.items() if name.startswith("evals/")))
    assert baseline["suite_content_sha256"] == suite["content_sha256"] and baseline["model"] == OLD
    assert manifest["failure_datasets"][0]["record_ids_sha256"] == digest(["f1", "f2"])
    assert [snapshot.get("records") for snapshot in manifest["memory_snapshots"]] == [2, None]
    assert manifest["failure_datasets"][0]["description"] == "by hand" and "description" not in suite
    # on disk: two spaces, sorted keys, text as it is, one newline at the end
    assert files["manifest.json"] == (json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()
    assert "caf\u00e9".encode() in files["manifest.json"]
    # the files are carried byte for byte
    assert files["evals/sixcat/graders/exact.py"] == (made.src / "suite" / "graders" / "exact.py").read_bytes()
    assert files["memory/remnic/bundle.json"] == (made.src / "memory" / "bundle.json").read_bytes()


def test_the_same_inputs_give_the_same_tar_wherever_they_lie(made, tmp_path):
    elsewhere = tmp_path / "deep" / "er"
    shutil.copytree(made.src, elsewhere)
    up.export_pack(made.request, tmp_path / "again.tar", base=elsewhere, created_at=WHEN)
    assert (tmp_path / "again.tar").read_bytes() == made.tar.read_bytes()
    with tarfile.open(made.tar) as archive:
        members = archive.getmembers()
    manifest = json.loads((made.dir / "manifest.json").read_text())
    assert [member.name for member in members] == ["manifest.json", *(entry["path"] for entry in manifest["files"])]
    for member in members:
        assert (member.type, member.mtime, member.uid, member.gid, member.uname, member.gname, member.mode) == (
            tarfile.REGTYPE, 0, 0, 0, "", "", 0o644)


def test_the_schema_file_is_what_the_reader_enforces(made, tmp_path, monkeypatch):
    schema = json.loads(up.SCHEMA_PATH.read_text())
    assert schema["properties"]["schema"]["const"] == up.SCHEMA
    assert set(up.KINDS) <= set(schema["required"]) and set(up.KINDS) <= set(schema["properties"])
    assert up.REMNIC_FORMAT in schema["$defs"]["memory_snapshot"]["properties"]["format"]["enum"]
    # a constraint the reader does not enforce must not sit in the schema unnoticed
    schema["properties"]["files"]["maxItems"] = 3
    (tmp_path / "schema.json").write_text(json.dumps(schema))
    monkeypatch.setattr(up, "SCHEMA_PATH", tmp_path / "schema.json")
    refused(made.tar, r"keywords this reader does not enforce: \['maxItems'\]")
    (tmp_path / "schema.json").write_text("[]")
    refused(made.tar, "schema.json: not a schema")
    monkeypatch.setattr(up, "SCHEMA_PATH", tmp_path / "gone.json")
    refused(made.tar, "the manifest schema cannot be read")


@pytest.mark.parametrize("value, schema, found", [
    (True, {"type": "integer"}, "not of type integer"),
    (1, {"type": "boolean"}, "not of type boolean"),
    (1, {"const": True}, "is not True"),
    ("abc\n", {"type": "string", "pattern": "^[a-c]+$"}, "does not match"),
    (-1, {"type": "integer", "minimum": 0}, "below 0"),
    ({"a": 1, "b": 2}, {"type": "object", "additionalProperties": False, "properties": {"a": {}}}, "x.b is not a key"),
    ({}, {"type": "object", "additionalProperties": False, "required": ["a"], "properties": {"a": {}}}, "x.a is missing"),
    ([1, "2"], {"type": "array", "items": {"type": "integer"}}, r"x\[1\] is not of type integer"),
    ("b", {"enum": ["a"]}, "none of"),
    ("", {"type": "string", "minLength": 1}, "length"),
    ("abc", {"type": "string", "maxLength": 2}, "length"),
    ([], {"type": "array", "minItems": 1}, "fewer than 1"),
])
def test_the_schema_reader_finds_each_violation(value, schema, found):
    problems = list(up._violations(value, schema, schema, "x"))
    assert len(problems) == 1 and re.search(found, problems[0])


@pytest.mark.parametrize("value, schema", [
    ("a", {"type": "string", "minLength": 1}), ("ab", {"type": "string", "maxLength": 2}),
    (0, {"type": "integer", "minimum": 0}), ([1], {"type": "array", "minItems": 1}), ([1, "a"], {"type": "array"}),
    (None, {}), (1.5, {}), ({"a": 1}, {"type": "object"}), (True, {"const": True}), ("a", {"enum": ["b", "a"]}),
    ("", {"type": "string"}),
    ("a-b", {"$ref": "#/$defs/word"}),
])
def test_the_schema_reader_lets_through_what_is_at_the_bound(value, schema):
    root = dict(schema, **{"$defs": {"word": {"type": "string", "pattern": "^[a-z-]+$"}}})
    assert list(up._violations(value, schema, root, "x")) == []


@pytest.mark.parametrize("schema, why", [
    ({"type": "string", "pattern": "^[a-z]"}, "not anchored"),
    ({"type": "string", "pattern": "[a-z]$"}, "not anchored"),
    ({"format": "date-time"}, "does not enforce"),
    ({"$ref": "#/$defs/nowhere"}, "does not define"),
    ({"$ref": "other.json#/x"}, "does not define"),
    ({"type": "number"}, "does not know"),
    ({"type": "string", "pattern": "[a-z]"}, "not anchored"),
    ({"type": "object", "properties": {"a": {}}}, "allows keys it does not name"),
])
def test_the_schema_reader_refuses_a_schema_it_cannot_enforce(schema, why):
    value = {"a": 1} if schema.get("type") == "object" else "text"
    with pytest.raises(up.PackError, match=why):
        list(up._violations(value, schema, schema, "x"))


# ---- import ------------------------------------------------------------------------

def test_import_writes_the_pack_out_as_the_directory_form_and_leaves_nothing_else(made, tmp_path):
    for number, pack in enumerate((made.tar, made.dir)):
        into = tmp_path / "imports" / f"gen8-{number}"
        into.parent.mkdir(exist_ok=True)
        report = up.import_pack(pack, into)
        assert tree(into) == tree(made.dir)
        assert report.manifest == up.verify_pack(into).manifest == up.verify_pack(made.tar).manifest
        assert leftovers(into.parent) == []
    with pytest.raises(up.PackError, match="exists already"):
        up.import_pack(made.tar, tmp_path / "imports" / "gen8-0")


def test_import_of_a_damaged_pack_writes_nothing(made, tmp_path):
    damaged = bytearray(made.tar.read_bytes())
    damaged[damaged.index(b"question c2")] ^= 1
    (tmp_path / "damaged.tar").write_bytes(damaged)
    with pytest.raises(up.PackError, match="does not match its SHA-256"):
        up.import_pack(tmp_path / "damaged.tar", tmp_path / "into")
    assert not (tmp_path / "into").exists() and leftovers(tmp_path) == []


def test_import_checks_again_when_into_appears_while_the_pack_is_read(made, tmp_path, monkeypatch):
    """`into` is taken between the first check and the rename: POSIX rename replaces
    an empty directory, so without a second look `into must not exist` is broken."""
    into = tmp_path / "into"
    real_verify = up.verify_pack
    calls = 0

    def racing(path):
        nonlocal calls
        calls += 1
        report = real_verify(path)
        if calls == 2:  # the staged copy just verified; `into` arrives only now
            into.mkdir()
        return report

    monkeypatch.setattr(up, "verify_pack", racing)
    with pytest.raises(up.PackError, match="exists already"):
        up.import_pack(made.tar, into)
    assert into.is_dir() and not list(into.iterdir()) and leftovers(tmp_path) == []


# ---- the files of a directory pack ---------------------------------------------------

def _flip(pack):
    path = pack / "evals/sixcat/graders/exact.py"
    path.write_bytes(path.read_bytes().replace(b"==", b"!="))


def _grow(pack):
    with open(pack / "memory/capsule/store.capsule.json.gz", "ab") as stream:
        stream.write(b"\0")


def _link_file(pack):
    path = pack / "failures/curated/records.jsonl"
    shutil.copy(path, pack.parent / "outside.jsonl")
    path.unlink()
    path.symlink_to(pack.parent / "outside.jsonl")


def _link_folder(pack):
    shutil.copytree(pack / "evals/sixcat/graders", pack.parent / "graders")
    shutil.rmtree(pack / "evals/sixcat/graders")
    (pack / "evals/sixcat/graders").symlink_to(pack.parent / "graders", target_is_directory=True)


def _pipe(pack):
    (pack / "baselines/sixcat/results.json").unlink()
    os.mkfifo(pack / "baselines/sixcat/results.json")


@pytest.mark.parametrize("damage, reason", [
    (_flip, r"'evals/sixcat/graders/exact.py' does not match its SHA-256"),
    (_grow, r"'memory/capsule/store.capsule.json.gz' has 27 bytes, the manifest says 26"),
    (lambda pack: (pack / CASES).unlink(), r"'evals/sixcat/cases.jsonl' is missing, or out of order"),
    (lambda pack: (pack / "evals/sixcat/notes.txt").write_text("new"), r"holds 'evals/sixcat/notes.txt', which the manifest does not list"),
    (lambda pack: (pack / "zz-last.txt").write_text("new"), r"holds 'zz-last.txt', which the manifest does not list"),
    (lambda pack: (pack / "memory/remnic/empty").mkdir(), "an empty directory"),
    (lambda pack: (pack / "manifest.json").unlink(), "no manifest.json"),
    (_link_file, "records.jsonl: cannot be opened as a regular file|records.jsonl: not a regular file"),
    (_link_folder, "graders: a link, not a directory"),
    (_pipe, "results.json: not a regular file"),
], ids=["flip", "grow", "missing", "unlisted", "unlisted-last", "empty-dir", "no-manifest", "link", "dir-link", "pipe"])
def test_a_directory_pack_with_one_file_wrong_is_refused(made, damage, reason):
    damage(made.dir)
    refused(made.dir, reason)


def test_a_manifest_edited_without_its_digest_is_refused(made):
    path = made.dir / "manifest.json"
    path.write_text(path.read_text().replace(WHEN, "2026-12-25T20:00:00Z"))
    refused(made.dir, "manifest_sha256 is not the digest of the manifest")
    path.write_text("[]")
    refused(made.dir, "manifest.json: not a JSON object")
    path.write_text('{"schema": "selfforge/base-model-upgrade-pack/v1", "schema": "selfforge/base-model-upgrade-pack/v1"}')
    refused(made.dir, "the key 'schema' is given twice")


def test_a_path_is_at_most_240_characters_of_plain_segments():
    assert up._check_path("a" * 240, "x") == "a" * 240 and up._check_path("a/.b/c..d/...", "x")
    for path in ("a" * 241, "", "a//b", "a/./b", "a/../b", "/a", "a/", "a b", "a\\b", "caf\u00e9", None, 7, ["a"]):
        with pytest.raises(up.PackError, match="is not a path a pack may hold"):
            up._check_path(path, "x")


def test_a_manifest_larger_than_the_limit_is_not_read(made, monkeypatch):
    monkeypatch.setattr(up, "MAX_MANIFEST_BYTES", (made.dir / "manifest.json").stat().st_size)
    assert up.verify_pack(made.tar).manifest == up.verify_pack(made.dir).manifest
    monkeypatch.setattr(up, "MAX_MANIFEST_BYTES", (made.dir / "manifest.json").stat().st_size - 1)
    for pack in (made.tar, made.dir):
        refused(pack, r"manifest.json is larger than \d+ bytes")


# ---- the manifest, with manifest_sha256 brought back in line ---------------------------

def _set(*keys_and_value):
    *keys, value = keys_and_value

    def edit(manifest):
        target = manifest
        for key in keys[:-1]:
            target = target[key]
        target[keys[-1]] = value
    return edit


def _add_file(path):
    def edit(manifest):
        manifest["files"].append({"path": path, "sha256": "0" * 64, "bytes": 0})
        manifest["files"].sort(key=lambda entry: entry["path"])
    return edit


MANIFEST_EDITS = {
    "unknown-key": (_set("signed_by", "nobody"), "manifest.signed_by is not a key of the schema"),
    "next-version": (_set("schema", "selfforge/base-model-upgrade-pack/v2"), "this reader knows only"),
    "no-model": (lambda m: m.pop("source_model"), "manifest.source_model is missing"),
    "model-without-revision": (lambda m: m["source_model"].pop("revision"), "source_model.revision is missing"),
    "dotdot": (_set("files", 0, "path", "evals/../x"), r"manifest.files\[0\].path does not match"),
    "absolute": (_set("files", 0, "path", "/etc/passwd"), r"manifest.files\[0\].path does not match"),
    "bytes-true": (_set("files", 0, "bytes", True), r"manifest.files\[0\].bytes is not of type integer"),
    "bytes-negative": (_set("files", 0, "bytes", -1), r"manifest.files\[0\].bytes is below 0"),
    "sha-uppercase": (_set("files", 0, "sha256", "A" * 64), r"manifest.files\[0\].sha256 does not match"),
    "id-uppercase": (_set("eval_suites", 0, "id", "Sixcat"), r"manifest.eval_suites\[0\].id does not match"),
    "format": (_set("memory_snapshots", 1, "format", "zip"), "format is none of"),
    "time-shape": (_set("created_at", "yesterday"), "manifest.created_at does not match"),
    "time": (_set("created_at", "2026-13-40T00:00:00Z"), "created_at: '2026-13-40T00:00:00Z' is not a time"),
    "frozen-time": (_set("baselines", 0, "frozen_at", "2026-02-30T00:00:00Z"), "frozen_at: .* is not a time"),
    "order": (lambda m: m["files"].reverse(), "not in rising order of path, or one is listed twice"),
    "twice": (lambda m: m["files"].insert(0, dict(m["files"][0])), "not in rising order of path, or one is listed twice"),
    "case": (_add_file("evals/sixcat/Cases.jsonl"), "two paths differ only in case"),
    "file-and-folder": (_add_file("evals/sixcat/graders"), "'evals/sixcat/graders' is listed as a file and is not one"),
    "lists-itself": (_add_file("manifest.json"), "'manifest.json' is listed as a file and is not one"),
    "content": (_set("memory_snapshots", 1, "content_sha256", "0" * 64), "memory/capsule/: content_sha256 is not the digest"),
    "cases-count": (_set("eval_suites", 0, "cases", 4), "cases.jsonl: the manifest gives another count or other ids"),
    "case-ids": (_set("eval_suites", 0, "case_ids_sha256", "0" * 64), "cases.jsonl: the manifest gives another count or other ids"),
    "cases-path": (_set("eval_suites", 0, "cases_path", "nope.jsonl"), "its cases file 'nope.jsonl' is not in the pack"),
    "suite-unknown": (_set("baselines", 0, "suite", "other"), "its suite 'other' is not in the pack"),
    "suite-content": (_set("baselines", 0, "suite_content_sha256", "0" * 64), "frozen on another content of the suite"),
    "passed": (_set("baselines", 0, "passed", 3), "results.json: the manifest gives other counts"),
    "baseline-cases": (_set("baselines", 0, "cases", 2), "results.json: the manifest gives other counts"),
    "records": (_set("failure_datasets", 0, "records", 3), "records.jsonl: the manifest gives another count or other ids"),
    "record-ids": (_set("failure_datasets", 0, "record_ids_sha256", "0" * 64), "another count or other ids"),
    "memory-count": (_set("memory_snapshots", 0, "records", 3), "memory/remnic/: the manifest gives another count"),
    "memory-no-count": (lambda m: m["memory_snapshots"][0].pop("records"), "memory/remnic/: the manifest gives another count"),
    "opaque-count": (_set("memory_snapshots", 1, "records", 1), "an opaque snapshot has no count of records"),
    "id-twice": (lambda m: m["eval_suites"].append(dict(m["eval_suites"][0])), "eval_suites: the id 'sixcat' is used twice"),
    "no-component": (lambda m: [m[key].clear() for key in up.KINDS], "the pack holds no component"),
    "orphan": (lambda m: m["memory_snapshots"].pop(1), "'memory/capsule/store.capsule.json.gz' belongs to no component"),
    "no-files": (_set("files", []), "manifest.files has fewer than 1 items"),
    "seven-wrong": (lambda m: [entry.update(bytes=-1) for entry in m["files"]],
                    r"does not match the schema: manifest.files\[0\].bytes is below 0; .*files\[4\].bytes is below 0; and 2 more$"),
    "six-wrong": (lambda m: [entry.update(bytes=-1) for entry in m["files"][:6]], r"files\[4\].bytes is below 0; and 1 more$"),
    "five-wrong": (lambda m: [entry.update(bytes=-1) for entry in m["files"][:5]], r"manifest.files\[4\].bytes is below 0$"),
    "snapshot-without-files": (lambda m: m["memory_snapshots"].append(
        {"id": "ghost", "format": "opaque", "content_sha256": digest([])}), "memory/ghost/ holds no file"),
    "wrong-after-opaque": (lambda m: (m["memory_snapshots"].reverse(), m["memory_snapshots"][1].update(records=3)),
                           "memory/remnic/: the manifest gives another count"),
}


@pytest.mark.parametrize("name", sorted(MANIFEST_EDITS))
def test_a_manifest_that_says_one_wrong_thing_is_refused(made, name):
    edit, reason = MANIFEST_EDITS[name]
    reseal(made.dir)
    assert up.verify_pack(made.dir).summary()["files"] == 7  # resealing alone changes nothing
    reseal(made.dir, edit)
    refused(made.dir, reason)


# ---- the contents of the files, with every hash brought back in line ----------------------

CASES, RESULTS = "evals/sixcat/cases.jsonl", "baselines/sixcat/results.json"
RECORDS, REMNIC = "failures/curated/records.jsonl", "memory/remnic/"


def _rows(name, change):
    def damage(pack):
        values = rows(pack / name)
        change(values)
        put_rows(pack / name, values)
    return damage


def _json(name, change):
    return lambda pack: edit_json(pack / name, change)


def _raw(name, data):
    return lambda pack: (pack / name).write_bytes(data)


def _both(change):
    """The same change to the Remnic manifest and to the copy of it in the bundle."""
    def damage(pack):
        edit_json(pack / REMNIC / "manifest.json", change)
        edit_json(pack / REMNIC / "bundle.json", lambda bundle: change(bundle["manifest"]))
    return damage


def _drop_memory(pack):
    edit_json(pack / REMNIC / "manifest.json", lambda manifest: manifest["files"].pop(0))
    edit_json(pack / REMNIC / "bundle.json", lambda bundle: (bundle["manifest"]["files"].pop(0), bundle["records"].pop(1)))


def _escape(pack):
    def rename(manifest):
        manifest["files"][0]["path"] = "../IDENTITY.md"
    _both(rename)(pack)
    edit_json(pack / REMNIC / "bundle.json", lambda bundle: bundle["records"][1].update(path="../IDENTITY.md"))


CONTENT_DAMAGE = {
    "case-id-twice": (_rows(CASES, lambda v: v[1].update(id="c1")), "cases.jsonl line 2: a case needs a string id that no other case has"),
    "case-without-id": (_rows(CASES, lambda v: v[0].pop("id")), "cases.jsonl line 1: a case needs a string id"),
    "case-not-object": (_raw(CASES, b'{"id": "c1"}\n["c2"]\n{"id": "c3"}\n'), "cases.jsonl line 2: not a JSON object"),
    "case-blank-line": (_raw(CASES, b'{"id": "c1"}\n\n{"id": "c2"}\n{"id": "c3"}\n'), "cases.jsonl line 2: not a JSON object"),
    "case-renamed": (_rows(CASES, lambda v: v[2].update(id="c9")), "cases.jsonl: the manifest gives another count or other ids"),
    "case-dropped": (_rows(CASES, lambda v: v.pop()), "cases.jsonl: the manifest gives another count or other ids"),
    "no-case": (_raw(CASES, b""), "cases.jsonl: no case"),
    "case-empty-last-line": (_raw(CASES, b'{"id": "c1"}\n{"id": "c2"}\n{"id": "c3"}\n\n'), "cases.jsonl line 4: not a JSON object"),
    "result-not-object": (_json(RESULTS, lambda v: v["cases"].append("c4")), "a result needs an id of its own"),
    "memory-file-not-object": (_both(lambda m: m["files"].append("notes.md")), "None is not a memory path"),
    "memory-record-not-object": (_json(REMNIC + "bundle.json", lambda v: v["records"].append("notes.md")), "the record None is not listed once"),
    "no-record": (_raw(RECORDS, b""), "records.jsonl: no record"),
    "result-dropped": (_json(RESULTS, lambda v: v["cases"].pop()), r"does not cover exactly the cases of 'sixcat' \(first difference: 'c3'\)"),
    "result-extra": (_json(RESULTS, lambda v: v["cases"].append({"id": "c4", "passed": True})), "first difference: 'c4'"),
    "result-flipped": (_json(RESULTS, lambda v: v["cases"][2].update(passed=True)), "results.json: the manifest gives other counts"),
    "result-not-bool": (_json(RESULTS, lambda v: v["cases"][0].update(passed="yes")), "a passed that is true or false"),
    "result-twice": (_json(RESULTS, lambda v: v["cases"][1].update(id="c1")), "a result needs an id of its own"),
    "result-schema": (_json(RESULTS, lambda v: v.update(schema="other/v1")), "results.json: schema is not"),
    "result-metric": (_json(RESULTS, lambda v: v["metrics"].update(pass_rate=True)), "metrics is not an object of numbers"),
    "result-cases": (_json(RESULTS, lambda v: v.update(cases={})), "results.json: cases is not a list"),
    "result-key-twice": (_raw(RESULTS, b'{"schema": "a", "schema": "b"}'), "results.json: the key 'schema' is given twice"),
    "result-nan": (_raw(RESULTS, b'{"schema": "selfforge/upgrade-pack-baseline/v1", "metrics": {"x": NaN}, "cases": []}'), "NaN is not JSON"),
    "result-not-utf8": (_raw(RESULTS, b'{"schema": "\xff"}'), "results.json: not JSON in UTF-8"),
    "record-no-provenance": (_rows(RECORDS, lambda v: v[1].pop("provenance")), "records.jsonl line 2: provenance needs a source and the SHA-256"),
    "record-short-digest": (_rows(RECORDS, lambda v: v[1]["provenance"].update(sha256="abc")), "line 2: provenance needs"),
    "record-no-source": (_rows(RECORDS, lambda v: v[1]["provenance"].update(source="")), "line 2: provenance needs"),
    "record-wrong-digest": (_rows(RECORDS, lambda v: v[0]["provenance"].update(sha256=sha(b"other"))), r"'f1' gives a SHA-256 that is not that of 'pack:baselines/sixcat/results.json'"),
    "record-source-absent": (_rows(RECORDS, lambda v: v[0]["provenance"].update(source="pack:baselines/gone/results.json")), "'f1' gives a SHA-256 that is not that of"),
    "record-suite-alone": (_rows(RECORDS, lambda v: v[0].pop("case_id")), "line 1: suite and case_id come together"),
    "record-unknown-case": (_rows(RECORDS, lambda v: v[0].update(case_id="c9")), "'f1' names a suite or case the pack does not hold"),
    "record-unknown-suite": (_rows(RECORDS, lambda v: v[0].update(suite="other")), "'f1' names a suite or case the pack does not hold"),
    "record-kind": (_rows(RECORDS, lambda v: v[1].update(kind="bug")), "line 2: kind is neither"),
    "record-id-twice": (_rows(RECORDS, lambda v: v[1].update(id="f1")), "line 2: a record needs a string id that no other record has"),
    "record-added": (_rows(RECORDS, lambda v: v.append(dict(v[1], id="f3"))), "records.jsonl: the manifest gives another count or other ids"),
    "baseline-edited": (_json(RESULTS, lambda v: v["metrics"].update(pass_rate=1.0)), "'f1' gives a SHA-256 that is not that of 'pack:baselines/sixcat/results.json'"),
    "memory-edited": (_json(REMNIC + "bundle.json", lambda v: v["records"][0].update(content="The gen8 adapter is fine.\n")), "the record 'facts/2026-12-01/tools.md' does not match its SHA-256 or size"),
    "memory-dropped": (_json(REMNIC + "bundle.json", lambda v: v["records"].pop()), "'IDENTITY.md' is listed and has no record"),
    "memory-unlisted": (_json(REMNIC + "bundle.json", lambda v: v["records"].append({"path": "new.md", "content": ""})), "the record 'new.md' is not listed once"),
    "memory-twice": (_json(REMNIC + "bundle.json", lambda v: v["records"].append(dict(v["records"][0]))), "is not listed once"),
    "memory-other-manifest": (_json(REMNIC + "manifest.json", lambda v: v.update(pluginVersion="1.0.0")), "bundle.json: its manifest is not the one beside it"),
    "memory-version": (_both(lambda m: m.update(schemaVersion=2)), "not the manifest of a Remnic json export, version 1"),
    "memory-escape": (_escape, r"'../IDENTITY.md' is not a memory path"),
    "memory-fewer": (_drop_memory, "memory/remnic/: the manifest gives another count of records"),
    "memory-extra-file": (lambda pack: (pack / REMNIC / "notes.txt").write_text("x"), "a Remnic json export is manifest.json and bundle.json, nothing else"),
    "baseline-extra-file": (lambda pack: (pack / "baselines/sixcat/raw.log").write_text("x"), "baselines/sixcat/ holds other than results.json"),
    "failures-extra-file": (lambda pack: (pack / "failures/curated/notes.md").write_text("x"), "failures/curated/ holds other than records.jsonl"),
}


@pytest.mark.parametrize("name", sorted(CONTENT_DAMAGE))
def test_a_pack_whose_hashes_all_match_and_whose_contents_do_not_agree_is_refused(made, name):
    damage, reason = CONTENT_DAMAGE[name]
    damage(made.dir)
    reseal(made.dir)
    refused(made.dir, reason)


def test_a_last_line_without_a_newline_is_a_line(made):
    path = made.dir / CASES
    assert path.read_bytes().endswith(b"}\n")
    path.write_bytes(path.read_bytes()[:-1])
    reseal(made.dir)
    assert up.verify_pack(made.dir).summary()["eval_suites"] == {"sixcat": 3}


def test_the_size_of_a_memory_record_is_counted_in_bytes(made):
    """'café' is four characters and five bytes."""
    bundle = json.loads((made.dir / REMNIC / "bundle.json").read_text())
    entry = next(entry for entry in bundle["manifest"]["files"] if entry["path"] == "IDENTITY.md")
    text = next(record["content"] for record in bundle["records"] if record["path"] == "IDENTITY.md")
    assert entry["bytes"] == len(text.encode()) == len(text) + 1

    def as_characters(manifest):
        next(entry for entry in manifest["files"] if entry["path"] == "IDENTITY.md")["bytes"] = len(text)
    _both(as_characters)(made.dir)
    reseal(made.dir)
    refused(made.dir, "the record 'IDENTITY.md' does not match its SHA-256 or size")


# ---- the tar -----------------------------------------------------------------------------

def members_of(path: Path) -> list[tuple[tarfile.TarInfo, bytes]]:
    with tarfile.open(path) as archive:
        return [(member, archive.extractfile(member).read()) for member in archive]


def write_tar(path: Path, members) -> Path:
    with tarfile.open(path, "w", format=tarfile.PAX_FORMAT) as archive:
        for member, data in members:
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    return path


def special(name: str, kind: bytes, target: str = "") -> tuple[tarfile.TarInfo, bytes]:
    member = tarfile.TarInfo(name)
    member.type, member.linkname = kind, target
    return member, b""


def _replace(index, entry):
    return lambda members: members[:index] + [entry(members[index][0].name)] + members[index + 1:]


TAR_DAMAGE = {
    "swapped": (lambda m: [m[0], m[2], m[1], *m[3:]], "is missing, or out of order"),
    "twice": (lambda m: [*m, m[-1]], "holds 'memory/remnic/manifest.json' twice"),
    "twice-inside": (lambda m: [m[0], m[1], *m[1:]], "is missing, or out of order"),
    "extra": (lambda m: [*m, (tarfile.TarInfo("memory/remnic/zz.md"), b"new")], "holds 'memory/remnic/zz.md', which the manifest does not list"),
    "climbs-out": (lambda m: [*m, (tarfile.TarInfo("../../../evil.txt"), b"evil")], r"holds '\.\./\.\./\.\./evil.txt', which the manifest does not list"),
    "climbs-out-first": (lambda m: [m[0], (tarfile.TarInfo("../../../evil.txt"), b"evil"), *m[1:]], "which the manifest does not list"),
    "absolute": (lambda m: [m[0], (tarfile.TarInfo("/tmp/evil.txt"), b"evil"), *m[1:]], "which the manifest does not list"),
    "manifest-last": (lambda m: [*m[1:], m[0]], "manifest.json is not its first file"),
    "no-manifest": (lambda m: m[1:], "manifest.json is not its first file"),
    "file-dropped": (lambda m: m[:-1], "is missing, or out of order"),
    "symlink": (_replace(2, lambda name: special(name, tarfile.SYMTYPE, "/etc/passwd")), "is not a regular file"),
    "hardlink": (_replace(2, lambda name: special(name, tarfile.LNKTYPE, "manifest.json")), "is not a regular file"),
    "folder": (lambda m: [m[0], special("evals", tarfile.DIRTYPE), *m[1:]], "'evals' is not a regular file"),
    "device": (_replace(3, lambda name: special(name, tarfile.CHRTYPE)), "is not a regular file"),
    "pipe": (_replace(3, lambda name: special(name, tarfile.FIFOTYPE)), "is not a regular file"),
    "longer": (lambda m: [*m[:-1], (m[-1][0], m[-1][1] + b"\n")], "bytes, the manifest says"),
    "other-bytes": (lambda m: [*m[:-1], (m[-1][0], m[-1][1][::-1])], "does not match its SHA-256"),
}


@pytest.mark.parametrize("name", sorted(TAR_DAMAGE))
def test_a_tar_with_one_member_wrong_is_refused_and_imports_nothing(made, tmp_path, name):
    change, reason = TAR_DAMAGE[name]
    assert write_tar(tmp_path / "same.tar", members_of(made.tar)).read_bytes() == made.tar.read_bytes()
    damaged = write_tar(tmp_path / "damaged.tar", change(members_of(made.tar)))
    refused(damaged, reason)
    (tmp_path / "a" / "b" / "c").mkdir(parents=True)
    before = sorted(tmp_path.rglob("*"))
    with pytest.raises(up.PackError, match=reason):
        up.import_pack(damaged, tmp_path / "a" / "b" / "c" / "into")
    assert sorted(tmp_path.rglob("*")) == before


def test_a_tar_that_is_cut_short_padded_with_more_or_compressed_is_refused(made, tmp_path):
    data = made.tar.read_bytes()
    last = members_of(made.tar)[-1][0]
    end = last.offset_data + (last.size + 511) // 512 * 512
    assert len(data) % 512 == 0 and len(data) - end >= 1024 and not data[end:].strip(b"\0")
    target = tmp_path / "t.tar"

    def check(content: bytes, reason: str) -> None:
        target.write_bytes(content)
        refused(target, reason)

    target.write_bytes(data[:end + 1024])  # the two empty blocks that end a tar are enough
    assert up.verify_pack(target).manifest == up.verify_pack(made.tar).manifest
    check(data[:end + 512], "the tar is cut short")
    check(data[:end], "the tar is cut short")
    check(data[:end - 512], "cannot be read to its end")  # inside the last file
    check(data[:-1], "the tar is cut short")
    check(data[:700], "cannot be read to its end")  # inside the manifest
    check(data + b"x" * 512, "bytes follow the last file of the tar")
    check(data + data, "bytes follow the last file of the tar")
    check(data[:end + 1024] + b"\0" * 511 + b"x", "bytes follow the last file of the tar")
    check(gzip.compress(data), "not a plain tar that can be read")
    check(b"", "not a plain tar that can be read")
    check(b"not a tar at all " * 100, "not a plain tar that can be read")
    refused(tmp_path / "absent.tar", "no such pack")


@pytest.mark.parametrize("loose_schema", [False, True])
@pytest.mark.parametrize("path", ["evals/sixcat/../../../../../evil.txt", "evals/sixcat/./x", "evals/sixcat/.."])
def test_a_manifest_cannot_name_a_path_that_climbs_out_whatever_the_schema_says(made, tmp_path, monkeypatch, path, loose_schema):
    """Import writes each file at the path the manifest gives. A tar made to match such a manifest in
    every digest is refused, with the schema as it is and with one whose pattern lets the path through."""
    members = members_of(made.tar)
    manifest = json.loads(members[0][1])
    manifest["files"].append({"path": path, "sha256": sha(b"evil"), "bytes": 4})
    manifest["files"].sort(key=lambda entry: entry["path"])
    del manifest["manifest_sha256"]
    manifest["manifest_sha256"] = digest(manifest)
    members[0] = (members[0][0], json.dumps(manifest).encode())
    members.append((tarfile.TarInfo(path), b"evil"))
    members[1:] = sorted(members[1:], key=lambda member: member[0].name)
    damaged = write_tar(tmp_path / "damaged.tar", members)
    reason = r"manifest.files\[\d\].path does not match"
    if loose_schema:
        schema = json.loads(up.SCHEMA_PATH.read_text())
        schema["$defs"]["path"]["pattern"] = "^[A-Za-z0-9._/-]+$"
        (tmp_path / "schema.json").write_text(json.dumps(schema))
        monkeypatch.setattr(up, "SCHEMA_PATH", tmp_path / "schema.json")
        reason = "is not a path a pack may hold"
    (tmp_path / "a" / "b" / "c").mkdir(parents=True)
    before = sorted(tmp_path.rglob("*"))
    refused(damaged, reason)
    with pytest.raises(up.PackError, match=reason):
        up.import_pack(damaged, tmp_path / "a" / "b" / "c" / "into")
    assert sorted(tmp_path.rglob("*")) == before


@pytest.mark.parametrize("size", [1, 511, 512, 513, 1024, 1537])
def test_the_end_of_the_tar_is_found_for_a_last_file_of_any_size(made, tmp_path, size):
    (made.src / "zz").mkdir()
    (made.src / "zz" / "blob.bin").write_bytes(b"\xa5" * size)
    request = dict(made.request, memory_snapshots=[*made.request["memory_snapshots"],
                                                   {"id": "zz", "root": "zz", "format": "opaque"}])
    up.export_pack(request, tmp_path / "z.tar", base=made.src)
    data = (tmp_path / "z.tar").read_bytes()
    last = members_of(tmp_path / "z.tar")[-1][0]
    assert (last.name, last.size) == ("memory/zz/blob.bin", size)
    end = last.offset_data + (size + 511) // 512 * 512
    (tmp_path / "least.tar").write_bytes(data[:end + 1024])
    assert up.verify_pack(tmp_path / "least.tar").summary()["memory_snapshots"]["zz"] == 1
    (tmp_path / "short.tar").write_bytes(data[:end + 512])
    refused(tmp_path / "short.tar", "the tar is cut short")
    (tmp_path / "more.tar").write_bytes(data[:end + 1024] + b"\0" * 512 + b"\1" + b"\0" * 511)
    refused(tmp_path / "more.tar", "bytes follow the last file of the tar")


# ---- export refuses -------------------------------------------------------------------------

def _request(change):
    def damage(source, request):
        change(request)
    return damage


def _source(change):
    def damage(source, request):
        change(source)
    return damage


EXPORT_REFUSALS = {
    "link": (_source(lambda s: (s / "suite" / "link.py").symlink_to(s / "results.json")), "cannot be opened as a regular file|not a regular file"),
    "folder-link": (_source(lambda s: (s / "suite" / "more").symlink_to(s / "capsule", target_is_directory=True)), "a link; a pack holds regular files only"),
    "space-in-name": (_source(lambda s: (s / "suite" / "read me.txt").write_text("x")), "'evals/sixcat/read me.txt' is not a path a pack may hold"),
    "id": (_request(lambda r: r["eval_suites"][0].update(id="../sixcat")), "'../sixcat' is not an id"),
    "unknown-key": (_request(lambda r: r.update(signature="x")), "an export request is an object with source_model"),
    "unknown-item-key": (_request(lambda r: r["baselines"][0].update(note="x")), "request baselines: each needs exactly"),
    "missing-item-key": (_request(lambda r: r["baselines"][0].pop("frozen_at")), "request baselines: each needs exactly"),
    "not-a-string": (_request(lambda r: r["baselines"][0].update(suite=["sixcat"])), "request baselines 'sixcat': suite is not a string"),
    "no-model": (_request(lambda r: r.pop("source_model")), "an export request is an object with source_model"),
    "not-a-list": (_request(lambda r: r.update(memory_snapshots={})), "request memory_snapshots: not a list"),
    "model": (_request(lambda r: r.update(source_model={"id": "gen8"})), "source_model.revision is missing"),
    "suite-not-in-request": (_request(lambda r: r["baselines"][0].update(suite="other")), "its suite 'other' is not in the request"),
    "cases-absent": (_request(lambda r: r["eval_suites"][0].update(cases="nope.jsonl")), "no cases file 'nope.jsonl'"),
    "cases-climb": (_request(lambda r: r["eval_suites"][0].update(cases="../results.json")), "is not a path a pack may hold"),
    "root-absent": (_request(lambda r: r["memory_snapshots"][1].update(root="nowhere")), "nowhere: not a directory"),
    "root-empty": (_source(lambda s: (s / "capsule" / "store.capsule.json.gz").unlink()), "capsule: holds no file"),
    "not-remnic": (_request(lambda r: r["memory_snapshots"][1].update(format=up.REMNIC_FORMAT)), "not a Remnic json export"),
    "format": (_request(lambda r: r["memory_snapshots"][1].update(format="zip")), "format is none of"),
    "time": (_request(lambda r: r["baselines"][0].update(frozen_at="last week")), "frozen_at does not match"),
    "results-short": (_source(lambda s: edit_json(s / "results.json", lambda v: v["cases"].pop())), "does not cover exactly the cases"),
    "stale-provenance": (_source(lambda s: edit_json(s / "results.json", lambda v: v["metrics"].update(runs=2))), "'f1' gives a SHA-256 that is not that of"),
    "no-provenance": (_source(lambda s: put_rows(s / "failures.jsonl", [{"id": "f1", "kind": "failure"}])), "provenance needs a source"),
    "no-record": (_source(lambda s: (s / "failures.jsonl").write_bytes(b"")), "failures.jsonl: no record"),
    "nothing": (_request(lambda r: [r.pop(key) for key in up.KINDS]), "manifest.files has fewer than 1 items"),
}


@pytest.mark.parametrize("name", sorted(EXPORT_REFUSALS))
@pytest.mark.parametrize("out", ["out.tar", "out"])
def test_export_refuses_and_leaves_nothing_behind(tmp_path, name, out):
    damage, reason = EXPORT_REFUSALS[name]
    source = tmp_path / "src"
    source.mkdir()
    request = write_inputs(source)
    damage(source, request)
    (tmp_path / "outputs").mkdir()
    with pytest.raises(up.PackError, match=reason):
        up.export_pack(request, tmp_path / "outputs" / out, base=source, created_at=WHEN)
    assert list((tmp_path / "outputs").iterdir()) == []


def test_export_does_not_write_over_what_is_there(made):
    for out in (made.tar, made.dir):
        before = out.read_bytes() if out.is_file() else tree(out)
        with pytest.raises(up.PackError, match="exists already"):
            up.export_pack(made.request, out, base=made.src, created_at=WHEN)
        assert (out.read_bytes() if out.is_file() else tree(out)) == before
    assert leftovers(made.tmp) == []


def test_export_takes_its_time_from_the_request_or_the_clock(made, tmp_path):
    up.export_pack(dict(made.request, created_at="2026-01-02T03:04:05Z"), tmp_path / "a.tar", base=made.src)
    assert up.verify_pack(tmp_path / "a.tar").manifest["created_at"] == "2026-01-02T03:04:05Z"
    def now() -> str:
        return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    before = now()
    stamp = up.export_pack(made.request, tmp_path / "b.tar", base=made.src).manifest["created_at"]
    assert before <= stamp <= now()


# ---- diff ---------------------------------------------------------------------------------------

def second_pack(tmp_path, name="next", **changes):
    source = tmp_path / f"src-{name}"
    source.mkdir()
    request = write_inputs(source, **changes)
    return source, request


def test_two_packs_of_the_same_contents_are_identical_whatever_their_form_or_time(made, tmp_path):
    assert up.diff_packs(up.verify_pack(made.tar), up.verify_pack(made.dir)) == {"same_manifest": True, "identical": True}
    up.export_pack(made.request, tmp_path / "later.tar", base=made.src, created_at="2027-01-01T00:00:00Z")
    assert up.diff_packs(up.verify_pack(made.tar), up.verify_pack(tmp_path / "later.tar")) == {
        "same_manifest": False, "identical": True}


def test_diff_names_the_regressions_of_the_next_model_on_the_same_suite(made, tmp_path):
    source, request = second_pack(
        tmp_path, results={"c1": False, "c2": True, "c3": True}, model=NEW,
        memory={"facts/2026-12-01/tools.md": "The gen9 adapter keeps the last tool call.\n",
                "IDENTITY.md": "caf\u00e9 notes, kept across base models\n", "facts/2026-12-24/new.md": "new\n"})
    request["source_model"] = NEW
    del request["target_model"]
    request["memory_snapshots"].pop()
    put_rows(source / "failures.jsonl", [
        {"id": "f2", "kind": "failure", "input": "call two tools", "observed": "one call",
         "provenance": {"source": "runs/gen8/trace-0412.jsonl", "sha256": sha(b"trace 0412")}},
        {"id": "f3", "kind": "regression", "suite": "sixcat", "case_id": "c1",
         "provenance": {"source": "pack:baselines/sixcat/results.json", "sha256": sha((source / "results.json").read_bytes())}}])
    up.export_pack(request, tmp_path / "next.tar", base=source, created_at=WHEN)
    difference = up.diff_packs(up.verify_pack(made.tar), up.verify_pack(tmp_path / "next.tar"))
    # the pass rate is 2 of 3 on both sides, so no metric moved: only the cases say what happened
    assert difference == {
        "same_manifest": False, "identical": False,
        "source_model": [OLD, NEW], "target_model": [NEW, None],
        "baselines": {"added": [], "removed": [], "changed": {"sixcat": {
            "model": [OLD, NEW], "comparable": True, "passed": [2, 2], "regressions": ["c1"], "fixes": ["c3"]}}},
        "failure_datasets": {"added": [], "removed": [], "changed": {"curated": {
            "records_added": ["f3"], "records_removed": ["f1"]}}},
        "memory_snapshots": {"added": [], "removed": ["capsule"], "changed": {"remnic": {
            "records_added": ["facts/2026-12-24/new.md"], "records_changed": ["facts/2026-12-01/tools.md"]}}},
    }  # and no eval_suites: the suite is the same, byte for byte


def test_diff_gives_no_regressions_when_the_suite_itself_changed(made, tmp_path):
    source, request = second_pack(tmp_path, results={"c1": False, "c2": True, "c3": False, "c4": True}, model=NEW)
    (source / "suite" / "graders" / "exact.py").write_text("def grade(out, want):\n    return out == want\n")
    (source / "suite" / "README.md").write_text("four cases now\n")
    request["eval_suites"][0]["version"] = "1.0.0"
    up.export_pack(request, tmp_path / "next", base=source, created_at=WHEN)
    difference = up.diff_packs(up.verify_pack(made.dir), up.verify_pack(tmp_path / "next"))
    assert difference["eval_suites"] == {"added": [], "removed": [], "changed": {"sixcat": {
        "version": ["0.9.0", "1.0.0"], "cases_added": ["c4"],
        "files_added": ["README.md"], "files_changed": ["cases.jsonl", "graders/exact.py"]}}}
    assert difference["baselines"]["changed"]["sixcat"] == {
        "model": [OLD, NEW], "comparable": False,
        "metrics": {"cases": [3, 4], "pass_rate": [2 / 3, 0.5]}}
    assert not difference["identical"]


def make_catalog_switch(tmp_path, *, right_ids, same_results=False):
    """Identical suite files; only the selected catalog in the manifest changes."""
    paths = (tmp_path / "left.tar", tmp_path / "right")
    left_ids = ("c1", "c2", "c3")
    left_results = dict.fromkeys(left_ids, True)
    right_results = left_results if same_results else dict.fromkeys(right_ids, False)
    catalogs = {
        "cases.jsonl": [{"id": case, "prompt": f"primary {case}"} for case in left_ids],
        "alternate.jsonl": [{"id": case, "prompt": f"alternate {case}"} for case in right_ids],
    }
    for side, path, results, catalog in zip(
        ("left", "right"), paths, (left_results, right_results), catalogs, strict=True,
    ):
        source, request = second_pack(tmp_path, name=side, results=results)
        request["failure_datasets"] = []
        request["memory_snapshots"] = []
        request["eval_suites"][0]["cases"] = catalog
        for name, entries in catalogs.items():
            put_rows(source / "suite" / name, entries)
        up.export_pack(request, path, base=source, created_at=WHEN)
    return paths


@pytest.mark.parametrize("right_ids", [("c4", "c5", "c6"), ("c1", "c2", "c3"), ("c1", "c2", "c4")])
def test_switching_case_catalog_never_compares_baseline_outcomes(tmp_path, right_ids):
    left_path, right_path = make_catalog_switch(tmp_path, right_ids=right_ids)
    left, right = up.verify_pack(left_path), up.verify_pack(right_path)
    assert left.manifest["eval_suites"][0]["content_sha256"] == right.manifest["eval_suites"][0]["content_sha256"]
    assert left.suites["sixcat"] != right.suites["sixcat"]
    difference = up.diff_packs(left, right)
    baseline = difference["baselines"]["changed"]["sixcat"]
    assert baseline["comparable"] is False
    assert not ({"regressions", "fixes", "passed"} & baseline.keys())
    assert baseline["metrics"]["pass_rate"] == [1.0, 0.0]
    assert difference["eval_suites"]["changed"]["sixcat"]["cases_path"] == ["cases.jsonl", "alternate.jsonl"]


def test_changed_catalog_is_visible_even_when_recorded_results_are_identical(tmp_path):
    paths = make_catalog_switch(tmp_path, right_ids=("c1", "c2", "c3"), same_results=True)
    left, right = map(up.verify_pack, paths)
    assert left.manifest["baselines"] == right.manifest["baselines"]
    difference = up.diff_packs(left, right)
    assert difference["baselines"]["changed"]["sixcat"] == {"comparable": False}


def test_diff_cli_reports_catalog_change_as_a_difference_not_a_refusal(tmp_path):
    paths = make_catalog_switch(tmp_path, right_ids=("c4", "c5", "c6"))
    run = subprocess.run(
        [sys.executable, "-m", "selfforge.upgrade_pack", "diff", *map(str, paths), "--json"],
        cwd=ROOT, capture_output=True, text=True, timeout=30,
    )
    assert (run.returncode, run.stderr) == (up.EXIT_DIFFERENT, "")
    difference = json.loads(run.stdout)
    assert difference["baselines"]["changed"]["sixcat"]["comparable"] is False

def test_diff_finds_the_one_component_that_changed_among_those_that_did_not(made, tmp_path):
    source, request = second_pack(tmp_path, memory={"IDENTITY.md": "caf\u00e9 notes, kept across base models\n"})
    del request["failure_datasets"][0]["description"]
    edit_json(source / "results.json", lambda body: body["metrics"].update(latency_ms=12.5))
    put_rows(source / "failures.jsonl", [dict(row, provenance=dict(
        row["provenance"], sha256=sha((source / "results.json").read_bytes()))) if row["id"] == "f1" else row
        for row in rows(source / "failures.jsonl")])
    up.export_pack(request, tmp_path / "next.tar", base=source, created_at=WHEN)
    assert up.diff_packs(up.verify_pack(made.tar), up.verify_pack(tmp_path / "next.tar")) == {
        "same_manifest": False, "identical": False,
        "baselines": {"added": [], "removed": [], "changed": {"sixcat": {
            "comparable": True, "passed": [2, 2], "regressions": [], "fixes": [], "metrics": {"latency_ms": [None, 12.5]}}}},
        "failure_datasets": {"added": [], "removed": [], "changed": {"curated": {
            "description": ["by hand", None], "records_changed": ["f1"]}}},
        # the capsule did not change and comes first; the snapshot after it did
        "memory_snapshots": {"added": [], "removed": [], "changed": {"remnic": {
            "records_removed": ["facts/2026-12-01/tools.md"]}}},
    }


def test_diff_lists_components_that_only_one_pack_holds(made, tmp_path):
    request = json.loads(json.dumps(made.request))
    request["memory_snapshots"][1]["id"] = "capsule-2"
    request["failure_datasets"] = []
    up.export_pack(request, tmp_path / "other.tar", base=made.src, created_at=WHEN)
    difference = up.diff_packs(up.verify_pack(made.tar), up.verify_pack(tmp_path / "other.tar"))
    assert difference == {"same_manifest": False, "identical": False,
                          "failure_datasets": {"added": [], "removed": ["curated"], "changed": {}},
                          "memory_snapshots": {"added": ["capsule-2"], "removed": ["capsule"], "changed": {}}}


# ---- command line -----------------------------------------------------------------------------------

def test_the_commands_export_verify_import_and_diff(made, tmp_path, capsys):
    (tmp_path / "request.json").write_text(json.dumps(dict(made.request, created_at=WHEN)))
    assert up.main(["export", "--request", str(tmp_path / "request.json"), "--base", str(made.src),
                    "--out", str(tmp_path / "cli.tar")]) == 0
    assert (tmp_path / "cli.tar").read_bytes() == made.tar.read_bytes()
    out = capsys.readouterr().out
    assert out.startswith(f"verified: {tmp_path / 'cli.tar'}\n") and "1 eval suites (3 cases), 1 baselines" in out
    assert "not checked: 1 provenance digests of sources outside the pack; opaque snapshots ['capsule']" in out

    assert up.main(["export", "--request", str(tmp_path / "request.json"), "--base", str(made.src),
                    "--out", str(tmp_path / "cli.tar")]) == 1
    assert capsys.readouterr().err == f"REFUSED: {tmp_path / 'cli.tar'}: exists already\n"

    assert up.main(["verify", str(made.dir), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == up.verify_pack(made.dir).summary()

    assert up.main(["import", str(made.tar), "--into", str(tmp_path / "in")]) == 0
    assert tree(tmp_path / "in") == tree(made.dir) and capsys.readouterr().out.startswith("verified: ")

    assert up.main(["diff", str(made.tar), str(tmp_path / "in"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"identical": True, "same_manifest": True}

    request = dict(made.request, source_model=NEW, created_at=WHEN)
    (made.src / "request.json").write_text(json.dumps(request))  # paths are relative to the request by default
    assert up.main(["export", "--request", str(made.src / "request.json"), "--out", str(tmp_path / "new"),
                    "--created-at", "2027-01-01T00:00:00Z"]) == 0
    capsys.readouterr()
    assert up.verify_pack(tmp_path / "new").manifest["created_at"] == "2027-01-01T00:00:00Z"
    assert up.main(["diff", str(made.tar), str(tmp_path / "new")]) == 3
    assert json.loads(capsys.readouterr().out) == {"identical": False, "same_manifest": False, "source_model": [OLD, NEW]}


def test_a_pack_of_memory_alone_and_what_the_report_says_was_not_checked(made, tmp_path, capsys):
    remnic, capsule = made.request["memory_snapshots"]
    up.export_pack({"source_model": OLD, "memory_snapshots": [remnic]}, tmp_path / "memory.tar", base=made.src)
    up.export_pack({"source_model": OLD, "memory_snapshots": [capsule]}, tmp_path / "capsule.tar", base=made.src)
    assert up.main(["verify", str(tmp_path / "memory.tar")]) == 0
    out = capsys.readouterr().out
    assert "0 eval suites (0 cases), 0 baselines, 0 failure datasets (0 records), 1 memory snapshots" in out
    assert "not checked" not in out  # every digest in this pack was checked
    assert up.main(["verify", str(tmp_path / "capsule.tar")]) == 0
    assert "  not checked: 0 provenance digests of sources outside the pack; opaque snapshots ['capsule']\n" in capsys.readouterr().out


@pytest.mark.parametrize("arguments", [[], ["export"], ["export", "--request", "r.json"], ["export", "--out", "x.tar"],
                                       ["import", "pack.tar"], ["diff", "pack.tar"], ["verify"], ["sign", "pack.tar"]])
def test_wrong_arguments_exit_2(arguments, capsys):
    with pytest.raises(SystemExit) as stopped:
        up.main(arguments)
    assert stopped.value.code == 2 and "usage: selfforge.upgrade_pack" in capsys.readouterr().err


def test_every_command_exits_1_and_prints_only_the_reason_when_a_pack_is_refused(made, tmp_path, capsys, monkeypatch):
    _flip(made.dir)
    reason = "REFUSED: " + str(made.dir) + ": 'evals/sixcat/graders/exact.py' does not match its SHA-256\n"
    for arguments in (["verify", str(made.dir)], ["verify", str(made.dir), "--json"],
                      ["import", str(made.dir), "--into", str(tmp_path / "in")],
                      ["diff", str(made.tar), str(made.dir)], ["diff", str(made.dir), str(made.tar)]):
        assert up.main(arguments) == 1
        assert capsys.readouterr() == ("", reason)
    assert up.verify_main([str(made.dir)]) == 1
    assert capsys.readouterr() == ("", reason)
    assert not (tmp_path / "in").exists()
    assert up.main(["export", "--request", str(tmp_path / "absent.json"), "--out", str(tmp_path / "x.tar")]) == 1
    assert capsys.readouterr().err.startswith("REFUSED: FileNotFoundError: ")
    # an error nobody foresaw is a refusal too, never a pass
    monkeypatch.setattr(up, "verify_pack", lambda path: 1 / 0)
    assert up.verify_main([str(made.tar)]) == 1 and up.main(["verify", str(made.tar)]) == 1
    assert capsys.readouterr() == ("", "REFUSED: ZeroDivisionError: division by zero\n" * 2)


def test_verify_upgrade_pack_runs_as_a_script_from_anywhere(made, tmp_path):
    script = [sys.executable, str(ROOT / "scripts" / "verify_upgrade_pack.py")]
    good = subprocess.run([*script, str(made.tar)], cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert (good.returncode, good.stderr) == (0, "") and good.stdout.startswith(f"verified: {made.tar}\n")
    _grow(made.dir)
    bad = subprocess.run([*script, str(made.dir), "--json"], cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert (bad.returncode, bad.stdout) == (1, "") and bad.stderr.startswith("REFUSED: ")
    usage = subprocess.run(script, cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert usage.returncode == 2 and "usage: verify_upgrade_pack" in usage.stderr
    module = subprocess.run([sys.executable, "-m", "selfforge.upgrade_pack", "diff", str(made.tar), str(made.tar)],
                            cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert module.returncode == 0 and json.loads(module.stdout)["identical"] is True
