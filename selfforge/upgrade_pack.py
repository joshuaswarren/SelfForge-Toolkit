"""BaseModelUpgradePack: what a team carries from one base model to the next, in one checked archive.

A pack holds four kinds of component:

    evals/<id>/...               an eval suite, carried as it is; one file lists the cases
    baselines/<id>/results.json  what one model scored on one suite of the pack
    failures/<id>/records.jsonl  curated failures and regressions, each with the SHA-256 of its source
    memory/<id>/...              a memory snapshot: a Remnic `export --format json`, or opaque files

and `manifest.json`, which lists every other file with its SHA-256 and size. The manifest is specified by
specs/base_model_upgrade_pack.schema.json; this module reads that file and enforces every keyword in it.

A pack is a directory, or a plain tar of one (`.tar`): manifest first, then the files in rising order of
path, as regular files with zeroed times and owners. The same inputs give the same bytes.

    python3 -m selfforge.upgrade_pack export --request request.json --out gen8.tar
    python3 -m selfforge.upgrade_pack verify gen8.tar          (also: scripts/verify_upgrade_pack.py gen8.tar)
    python3 -m selfforge.upgrade_pack import gen8.tar --into packs/gen8
    python3 -m selfforge.upgrade_pack diff gen8.tar gen9.tar
    python3 -m selfforge.upgrade_pack replay packs/gen8        (also: scripts/replay_upgrade_pack.py packs/gen8)

Exit 0: done, verified, or the two packs hold the same. 1: refused. 2: wrong arguments. 3: the packs differ.

What `verify` refuses, beyond a manifest that does not match the schema:

- a file that is not listed, a listed file that is absent, a wrong size or SHA-256, a wrong `manifest_sha256`;
- anything that is not a regular file (links, devices, sparse members), an empty directory, paths that
  differ only in case, bytes after the end of the tar;
- a component whose `content_sha256`, counts or id digests do not match its files;
- a baseline whose suite is not in the pack, whose `suite_content_sha256` is not that suite's, or whose
  results do not cover exactly the cases of the suite;
- a failure record without `provenance.source` and `provenance.sha256`, one whose source is `pack:<path>`
  and whose digest is not that file's, or one that names a suite or case the pack does not hold;
- a Remnic snapshot whose records do not match the hashes and sizes of its own manifest.

What it cannot check: a provenance digest whose source is outside the pack, and the files of an `opaque`
snapshot beyond their hashes. It counts both in its report. `manifest_sha256` is not a signature.

`import` verifies the pack, writes it out as a directory beside the destination, verifies that directory,
and only then renames it into place. It does not load memory into a Remnic store: that is
`remnic import --format json --from <dir>/memory/<id>`.

`replay` reports the pass rates a completed swap froze: the pack is verified first, then every baseline
gives one entry with its pass rate recomputed from the frozen per-case results and the cases that failed
named, plus an aggregate over all of them, as `selfforge/upgrade-pack-replay/v1` JSON. A metric the
results.json records under a name the report also gives (`pass_rate`, `cases`, `passed`, `failed`) must
match what the per-case results give: a pack whose recorded metrics disagree with its frozen results is
refused, so the report cannot contradict what was frozen.

File formats inside a pack:

    cases        JSON Lines; each line an object with a string "id" of its own
    results.json {"schema": "selfforge/upgrade-pack-baseline/v1", "metrics": {name: number},
                  "cases": [{"id": ..., "passed": true or false, ...}]}
    records.jsonl JSON Lines; each line {"id": ..., "kind": "failure" or "regression",
                  "provenance": {"source": ..., "sha256": ...}, ...}, optionally "suite" and "case_id"
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any, BinaryIO, Iterator

SCHEMA = "selfforge/base-model-upgrade-pack/v1"
BASELINE_SCHEMA = "selfforge/upgrade-pack-baseline/v1"
REPLAY_SCHEMA = "selfforge/upgrade-pack-replay/v1"
SCHEMA_PATH = Path(__file__).resolve().parent.parent / "specs" / "base_model_upgrade_pack.schema.json"
MANIFEST = "manifest.json"
MAX_MANIFEST_BYTES = 16 << 20
REMNIC_FORMAT = "remnic-export-json/1"
REMNIC_EXPORT_FORMAT = "openclaw-engram-export"  # `format` of the manifest Remnic's json export writes
KINDS = {"eval_suites": "evals", "baselines": "baselines", "failure_datasets": "failures",
         "memory_snapshots": "memory"}
EXIT_OK, EXIT_REFUSED, EXIT_DIFFERENT = 0, 1, 3

_CHUNK = 1 << 20
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_SHA256 = re.compile(r"[0-9a-f]{64}")
_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_SEGMENT = re.compile(r"[A-Za-z0-9._-]+")


class PackError(Exception):
    """Why a pack, a request or a schema is refused."""


# ---- JSON, digests ----------------------------------------------------------

def _loads(data: bytes, where: str) -> Any:
    """Strict JSON: UTF-8, no key twice in one object, no NaN or Infinity."""
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in items:
            if key in out:
                raise PackError(f"{where}: the key {key!r} is given twice")
            out[key] = value
        return out

    def constant(name: str) -> Any:
        raise PackError(f"{where}: {name} is not JSON")

    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=pairs, parse_constant=constant)
    except RecursionError:
        raise PackError(f"{where}: nested too deep") from None
    except ValueError as error:  # UnicodeDecodeError and JSONDecodeError
        raise PackError(f"{where}: not JSON in UTF-8 ({error})") from None


def _lines(data: bytes, where: str) -> list[dict[str, Any]]:
    """JSON Lines: one object per line, no empty line, at most one newline at the end."""
    rows = data.split(b"\n")
    if rows and rows[-1] == b"":
        rows.pop()
    out = []
    for number, row in enumerate(rows, 1):
        value = _loads(row, f"{where} line {number}") if row.strip() else None
        if not isinstance(value, dict):
            raise PackError(f"{where} line {number}: not a JSON object")
        out.append(value)
    return out


def _canon(value: Any) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                          allow_nan=False).encode("utf-8")
    except ValueError as error:  # a lone surrogate, or a float that is not a number
        raise PackError(f"cannot be written as JSON in UTF-8 ({error})") from None


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _digest(value: Any) -> str:
    return _sha(_canon(value))


def _timestamp(text: str, where: str) -> None:
    try:
        datetime.datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        raise PackError(f"{where}: {text!r} is not a time") from None


def _check_path(path: Any, where: str) -> str:
    if not isinstance(path, str) or not 0 < len(path) <= 240 or any(
            not _SEGMENT.fullmatch(segment) or segment in (".", "..") for segment in path.split("/")):
        raise PackError(f"{where}: {path!r} is not a path a pack may hold")
    return path


# ---- the schema ---------------------------------------------------------------

_ANNOTATIONS = {"$schema", "$id", "$defs", "title", "description"}
_ENFORCED = {"$ref", "type", "const", "enum", "required", "properties", "additionalProperties", "items",
             "pattern", "minimum", "minLength", "maxLength", "minItems"}
_TYPES = {"object": dict, "array": list, "string": str, "integer": int, "boolean": bool}


def load_schema() -> dict[str, Any]:
    try:
        schema = _loads(SCHEMA_PATH.read_bytes(), str(SCHEMA_PATH))
    except OSError as error:
        raise PackError(f"the manifest schema cannot be read: {error}") from None
    if not isinstance(schema, dict):
        raise PackError(f"{SCHEMA_PATH}: not a schema")
    return schema


def _same(value: Any, wanted: Any) -> bool:
    return type(value) is type(wanted) and value == wanted


def _violations(value: Any, schema: dict[str, Any], root: dict[str, Any], where: str) -> Iterator[str]:
    """Where `value` breaks `schema`. A schema keyword this does not enforce is refused, not skipped."""
    unknown = set(schema) - _ANNOTATIONS - _ENFORCED
    if unknown:
        raise PackError(f"the manifest schema uses keywords this reader does not enforce: {sorted(unknown)}")
    if "$ref" in schema:
        name = schema["$ref"].removeprefix("#/$defs/")
        if name == schema["$ref"] or name not in root.get("$defs", {}):
            raise PackError(f"the manifest schema refers to {schema['$ref']!r}, which it does not define")
        yield from _violations(value, root["$defs"][name], root, where)
    if "const" in schema and not _same(value, schema["const"]):
        yield f"{where} is not {schema['const']!r}"
    if "enum" in schema and not any(_same(value, choice) for choice in schema["enum"]):
        yield f"{where} is none of {schema['enum']!r}"
    if "type" in schema:
        if schema["type"] not in _TYPES:
            raise PackError(f"the manifest schema uses the type {schema['type']!r}, which this reader does not know")
        if not isinstance(value, _TYPES[schema["type"]]) or (isinstance(value, bool) and schema["type"] != "boolean"):
            yield f"{where} is not of type {schema['type']}"
            return
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0) or len(value) > schema.get("maxLength", len(value)):
            yield f"{where} has a length that is not allowed"
        pattern = schema.get("pattern")
        if pattern is not None:
            if not (pattern.startswith("^") and pattern.endswith("$")):
                raise PackError(f"the manifest schema has the pattern {pattern!r}, which is not anchored at both ends")
            if not re.fullmatch(pattern[1:-1], value):
                yield f"{where} does not match {pattern}"
    elif isinstance(value, int) and not isinstance(value, bool):
        if value < schema.get("minimum", value):
            yield f"{where} is below {schema['minimum']}"
    elif isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            yield f"{where} has fewer than {schema['minItems']} items"
        if "items" in schema:
            for index, item in enumerate(value):
                yield from _violations(item, schema["items"], root, f"{where}[{index}]")
    elif isinstance(value, dict):
        properties = schema.get("properties", {})
        if schema.get("additionalProperties", True) is not False and "properties" in schema:
            raise PackError("the manifest schema has an object that allows keys it does not name")
        for key in schema.get("required", []):
            if key not in value:
                yield f"{where}.{key} is missing"
        for key, item in value.items():
            if key in properties:
                yield from _violations(item, properties[key], root, f"{where}.{key}")
            elif "properties" in schema:
                yield f"{where}.{key} is not a key of the schema"


def _check_manifest(raw: bytes) -> dict[str, Any]:
    manifest = _loads(raw, MANIFEST)
    if not isinstance(manifest, dict):
        raise PackError(f"{MANIFEST}: not a JSON object")
    if not _same(manifest.get("schema"), SCHEMA):
        raise PackError(f"{MANIFEST}: schema is {manifest.get('schema')!r}; this reader knows only {SCHEMA!r}")
    schema = load_schema()
    problems = list(_violations(manifest, schema, schema, "manifest"))
    if problems:
        more = f"; and {len(problems) - 5} more" if len(problems) > 5 else ""
        raise PackError(f"{MANIFEST} does not match the schema: " + "; ".join(problems[:5]) + more)
    if _digest({key: value for key, value in manifest.items() if key != "manifest_sha256"}) != manifest["manifest_sha256"]:
        raise PackError(f"{MANIFEST}: manifest_sha256 is not the digest of the manifest")
    # The schema says this too. It is said again here because import writes files at these paths, and
    # that must not rest on the text of a pattern.
    paths = [_check_path(entry["path"], MANIFEST) for entry in manifest["files"]]
    for suite in manifest["eval_suites"]:
        _check_path(suite["cases_path"], MANIFEST)
    if paths != sorted(set(paths)):
        raise PackError(f"{MANIFEST}: files are not in rising order of path, or one is listed twice")
    if len({path.lower() for path in paths}) != len(paths):
        raise PackError(f"{MANIFEST}: two paths differ only in case")
    folders = {path[:cut] for path in paths for cut in range(len(path)) if path[cut] == "/"}
    clash = sorted(folders & set(paths))
    if clash or MANIFEST in paths:
        raise PackError(f"{MANIFEST}: {(clash or [MANIFEST])[0]!r} is listed as a file and is not one")
    return manifest


# ---- the files inside a pack --------------------------------------------------

def _parse_cases(data: bytes, where: str) -> dict[str, str]:
    """Case id -> digest of the case."""
    cases: dict[str, str] = {}
    for number, row in enumerate(_lines(data, where), 1):
        case = row.get("id")
        if not isinstance(case, str) or not case or case in cases:
            raise PackError(f"{where} line {number}: a case needs a string id that no other case has")
        cases[case] = _digest(row)
    if not cases:
        raise PackError(f"{where}: no case")
    return cases


def _parse_results(data: bytes, where: str) -> tuple[dict[str, float], dict[str, bool]]:
    """Metrics, and case id -> passed."""
    body = _loads(data, where)
    if not isinstance(body, dict) or not _same(body.get("schema"), BASELINE_SCHEMA):
        raise PackError(f"{where}: schema is not {BASELINE_SCHEMA!r}")
    metrics, rows = body.get("metrics"), body.get("cases")
    if not isinstance(metrics, dict) or any(
            isinstance(value, bool) or not isinstance(value, (int, float)) for value in metrics.values()):
        raise PackError(f"{where}: metrics is not an object of numbers")
    if not isinstance(rows, list):
        raise PackError(f"{where}: cases is not a list")
    results: dict[str, bool] = {}
    for row in rows:
        case = row.get("id") if isinstance(row, dict) else None
        if not isinstance(case, str) or case in results or not isinstance(row.get("passed"), bool):
            raise PackError(f"{where}: a result needs an id of its own and a passed that is true or false")
        results[case] = row["passed"]
    return metrics, results


def _parse_failures(data: bytes, where: str) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for number, row in enumerate(_lines(data, where), 1):
        here = f"{where} line {number}"
        record = row.get("id")
        if not isinstance(record, str) or not record or record in records:
            raise PackError(f"{here}: a record needs a string id that no other record has")
        if row.get("kind") not in ("failure", "regression"):
            raise PackError(f"{here}: kind is neither 'failure' nor 'regression'")
        provenance = row.get("provenance")
        if (not isinstance(provenance, dict) or not isinstance(provenance.get("source"), str)
                or not provenance["source"] or not isinstance(provenance.get("sha256"), str)
                or not _SHA256.fullmatch(provenance["sha256"])):
            raise PackError(f"{here}: provenance needs a source and the SHA-256 of that source")
        if ("suite" in row) != ("case_id" in row) or not all(
                isinstance(row.get(key, ""), str) for key in ("suite", "case_id")):
            raise PackError(f"{here}: suite and case_id come together, as strings")
        records[record] = row
    if not records:
        raise PackError(f"{where}: no record")
    return records


def _parse_remnic(manifest_raw: bytes, bundle_raw: bytes, where: str) -> dict[str, str]:
    """Memory path -> SHA-256, for what Remnic's `export --format json` writes: manifest.json with
    {format, schemaVersion, files: [{path, sha256, bytes}]} and bundle.json with that manifest and
    records: [{path, content}]. Every record is checked against the manifest's hash and size."""
    manifest, bundle = _loads(manifest_raw, f"{where}manifest.json"), _loads(bundle_raw, f"{where}bundle.json")
    if (not isinstance(manifest, dict) or manifest.get("format") != REMNIC_EXPORT_FORMAT
            or not _same(manifest.get("schemaVersion"), 1) or not isinstance(manifest.get("files"), list)):
        raise PackError(f"{where}manifest.json: not the manifest of a Remnic json export, version 1")
    if not isinstance(bundle, dict) or bundle.get("manifest") != manifest or not isinstance(bundle.get("records"), list):
        raise PackError(f"{where}bundle.json: its manifest is not the one beside it, or it has no records")
    listed: dict[str, tuple[Any, Any]] = {}
    for entry in manifest["files"]:
        path = entry.get("path") if isinstance(entry, dict) else None
        if (not isinstance(path, str) or path in listed or path.startswith("/") or "\\" in path or "\0" in path
                or any(segment in ("", ".", "..") for segment in path.split("/"))):
            raise PackError(f"{where}manifest.json: {path!r} is not a memory path, or is listed twice")
        listed[path] = (entry.get("sha256"), entry.get("bytes"))
    seen: dict[str, str] = {}
    for record in bundle["records"]:
        path = record.get("path") if isinstance(record, dict) else None
        content = record.get("content") if isinstance(record, dict) else None
        if not isinstance(path, str) or not isinstance(content, str) or path in seen or path not in listed:
            raise PackError(f"{where}bundle.json: the record {path!r} is not listed once in the manifest")
        try:
            raw = content.encode("utf-8")
        except UnicodeEncodeError:
            raise PackError(f"{where}bundle.json: the record {path!r} is not Unicode") from None
        if not (_same(listed[path][0], _sha(raw)) and _same(listed[path][1], len(raw))):
            raise PackError(f"{where}bundle.json: the record {path!r} does not match its SHA-256 or size")
        seen[path] = _sha(raw)
    if len(seen) != len(listed):
        raise PackError(f"{where}bundle.json: {sorted(set(listed) - set(seen))[0]!r} is listed and has no record")
    return seen


# ---- reading a pack -----------------------------------------------------------

def _open_regular(path: Path) -> tuple[BinaryIO, int]:
    """Open a regular file, and no link, pipe or device in its place; the stream and its size."""
    try:
        if not stat.S_ISREG(os.lstat(path).st_mode):  # before the open: opening a pipe would wait
            raise PackError(f"{path}: not a regular file")
        descriptor = os.open(path, os.O_RDONLY | _NOFOLLOW)
    except OSError as error:
        raise PackError(f"{path}: cannot be opened as a regular file ({error.strerror})") from None
    stream = os.fdopen(descriptor, "rb")
    status = os.fstat(descriptor)
    if not stat.S_ISREG(status.st_mode):
        stream.close()
        raise PackError(f"{path}: not a regular file")
    return stream, status.st_size


def _dir_members(root: Path) -> Iterator[tuple[str, int, BinaryIO]]:
    found = []
    for folder, folders, names in os.walk(root, followlinks=False):
        if not folders and not names:
            raise PackError(f"{folder}: an empty directory")
        for name in folders:
            if os.path.islink(os.path.join(folder, name)):
                raise PackError(f"{os.path.join(folder, name)}: a link, not a directory")
        found.extend((Path(folder) / name).relative_to(root).as_posix() for name in names)
    if MANIFEST not in found:
        raise PackError(f"{root}: no {MANIFEST}")
    found.remove(MANIFEST)
    for name in [MANIFEST, *sorted(found)]:
        stream, size = _open_regular(root / name)
        with stream:
            yield name, size, stream


def _tar_members(path: Path) -> Iterator[tuple[str, int, BinaryIO]]:
    try:
        with open(path, "rb") as raw, tarfile.open(fileobj=raw, mode="r:") as archive:
            end = 0
            while (member := archive.next()) is not None:
                if member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or member.sparse is not None:
                    raise PackError(f"{path}: {member.name!r} is not a regular file")
                stream = archive.extractfile(member)
                assert stream is not None
                yield member.name, member.size, stream
                end = member.offset_data + (member.size + 511) // 512 * 512
            total = raw.seek(0, os.SEEK_END)
            raw.seek(end)
            if total % 512 or total - end < 1024:
                raise PackError(f"{path}: the tar is cut short")
            while chunk := raw.read(_CHUNK):
                if chunk.strip(b"\0"):
                    raise PackError(f"{path}: bytes follow the last file of the tar")
    except (tarfile.TarError, EOFError, OSError) as error:
        raise PackError(f"{path}: not a plain tar that can be read ({error})") from None


def _parsed_paths(manifest: dict[str, Any]) -> set[str]:
    """The files whose contents `verify` reads, not only hashes."""
    paths = {f"evals/{suite['id']}/{suite['cases_path']}" for suite in manifest["eval_suites"]}
    paths |= {f"baselines/{baseline['id']}/results.json" for baseline in manifest["baselines"]}
    paths |= {f"failures/{dataset['id']}/records.jsonl" for dataset in manifest["failure_datasets"]}
    for snapshot in manifest["memory_snapshots"]:
        if snapshot["format"] == REMNIC_FORMAT:
            paths |= {f"memory/{snapshot['id']}/manifest.json", f"memory/{snapshot['id']}/bundle.json"}
    return paths


def _read_pack(path: Path, copy_to: Path | None = None) -> tuple[dict[str, Any], dict[str, bytes]]:
    """The manifest and the files `verify` parses, after every file matched its size and SHA-256 and no
    other file was found. With `copy_to`, the files are also written there as they are read."""
    path = Path(path)
    if not os.path.exists(path):
        raise PackError(f"{path}: no such pack")
    members = _dir_members(path) if path.is_dir() else _tar_members(path)
    try:
        name, size, stream = next(members, ("", 0, None))
        if name != MANIFEST or stream is None:
            raise PackError(f"{path}: {MANIFEST} is not its first file")
        if size > MAX_MANIFEST_BYTES:
            raise PackError(f"{path}: {MANIFEST} is larger than {MAX_MANIFEST_BYTES} bytes")
        raw = stream.read(MAX_MANIFEST_BYTES + 1)
        manifest = _check_manifest(raw)
        if copy_to is not None:
            (copy_to / MANIFEST).write_bytes(raw)
        wanted, kept = _parsed_paths(manifest), {}
        listed = {entry["path"] for entry in manifest["files"]}
        for entry in manifest["files"]:
            name, size, stream = next(members, ("", 0, None))
            if name != entry["path"] or stream is None:
                if stream is not None and name not in listed:
                    raise PackError(f"{path}: holds {name!r}, which the manifest does not list")
                raise PackError(f"{path}: {entry['path']!r} is missing, or out of order")
            if size != entry["bytes"]:
                raise PackError(f"{path}: {name!r} has {size} bytes, the manifest says {entry['bytes']}")
            sink = None
            if copy_to is not None:
                (copy_to / name).parent.mkdir(parents=True, exist_ok=True)
                sink = open(copy_to / name, "xb")
            digest, parts, read = hashlib.sha256(), [], 0
            try:
                while chunk := stream.read(_CHUNK):
                    digest.update(chunk)
                    read += len(chunk)
                    if name in wanted:
                        parts.append(chunk)
                    if sink is not None:
                        sink.write(chunk)
            finally:
                if sink is not None:
                    sink.close()
            if read != size or digest.hexdigest() != entry["sha256"]:
                raise PackError(f"{path}: {name!r} does not match its SHA-256")
            if name in wanted:
                kept[name] = b"".join(parts)
        extra = next(members, None)
        if extra is not None and extra[0] in listed:
            raise PackError(f"{path}: holds {extra[0]!r} twice")
        if extra is not None:
            raise PackError(f"{path}: holds {extra[0]!r}, which the manifest does not list")
        return manifest, kept
    except (tarfile.TarError, EOFError, OSError) as error:  # a member that ends before its size, a full disk
        raise PackError(f"{path}: cannot be read to its end ({error})") from None
    finally:
        members.close()


# ---- what the files must say ---------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Report:
    """A verified pack."""
    manifest: dict[str, Any]
    files: dict[str, dict[str, dict[str, str]]]             # kind -> id -> path under the component -> SHA-256
    suites: dict[str, dict[str, str]]                       # id -> case id -> digest
    baselines: dict[str, tuple[dict[str, float], dict[str, bool]]]
    failures: dict[str, dict[str, str]]                     # id -> record id -> digest
    memory: dict[str, dict[str, str]]                       # id -> record or file path -> SHA-256
    unchecked_provenance: int                               # digests of sources that are not in the pack
    opaque_snapshots: tuple[str, ...]

    def summary(self) -> dict[str, Any]:
        manifest = self.manifest
        return {
            "schema": manifest["schema"], "manifest_sha256": manifest["manifest_sha256"],
            "created_at": manifest["created_at"], "source_model": manifest["source_model"],
            "target_model": manifest.get("target_model"),
            "files": len(manifest["files"]), "bytes": sum(entry["bytes"] for entry in manifest["files"]),
            "eval_suites": {name: len(cases) for name, cases in self.suites.items()},
            "baselines": {entry["id"]: {"suite": entry["suite"], "cases": entry["cases"], "passed": entry["passed"]}
                          for entry in manifest["baselines"]},
            "failure_datasets": {name: len(records) for name, records in self.failures.items()},
            "memory_snapshots": {name: len(records) for name, records in self.memory.items()},
            "not_checked": {"provenance_outside_the_pack": self.unchecked_provenance,
                            "opaque_snapshots": list(self.opaque_snapshots)},
        }


def _check_contents(manifest: dict[str, Any], kept: dict[str, bytes]) -> Report:
    _timestamp(manifest["created_at"], "created_at")
    listed = {entry["path"]: entry for entry in manifest["files"]}
    members: dict[str, list[list[Any]]] = {}
    for key, folder in KINDS.items():
        for component in manifest[key]:
            if f"{folder}/{component['id']}/" in members:
                raise PackError(f"{key}: the id {component['id']!r} is used twice")
            members[f"{folder}/{component['id']}/"] = []
    if not members:
        raise PackError("the pack holds no component")
    for path, entry in listed.items():
        root = "/".join(path.split("/")[:2]) + "/"
        if root not in members or not path.startswith(root):
            raise PackError(f"{path!r} belongs to no component of the manifest")
        members[root].append([path[len(root):], entry["sha256"], entry["bytes"]])
    files: dict[str, dict[str, dict[str, str]]] = {key: {} for key in KINDS}
    for key, folder in KINDS.items():
        for component in manifest[key]:
            mine = members[f"{folder}/{component['id']}/"]
            if not mine:
                raise PackError(f"{folder}/{component['id']}/ holds no file")
            if _digest(sorted(mine)) != component["content_sha256"]:
                raise PackError(f"{folder}/{component['id']}/: content_sha256 is not the digest of its files")
            files[key][component["id"]] = {name: digest for name, digest, _ in mine}

    suites: dict[str, dict[str, str]] = {}
    for suite in manifest["eval_suites"]:
        path = f"evals/{suite['id']}/{suite['cases_path']}"
        if path not in listed:
            raise PackError(f"evals/{suite['id']}/: its cases file {suite['cases_path']!r} is not in the pack")
        cases = _parse_cases(kept[path], path)
        if len(cases) != suite["cases"] or _digest(sorted(cases)) != suite["case_ids_sha256"]:
            raise PackError(f"{path}: the manifest gives another count or other ids")
        suites[suite["id"]] = cases

    by_suite = {suite["id"]: suite for suite in manifest["eval_suites"]}
    baselines: dict[str, tuple[dict[str, float], dict[str, bool]]] = {}
    for baseline in manifest["baselines"]:
        root = f"baselines/{baseline['id']}/"
        if list(files["baselines"][baseline["id"]]) != ["results.json"]:
            raise PackError(f"{root} holds other than results.json")
        suite = by_suite.get(baseline["suite"])
        if suite is None:
            raise PackError(f"{root}: its suite {baseline['suite']!r} is not in the pack")
        if suite["content_sha256"] != baseline["suite_content_sha256"]:
            raise PackError(f"{root}: frozen on another content of the suite {baseline['suite']!r}")
        _timestamp(baseline["frozen_at"], f"{root}frozen_at")
        metrics, results = _parse_results(kept[f"{root}results.json"], f"{root}results.json")
        if set(results) != set(suites[baseline["suite"]]):
            odd = sorted(set(results) ^ set(suites[baseline["suite"]]))
            raise PackError(f"{root}results.json: does not cover exactly the cases of {baseline['suite']!r} "
                            f"(first difference: {odd[0]!r})")
        if len(results) != baseline["cases"] or sum(results.values()) != baseline["passed"]:
            raise PackError(f"{root}results.json: the manifest gives other counts")
        baselines[baseline["id"]] = (metrics, results)

    failures: dict[str, dict[str, str]] = {}
    unchecked = 0
    for dataset in manifest["failure_datasets"]:
        root = f"failures/{dataset['id']}/"
        if list(files["failure_datasets"][dataset["id"]]) != ["records.jsonl"]:
            raise PackError(f"{root} holds other than records.jsonl")
        records = _parse_failures(kept[f"{root}records.jsonl"], f"{root}records.jsonl")
        if len(records) != dataset["records"] or _digest(sorted(records)) != dataset["record_ids_sha256"]:
            raise PackError(f"{root}records.jsonl: the manifest gives another count or other ids")
        for name, record in records.items():
            source, digest = record["provenance"]["source"], record["provenance"]["sha256"]
            if not source.startswith("pack:"):
                unchecked += 1
            elif source[5:] not in listed or listed[source[5:]]["sha256"] != digest:
                raise PackError(f"{root}records.jsonl: {name!r} gives a SHA-256 that is not that of {source!r}")
            if "suite" in record and record["case_id"] not in suites.get(record["suite"], {}):
                raise PackError(f"{root}records.jsonl: {name!r} names a suite or case the pack does not hold")
        failures[dataset["id"]] = {name: _digest(record) for name, record in records.items()}

    memory: dict[str, dict[str, str]] = {}
    opaque = []
    for snapshot in manifest["memory_snapshots"]:
        root, mine = f"memory/{snapshot['id']}/", files["memory_snapshots"][snapshot["id"]]
        if snapshot["format"] != REMNIC_FORMAT:
            if "records" in snapshot:
                raise PackError(f"{root}: an opaque snapshot has no count of records")
            memory[snapshot["id"]] = dict(mine)
            opaque.append(snapshot["id"])
            continue
        if sorted(mine) != ["bundle.json", "manifest.json"]:
            raise PackError(f"{root}: a Remnic json export is manifest.json and bundle.json, nothing else")
        records = _parse_remnic(kept[f"{root}manifest.json"], kept[f"{root}bundle.json"], root)
        if snapshot.get("records") != len(records):
            raise PackError(f"{root}: the manifest gives another count of records")
        memory[snapshot["id"]] = records
    return Report(manifest, files, suites, baselines, failures, memory, unchecked, tuple(opaque))


def verify_pack(path: Path | str) -> Report:
    """The pack at `path`, a directory or a tar, or PackError."""
    return _check_contents(*_read_pack(Path(path)))


# ---- import ----------------------------------------------------------------------

def import_pack(path: Path | str, into: Path | str) -> Report:
    """Write the verified pack at `path` out as the directory `into`, which must not exist."""
    into = Path(into)
    if os.path.lexists(into):
        raise PackError(f"{into}: exists already")
    before = verify_pack(path)
    stage = Path(tempfile.mkdtemp(prefix=".upgrade-pack-", dir=into.parent))
    try:
        (stage / "pack").mkdir()
        _read_pack(Path(path), copy_to=stage / "pack")
        after = verify_pack(stage / "pack")
        if after.manifest != before.manifest:
            raise PackError(f"{path}: changed while it was read")
        if os.path.lexists(into):  # export does this too: `into` may appear while the pack is read
            raise PackError(f"{into}: exists already")
        os.rename(stage / "pack", into)
        return after
    finally:
        shutil.rmtree(stage, ignore_errors=True)


# ---- export ----------------------------------------------------------------------

_REQUEST = {
    "eval_suites": {"id", "version", "root", "cases"},
    "baselines": {"id", "suite", "results", "model", "frozen_at"},
    "failure_datasets": {"id", "records"},
    "memory_snapshots": {"id", "root", "format"},
}


def _check_request(request: Any) -> None:
    allowed = {"source_model", "target_model", "description", "created_at", *_REQUEST}
    if not isinstance(request, dict) or set(request) - allowed or "source_model" not in request:
        raise PackError(f"an export request is an object with source_model and any of {sorted(allowed)}")
    for key, needed in _REQUEST.items():
        items = request.get(key, [])
        if not isinstance(items, list):
            raise PackError(f"request {key}: not a list")
        for item in items:
            if not isinstance(item, dict) or set(item) - needed - {"description"} or needed - set(item):
                raise PackError(f"request {key}: each needs exactly {sorted(needed)}, and may have a description")
            if not isinstance(item["id"], str) or not _ID.fullmatch(item["id"]):
                raise PackError(f"request {key}: {item['id']!r} is not an id")
            for name in needed - {"model"}:
                if not isinstance(item[name], str) or not item[name]:
                    raise PackError(f"request {key} {item['id']!r}: {name} is not a string")


def _copy_in(source: Path, target: Path) -> list[Any]:
    """Copy one regular file; its SHA-256 and size as they were copied."""
    stream, _ = _open_regular(source)
    with stream:
        target.parent.mkdir(parents=True, exist_ok=True)
        digest, size = hashlib.sha256(), 0
        with open(target, "xb") as sink:
            while chunk := stream.read(_CHUNK):
                digest.update(chunk)
                size += len(chunk)
                sink.write(chunk)
    return [digest.hexdigest(), size]


def _source_files(root: Path) -> list[tuple[str, Path]]:
    if root.is_symlink() or not root.is_dir():
        raise PackError(f"{root}: not a directory")

    def unreadable(error: OSError) -> None:  # os.walk skips such a folder unless told otherwise
        raise PackError(f"{error.filename}: cannot be read ({error.strerror})")

    found = []
    for folder, folders, names in os.walk(root, onerror=unreadable, followlinks=False):
        for name in folders:
            if os.path.islink(os.path.join(folder, name)):
                raise PackError(f"{os.path.join(folder, name)}: a link; a pack holds regular files only")
        found.extend(((Path(folder) / name).relative_to(root).as_posix(), Path(folder) / name) for name in names)
    if not found:
        raise PackError(f"{root}: holds no file")
    return sorted(found)


def _write_tar(tree: Path, manifest: dict[str, Any], target: Path) -> None:
    with tarfile.open(target, "w", format=tarfile.PAX_FORMAT) as archive:
        for name in [MANIFEST, *(entry["path"] for entry in manifest["files"])]:
            member = tarfile.TarInfo(name)  # time 0, owner 0, no owner names, mode 0644
            member.size = (tree / name).stat().st_size
            with open(tree / name, "rb") as stream:
                archive.addfile(member, stream)


def export_pack(request: dict[str, Any], out: Path | str, base: Path | str = ".",
                created_at: str | None = None) -> Report:
    """Build the pack `request` describes at `out`: a tar when the name ends in .tar, else a directory.
    Paths in the request are relative to `base`. Nothing is left at `out` unless the result verifies."""
    out, base = Path(out), Path(base)
    _check_request(request)
    if os.path.lexists(out):
        raise PackError(f"{out}: exists already")
    stage = Path(tempfile.mkdtemp(prefix=".upgrade-pack-", dir=out.parent))
    try:
        tree = stage / "pack"
        tree.mkdir()
        entries: dict[str, list[Any]] = {}

        def put(source: Path, path: str) -> None:
            entries[_check_path(path, str(source))] = _copy_in(source, tree / path)

        def content(root: str) -> str:
            return _digest(sorted([path[len(root):], *entry] for path, entry in entries.items() if path.startswith(root)))

        def described(item: dict[str, Any], **fields: Any) -> dict[str, Any]:
            return {"id": item["id"], **({"description": item["description"]} if "description" in item else {}), **fields}

        manifest: dict[str, Any] = {
            "schema": SCHEMA,
            "created_at": created_at or request.get("created_at")
            or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source_model": request["source_model"],
            **{key: request[key] for key in ("target_model", "description") if key in request},
            **{key: [] for key in KINDS},
        }
        suite_digests: dict[str, str] = {}
        for item in request.get("eval_suites", []):
            root = f"evals/{item['id']}/"
            for name, source in _source_files(base / item["root"]):
                put(source, root + name)
            if root + _check_path(item["cases"], f"request eval_suites {item['id']!r} cases") not in entries:
                raise PackError(f"{base / item['root']}: no cases file {item['cases']!r}")
            cases = _parse_cases((tree / root / item["cases"]).read_bytes(), str(base / item["root"] / item["cases"]))
            suite_digests[item["id"]] = content(root)
            manifest["eval_suites"].append(described(
                item, version=item["version"], cases_path=item["cases"], cases=len(cases),
                case_ids_sha256=_digest(sorted(cases)), content_sha256=suite_digests[item["id"]]))
        for item in request.get("baselines", []):
            root = f"baselines/{item['id']}/"
            put(base / item["results"], root + "results.json")
            _, results = _parse_results((tree / root / "results.json").read_bytes(), str(base / item["results"]))
            if item["suite"] not in suite_digests:
                raise PackError(f"request baselines {item['id']!r}: its suite {item['suite']!r} is not in the request")
            manifest["baselines"].append(described(
                item, suite=item["suite"], suite_content_sha256=suite_digests[item["suite"]], model=item["model"],
                frozen_at=item["frozen_at"], cases=len(results), passed=sum(results.values()),
                content_sha256=content(root)))
        for item in request.get("failure_datasets", []):
            root = f"failures/{item['id']}/"
            put(base / item["records"], root + "records.jsonl")
            records = _parse_failures((tree / root / "records.jsonl").read_bytes(), str(base / item["records"]))
            manifest["failure_datasets"].append(described(
                item, records=len(records), record_ids_sha256=_digest(sorted(records)), content_sha256=content(root)))
        for item in request.get("memory_snapshots", []):
            root = f"memory/{item['id']}/"
            for name, source in _source_files(base / item["root"]):
                put(source, root + name)
            count = {}
            if item["format"] == REMNIC_FORMAT:
                if not {root + "manifest.json", root + "bundle.json"} <= set(entries):
                    raise PackError(f"{base / item['root']}: not a Remnic json export (manifest.json and bundle.json)")
                count = {"records": len(_parse_remnic((tree / root / "manifest.json").read_bytes(),
                                                      (tree / root / "bundle.json").read_bytes(), root))}
            manifest["memory_snapshots"].append(described(item, format=item["format"], **count, content_sha256=content(root)))
        manifest["files"] = [{"path": path, "sha256": entries[path][0], "bytes": entries[path][1]} for path in sorted(entries)]
        manifest["manifest_sha256"] = _digest(manifest)
        (tree / MANIFEST).write_bytes(
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8") + b"\n")
        built = tree
        if out.suffix == ".tar":
            built = stage / "pack.tar"
            _write_tar(tree, manifest, built)
        report = verify_pack(built)
        if os.path.lexists(out):
            raise PackError(f"{out}: exists already")
        os.rename(built, out)
        return report
    finally:
        shutil.rmtree(stage, ignore_errors=True)


# ---- diff ------------------------------------------------------------------------

_DERIVED = {"content_sha256", "case_ids_sha256", "record_ids_sha256", "suite_content_sha256", "cases", "passed",
            "records"}


def _keys(left: dict[str, Any], right: dict[str, Any], prefix: str) -> dict[str, list[str]]:
    out = {f"{prefix}_added": sorted(set(right) - set(left)), f"{prefix}_removed": sorted(set(left) - set(right)),
           f"{prefix}_changed": sorted(key for key in set(left) & set(right) if left[key] != right[key])}
    return {key: value for key, value in out.items() if value}


def diff_packs(left: Report, right: Report) -> dict[str, Any]:
    """What differs between two verified packs. `identical` is about what they hold, not when they were
    made. Baseline outcomes are comparable only with the same suite files and selected case catalog."""
    left_catalogs = {suite["id"]: suite["cases_path"] for suite in left.manifest["eval_suites"]}
    right_catalogs = {suite["id"]: suite["cases_path"] for suite in right.manifest["eval_suites"]}
    out: dict[str, Any] = {"same_manifest": left.manifest["manifest_sha256"] == right.manifest["manifest_sha256"]}
    for key in ("source_model", "target_model"):
        if left.manifest.get(key) != right.manifest.get(key):
            out[key] = [left.manifest.get(key), right.manifest.get(key)]
    for key in KINDS:
        ours = {component["id"]: component for component in left.manifest[key]}
        theirs = {component["id"]: component for component in right.manifest[key]}
        changed: dict[str, Any] = {}
        for name in sorted(set(ours) & set(theirs)):
            # The suite digest covers every file, but not which file its
            # manifest selects as the cases. Even byte-identical baseline
            # results can refer to different cases under the same IDs.
            catalog_changed = (key == "baselines"
                               and left_catalogs[ours[name]["suite"]] != right_catalogs[theirs[name]["suite"]])
            if ours[name] == theirs[name] and not catalog_changed:
                continue
            detail: dict[str, Any] = {field: [ours[name].get(field), theirs[name].get(field)]
                                      for field in sorted((set(ours[name]) | set(theirs[name])) - _DERIVED)
                                      if ours[name].get(field) != theirs[name].get(field)}
            if key == "eval_suites":
                detail |= _keys(left.suites[name], right.suites[name], "cases")
                detail |= _keys(left.files[key][name], right.files[key][name], "files")
            elif key == "baselines":
                (metrics_a, results_a), (metrics_b, results_b) = left.baselines[name], right.baselines[name]
                detail["comparable"] = (not catalog_changed
                                        and ours[name]["suite_content_sha256"] == theirs[name]["suite_content_sha256"])
                moved = {metric: [metrics_a.get(metric), metrics_b.get(metric)]
                         for metric in sorted(set(metrics_a) | set(metrics_b))
                         if metrics_a.get(metric) != metrics_b.get(metric)}
                if moved:
                    detail["metrics"] = moved
                if detail["comparable"]:
                    detail["passed"] = [ours[name]["passed"], theirs[name]["passed"]]
                    detail["regressions"] = sorted(case for case in results_a if results_a[case] and not results_b[case])
                    detail["fixes"] = sorted(case for case in results_a if not results_a[case] and results_b[case])
            elif key == "failure_datasets":
                detail |= _keys(left.failures[name], right.failures[name], "records")
            else:
                detail |= _keys(left.memory[name], right.memory[name], "records")
            changed[name] = detail
        section = {"added": sorted(set(theirs) - set(ours)), "removed": sorted(set(ours) - set(theirs)),
                   "changed": changed}
        if any(section.values()):
            out[key] = section
    out["identical"] = set(out) == {"same_manifest"}
    return out


# ---- replay: the frozen pass rates --------------------------------------------------

# Metric names this report derives from the per-case results itself. Where a frozen results.json
# records one of them, it must agree with those results, or the replay would not match what was
# frozen and the pack is refused.
REPLAY_METRICS = ("cases", "failed", "pass_rate", "passed")
_PASS_RATE_TOLERANCE = 1e-9


def replay_report(path: Path | str) -> dict[str, Any]:
    """The frozen pass rates of a completed swap, per eval and in aggregate, or PackError.

    The pack at `path`, a directory or a tar, is verified first. Every baseline then gives one entry
    of `evals` - its pass rate, recomputed from the frozen per-case results, with the failed cases
    named - and `aggregate` sums the entries over all baselines. The report holds no path of its own,
    so the same pack gives the same JSON however it is stored.
    """
    report = verify_pack(path)
    manifest = report.manifest
    if not manifest["baselines"]:
        raise PackError(f"{path}: the pack freezes no baseline, so there is no pass rate to replay")
    suite_of = {suite["id"]: suite for suite in manifest["eval_suites"]}
    evals: list[dict[str, Any]] = []
    total_cases = total_passed = 0
    for entry in sorted(manifest["baselines"], key=lambda item: item["id"]):
        root = f"baselines/{entry['id']}/"
        metrics, results = report.baselines[entry["id"]]
        cases, passed = len(results), sum(results.values())
        failed, rate = cases - passed, passed / cases
        derived = {"cases": cases, "passed": passed, "failed": failed, "pass_rate": rate}
        for name in REPLAY_METRICS:
            if name not in metrics:
                continue
            want, got = metrics[name], derived[name]
            alike = abs(want - got) <= _PASS_RATE_TOLERANCE if isinstance(got, float) else want == got
            if not alike:
                raise PackError(f"{root}results.json: metrics {name!r} = {want!r} is not what the frozen results "
                                f"give ({got!r}); the replay would not match the frozen eval results")
        suite = suite_of[entry["suite"]]
        evals.append({"eval": entry["id"], "suite": entry["suite"], "suite_version": suite["version"],
                      "model": entry["model"], "frozen_at": entry["frozen_at"], "cases": cases,
                      "passed": passed, "failed": failed, "pass_rate": rate, "metrics": dict(metrics),
                      "failed_cases": sorted(case for case, ok in results.items() if not ok)})
        total_cases, total_passed = total_cases + cases, total_passed + passed
    out: dict[str, Any] = {
        "schema": REPLAY_SCHEMA, "manifest_sha256": manifest["manifest_sha256"],
        "created_at": manifest["created_at"], "source_model": manifest["source_model"],
        "evals": evals,
        "aggregate": {"evals": len(evals), "suites": len({item["suite"] for item in evals}),
                      "cases": total_cases, "passed": total_passed, "failed": total_cases - total_passed,
                      "pass_rate": total_passed / total_cases},
    }
    if "target_model" in manifest:
        out["target_model"] = manifest["target_model"]
    if manifest.get("description"):
        out["description"] = manifest["description"]
    return out


def _replay_json(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2, sort_keys=True) + "\n"


def _replay_summary(path: str, report: dict[str, Any]) -> None:
    source, aggregate = report["source_model"], report["aggregate"]
    print(f"replay: {path}")
    print(f"  {report['schema']}, manifest sha256 {report['manifest_sha256']}")
    print(f"  source model {source['id']} @ {source['revision']}, {aggregate['evals']} evals on "
          f"{aggregate['suites']} suites")
    for item in report["evals"]:
        model = item["model"]
        print(f"  {item['eval']}: suite {item['suite']} {item['suite_version']}, "
              f"model {model['id']} @ {model['revision']}, frozen {item['frozen_at']}")
        print(f"    {item['passed']}/{item['cases']} passed, pass rate {item['pass_rate']:.6f}"
              + (f"; failed: {', '.join(item['failed_cases'])}" if item["failed_cases"] else ""))
    print(f"  aggregate: {aggregate['passed']}/{aggregate['cases']} cases over {aggregate['evals']} evals, "
          f"pass rate {aggregate['pass_rate']:.6f}")


def _print_replay(path: str, report: dict[str, Any], out: str | None, summary: bool) -> None:
    if out:
        target = Path(out)
        if os.path.lexists(target):
            raise PackError(f"{target}: exists already")
        target.write_text(_replay_json(report), encoding="utf-8")
    if out or summary:
        _replay_summary(path, report)
    else:
        sys.stdout.write(_replay_json(report))


# ---- command line ------------------------------------------------------------------

def _print_report(path: str, report: Report, as_json: bool) -> None:
    summary = report.summary()
    if as_json:
        print(json.dumps(summary, indent=2, sort_keys=True))
        return
    model = summary["source_model"]
    print(f"verified: {path}")
    print(f"  {summary['schema']}, manifest sha256 {summary['manifest_sha256']}")
    print(f"  source model {model['id']} @ {model['revision']}, {summary['files']} files, {summary['bytes']} bytes")
    print(f"  {len(summary['eval_suites'])} eval suites ({sum(summary['eval_suites'].values())} cases), "
          f"{len(summary['baselines'])} baselines, "
          f"{len(summary['failure_datasets'])} failure datasets ({sum(summary['failure_datasets'].values())} records), "
          f"{len(summary['memory_snapshots'])} memory snapshots")
    unchecked = summary["not_checked"]
    if unchecked["provenance_outside_the_pack"] or unchecked["opaque_snapshots"]:
        print(f"  not checked: {unchecked['provenance_outside_the_pack']} provenance digests of sources outside "
              f"the pack; opaque snapshots {unchecked['opaque_snapshots']}")


def _run(arguments: argparse.Namespace) -> int:
    if arguments.command == "verify":
        _print_report(arguments.pack, verify_pack(arguments.pack), arguments.json)
    elif arguments.command == "export":
        request_path = Path(arguments.request)
        request = _loads(request_path.read_bytes(), str(request_path))
        report = export_pack(request, arguments.out, base=arguments.base or request_path.parent,
                             created_at=arguments.created_at)
        _print_report(arguments.out, report, arguments.json)
    elif arguments.command == "import":
        _print_report(arguments.into, import_pack(arguments.pack, arguments.into), arguments.json)
    elif arguments.command == "replay":
        _print_replay(arguments.pack, replay_report(arguments.pack), arguments.out, arguments.summary)
    else:
        difference = diff_packs(verify_pack(arguments.left), verify_pack(arguments.right))
        print(json.dumps(difference, indent=None if arguments.json else 2, sort_keys=True))
        return EXIT_OK if difference["identical"] else EXIT_DIFFERENT
    return EXIT_OK


def _guarded(arguments: argparse.Namespace) -> int:
    """Anything that goes wrong is a refusal: exit 1, and the reason on stderr."""
    try:
        return _run(arguments)
    except PackError as error:
        print(f"REFUSED: {error}", file=sys.stderr)
    except Exception as error:  # noqa: BLE001 - an error this module did not foresee must not read as a pass
        print(f"REFUSED: {type(error).__name__}: {error}", file=sys.stderr)
    return EXIT_REFUSED


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="selfforge.upgrade_pack", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify", help="check a pack; exit 1 unless everything matches")
    verify.add_argument("pack")
    export = commands.add_parser("export", help="build a pack from a request")
    export.add_argument("--request", required=True, help="JSON: source_model, eval_suites, baselines, "
                        "failure_datasets, memory_snapshots")
    export.add_argument("--out", required=True, help="a .tar, or a directory; must not exist")
    export.add_argument("--base", help="what the paths of the request are relative to (default: its directory)")
    export.add_argument("--created-at", help="UTC, as 2026-12-24T20:00:00Z (default: now)")
    importer = commands.add_parser("import", help="verify a pack and write it out as a directory")
    importer.add_argument("pack")
    importer.add_argument("--into", required=True, help="the directory to write; must not exist")
    diff = commands.add_parser("diff", help="what differs between two packs; exit 3 when they differ")
    diff.add_argument("left")
    diff.add_argument("right")
    replay = commands.add_parser("replay", help="the frozen pass rates of a pack, as JSON; "
                                 "exit 1 when a recorded metric disagrees with them")
    replay.add_argument("pack")
    replay.add_argument("--out", help="write the JSON report to this file; must not exist")
    replay.add_argument("--summary", action="store_true", help="print a summary, not the JSON")
    for command in (verify, export, importer, diff):
        command.add_argument("--json", action="store_true", help="print JSON")
    return _guarded(parser.parse_args(argv))


def replay_main(argv: list[str] | None = None) -> int:
    """scripts/replay_upgrade_pack.py: the frozen pass rates of a completed swap, as JSON."""
    parser = argparse.ArgumentParser(prog="replay_upgrade_pack", description="Replay the frozen eval "
                                     "results of a BaseModelUpgradePack: per-eval and aggregate pass rates "
                                     "as JSON. Exit 0: the report matches the frozen results. 1: refused, "
                                     "with the reason on stderr. 2: wrong arguments.")
    parser.add_argument("pack", help="a pack: a directory, or a .tar")
    parser.add_argument("--out", help="write the JSON report to this file; must not exist")
    parser.add_argument("--summary", action="store_true", help="print a summary, not the JSON")
    arguments = parser.parse_args(argv)
    arguments.command = "replay"
    return _guarded(arguments)


def verify_main(argv: list[str] | None = None) -> int:
    """scripts/verify_upgrade_pack.py: exit 0 only for a pack that verifies."""
    parser = argparse.ArgumentParser(prog="verify_upgrade_pack", description="Check a BaseModelUpgradePack. "
                                     "Exit 0: every check passed. 1: refused, with the reason on stderr.")
    parser.add_argument("pack", help="a pack: a directory, or a .tar")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    arguments = parser.parse_args(argv)
    arguments.command = "verify"
    return _guarded(arguments)


if __name__ == "__main__":
    raise SystemExit(main())
