#!/usr/bin/env python3
"""Graft changed tensors into a GGUF in place of a re-download, and check a model cache before a retrain (WB #338).

A publisher replaces a few tensors of a large GGUF (the case this was written for: ``blk.40.*`` of a 36 GB
Qwen4 file, 594 MB of tensors). Every machine that holds the old file would download all of it again. This
makes a small patch, on one machine that has both files or from the old file and a download of the changed
tensors alone, and applies it everywhere else.

    fetch-patch make the patch from the cached old file and the published release: only the selected tensors
                are downloaded, by byte range. Refused unless old + patch hashes to the published file.
    make-patch  compare the old and the new file, and write the selected tensors of the new one as a small
                GGUF with a manifest. Refused unless the two files are the same outside those tensors, so
                that old + patch is the new file to the byte.
    graft       write old + patch to a temporary file beside the target, flush it to the disk, read it back
                and compare its SHA-256 with the new file's, then put it in the target's place in one rename.
                Any failure leaves the target as it was.
    check       say whether cached files are the new ones, before a retrain reads them.

What ``graft`` does, in order. Nothing before step 6 writes to the target or gives its name to another file.

    1. The patch's own tensors are hashed against its manifest.
    2. The directory is locked against a second graft, and the temporary file of a graft that died is removed.
       The target's selected tensors are hashed: already the new ones (nothing to do), the old ones (go on), or
       neither (refused).
    3. The hard link of a graft that died is removed, and free space for one more copy of the file is checked.
       The target gets a second name and loses it again: where it cannot have one (exFAT, or a file of another
       user that this one may not write), step 6 could not make its link, and the graft is refused here.
    4. The temporary file is written: the target's bytes, with the patch's bytes at the selected tensors'
       offsets. The bytes read must hash to the manifest's old file and the bytes written to its new file.
    5. The temporary file is flushed (F_FULLFSYNC where there is one) and read back from the file system;
       it must hash to the new file again.
    6. A hard link to the old file is made beside it, the temporary file is renamed over the target, and the
       directory is flushed. A program that has the old file open keeps reading the old file.
    7. The file now at the target must be the one that was verified, and its selected tensors the new ones.
       If not, the hard link is renamed back over the target.
    8. The hard link is removed (``--keep-backup`` keeps it as ``NAME.pre-graft``) and ``NAME.graft.json``
       records what was done.

``graft --dry-run`` does steps 1 to 4 without the temporary file: it reads the target once and hashes what
step 4 would read and write, so a target that differs from the old file outside the selected tensors is
refused by the dry run and not after the write. It removes nothing and does not try the second name.

Limits. A graft keeps every offset: a tensor that changed type, shape or size, or a changed header, cannot
be grafted, and ``make-patch`` refuses to make such a patch. The temporary file needs as much free space as
the model. One file at a time: for a split model, make and apply a patch for each shard that changed.
The lock is ``flock`` on the directory, so this runs on Linux and macOS and not on Windows.

``check`` uses two kinds of evidence. With ``--release`` it hashes each whole file and looks the hash up in a
table of the published files, which also covers the shards an update did not change. With ``--manifest`` it
hashes the selected tensors of each file. Either settles it: new, old, or neither. Without them, or for a file
the manifest does not describe, it has only the file's modification time. A GGUF is told by its name or by its
first four bytes, so a blob of the hub cache, which is named by its hash, is read like any other. A file last written before
``--cutoff`` (2026-12-07 UTC by default) cannot be a file published after it. A file written later proves
nothing, because a copy of an old file is new on disk; it passes only with ``--date-only``.

Exit status, all four commands: 0 done, or the cache may be used; 1 refused, the reason printed and the
target unchanged; 2 bad input.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import fcntl
import fnmatch
import hashlib
import http.client
import json
import os
import re
import stat
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterator

SCHEMA = "selfforge-gguf-graft/1"
RELEASE_SCHEMA = "selfforge-gguf-release/1"
DEFAULT_RELEASE = Path(__file__).resolve().parent.parent / "configs" / "qwen4-35b-a3b-gguf-mtp-update.json"
HUB = "https://huggingface.co"
TRIES = 5  # in a row without a byte received
RETRY_WAIT = 2.0  # seconds, times the number of failures in a row
MERGE_GAP = 64 << 10  # tensors no further apart than this are downloaded in one request
MANIFEST_KEY = "selfforge.graft.manifest"
DEFAULT_SELECT = ("blk.40.*",)
DEFAULT_CUTOFF = "2026-12-07"
DEFAULT_GLOBS = ("*.gguf",)
BACKUP_SUFFIX = ".pre-graft"
RECEIPT_SUFFIX = ".graft.json"
CHUNK = 8 << 20
SPACE_MARGIN = 64 << 20  # room left on the volume beyond the temporary file
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_COMMIT = re.compile(r"[0-9a-f]{40}\Z")
_SPLIT = re.compile(r"(.+-)\d{5}(-of-(\d{5})\.gguf)\Z")
_REPO = re.compile(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*")
_LAYOUT = ("name", "type", "shape", "n_bytes", "offset")


class Refused(Exception):
    """The request is understood and will not be done. The target is as it was."""


class BadInput(Exception):
    """A file that cannot be read or parsed, or an argument that makes no sense."""


class RollbackFailed(Exception):
    """The graft failed after the rename and the rollback could not be completed durably."""


@dataclass
class Gguf:
    path: Path
    size: int
    data_offset: int
    arch: str
    manifest_text: str | None
    tensors: list[dict[str, Any]]  # name, type, shape, n_bytes, offset (from the start of the file), by offset


def _open_reader(path: Path):
    try:
        from gguf import GGUFReader
    except ImportError:
        raise BadInput("the gguf package is needed to read a GGUF file (pip install gguf)") from None
    try:
        return GGUFReader(str(path))
    except Exception as e:  # noqa: BLE001  (the reader raises whatever numpy raises on a damaged file)
        raise BadInput(f"{path}: not a GGUF file that can be read ({type(e).__name__}: {e})") from None


def read_gguf(path: Path) -> Gguf:
    """The tensor table of a GGUF file. Every tensor must lie inside the file and overlap no other."""
    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError as e:
        raise BadInput(f"{path}: {e.strerror}") from None
    reader = _open_reader(path)
    tensors = sorted(({"name": str(t.name), "type": t.tensor_type.name, "shape": [int(d) for d in t.shape],
                       "n_bytes": int(t.n_bytes), "offset": int(t.data_offset)} for t in reader.tensors),
                     key=lambda t: (t["offset"], t["n_bytes"]))
    data_offset = int(reader.data_offset)
    end = data_offset
    for t in tensors:
        if t["offset"] < end or t["offset"] + t["n_bytes"] > size:
            raise BadInput(f"{path}: tensor {t['name']} at {t['offset']}+{t['n_bytes']} overlaps another "
                           f"or runs past the end of the file ({size} bytes)")
        end = t["offset"] + t["n_bytes"]
    if len({t["name"] for t in tensors}) != len(tensors):
        raise BadInput(f"{path}: two tensors have the same name")

    def text(key: str) -> str | None:
        field = reader.fields.get(key)
        try:
            return None if field is None else str(field.contents())
        except UnicodeDecodeError:
            raise BadInput(f"{path}: the text of {key} is not UTF-8") from None

    return Gguf(path, size, data_offset, text("general.architecture") or "unknown", text(MANIFEST_KEY), tensors)


# ---- bytes and hashes -----------------------------------------------------------------------------------------------
def _chunks(fh: BinaryIO, offset: int, n_bytes: int, what: str) -> Iterator[bytes]:
    fh.seek(offset)
    left = n_bytes
    while left:
        block = fh.read(min(CHUNK, left))
        if not block:
            raise Refused(f"{what}: the file ended {left} bytes early; it changed while it was read")
        left -= len(block)
        yield block


def hash_range(path: Path, offset: int, n_bytes: int) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in _chunks(fh, offset, n_bytes, str(path)):
            digest.update(block)
    return digest.hexdigest()


def hash_file(path: Path) -> str:
    return hash_range(path, 0, os.stat(path).st_size)


def _fsync(fd: int) -> None:
    """Flush to the disk itself. On macOS fsync stops at the drive's cache; F_FULLFSYNC does not."""
    full = getattr(fcntl, "F_FULLFSYNC", None)
    if full is not None:
        try:
            fcntl.fcntl(fd, full)
            return
        except OSError:
            pass  # a file system without it
    os.fsync(fd)


def _fsync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        _fsync(fd)
    finally:
        os.close(fd)


def _free_bytes(directory: Path) -> int:
    usage = os.statvfs(directory)
    return usage.f_bavail * usage.f_frsize


@contextlib.contextmanager
def _stage_output(path: Path) -> Iterator[Path]:
    """Own a unique sibling before opening it with either writer."""
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    with tmp.open("xb"):
        pass
    try:
        yield tmp
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink()


def _write_atomic(path: Path, data: bytes) -> None:
    with _stage_output(path) as tmp:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            _fsync(fh.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)


# ---- the manifest ---------------------------------------------------------------------------------------------------
def validate_manifest(manifest: Any, source: str) -> dict[str, Any]:
    """A manifest of this schema with every field `graft` and `check` read, or BadInput."""
    def bad(why: str) -> BadInput:
        return BadInput(f"{source}: not a graft manifest ({why})")

    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise bad(f"schema is not {SCHEMA}")
    for side in ("base", "result"):
        entry = manifest.get(side)
        if not isinstance(entry, dict) or type(entry.get("size")) is not int or entry["size"] <= 0 \
                or not isinstance(entry.get("sha256"), str) or not _SHA.match(entry["sha256"]):
            raise bad(f"{side} needs a size and a sha256")
    if manifest["base"]["size"] != manifest["result"]["size"]:
        raise bad("base and result differ in size")
    tensors = manifest.get("tensors")
    if not isinstance(tensors, list) or not tensors:
        raise bad("no tensors")
    for t in tensors:
        ok = (isinstance(t, dict) and isinstance(t.get("name"), str) and isinstance(t.get("type"), str)
              and isinstance(t.get("shape"), list) and all(type(d) is int for d in t["shape"])
              and type(t.get("n_bytes")) is int and t["n_bytes"] > 0 and type(t.get("offset")) is int and t["offset"] > 0
              and all(isinstance(t.get(k), str) and _SHA.match(t[k]) for k in ("old_sha256", "new_sha256")))
        if not ok:
            raise bad(f"tensor entry {t.get('name') if isinstance(t, dict) else repr(t)} is incomplete")
        if t["offset"] + t["n_bytes"] > manifest["base"]["size"]:
            raise bad(f"tensor {t['name']} runs past the end of the file")
    if len({t["name"] for t in tensors}) != len(tensors):
        raise bad("a tensor is listed twice")
    # make-patch and fetch-patch refuse to write such a patch. One written by hand would make `check` call the old
    # file the new one: its tensors hash to the "new" ones of the manifest.
    if manifest["base"]["sha256"] == manifest["result"]["sha256"] or all(t["old_sha256"] == t["new_sha256"] for t in tensors):
        raise bad("it changes nothing: the old and the new file are the same")
    return manifest


def load_manifest(path: Path) -> dict[str, Any]:
    """The manifest in a patch GGUF, or in the JSON file written beside it."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8") if path.suffix == ".json" else read_gguf(path).manifest_text
        if text is None:
            raise BadInput(f"{path}: no {MANIFEST_KEY} in this GGUF; it was not written by make-patch")
        manifest = json.loads(text)
    except OSError as e:
        raise BadInput(f"{path}: {e.strerror}") from None
    except (ValueError, RecursionError) as e:  # not JSON, not UTF-8, or nested too deep to read
        raise BadInput(f"{path}: the manifest is not JSON ({e})") from None
    return validate_manifest(manifest, str(path))


def load_release(path: Path = DEFAULT_RELEASE) -> dict[str, Any]:
    """The table of a published update: each file's size and SHA-256 before and after it."""
    def bad(why: str) -> BadInput:
        return BadInput(f"{path}: not a release table ({why})")

    try:
        release = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as e:
        raise BadInput(f"{path}: {e.strerror}") from None
    except (ValueError, RecursionError) as e:
        raise bad(f"not JSON: {e}") from None
    if not isinstance(release, dict) or release.get("schema") != RELEASE_SCHEMA:
        raise bad(f"schema is not {RELEASE_SCHEMA}")
    if not isinstance(release.get("repo"), str) or not _REPO.fullmatch(release["repo"]):
        raise bad("repo is not ORG/NAME")
    if not all(isinstance(release.get(k), str) and _COMMIT.match(release[k]) for k in ("old_revision", "new_revision")):
        raise bad("old_revision and new_revision must be full commit hashes")
    globs, files = release.get("select"), release.get("files")
    if not isinstance(globs, list) or not globs or not all(isinstance(p, str) for p in globs):
        raise bad("select needs tensor names")
    if not isinstance(files, list) or not files:
        raise bad("no files")
    for f in files:
        if not (isinstance(f, dict) and isinstance(f.get("path"), str) and type(f.get("size")) is int and f["size"] > 0
                and all(isinstance(f.get(k), str) and _SHA.match(f[k]) for k in ("old_sha256", "new_sha256"))):
            raise bad(f"file entry {f.get('path') if isinstance(f, dict) else repr(f)} is incomplete")
    if len({Path(f["path"]).name for f in files}) != len(files):
        raise bad("two files have the same name")
    return release


def release_state(path: Path, release: dict[str, Any]) -> tuple[str, str]:
    """What a file is to a published update, by the hash of all of it: ("post" | "pre" | "unknown", why)."""
    digest = hash_file(path)
    for f in release["files"]:
        if digest == f["new_sha256"]:
            same = ", which the update did not change" if digest == f["old_sha256"] else ""
            return "post", f"the whole file is the published {f['path']}{same} (sha256 {digest[:16]}…)"
    for f in release["files"]:
        if digest == f["old_sha256"]:
            return "pre", f"the whole file is {f['path']} from before the update (sha256 {digest[:16]}…)"
    return "unknown", f"no file of {release['repo']} before or after the update has its sha256 ({digest[:16]}…)"


def tensor_state(path: Path, manifest: dict[str, Any]) -> tuple[str, str]:
    """What the manifest's tensors are in this file: ("post" | "pre" | "unknown" | "other", why).

    "other" is a file the manifest does not describe (another size or another layout). "unknown" is a file
    it does describe whose tensors are neither all the old ones nor all the new ones."""
    gguf = read_gguf(path)
    if gguf.size != manifest["base"]["size"]:
        return "other", f"{gguf.size} bytes, the manifest's file is {manifest['base']['size']}"
    table = {t["name"]: t for t in gguf.tensors}
    for want in manifest["tensors"]:
        have = table.get(want["name"])
        if have is None:
            return "other", f"no tensor {want['name']}"
        if any(have[k] != want[k] for k in _LAYOUT):
            return "other", f"tensor {want['name']} is {have['type']} {have['shape']} at {have['offset']}, " \
                            f"the manifest's is {want['type']} {want['shape']} at {want['offset']}"
    old = new = True
    odd = ""
    for want in manifest["tensors"]:
        digest = hash_range(path, want["offset"], want["n_bytes"])
        old, new = old and digest == want["old_sha256"], new and digest == want["new_sha256"]
        if digest not in (want["old_sha256"], want["new_sha256"]) and not odd:
            odd = f"tensor {want['name']} is neither the old nor the new one (sha256 {digest[:16]}…)"
    if new:
        return "post", f"{len(manifest['tensors'])} tensors are the new ones"
    if old:
        return "pre", f"{len(manifest['tensors'])} tensors are the old ones"
    return "unknown", odd or "some tensors are the old ones and some the new ones"


# ---- make-patch -----------------------------------------------------------------------------------------------------
def select(tensors: list[dict[str, Any]], patterns: tuple[str, ...]) -> list[dict[str, Any]]:
    return [t for t in tensors if any(fnmatch.fnmatchcase(t["name"], p) for p in patterns)]


def _regions(gguf: Gguf) -> Iterator[tuple[int, int, str, dict[str, Any] | None]]:
    """The whole file as (offset, n_bytes, label, tensor or None): the header, each tensor, the bytes between."""
    at = 0
    for t in gguf.tensors:
        if t["offset"] > at:
            yield at, t["offset"] - at, "the header" if at == 0 else f"the padding before {t['name']}", None
        yield t["offset"], t["n_bytes"], t["name"], t
        at = t["offset"] + t["n_bytes"]
    if gguf.size > at:
        yield at, gguf.size - at, "the bytes after the last tensor", None


def _refuse_overwrite(out: Path, *inputs: Path) -> None:
    """Neither the patch nor the manifest that is written beside it as OUT.json may take the place of an input."""
    for written, what in ((out, f"--out {out}"), (Path(str(out) + ".json"), f"{out}.json, the manifest beside --out,")):
        for path in inputs:
            if written.exists() and path.exists() and os.path.samefile(written, path):
                raise BadInput(f"{what} is {path}, which the patch is made from")


def _write_patch(out: Path, arch: str, reader: Any, data: Callable[[Any], Any], base: dict[str, Any],
                 result: dict[str, Any], entries: list[dict[str, Any]], patterns: tuple[str, ...]) -> dict[str, Any]:
    """Write `entries` as a patch GGUF, each laid out as in `reader` with the array `data(tensor)` as its bytes."""
    manifest = validate_manifest({
        "schema": SCHEMA,
        "select": list(patterns),
        "made": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base": base,
        "result": result,
        "tensors": entries,
    }, "make-patch")

    from gguf import GGUFWriter
    by_name = {str(t.name): t for t in reader.tensors}
    with _stage_output(out) as tmp:
        writer = GGUFWriter(str(tmp), arch, endianess=reader.endianess)
        writer.add_string(MANIFEST_KEY, json.dumps(manifest, sort_keys=True))
        for entry in entries:
            t = by_name[entry["name"]]
            writer.add_tensor_info(entry["name"], t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        for entry in entries:
            writer.write_tensor_data(data(by_name[entry["name"]]))
        writer.close()
        _patch_plan(manifest, tmp)  # what was written is read back and hashed before it gets its name
        with open(tmp, "rb") as fh:
            _fsync(fh.fileno())
        os.replace(tmp, out)
        _fsync_dir(out.parent)
    _write_atomic(Path(str(out) + ".json"), (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode())
    return manifest


def make_patch(old: Path, new: Path, out: Path, patterns: tuple[str, ...] = DEFAULT_SELECT) -> dict[str, Any]:
    """Write the selected tensors of `new` to `out` with a manifest, and the manifest to `out`.json.

    Refused unless `old` with those tensors replaced is `new` to the byte."""
    old, new, out = Path(old), Path(new), Path(out)
    _refuse_overwrite(out, old, new)
    a, b = read_gguf(old), read_gguf(new)
    if a.size != b.size:
        raise Refused(f"{old} is {a.size} bytes and {new} is {b.size}: a graft keeps every offset, "
                      f"so the two files must be the same size")
    if a.tensors != b.tensors:
        names_a, names_b = [t["name"] for t in a.tensors], [t["name"] for t in b.tensors]
        first = next((x["name"] for x, y in zip(a.tensors, b.tensors) if x != y), None) \
            if names_a == names_b else next(iter(sorted(set(names_a) ^ set(names_b))), None)
        raise Refused(f"the tensor tables differ (first at {first}): a graft cannot move, resize or retype a tensor")
    chosen = select(a.tensors, patterns)
    if not chosen:
        raise Refused(f"no tensor in {old} matches {' '.join(patterns)}")
    chosen_names = {t["name"] for t in chosen}

    whole_old, whole_new = hashlib.sha256(), hashlib.sha256()
    entries, outside = [], []
    with open(old, "rb") as fa, open(new, "rb") as fb:
        for offset, n_bytes, label, tensor in _regions(a):
            mine = tensor is not None and tensor["name"] in chosen_names
            part_old, part_new, same = hashlib.sha256(), hashlib.sha256(), True
            for x, y in zip(_chunks(fa, offset, n_bytes, str(old)), _chunks(fb, offset, n_bytes, str(new)), strict=True):
                whole_old.update(x)
                whole_new.update(y)
                same = same and x == y
                if mine:
                    part_old.update(x)
                    part_new.update(y)
            if mine:
                entries.append({**tensor, "old_sha256": part_old.hexdigest(), "new_sha256": part_new.hexdigest()})
            elif not same:
                outside.append(label)
    if outside:
        more = f" and {len(outside) - 8} more" if len(outside) > 8 else ""
        raise Refused(f"the files also differ outside {' '.join(patterns)}: {', '.join(outside[:8])}{more}. "
                      f"A patch of the selected tensors would not make the new file; widen --tensors, "
                      f"or download the new file where the header changed")
    if all(e["old_sha256"] == e["new_sha256"] for e in entries):
        raise Refused(f"the tensors matching {' '.join(patterns)} are the same in both files: nothing to graft")

    return _write_patch(out, b.arch, _open_reader(new), lambda t: t.data,
                        {"name": old.name, "size": a.size, "sha256": whole_old.hexdigest()},
                        {"name": new.name, "size": b.size, "sha256": whole_new.hexdigest()}, entries, patterns)


# ---- fetch-patch ----------------------------------------------------------------------------------------------------
def _remote_chunks(url: str, offset: int, n_bytes: int, size: int) -> Iterator[bytes]:
    """`n_bytes` from `offset` of the `size`-byte file at `url`. A dropped connection goes on where it stopped.

    No credentials are sent: the release is public, and a redirect would carry them to another host."""
    end, failures = offset + n_bytes, 0
    while offset < end:
        want = f"bytes {offset}-{end - 1}/{size}"
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-{end - 1}"})
            with urllib.request.urlopen(request, timeout=60) as response:
                got = response.headers.get("Content-Range")
                if response.status != 206 or got != want:
                    raise Refused(f"{url}: asked for {want}, the server answered {response.status} {got}")
                while offset < end:
                    block = response.read(min(CHUNK, end - offset))
                    if not block:
                        raise ConnectionError("the connection closed early")
                    offset, failures = offset + len(block), 0
                    yield block
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code not in (408, 429):
                raise Refused(f"{url}: {e.code} {e.reason}") from None
            why: Exception = e
        except (OSError, http.client.HTTPException) as e:
            why = e
        else:
            return
        failures += 1
        if failures == TRIES:
            raise OSError(f"{url}: {why} ({TRIES} tries)")
        time.sleep(RETRY_WAIT * failures)


def fetch_patch(target: Path, out: Path, release: dict[str, Any], *, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Write the patch that brings `target` to the published release, downloading only the release's tensors.

    `target` is read and never written. Refused unless it is the file from before the update to the byte, and
    the same file with the downloaded tensors is the published one to the byte."""
    target, out = Path(target), Path(out)
    entry = next((f for f in release["files"] if Path(f["path"]).name == target.name), None)
    if entry is None:
        raise BadInput(f"{target.name} is not the name of a file of {release['repo']} in the release table")
    if entry["old_sha256"] == entry["new_sha256"]:
        raise Refused(f"the update did not change {entry['path']}: nothing to graft")
    _refuse_overwrite(out, target)
    old = read_gguf(target)
    if old.size != entry["size"]:
        raise Refused(f"{target} is {old.size} bytes, {entry['path']} is {entry['size']}: download it again")
    patterns = tuple(release["select"])
    chosen = select(old.tensors, patterns)
    if not chosen:
        raise Refused(f"no tensor in {target} matches {' '.join(patterns)}")
    first, names = chosen[0]["offset"], {t["name"] for t in chosen}
    changed = sum(t["n_bytes"] for t in chosen)
    need, free = 2 * changed + SPACE_MARGIN, _free_bytes(out.parent)
    if free < need:
        raise Refused(f"{out.parent} has {free} bytes free and the download and the patch need {need}")

    log(f"hashing {target} ({old.size} bytes)")
    whole = head = hashlib.sha256()
    entries = []
    with open(target, "rb") as fh:
        for offset, n_bytes, _, tensor in _regions(old):
            if offset == first:
                head = whole.copy()  # everything before the first tensor that changes, for the second hash below
            mine = tensor is not None and tensor["name"] in names
            part = hashlib.sha256()
            for block in _chunks(fh, offset, n_bytes, str(target)):
                whole.update(block)
                if mine:
                    part.update(block)
            if mine:
                entries.append({**tensor, "old_sha256": part.hexdigest()})
    if whole.hexdigest() == entry["new_sha256"]:
        raise Refused(f"{target} is already the published file: nothing to fetch")
    if whole.hexdigest() != entry["old_sha256"]:
        raise Refused(f"{target} is not {entry['path']} from before the update (sha256 {whole.hexdigest()[:16]}…, "
                      f"wanted {entry['old_sha256'][:16]}…): a patch cannot repair it, download it again")

    url = f"{HUB}/{release['repo']}/resolve/{release['new_revision']}/{urllib.parse.quote(entry['path'])}"
    log(f"downloading {len(chosen)} tensors ({changed} bytes) of {url}")
    with tempfile.TemporaryFile(dir=out.parent) as spool:  # it has no name, so a fetch that is killed leaves nothing
        # One request for tensors that lie side by side. The padding between two of them is fetched and not used.
        runs: list[list[int]] = []  # [start, end] in the published file
        where = {}  # tensor name -> its offset in the spool
        fetched = 0
        for t in chosen:
            if not runs or t["offset"] - runs[-1][1] > MERGE_GAP:
                fetched += runs[-1][1] - runs[-1][0] if runs else 0
                runs.append([t["offset"], t["offset"]])
            where[t["name"]] = fetched + t["offset"] - runs[-1][0]
            runs[-1][1] = t["offset"] + t["n_bytes"]
        for start, end in runs:
            for block in _remote_chunks(url, start, end - start, old.size):
                spool.write(block)
        spool.flush()

        result = head
        new_sha = {}
        with open(target, "rb") as fh:
            for offset, n_bytes, _, tensor in _regions(old):
                if offset < first:
                    continue
                if tensor is None or tensor["name"] not in names:
                    for block in _chunks(fh, offset, n_bytes, str(target)):
                        result.update(block)
                    continue
                part = hashlib.sha256()
                for block in _chunks(spool, where[tensor["name"]], n_bytes, "the download"):
                    result.update(block)
                    part.update(block)
                new_sha[tensor["name"]] = part.hexdigest()
        if result.hexdigest() != entry["new_sha256"]:
            raise Refused(f"{target} with the downloaded tensors is not the published file (sha256 "
                          f"{result.hexdigest()[:16]}…, wanted {entry['new_sha256'][:16]}…): the download is damaged, "
                          f"or the update changed more than {' '.join(patterns)}. No patch was written")

        import numpy as np
        return _write_patch(
            out, old.arch, _open_reader(target),
            lambda t: np.memmap(spool, dtype=t.data.dtype, mode="r", offset=where[str(t.name)], shape=t.data.shape),
            {"name": target.name, "size": old.size, "sha256": entry["old_sha256"]},
            {"name": target.name, "size": old.size, "sha256": entry["new_sha256"], "url": url},
            [{**e, "new_sha256": new_sha[e["name"]]} for e in entries], patterns)


# ---- graft ----------------------------------------------------------------------------------------------------------
def _patch_plan(manifest: dict[str, Any], patch: Path) -> list[tuple[int, int, int, str]]:
    """(offset in the target, n_bytes, offset in the patch, name) by target offset, once the patch's own bytes
    hash to the manifest's new tensors."""
    table = {t["name"]: t for t in read_gguf(patch).tensors}
    plan = []
    for want in manifest["tensors"]:
        have = table.get(want["name"])
        if have is None:
            raise Refused(f"{patch}: the patch has no tensor {want['name']}")
        if any(have[k] != want[k] for k in ("type", "shape", "n_bytes")):
            raise Refused(f"{patch}: tensor {want['name']} is {have['type']} {have['shape']}, "
                          f"the manifest says {want['type']} {want['shape']}")
        digest = hash_range(patch, have["offset"], have["n_bytes"])
        if digest != want["new_sha256"]:
            raise Refused(f"{patch}: tensor {want['name']} does not hash to the manifest's "
                          f"(sha256 {digest[:16]}…, wanted {want['new_sha256'][:16]}…): the patch is damaged")
        plan.append((want["offset"], want["n_bytes"], have["offset"], want["name"]))
    plan.sort()
    for (offset, n_bytes, _, name), (after, _, _, _) in zip(plan, plan[1:]):
        if offset + n_bytes > after:
            raise BadInput(f"{patch}: the manifest's tensor {name} overlaps the next one")
    return plan


@contextlib.contextmanager
def _locked(directory: Path) -> Iterator[None]:
    """One graft at a time in a directory. The lock is on the directory itself: it leaves no file behind, and
    the kernel drops it if this process dies."""
    fd = os.open(directory, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Refused(f"another graft is running in {directory}") from None
        except OSError as e:
            raise Refused(f"{directory} cannot be locked ({e.strerror}), so a second graft could not be kept out") from None
        yield
    finally:
        os.close(fd)


def _unfinished(target: Path) -> list[Path]:
    """The temporary files of grafts of `target` that died. Only the holder of the lock may take them for dead.

    Matched as text and not with a glob, to which the brackets of ``model[Q8_0].gguf`` are a set of characters."""
    name = re.compile(re.escape(f".{target.name}.graft") + r"(?:-\d+|\.json\.\d+(?:\.[0-9a-f]{32})?)\.tmp")
    return sorted(p for p in target.parent.iterdir() if name.fullmatch(p.name))


def _write_grafted(source: Path, patch: Path, plan: list[tuple[int, int, int, str]], tmp: Path | None,
                   size: int, mode: int) -> tuple[str, str]:
    """Write `source` with the patch's tensors to `tmp` and flush it. Returns the SHA-256 of the bytes read
    from `source` and of the bytes written.

    Without `tmp` (a dry run) the same bytes are read and hashed in the same order, and none is written."""
    read, written = hashlib.sha256(), hashlib.sha256()
    with contextlib.ExitStack() as files:
        out = None
        if tmp is not None:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            out = files.enter_context(os.fdopen(fd, "wb"))
            os.fchmod(out.fileno(), mode)  # the old file's permissions, whatever the umask
        src, pat = files.enter_context(open(source, "rb")), files.enter_context(open(patch, "rb"))
        if os.fstat(src.fileno()).st_size != size:
            raise Refused(f"{source} changed size while the graft was being prepared")
        at = 0
        for offset, n_bytes, patch_offset, name in [*plan, (size, 0, 0, "")]:
            for block in _chunks(src, at, offset - at, str(source)):  # the bytes that stay
                read.update(block)
                written.update(block)
                if out is not None:
                    out.write(block)
            for block in _chunks(src, offset, n_bytes, str(source)):  # the old tensor: read to prove the base
                read.update(block)
            for block in _chunks(pat, patch_offset, n_bytes, f"{patch} ({name})"):
                written.update(block)
                if out is not None:
                    out.write(block)
            at = offset + n_bytes
        if out is not None:
            out.flush()
            _fsync(out.fileno())
    return read.hexdigest(), written.hexdigest()


def _refuse_other_base(target: Path, read_sha: str, manifest: dict[str, Any]) -> None:
    if read_sha != manifest["base"]["sha256"]:
        raise Refused(f"{target} is not the file this patch was made from: outside the grafted tensors it "
                      f"hashes to {read_sha[:16]}…, the manifest's base is {manifest['base']['sha256'][:16]}…")


def _try_rollback_link(target: Path, name: Path) -> None:
    """Refused unless `target` can get a second name, which is how step 6 keeps the old file within reach.

    A file system without hard links (exFAT) cannot give one. Nor can Linux for a file that this user may
    read but neither owns nor may write (`fs.protected_hardlinks`), as in a cache shared by a group. The
    graft found that out at step 6, after it had written the whole temporary file and read it back.
    `name` is the temporary file's: if this process dies between the two calls, the next graft removes it."""
    try:
        os.link(target, name)
    except FileExistsError:
        raise
    except OSError as e:
        raise Refused(f"{target.parent} gives {target.name} no second name ({e.strerror}): a graft keeps the old "
                      f"file under one until the new file is checked. Nothing was written. Copy the model to a "
                      f"file system with hard links, as a file of your own, or download the new file") from None
    name.unlink()


def _target_generation(target: Path) -> tuple[bool, tuple[int, ...], tuple[int, ...]]:
    def identity(info: os.stat_result) -> tuple[int, ...]:
        # Linking/unlinking the rollback name changes ctime, not the data mtime.
        return info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns

    entry = target.lstat()
    is_link = stat.S_ISLNK(entry.st_mode)
    return is_link, identity(entry), identity(target.stat() if is_link else entry)


def _require_same_target(target: Path, expected: tuple[bool, tuple[int, ...], tuple[int, ...]]) -> None:
    try:
        if _target_generation(target) == expected:
            return
    except FileNotFoundError:
        pass
    raise Refused(f"target changed while the graft was being prepared: {target}")


def _verify_swapped(target: Path, verified: os.stat_result, manifest: dict[str, Any]) -> None:
    now = os.stat(target)
    if (now.st_dev, now.st_ino, now.st_size) != (verified.st_dev, verified.st_ino, verified.st_size):
        raise Refused(f"{target} is not the file that was verified a moment ago")
    state, why = tensor_state(target, manifest)
    if state != "post":
        raise Refused(f"{target} after the swap: {why}")


def graft(target: Path, patch: Path, *, keep_backup: bool = False, replace_symlink: bool = False,
          dry_run: bool = False, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Put the patch's tensors into `target`. Returns {"status": "grafted" | "already" | "dry-run", ...}.

    Raises Refused or BadInput with `target` unchanged. Any other failure also leaves it unchanged or restores
    it, except RollbackFailed, which says where the old file is."""
    target, patch = Path(target), Path(patch)
    manifest = load_manifest(patch)
    plan = _patch_plan(manifest, patch)
    if not target.is_file():
        raise BadInput(f"{target}: no such file")
    patched = sum(n_bytes for _, n_bytes, _, _ in plan)
    summary = {"target": str(target), "tensors": len(plan), "patched_bytes": patched, "size": manifest["result"]["size"],
               "base_sha256": manifest["base"]["sha256"], "result_sha256": manifest["result"]["sha256"]}
    backup = Path(str(target) + BACKUP_SUFFIX)
    directory = target.parent
    tmp = directory / f".{target.name}.graft-{os.getpid()}.tmp"
    # The target is looked at under the lock, not before it. A running graft's rollback link looks like one that a dead
    # graft left, and by the time the lock is free it can be the only copy of the old file, kept by --keep-backup.
    with _locked(directory):
        original = _target_generation(target)
        is_link = original[0]
        if is_link and not replace_symlink:
            raise Refused(f"{target} is a symbolic link to {os.readlink(target)}. A cache that names files by "
                          f"their hash would then hold the new file under the old hash. Pass --replace-symlink to put "
                          f"the grafted file in the link's place and leave the linked file alone")
        source = target.resolve()
        state, why = tensor_state(source, manifest)
        if state not in ("pre", "post"):
            raise Refused(f"{target} is not the file this patch was made from: {why}")
        # What a dead graft left goes before the free space is read: it is as large as the model, and on a disk with
        # room for one copy it is the reason there is none. It goes also when the file is the new one by now, or no
        # later graft would remove it. A dry run removes nothing and counts it as free.
        reclaimable = 0
        leftovers = _unfinished(target)
        # A caller can give a model or patch a staging-like name, including the
        # referent of a cache link. Refuse before reaping any of the entries.
        inputs = {source, patch.resolve(), patch.parent.resolve() / patch.name}
        cache_dir = directory.resolve()
        for stale in leftovers:
            if cache_dir / stale.name in inputs:
                raise Refused(f"input {stale} has the name of a graft temporary file; move it before grafting")
        if tmp.is_symlink():
            raise Refused(f"{tmp} is a symbolic link, not a graft temporary file; move it before grafting")
        for stale in leftovers:
            if stale.is_symlink():  # a graft creates files and hard links, never a staging symlink
                continue
            if dry_run:
                left = stale.lstat()
                reclaimable += left.st_blocks * 512 if left.st_nlink == 1 else 0  # a second name frees nothing
                continue
            try:
                stale.unlink()
                log(f"removed {stale.name}, left by a graft that did not finish")
            except OSError as e:  # it takes room, which is measured below, and does no other harm
                log(f"{stale.name}, left by a graft that did not finish, could not be removed: {e.strerror}")
        in_the_way = backup.exists() or backup.is_symlink()
        if state == "post":
            log(f"already grafted: {target} ({why}); `check --full` hashes the rest of the file")
            if in_the_way:
                log(f"{backup} is the file from before the graft; remove it when it is no longer wanted")
            return {"status": "already", **summary}
        # A graft that died between making the rollback link and the rename leaves the target under two names.
        # That second name holds nothing the target does not, and is removed. Any other file there is not ours to remove.
        second_name = in_the_way and (os.readlink(backup) == os.readlink(target) if is_link and backup.is_symlink()
                                      else not is_link and not backup.is_symlink() and os.path.samefile(backup, target))
        if in_the_way and not second_name:
            raise Refused(f"{backup} is in the way, left by an earlier graft. It is the file from before that graft: "
                          f"move it away or remove it, then run again")
        if second_name and not dry_run:
            log(f"removing {backup.name}, a second name for {target.name} left by a graft that did not finish")
            backup.unlink()
        need, free = manifest["result"]["size"] + SPACE_MARGIN, _free_bytes(directory) + reclaimable
        if free < need:
            raise Refused(f"{directory} has {free} bytes free and the temporary file needs {need}")
        if dry_run:
            # The pass a graft makes, without the file: a target that differs from the base outside the grafted
            # tensors has the old tensors too, and only the hash of everything read tells.
            read_sha, written_sha = _write_grafted(source, patch, plan, None, manifest["result"]["size"], 0)
            _refuse_other_base(target, read_sha, manifest)
            if written_sha != manifest["result"]["sha256"]:
                raise Refused(f"the grafted file would not hash to the manifest's result: {written_sha[:16]}…, "
                              f"wanted {manifest['result']['sha256'][:16]}…")
            _require_same_target(target, original)
            log(f"would graft {len(plan)} tensors ({patched} bytes) into {target} ({summary['size']} bytes): the file "
                f"hashes to the manifest's old file and, with the patch, to its new one; nothing written")
            return {"status": "dry-run", **summary}
        if not is_link:
            _try_rollback_link(target, tmp)
        swapped = made_backup = False
        try:
            read_sha, written_sha = _write_grafted(source, patch, plan, tmp, manifest["result"]["size"],
                                                   os.stat(source).st_mode & 0o777)
            _refuse_other_base(target, read_sha, manifest)
            on_disk = hash_file(tmp)
            if not written_sha == on_disk == manifest["result"]["sha256"]:
                raise Refused(f"the grafted file does not hash to the manifest's result: wrote {written_sha[:16]}…, "
                              f"read back {on_disk[:16]}…, wanted {manifest['result']['sha256'][:16]}…")
            verified = os.stat(tmp)
            # The flock only coordinates other grafters, not cache updates.
            _require_same_target(target, original)
            if is_link:
                os.symlink(os.readlink(target), backup)
            else:
                os.link(target, backup)
            made_backup = True
            _fsync_dir(directory)
            _require_same_target(target, original)
            # `swapped` before the rename, and the rollback told by the temporary file: a signal that arrives as
            # `os.replace` returns lands before the next line runs, with the rename committed. Taken for a failure
            # before the swap, its cleanup would remove `backup`, the old file's last other name, and leave the
            # new file at the target. A rename that failed leaves the temporary file, and the old cleanup undoes
            # that: there `backup` over the target would be rename's no-op on two names of one file.
            swapped = True
            os.replace(tmp, target)
            _fsync_dir(directory)
            _verify_swapped(target, verified, manifest)
        except BaseException:
            if swapped and not tmp.exists():  # the rename committed: put the old file back; `backup` is the old
                try:                          # file under another name
                    os.replace(backup, target)
                except OSError as e:
                    raise RollbackFailed(f"the graft failed after the rename, and the old file could not be put back "
                                         f"({e.strerror}). It is whole at {backup}: move it to {target} by hand") from None
                try:
                    _fsync_dir(directory)
                except OSError as e:
                    raise RollbackFailed(f"the old file was put back at {target}, but rollback durability could "
                                         f"not be confirmed ({e.strerror}); check the target before using it") from e
                log(f"rolled back: {target} is the file from before the graft")
            else:
                with contextlib.suppress(OSError):
                    tmp.unlink()
                if made_backup:
                    with contextlib.suppress(OSError):
                        backup.unlink()
            raise
        if not keep_backup:
            try:
                backup.unlink()
            except OSError as e:  # the new file is in place and verified, so this is not a failed graft
                keep_backup = True
                log(f"grafted, but {backup}, the file from before the graft, could not be removed: {e.strerror}")
        receipt = {"schema": SCHEMA, "status": "grafted", **summary, "patch": patch.name, "select": manifest.get("select"),
                   "grafted": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                   "kept_backup": str(backup) if keep_backup else None}
        try:
            _write_atomic(Path(str(target) + RECEIPT_SUFFIX), (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode())
        except OSError as e:  # the model is in place and verified; only its note is missing
            log(f"grafted, but {target}{RECEIPT_SUFFIX} could not be written: {e.strerror}")
    log(f"grafted {len(plan)} tensors ({patched} bytes) into {target}; sha256 {manifest['result']['sha256']}")
    return {"status": "grafted", **summary}


# ---- check ----------------------------------------------------------------------------------------------------------
def parse_cutoff(text: str) -> float:
    """A date (midnight UTC) or a date and time with an offset, as seconds since the epoch."""
    try:
        when = datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        raise BadInput(f"--cutoff {text!r} is not a date (2026-12-07) or a time (2026-12-07T18:30:00Z)") from None
    if when.tzinfo is None:
        when = when.replace(tzinfo=datetime.timezone.utc)
    return when.timestamp()


def hf_snapshots(repo: str, cache: Path | None = None) -> Path:
    """Where the Hugging Face hub cache keeps a model's files."""
    if not _REPO.fullmatch(repo):
        raise BadInput(f"--repo {repo!r} is not ORG/NAME")
    if cache is None:
        cache = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME") or Path.home() / ".cache/huggingface") / "hub")
    return Path(cache) / ("models--" + repo.replace("/", "--")) / "snapshots"


def _files_under(directory: Path) -> Iterator[Path]:
    """Every file under `directory`, and every link whose file is gone. Links to directories are followed, each
    directory once. One that cannot be read raises: what was not looked at must not pass as if it were empty."""
    def unreadable(error: OSError) -> None:
        raise error

    seen = set()
    for here, directories, names in os.walk(directory, onerror=unreadable, followlinks=True):
        at = os.stat(here)
        if (at.st_dev, at.st_ino) in seen:
            directories.clear()
            continue
        seen.add((at.st_dev, at.st_ino))
        directories.sort()
        yield from (p for p in (Path(here, name) for name in names) if p.is_file() or not p.exists())


def find_models(paths: list[Path], globs: tuple[str, ...] = DEFAULT_GLOBS) -> list[Path]:
    """Every file named, and every file under a directory named whose name matches one of `globs`."""
    found = []
    for path in map(Path, paths):
        if path.is_dir():
            found += sorted(p for p in _files_under(path) if any(fnmatch.fnmatch(p.name, g) for g in globs))
        elif path.is_file():
            found.append(path)
        else:
            raise BadInput(f"{path}: no such file or directory")
    return list(dict.fromkeys(found))


def absent_shards(files: list[Path]) -> list[Path]:
    """The expected shards that are neither regular files nor entries already checked."""
    checked = set(files)
    absent = {}
    for path in files:
        split = _SPLIT.match(path.name)
        for n in range(1, int(split[3]) + 1) if split else ():
            shard = path.with_name(f"{split[1]}{n:05d}{split[2]}")
            if shard not in checked and not shard.is_file():
                absent[shard] = None
    return list(absent)


def is_gguf(path: Path) -> bool:
    """A GGUF file by its name or by its first four bytes.

    The hub cache keeps each model as a blob named by its hash, a copy can be named MODEL.GGUF, and
    `graft --keep-backup` leaves the old model as NAME.gguf.pre-graft. Told by the name alone, such a file was
    judged by its date with a manifest at hand that says it is the old one."""
    if path.suffix.lower() == ".gguf":
        return True
    with open(path, "rb") as fh:
        return fh.read(4) == b"GGUF"


def check_file(path: Path, manifest: dict[str, Any] | None, cutoff: float, *, full: bool = False) -> dict[str, Any]:
    """{"verdict": "post" | "pre" | "unknown" | "missing" | "stale-date" | "after-cutoff",
    "evidence": "content" | "date" | "none", "why"}.

    Only "post" is proof that the file is the new one."""
    if path.is_symlink() and not path.exists():
        return {"verdict": "missing", "evidence": "none",
                "why": f"a link to {os.readlink(path)}, which is not there; download the file again"}
    why_date = ""
    model = is_gguf(path)
    if manifest is not None and model:
        state, why = tensor_state(path, manifest)
        if state == "post" and full:
            digest = hash_file(path)
            if digest != manifest["result"]["sha256"]:
                state, why = "unknown", (f"the selected tensors are the new ones, and the whole file hashes to "
                                         f"{digest[:16]}…, not the published {manifest['result']['sha256'][:16]}…")
            else:
                why = f"the whole file is the published one (sha256 {digest[:16]}…)"
        if state != "other":
            return {"verdict": state, "evidence": "content", "why": why}
        why_date = f"the manifest does not describe this file ({why}); "
    if model:
        try:
            read_gguf(path)
        except Exception as e:
            return {"verdict": "unknown", "evidence": "content",
                    "why": f"{why_date}not a whole GGUF ({e}); download the file again"}
    written = os.stat(path).st_mtime
    stamp = datetime.datetime.fromtimestamp(written, datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    if written < cutoff:
        return {"verdict": "stale-date", "evidence": "date", "why": f"{why_date}last written {stamp}, before the cutoff"}
    return {"verdict": "after-cutoff", "evidence": "date",
            "why": f"{why_date}last written {stamp}, after the cutoff, which a copy of an old file would be too"}


def check_cache(paths: list[Path], *, manifest: dict[str, Any] | None = None, release: dict[str, Any] | None = None,
                cutoff: str = DEFAULT_CUTOFF, full: bool = False, date_only: bool = False,
                globs: tuple[str, ...] = DEFAULT_GLOBS, log: Callable[[str], None] = print) -> bool:
    """True when every model file found is the new one: by content, or with `date_only` by having been
    written after the cutoff. Finding no file at all is BadInput, not a pass. In a directory, a split model
    must have all its shards; a shard named by itself is judged by itself.

    With `release` each whole file is hashed, and only its hash decides."""
    if release is not None and (manifest is not None or date_only):
        raise BadInput("a release table settles every file by its hash: leave out --manifest and --date-only")
    if full and manifest is None and release is None:
        raise BadInput("--full hashes each whole file against the published one, which only a manifest names: "
                       "give --manifest, or --release for the table of published files")
    when = parse_cutoff(cutoff)
    files = find_models(paths, globs)
    if not files:
        raise BadInput(f"no file matching {' '.join(globs)} under {' '.join(map(str, paths))}: nothing was checked")
    ok = True
    hashed: dict[str, tuple[str, str]] = {}  # the hub cache links one blob from several snapshots
    for path in files:
        if release is not None and path.exists():
            real = os.path.realpath(path)
            if real not in hashed:
                hashed[real] = release_state(path, release)
            result = dict(zip(("verdict", "why"), hashed[real]))
        else:
            result = check_file(path, manifest, when, full=full)
        verdict = result["verdict"]
        passed = verdict == "post" or (verdict == "after-cutoff" and date_only)
        word = {"post": "PASS", "pre": "STALE", "stale-date": "STALE", "unknown": "UNKNOWN", "missing": "MISSING",
                "after-cutoff": "PASS (date only)" if date_only else "UNVERIFIED"}[verdict]
        hint = {"pre": "; graft the patch, or download the file again",
                "stale-date": "; --release tells a file the update did not change from an old one",
                "after-cutoff": "" if date_only else "; --date-only accepts the date" if manifest is not None
                else "; pass --manifest to check its content, or --date-only to accept the date"}
        log(f"{word}  {path}: {result['why']}{hint.get(verdict, '')}")
        ok = ok and passed
    named = set(map(Path, paths))
    for shard in absent_shards([path for path in files if path not in named]):
        log(f"MISSING  {shard}: other shards of this model are here and this one is not; download it")
        ok = False
    return ok


# ---- command line ---------------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    table = {"type": Path, "metavar": "FILE", "help": f"the table of published files (default {DEFAULT_RELEASE.name})"}
    fe = sub.add_parser("fetch-patch", help="download only the changed tensors of a published update, as a patch")
    fe.add_argument("--target", type=Path, required=True, help="the cached GGUF from before the update; it is only read")
    fe.add_argument("--out", type=Path, required=True, help="the patch to write (a GGUF); its manifest goes to OUT.json")
    fe.add_argument("--release-file", default=DEFAULT_RELEASE, **table)

    mk = sub.add_parser("make-patch", help="write the changed tensors of NEW as a patch for OLD")
    mk.add_argument("--old", type=Path, required=True, help="the file as it is cached")
    mk.add_argument("--new", type=Path, required=True, help="the file as it is published now")
    mk.add_argument("--out", type=Path, required=True, help="the patch to write (a GGUF); its manifest goes to OUT.json")
    mk.add_argument("--tensors", nargs="+", default=list(DEFAULT_SELECT), metavar="GLOB",
                    help=f"tensor names to take from NEW (default {' '.join(DEFAULT_SELECT)})")

    gr = sub.add_parser("graft", help="apply a patch to a cached file, atomically")
    gr.add_argument("--target", type=Path, required=True, help="the cached GGUF to bring up to date")
    gr.add_argument("--patch", type=Path, required=True, help="a patch written by fetch-patch or make-patch")
    gr.add_argument("--dry-run", action="store_true",
                    help="read and hash what a graft would, and write nothing; the rollback link is not tried")
    gr.add_argument("--keep-backup", action="store_true", help=f"keep the old file as TARGET{BACKUP_SUFFIX}")
    gr.add_argument("--replace-symlink", action="store_true",
                    help="when TARGET is a symbolic link, put the grafted file in its place; the linked file stays")

    ck = sub.add_parser("check", help="refuse a retrain on a cache that is not the new files")
    ck.add_argument("paths", nargs="*", type=Path, help="model files, or directories to search")
    ck.add_argument("--repo", action="append", default=[], metavar="ORG/NAME",
                    help="also search this model in the Hugging Face hub cache")
    ck.add_argument("--hf-cache", type=Path, help="the hub cache (default: HF_HUB_CACHE, HF_HOME/hub, ~/.cache/huggingface/hub)")
    ck.add_argument("--release", action="store_true",
                    help="hash each whole file and look it up in the table of published files; no network")
    ck.add_argument("--release-file", **table)
    ck.add_argument("--manifest", type=Path, help="a patch, or the .json beside it: check content, not dates")
    ck.add_argument("--cutoff", default=DEFAULT_CUTOFF, help=f"when the new files were published (default {DEFAULT_CUTOFF}, UTC)")
    ck.add_argument("--full", action="store_true", help="also hash each whole file against the published one")
    ck.add_argument("--date-only", action="store_true", help="accept a file written after the cutoff without checking content")
    ck.add_argument("--glob", nargs="+", default=list(DEFAULT_GLOBS), metavar="GLOB",
                    help=f"file names to check in a directory (default {' '.join(DEFAULT_GLOBS)})")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command in ("make-patch", "fetch-patch"):
            manifest = make_patch(args.old, args.new, args.out, tuple(args.tensors)) if args.command == "make-patch" \
                else fetch_patch(args.target, args.out, load_release(args.release_file))
            patched = sum(t["n_bytes"] for t in manifest["tensors"])
            print(f"wrote {args.out} ({args.out.stat().st_size} bytes): {len(manifest['tensors'])} tensors, {patched} bytes, "
                  f"for a file of {manifest['result']['size']} bytes")
            print(f"old sha256 {manifest['base']['sha256']}")
            print(f"new sha256 {manifest['result']['sha256']}  "
                  f"({'compare with' if args.command == 'make-patch' else 'the same as'} the publisher's)")
            return 0
        if args.command == "graft":
            graft(args.target, args.patch, keep_backup=args.keep_backup, replace_symlink=args.replace_symlink,
                  dry_run=args.dry_run)
            return 0
        paths = [*args.paths, *(hf_snapshots(repo, args.hf_cache) for repo in args.repo)]
        if not paths:
            raise BadInput("check needs a file, a directory or --repo")
        manifest = load_manifest(args.manifest) if args.manifest else None
        release = load_release(args.release_file or DEFAULT_RELEASE) if args.release or args.release_file else None
        if check_cache(paths, manifest=manifest, release=release, cutoff=args.cutoff, full=args.full,
                       date_only=args.date_only, globs=tuple(args.glob)):
            print("PASS  the retrain may read this cache")
            return 0
        print("REFUSED  do not retrain on this cache")
        return 1
    except Refused as e:
        print(f"REFUSED  {e}", file=sys.stderr)
        return 1
    except BadInput as e:
        print(f"BAD INPUT  {e}", file=sys.stderr)
        return 2
    except RollbackFailed as e:
        print(f"NOT ROLLED BACK  {e}", file=sys.stderr)
        return 1
    except OSError as e:  # a full disk, a read error, a directory that is not there
        unchanged = f"; {args.target} is unchanged" if args.command == "graft" else ""
        print(f"FAILED  {e}{unchanged}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
