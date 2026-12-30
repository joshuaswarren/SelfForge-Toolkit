"""The GGUF delta graft and the cache check (WB #338), on synthetic GGUF files of a few hundred kilobytes.

Every file here is written by the test with GGUFWriter: a model with 41 block names' worth of tensor names but only
a handful of tensors, in float32, float16 and a block-quantized type. No model is downloaded: the "hub" of the
fetch-patch tests is a loopback server. Nothing leaves the temporary directory. `CHUNK` is cut to 4 KiB so that tensors and the gaps between them cross many read boundaries.
"""
from __future__ import annotations

import errno
import fcntl
import hashlib
import http.server
import itertools
import json
import os
import signal
import struct
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import gguf_delta_graft as g  # noqa: E402

Q = gguf.GGMLQuantizationType
# name, kind, shape. Q8_0 packs 32 values into 34 bytes, so its rows are multiples of 34 bytes.
TENSORS = [
    ("token_embd.weight", "f32", (61, 37)),
    ("blk.0.attn_q.weight", "f16", (53, 29)),
    ("blk.4.ffn_up.weight", "q8", (7, 34 * 23)),
    ("blk.39.ffn_down.weight", "f32", (41, 19)),
    ("blk.40.attn_q.weight", "f16", (67, 43)),
    ("blk.40.ffn_up.weight", "q8", (9, 34 * 31)),
    ("blk.40.norm.weight", "f32", (13,)),
    ("blk.400.decoy.weight", "f32", (11, 5)),  # "blk.40.*" must not take this one
    ("output.weight", "f16", (37, 61)),
]
BLK40 = ["blk.40.attn_q.weight", "blk.40.ffn_up.weight", "blk.40.norm.weight"]


def _values(name: str, kind: str, shape: tuple[int, ...], version: int) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(f"{name}/{version}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    if kind == "q8":
        return rng.integers(0, 256, size=shape, dtype=np.uint8)
    return rng.standard_normal(shape).astype(np.float32 if kind == "f32" else np.float16)


def write_model(path: Path, versions: dict[str, int] | None = None, *, title: str = "tiny-qwen4",
                tensors: list[tuple[str, str, tuple[int, ...]]] = TENSORS) -> Path:
    """A GGUF whose tensor `name` holds version `versions[name]` of its values (0 when not named)."""
    versions = versions or {}
    writer = gguf.GGUFWriter(str(path), "qwen4")
    writer.add_string("general.name", title)
    writer.add_uint32("qwen4.block_count", 40)
    for name, kind, shape in tensors:
        writer.add_tensor(name, _values(name, kind, shape, versions.get(name, 0)), raw_dtype=Q.Q8_0 if kind == "q8" else None)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def litter(directory: Path) -> list[str]:
    """Files a graft must not leave behind."""
    return sorted(p.name for p in directory.iterdir() if p.name.startswith(".") or p.name.endswith((".tmp", g.BACKUP_SUFFIX)))


@pytest.fixture(autouse=True)
def small_chunks(monkeypatch):
    monkeypatch.setattr(g, "CHUNK", 4096)


@pytest.fixture
def files(tmp_path):
    """The cached file, the published file, and the patch between them, each in its own directory."""
    for name in ("cache", "upstream", "patches"):
        (tmp_path / name).mkdir()
    old = write_model(tmp_path / "cache" / "model.gguf")
    new = write_model(tmp_path / "upstream" / "model.gguf", {name: 1 for name in BLK40})
    patch = tmp_path / "patches" / "blk40.patch.gguf"
    manifest = g.make_patch(old, new, patch)
    return {"old": old, "new": new, "patch": patch, "manifest": manifest, "old_bytes": old.read_bytes(), "tmp": tmp_path}


# ---- the fixtures are what they claim, by a second reader ----------------------------------------------------------
def _independent_offsets(path: Path) -> dict[str, int]:
    """Tensor name -> offset from the start of the file, read from the bytes with `struct` and the GGUF v3 layout."""
    data = path.read_bytes()
    at = 0

    def take(fmt: str):
        nonlocal at
        (value,) = struct.unpack_from("<" + fmt, data, at)
        at += struct.calcsize("<" + fmt)
        return value

    def text() -> str:
        nonlocal at
        length = take("Q")
        out = data[at:at + length].decode()
        at += length
        return out

    scalars = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def value(kind: int):
        if kind == 8:
            return text()
        if kind == 9:
            item, count = take("I"), take("Q")
            return [value(item) for _ in range(count)]
        return take(scalars[kind])

    assert data[:4] == b"GGUF"
    at = 4
    assert take("I") == 3
    tensor_count, kv_count = take("Q"), take("Q")
    alignment = 32
    for _ in range(kv_count):
        key = text()
        got = value(take("I"))
        if key == "general.alignment":
            alignment = got
    relative = {}
    for _ in range(tensor_count):
        name = text()
        for _ in range(take("I")):
            take("Q")
        take("I")
        relative[name] = take("Q")
    start = -(-at // alignment) * alignment
    return {name: start + offset for name, offset in relative.items()}


def test_the_tool_and_a_second_reader_agree_on_where_every_tensor_is(files):
    table = {t["name"]: t for t in g.read_gguf(files["old"]).tensors}
    assert {name: t["offset"] for name, t in table.items()} == _independent_offsets(files["old"])
    assert [t["name"] for t in g.read_gguf(files["old"]).tensors] == [name for name, _, _ in TENSORS]
    name, kind, shape = TENSORS[4]
    at = table[name]
    assert files["old_bytes"][at["offset"]:at["offset"] + at["n_bytes"]] == _values(name, kind, shape, 0).tobytes()
    assert (at["type"], at["shape"], at["n_bytes"]) == ("F16", [43, 67], 67 * 43 * 2)
    assert table["blk.40.ffn_up.weight"]["type"] == "Q8_0" and table["blk.40.ffn_up.weight"]["n_bytes"] == 9 * 34 * 31


# ---- make-patch ---------------------------------------------------------------------------------------------------
def test_a_patch_holds_the_selected_tensors_of_the_new_file_and_says_what_it_is_for(files):
    manifest, patch = files["manifest"], files["patch"]
    assert [t["name"] for t in manifest["tensors"]] == BLK40, "not blk.400.decoy.weight"
    assert manifest["base"] == {"name": "model.gguf", "size": len(files["old_bytes"]), "sha256": sha(files["old"])}
    assert manifest["result"]["sha256"] == sha(files["new"]) != manifest["base"]["sha256"]
    assert manifest["select"] == ["blk.40.*"] and manifest["schema"] == g.SCHEMA
    new_bytes = files["new"].read_bytes()
    for entry in manifest["tensors"]:
        span = slice(entry["offset"], entry["offset"] + entry["n_bytes"])
        assert entry["old_sha256"] == hashlib.sha256(files["old_bytes"][span]).hexdigest()
        assert entry["new_sha256"] == hashlib.sha256(new_bytes[span]).hexdigest() != entry["old_sha256"]

    inside = g.read_gguf(patch)
    assert [t["name"] for t in inside.tensors] == BLK40 and inside.arch == "qwen4"
    carried = sum(t["n_bytes"] for t in manifest["tensors"])
    assert carried <= patch.stat().st_size < carried + 4096 < len(files["old_bytes"]), "the tensors, a header, and no more"
    assert g.load_manifest(patch) == manifest == g.load_manifest(Path(str(patch) + ".json"))
    assert litter(patch.parent) == []


def test_a_selected_tensor_that_did_not_change_is_carried_and_marked_by_equal_hashes(tmp_path):
    old = write_model(tmp_path / "old.gguf")
    new = write_model(tmp_path / "new.gguf", {"blk.40.attn_q.weight": 1})
    manifest = g.make_patch(old, new, tmp_path / "p.gguf")
    same = {t["name"]: t["old_sha256"] == t["new_sha256"] for t in manifest["tensors"]}
    assert same == {"blk.40.attn_q.weight": False, "blk.40.ffn_up.weight": True, "blk.40.norm.weight": True}
    assert g.graft(old, tmp_path / "p.gguf", log=lambda _: None)["status"] == "grafted"
    assert sha(old) == sha(new)


@pytest.mark.parametrize("change, says", [
    ({"blk.39.ffn_down.weight": 1}, "blk.39.ffn_down.weight"),
    ({"blk.400.decoy.weight": 1}, "blk.400.decoy.weight"),
    ({"token_embd.weight": 1, "output.weight": 1}, "token_embd.weight, output.weight"),
])
def test_a_patch_is_refused_when_the_files_differ_outside_the_selection(tmp_path, change, says):
    old = write_model(tmp_path / "old.gguf")
    new = write_model(tmp_path / "new.gguf", {**{name: 1 for name in BLK40}, **change})
    with pytest.raises(g.Refused, match="also differ outside") as refused:
        g.make_patch(old, new, tmp_path / "p.gguf")
    assert says in str(refused.value)
    assert not (tmp_path / "p.gguf").exists() and not (tmp_path / "p.gguf.json").exists() and litter(tmp_path) == []
    wider = g.make_patch(old, new, tmp_path / "wide.gguf", ("blk.40.*", *change))  # the remedy it names
    assert len(wider["tensors"]) == 3 + len(change)


def test_a_patch_is_refused_when_the_header_changed(tmp_path):
    old = write_model(tmp_path / "old.gguf", title="tiny-qwen4")
    new = write_model(tmp_path / "new.gguf", {name: 1 for name in BLK40}, title="tiny-qwen5")  # same length
    assert old.stat().st_size == new.stat().st_size
    with pytest.raises(g.Refused, match="outside blk.40.*: the header"):
        g.make_patch(old, new, tmp_path / "p.gguf")


def test_a_patch_is_refused_when_a_tensor_moved_resized_or_went_missing(tmp_path):
    old = write_model(tmp_path / "old.gguf")
    longer = write_model(tmp_path / "longer.gguf", title="a longer name that moves every tensor")
    with pytest.raises(g.Refused, match="same size"):
        g.make_patch(old, longer, tmp_path / "p.gguf")
    # float32 (41, 19) and float16 (41, 38) are both 3116 bytes: same file size, another type and shape
    retyped = write_model(tmp_path / "retyped.gguf", tensors=[(n, "f16", (41, 38)) if n == "blk.39.ffn_down.weight" else (n, k, s)
                                                              for n, k, s in TENSORS])
    assert retyped.stat().st_size == old.stat().st_size
    with pytest.raises(g.Refused, match=r"tensor tables differ \(first at blk.39.ffn_down.weight\)"):
        g.make_patch(old, retyped, tmp_path / "p.gguf")
    renamed = write_model(tmp_path / "renamed.gguf", tensors=[("blk.0.attn_k.weight" if n == "blk.0.attn_q.weight" else n, k, s)
                                                              for n, k, s in TENSORS])
    assert renamed.stat().st_size == old.stat().st_size
    with pytest.raises(g.Refused, match=r"tensor tables differ \(first at blk.0.attn_k.weight\)"):
        g.make_patch(old, renamed, tmp_path / "p.gguf")


def test_patch_publication_never_reuses_an_existing_staging_path(files):
    out = files["patch"].with_name("new.patch.gguf")
    old_names = [
        out.with_name(f".{out.name}.{os.getpid()}.tmp"),
        out.with_name(f".{out.name}.json.{os.getpid()}.tmp"),
    ]
    for path in old_names:
        path.write_bytes(b"prior file, not ours to overwrite")

    assert g.make_patch(files["old"], files["new"], out)["result"] == files["manifest"]["result"]
    assert g.load_manifest(out)["tensors"] == files["manifest"]["tensors"]
    assert all(p.read_bytes() == b"prior file, not ours to overwrite" for p in old_names)


def test_a_patch_of_nothing_is_refused(tmp_path):
    old = write_model(tmp_path / "old.gguf")
    same = write_model(tmp_path / "same.gguf")
    with pytest.raises(g.Refused, match="nothing to graft"):
        g.make_patch(old, same, tmp_path / "p.gguf")
    with pytest.raises(g.Refused, match="no tensor in .* matches blk.41"):
        g.make_patch(old, same, tmp_path / "p.gguf", ("blk.41.*",))


# ---- graft: what it does ------------------------------------------------------------------------------------------
def test_a_grafted_file_is_the_published_file_to_the_byte(files):
    old, before = files["old"], os.stat(files["old"])
    os.chmod(old, 0o664)
    said, umask = [], os.umask(0o077)  # a umask that would make a new file 0600
    try:
        out = g.graft(old, files["patch"], log=said.append)
    finally:
        os.umask(umask)

    assert out["status"] == "grafted" and out["tensors"] == 3
    assert old.read_bytes() == files["new"].read_bytes()
    after = os.stat(old)
    assert after.st_ino != before.st_ino, "a new file took the name; the old one was never written to"
    assert after.st_mode & 0o777 == 0o664, "the old file's permissions, not the umask's"
    assert litter(old.parent) == [], "no temporary file, lock or backup is left"
    receipt = json.loads(Path(str(old) + g.RECEIPT_SUFFIX).read_text())
    assert receipt["result_sha256"] == sha(files["new"]) and receipt["base_sha256"] == hashlib.sha256(files["old_bytes"]).hexdigest()
    assert receipt["patched_bytes"] == sum(t["n_bytes"] for t in files["manifest"]["tensors"]) and receipt["kept_backup"] is None
    assert "grafted 3 tensors" in said[-1]

    reader = gguf.GGUFReader(str(old))  # and it is still a model: every tensor reads, the others unchanged
    for name, kind, shape in TENSORS:
        tensor = next(t for t in reader.tensors if t.name == name)
        assert bytes(tensor.data.tobytes()) == _values(name, kind, shape, 1 if name in BLK40 else 0).tobytes(), name


def test_a_program_that_has_the_old_file_open_keeps_reading_the_old_file(files):
    with open(files["old"], "rb") as held:
        g.graft(files["old"], files["patch"], log=lambda _: None)
        assert held.read() == files["old_bytes"]
    assert sha(files["old"]) == sha(files["new"])


def test_a_second_graft_does_nothing(files):
    g.graft(files["old"], files["patch"], log=lambda _: None)
    inode, said = os.stat(files["old"]).st_ino, []
    assert g.graft(files["old"], files["patch"], log=said.append)["status"] == "already"
    assert os.stat(files["old"]).st_ino == inode and "already grafted" in said[0]


def test_a_dry_run_checks_and_writes_nothing(files):
    before = os.stat(files["old"])
    assert g.graft(files["old"], files["patch"], dry_run=True, log=lambda _: None)["status"] == "dry-run"
    after = os.stat(files["old"])
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert sorted(p.name for p in files["old"].parent.iterdir()) == ["model.gguf"]


def test_a_dry_run_refuses_what_the_graft_would_refuse_only_after_the_write(files, capsys):
    """The file's blk.40 is the old one and another tensor is not. The dry run said "would graft", and the graft
    then wrote the whole temporary file to find that out. The dry run now reads what the graft reads."""
    said = []
    assert g.graft(files["old"], files["patch"], dry_run=True, log=said.append)["status"] == "dry-run"
    assert "hashes to the manifest's old file" in said[-1] and "nothing written" in said[-1]

    write_model(files["old"], {"output.weight": 3})
    files["old_bytes"], before = files["old"].read_bytes(), os.stat(files["old"])
    with pytest.raises(g.Refused, match="outside the grafted tensors"):
        g.graft(files["old"], files["patch"], dry_run=True, log=lambda _: None)
    assert g.main(["graft", "--target", str(files["old"]), "--patch", str(files["patch"]), "--dry-run"]) == 1
    assert "REFUSED" in capsys.readouterr().err
    assert unchanged(files) and os.stat(files["old"]).st_mtime_ns == before.st_mtime_ns


def test_a_dry_run_says_when_the_result_would_not_be_the_manifests(files, monkeypatch):
    """A manifest whose result is not what its own tensors make. The graft refuses it after the write, at the read back."""
    wrong = {**files["manifest"], "result": {**files["manifest"]["result"], "sha256": "0" * 64}}
    monkeypatch.setattr(g, "load_manifest", lambda path: wrong)
    with pytest.raises(g.Refused, match="would not hash to the manifest's result"):
        g.graft(files["old"], files["patch"], dry_run=True, log=lambda _: None)
    with pytest.raises(g.Refused, match="does not hash to the manifest's result"):
        g.graft(files["old"], files["patch"], log=lambda _: None)
    assert unchanged(files)


def test_a_dry_run_counts_no_room_for_a_second_name_of_the_target(files, monkeypatch):
    """A graft that dies while it tries the rollback link leaves the target under a second name. Removing a name
    frees no room, so a dry run must not count the model's size as room the graft will have."""
    probe = files["old"].with_name(".model.gguf.graft-99999.tmp")
    os.link(files["old"], probe)
    need = files["manifest"]["result"]["size"] + g.SPACE_MARGIN
    monkeypatch.setattr(g, "_free_bytes", lambda directory: need - 1)
    with pytest.raises(g.Refused, match="bytes free"):
        g.graft(files["old"], files["patch"], dry_run=True, log=lambda _: None)
    assert probe.exists(), "a dry run removes nothing"
    monkeypatch.setattr(g, "_free_bytes", lambda directory: need)
    assert g.graft(files["old"], files["patch"], log=lambda _: None)["status"] == "grafted"
    assert sha(files["old"]) == sha(files["new"]) and litter(files["old"].parent) == []


def test_the_old_file_can_be_kept(files):
    inode = os.stat(files["old"]).st_ino
    g.graft(files["old"], files["patch"], keep_backup=True, log=lambda _: None)
    backup = Path(str(files["old"]) + g.BACKUP_SUFFIX)
    assert backup.read_bytes() == files["old_bytes"] and os.stat(backup).st_ino == inode, "the very file, not a copy"
    assert json.loads(Path(str(files["old"]) + g.RECEIPT_SUFFIX).read_text())["kept_backup"] == str(backup)
    said = []
    assert g.graft(files["old"], files["patch"], log=said.append)["status"] == "already"
    assert "is the file from before the graft" in said[1]
    write_model(files["old"])  # the old file again, under its own name, as a fresh download of it would be
    with pytest.raises(g.Refused, match="in the way"):  # a later graft does not write over the kept file
        g.graft(files["old"], files["patch"], log=lambda _: None)
    assert backup.read_bytes() == files["old_bytes"] and files["old"].read_bytes() == files["old_bytes"]


# ---- graft: what it refuses, with the target as it was -------------------------------------------------------------
def unchanged(files) -> bool:
    return files["old"].read_bytes() == files["old_bytes"] and litter(files["old"].parent) == []


@pytest.mark.parametrize("dry_run", [False, True], ids=["graft", "dry-run"])
@pytest.mark.parametrize("reserved_input", ["patch", "patch-link", "target-blob"])
def test_graft_does_not_reap_a_live_input_with_a_staging_name(files, reserved_input, dry_run):
    target, patch = files["old"], files["patch"]
    reserved = target.with_name(".model.gguf.graft-99999.tmp")
    if reserved_input == "patch":
        patch = patch.rename(reserved)
    elif reserved_input == "patch-link":
        patch.rename(reserved)
        patch.symlink_to(reserved)
    else:
        target.rename(reserved)
        target.symlink_to(reserved)
    base_bytes, patch_bytes = target.read_bytes(), patch.read_bytes()

    with pytest.raises(g.Refused, match="input .* has the name of a graft temporary file"):
        g.graft(target, patch, dry_run=dry_run, replace_symlink=True, log=lambda _: None)

    assert target.read_bytes() == base_bytes and patch.read_bytes() == patch_bytes
    assert litter(target.parent) == [reserved.name]
@pytest.mark.parametrize("dry_run", [False, True], ids=["graft", "dry-run"])
@pytest.mark.parametrize("change", ["direct", "cache-link", "cache-blob"])
def test_a_replacement_during_graft_is_not_clobbered(files, monkeypatch, dry_run, change):
    target = files["old"]
    symlink = change != "direct"
    if symlink:
        blob = target.with_name("cached-blob")
        target.rename(blob)
        target.symlink_to(blob.name)
    other = write_model(target.with_name("other.gguf"), {"output.weight": 2})
    other_bytes = other.read_bytes()
    write_grafted = g._write_grafted

    def replace_after_copy(*args, **kwargs):
        hashes = write_grafted(*args, **kwargs)
        if change == "cache-link":
            target.unlink()
            target.symlink_to(other.name)
        elif change == "cache-blob":
            os.replace(other, blob)
        else:
            os.replace(other, target)
        return hashes

    monkeypatch.setattr(g, "_write_grafted", replace_after_copy)
    with pytest.raises(g.Refused, match="target changed while the graft was being prepared"):
        g.graft(target, files["patch"], replace_symlink=symlink, dry_run=dry_run, log=lambda _: None)
    assert target.is_symlink() == symlink and target.read_bytes() == other_bytes
    assert litter(target.parent) == []
    assert not Path(str(target) + g.RECEIPT_SUFFIX).exists()
    if change == "cache-link":
        assert blob.read_bytes() == files["old_bytes"]
    elif change == "cache-blob":
        assert target.readlink() == Path(blob.name)


def test_a_file_the_patch_was_not_made_from_is_refused_before_anything_is_written(files):
    write_model(files["old"], {"blk.40.norm.weight": 7})  # its blk.40 is neither the old nor the new one
    files["old_bytes"] = files["old"].read_bytes()
    with pytest.raises(g.Refused, match="blk.40.norm.weight is neither the old nor the new"):
        g.graft(files["old"], files["patch"], log=lambda _: None)
    assert unchanged(files)

    write_model(files["old"], {"blk.40.attn_q.weight": 1})  # half grafted by something else
    files["old_bytes"] = files["old"].read_bytes()
    with pytest.raises(g.Refused, match="some tensors are the old ones and some the new"):
        g.graft(files["old"], files["patch"], log=lambda _: None)
    assert unchanged(files)


def test_a_file_that_differs_from_the_base_outside_the_grafted_tensors_is_refused(files):
    """Its blk.40 is the old one, so only the hash of everything read can tell."""
    write_model(files["old"], {"output.weight": 3})
    files["old_bytes"] = files["old"].read_bytes()
    with pytest.raises(g.Refused, match="outside the grafted tensors"):
        g.graft(files["old"], files["patch"], log=lambda _: None)
    assert unchanged(files)


def test_another_model_is_refused(files, tmp_path):
    other = write_model(tmp_path / "cache" / "other.gguf", tensors=TENSORS[:6])
    with pytest.raises(g.Refused, match="not the file this patch was made from"):
        g.graft(other, files["patch"], log=lambda _: None)
    with pytest.raises(g.BadInput, match="no such file"):
        g.graft(tmp_path / "cache" / "absent.gguf", files["patch"], log=lambda _: None)
    assert other.read_bytes() == write_model(tmp_path / "again.gguf", tensors=TENSORS[:6]).read_bytes()
    assert litter(other.parent) == []


@pytest.mark.parametrize("where", ["first", "last"])
def test_a_damaged_patch_is_refused(files, where):
    table = g.read_gguf(files["patch"]).tensors
    tensor = table[0] if where == "first" else table[-1]
    at = tensor["offset"] if where == "first" else tensor["offset"] + tensor["n_bytes"] - 1
    data = bytearray(files["patch"].read_bytes())
    data[at] ^= 0x01
    files["patch"].write_bytes(data)
    with pytest.raises(g.Refused, match="the patch is damaged"):
        g.graft(files["old"], files["patch"], log=lambda _: None)
    assert unchanged(files)


def test_a_gguf_that_is_not_a_patch_and_a_cut_off_patch_are_bad_input(files, tmp_path):
    with pytest.raises(g.BadInput, match="not written by make-patch"):
        g.graft(files["old"], files["new"], log=lambda _: None)
    cut = tmp_path / "cut.gguf"
    cut.write_bytes(files["patch"].read_bytes()[:-200])
    with pytest.raises(g.BadInput, match="runs past the end|not a GGUF"):
        g.graft(files["old"], cut, log=lambda _: None)
    junk = tmp_path / "junk.gguf"
    junk.write_bytes(b"not a model at all" * 40)
    with pytest.raises(g.BadInput, match="not a GGUF file"):
        g.graft(files["old"], junk, log=lambda _: None)
    assert unchanged(files)


def _repack(files, change) -> Path:
    """The patch again with its manifest changed by `change`: what a wrong or tampered manifest would be."""
    manifest = json.loads(json.dumps(files["manifest"]))
    change(manifest)
    reader, out = gguf.GGUFReader(str(files["patch"])), files["tmp"] / "repacked.gguf"
    writer = gguf.GGUFWriter(str(out), "qwen4")
    writer.add_string(g.MANIFEST_KEY, json.dumps(manifest))
    for tensor in reader.tensors:
        writer.add_tensor(tensor.name, np.array(tensor.data), raw_dtype=tensor.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return out


def test_a_manifest_whose_result_is_not_what_the_graft_makes_is_refused_at_the_last_check(files):
    """Every tensor hash is right and the whole-file hash is not: only the read back of the temporary file can tell."""
    lying = _repack(files, lambda m: m["result"].update(sha256="5" * 64))
    with pytest.raises(g.Refused, match="does not hash to the manifest's result: wrote .* read back .* wanted 5555"):
        g.graft(files["old"], lying, log=lambda _: None)
    assert unchanged(files)
    wrong_base = _repack(files, lambda m: m["base"].update(sha256="6" * 64))
    with pytest.raises(g.Refused, match="outside the grafted tensors"):
        g.graft(files["old"], wrong_base, log=lambda _: None)
    assert unchanged(files)
    moved = _repack(files, lambda m: m["tensors"][1].update(offset=m["tensors"][0]["offset"] + 1))
    with pytest.raises(g.BadInput, match="overlaps the next one"):
        g.graft(files["old"], moved, log=lambda _: None)
    assert unchanged(files)
    assert g.graft(files["old"], _repack(files, lambda m: None), log=lambda _: None)["status"] == "grafted"  # the helper itself is sound


def test_a_file_that_ends_early_is_not_hashed_as_if_it_were_whole(files):
    size = len(files["old_bytes"])
    assert g.hash_range(files["old"], 0, size) == hashlib.sha256(files["old_bytes"]).hexdigest() == g.hash_file(files["old"])
    assert g.hash_range(files["old"], 100, 9000) == hashlib.sha256(files["old_bytes"][100:9100]).hexdigest()
    with pytest.raises(g.Refused, match="ended 10 bytes early"):
        g.hash_range(files["old"], 0, size + 10)


def test_no_room_for_the_temporary_file_is_refused(files, monkeypatch):
    monkeypatch.setattr(g, "_free_bytes", lambda _: len(files["old_bytes"]) + g.SPACE_MARGIN - 1)
    with pytest.raises(g.Refused, match="bytes free and the temporary file needs"):
        g.graft(files["old"], files["patch"], log=lambda _: None)
    assert unchanged(files)
    monkeypatch.setattr(g, "_free_bytes", lambda _: len(files["old_bytes"]) + g.SPACE_MARGIN)
    assert g.graft(files["old"], files["patch"], log=lambda _: None)["status"] == "grafted"


def test_two_grafts_in_one_directory_do_not_run_at_once(files):
    held = os.open(files["old"].parent, os.O_RDONLY)
    try:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(g.Refused, match="another graft is running"):
            g.graft(files["old"], files["patch"], log=lambda _: None)
        assert unchanged(files)
    finally:
        os.close(held)
    assert g.graft(files["old"], files["patch"], log=lambda _: None)["status"] == "grafted"


def test_a_symbolic_link_into_a_cache_of_hashed_files_is_refused_unless_asked(files, tmp_path):
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    blob = blobs / hashlib.sha256(files["old_bytes"]).hexdigest()
    os.replace(files["old"], blob)
    os.symlink(os.path.relpath(blob, files["old"].parent), files["old"])
    with pytest.raises(g.Refused, match="is a symbolic link"):
        g.graft(files["old"], files["patch"], log=lambda _: None)
    assert files["old"].is_symlink() and blob.read_bytes() == files["old_bytes"] and litter(files["old"].parent) == []

    g.graft(files["old"], files["patch"], replace_symlink=True, log=lambda _: None)
    assert not files["old"].is_symlink() and sha(files["old"]) == sha(files["new"])
    assert blob.read_bytes() == files["old_bytes"], "the file named by its hash still has that hash"
    assert litter(files["old"].parent) == []


# ---- graft: failures on the way, each leaving the target as it was --------------------------------------------------
def _fail_once(monkeypatch, owner, name: str, when, error: BaseException) -> None:
    """Make `owner.name` raise `error` on the calls `when(call number, *args)` picks, and work as before on the rest."""
    real, calls = getattr(owner, name), {"n": 0}

    def wrapped(*args, **kwargs):
        calls["n"] += 1
        if when(calls["n"], *args):
            raise error
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, wrapped)


@pytest.mark.parametrize("error", [OSError(5, "Input/output error"), KeyboardInterrupt()], ids=["io-error", "interrupt"])
def test_a_failure_while_the_temporary_file_is_flushed_leaves_the_target_alone(files, monkeypatch, error):
    _fail_once(monkeypatch, g, "_fsync", lambda n, *_: n == 1, error)
    with pytest.raises(type(error)):
        g.graft(files["old"], files["patch"], log=lambda _: None)
    assert unchanged(files)


def test_a_temporary_file_that_does_not_read_back_as_written_is_refused(files, monkeypatch):
    """The disk returned other bytes than were written: one bit of the temporary file is flipped before the read back."""
    real = g.hash_file

    def flipped(path):
        if ".graft-" in Path(path).name:
            with open(path, "r+b") as fh:
                fh.seek(files["manifest"]["tensors"][0]["offset"] - 3)
                byte = fh.read(1)
                fh.seek(-1, os.SEEK_CUR)
                fh.write(bytes([byte[0] ^ 0x10]))
        return real(path)

    monkeypatch.setattr(g, "hash_file", flipped)
    with pytest.raises(g.Refused, match="does not hash to the manifest's result"):
        g.graft(files["old"], files["patch"], log=lambda _: None)
    assert unchanged(files)


def test_a_temp_mode_failure_releases_the_graft_descriptor(files, monkeypatch):
    opened = []

    def fail_mode(fd, mode):
        opened.append(fd)
        raise OSError(1, "cannot set temporary mode")

    monkeypatch.setattr(g.os, "fchmod", fail_mode)
    with pytest.raises(OSError, match="cannot set temporary mode"):
        g.graft(files["old"], files["patch"], log=lambda _: None)
    try:
        assert unchanged(files) and len(opened) == 1
        with pytest.raises(OSError) as caught:
            os.fstat(opened[0])
        assert caught.value.errno == errno.EBADF
    finally:
        for fd in opened:
            try:
                os.close(fd)
            except OSError:
                pass


def test_a_rename_that_fails_leaves_the_target_alone(files, monkeypatch):
    _fail_once(monkeypatch, g.os, "replace", lambda n, src, *_: ".graft-" in Path(src).name, OSError(1, "Operation not permitted"))
    with pytest.raises(OSError):
        g.graft(files["old"], files["patch"], log=lambda _: None)
    assert unchanged(files)


def test_a_file_system_that_cannot_hold_the_rollback_link_gets_no_swap(files, monkeypatch, capsys):
    """exFAT has no hard links, and Linux gives none to another user's file that this one may not write. The graft
    met that at step 6, with the temporary file written and read back. It is refused before the write now."""
    written, real = [], g._write_grafted
    monkeypatch.setattr(g, "_write_grafted", lambda *args: (written.append(args[3]), real(*args))[1])
    monkeypatch.setattr(g.os, "link", lambda *a, **k: (_ for _ in ()).throw(OSError(95, "Operation not supported")))
    with pytest.raises(g.Refused, match="no second name .Operation not supported.: .* Nothing was written"):
        g.graft(files["old"], files["patch"], log=lambda _: None)
    assert unchanged(files) and written == []
    assert g.main(["graft", "--target", str(files["old"]), "--patch", str(files["patch"])]) == 1
    assert "REFUSED" in capsys.readouterr().err and unchanged(files) and written == []
    # A dry run writes nothing, a name included, so it cannot know.
    assert g.graft(files["old"], files["patch"], dry_run=True, log=lambda _: None)["status"] == "dry-run"
    assert written == [None] and unchanged(files)


def test_a_rollback_link_that_fails_after_it_was_tried_still_gets_no_swap(files, monkeypatch):
    """The second name could be made a moment ago and cannot at step 6: the temporary file goes, the target stays."""
    _fail_once(monkeypatch, g.os, "link", lambda n, *_: n == 2, OSError(31, "Too many links"))
    with pytest.raises(OSError, match="Too many links"):
        g.graft(files["old"], files["patch"], log=lambda _: None)
    assert unchanged(files)


def test_a_linked_target_is_not_given_a_second_name(files, monkeypatch):
    """Its rollback link is a symbolic link, made where the target is one already. No hard link is tried or needed."""
    files["old"].symlink_to(files["old"].rename(files["tmp"] / "blob"))
    monkeypatch.setattr(g.os, "link", lambda *a, **k: (_ for _ in ()).throw(OSError(95, "Operation not supported")))
    assert g.graft(files["old"], files["patch"], replace_symlink=True, log=lambda _: None)["status"] == "grafted"
    assert sha(files["old"]) == sha(files["new"]) and litter(files["old"].parent) == []


@pytest.mark.parametrize("linked", [False, True], ids=["file", "symlink"])
@pytest.mark.parametrize("fault", ["wrong-file", "wrong-tensors", "flush"])
def test_a_failure_after_the_swap_puts_the_old_file_back(files, monkeypatch, fault, linked):
    inode, said = os.stat(files["old"]).st_ino, []
    if linked:  # the hub cache names the file by its hash, and the snapshot path is a link to it
        files["old"].symlink_to(files["old"].rename(files["tmp"] / "blob"))
    if fault == "wrong-file":  # something else wrote the name between the rename and the check
        real = g._verify_swapped
        other = {**{name: 1 for name in BLK40}, "output.weight": 9}  # the new blk.40, and not the file that was verified
        monkeypatch.setattr(g, "_verify_swapped", lambda target, verified, manifest: (
            write_model(Path(str(target) + ".x"), other), os.replace(str(target) + ".x", target), real(target, verified, manifest)))
    elif fault == "wrong-tensors":
        monkeypatch.setattr(g, "tensor_state", _states(g.tensor_state, ["pre", "unknown"]))
    else:  # the directory flush after the rename fails: the rename may not have reached the disk
        _fail_once(monkeypatch, g, "_fsync_dir", lambda n, *_: n == 2, OSError(5, "Input/output error"))
    with pytest.raises((g.Refused, OSError)):
        g.graft(files["old"], files["patch"], replace_symlink=linked, log=said.append)
    assert unchanged(files)
    assert os.stat(files["old"]).st_ino == inode, "the very file from before, by the rollback link"
    assert any("rolled back" in line for line in said)
    monkeypatch.undo()
    monkeypatch.setattr(g, "CHUNK", 4096)
    assert g.graft(files["old"], files["patch"], replace_symlink=linked,
                   log=lambda _: None)["status"] == "grafted"  # and it can be tried again


@pytest.mark.parametrize("error", [KeyboardInterrupt(), OSError(5, "Input/output error")], ids=["interrupt", "io-error"])
def test_a_failure_as_the_rename_returns_puts_the_old_file_back(files, monkeypatch, error):
    """The rename commits, and the failure is raised as the call returns - where a signal is delivered, before the
    code can note the swap. It must be rolled back, not cleaned up: that would remove the backup, the old file's
    last other name, and leave the file that was never checked at the target."""
    inode, said = os.stat(files["old"]).st_ino, []
    real = os.replace

    def replace(src, dst):
        real(src, dst)
        if ".graft-" in Path(src).name:  # the swap, and not the receipt's or the rollback's rename
            raise error

    monkeypatch.setattr(os, "replace", replace)
    with pytest.raises(type(error)):
        g.graft(files["old"], files["patch"], log=said.append)
    assert unchanged(files)
    assert os.stat(files["old"]).st_ino == inode, "the very file from before, by the rollback link"
    assert any("rolled back" in line for line in said)
    monkeypatch.undo()
    monkeypatch.setattr(g, "CHUNK", 4096)
    assert g.graft(files["old"], files["patch"], log=lambda _: None)["status"] == "grafted"  # and it can be tried again


def test_a_rollback_that_cannot_be_done_says_where_the_old_file_is(files, monkeypatch, capsys):
    backup, real_replace, real_state = Path(str(files["old"]) + g.BACKUP_SUFFIX), os.replace, g.tensor_state

    def broken():  # the check after the swap fails, and then the rename back fails too
        monkeypatch.setattr(g, "tensor_state", _states(real_state, ["pre", "unknown"]))
        monkeypatch.setattr(g.os, "replace", lambda src, dst: real_replace(src, dst) if not str(src).endswith(g.BACKUP_SUFFIX)
                            else (_ for _ in ()).throw(OSError(30, "Read-only file system")))

    broken()
    with pytest.raises(g.RollbackFailed, match=f"It is whole at {backup}: move it to {files['old']} by hand"):
        g.graft(files["old"], files["patch"], log=lambda _: None)
    assert backup.read_bytes() == files["old_bytes"], "the old file is not removed when it could not be put back"

    real_replace(backup, files["old"])  # by hand, as the message says
    broken()
    assert g.main(["graft", "--target", str(files["old"]), "--patch", str(files["patch"])]) == 1
    assert capsys.readouterr().err.startswith("NOT ROLLED BACK  the graft failed after the rename")
    assert backup.read_bytes() == files["old_bytes"]


def test_a_rollback_with_a_failed_directory_sync_is_not_reported_as_durable(files, monkeypatch, capsys):
    target = files["old"]
    monkeypatch.setattr(g, "tensor_state", _states(g.tensor_state, ["pre", "unknown"]))
    _fail_once(monkeypatch, g, "_fsync_dir", lambda n, *_: n == 3, OSError(5, "Input/output error"))

    assert g.main(["graft", "--target", str(target), "--patch", str(files["patch"])]) == 1

    captured = capsys.readouterr()
    assert "rollback durability could not be confirmed" in captured.err
    assert str(target) in captured.err
    assert "rolled back:" not in captured.out
    assert unchanged(files)


def test_a_failure_of_the_disk_is_a_message_and_exit_1_not_a_traceback(files, monkeypatch, capsys):
    assert g.main(["make-patch", "--old", str(files["old"]), "--new", str(files["new"]), "--out", str(files["tmp"] / "absent" / "p.gguf")]) == 1
    assert capsys.readouterr().err.startswith("FAILED  [Errno 2]")
    _fail_once(monkeypatch, g, "_fsync", lambda n, *_: n == 1, OSError(28, "No space left on device"))
    assert g.main(["graft", "--target", str(files["old"]), "--patch", str(files["patch"])]) == 1
    assert capsys.readouterr().err.strip() == f"FAILED  [Errno 28] No space left on device; {files['old']} is unchanged"
    assert unchanged(files)


def _states(real, script: list[str]):
    """`tensor_state` that answers from `script` first, then tells the truth."""
    def state(path, manifest):
        truth = real(path, manifest)
        return (script.pop(0), "scripted") if script else truth
    return state


def test_a_graft_killed_before_the_rename_leaves_the_target_whole_and_the_next_one_cleans_up(files, tmp_path):
    """A real process, killed with SIGKILL at the moment it would rename: no handler and no `finally` runs."""
    driver = tmp_path / "driver.py"
    driver.write_text(textwrap.dedent(f"""
        import os, signal, sys
        sys.path.insert(0, {str(SCRIPTS)!r})
        import gguf_delta_graft as g
        real = os.replace
        def die(src, dst):
            if ".graft-" in os.path.basename(str(src)):
                os.kill(os.getpid(), signal.SIGKILL)
            return real(src, dst)
        g.os.replace = die
        g.graft({str(files["old"])!r}, {str(files["patch"])!r})
    """))
    done = subprocess.run([sys.executable, str(driver)], capture_output=True, text=True, timeout=120)
    assert done.returncode == -signal.SIGKILL, done.stderr
    assert files["old"].read_bytes() == files["old_bytes"], "the target is the old file, whole"
    left = litter(files["old"].parent)
    assert len(left) == 2 and left[0].endswith(".tmp") and left[1].endswith(g.BACKUP_SUFFIX), left

    assert os.path.samefile(files["old"], str(files["old"]) + g.BACKUP_SUFFIX), "the rollback link is a second name, not a copy"

    said = []
    assert g.graft(files["old"], files["patch"], log=said.append)["status"] == "grafted"
    assert "left by a graft that did not finish" in said[0] and "a second name for model.gguf" in said[1]
    assert sha(files["old"]) == sha(files["new"]) and litter(files["old"].parent) == []


class _Disk:
    """What a directory can hold after the power goes out while the code under test works in it.

    The real directory is what running programs see. This keeps beside it what has been flushed: a file's bytes when the
    file is flushed, and names when the directory is. A cut keeps what was flushed. Of the changes of names since then it
    keeps any selection, and a file that was not flushed is there empty, cut short, with zeros where blocks never arrived,
    or whole. A rename is one change: the new name appears and the old one goes together, or neither."""

    def __init__(self, directory: Path, patcher):
        self.directory, self.open, self.flushed, self.pending, self.cuts = directory, {}, {}, [], []
        self.gave_up_the_old = False  # set when the code removes the rollback link on purpose
        self.names = self._look()
        self.on_disk = dict(self.names)
        self.flushed = {inode: self._bytes(inode) for inode in self.open}
        patcher.setattr(g, "_fsync", self._flush)  # the real one is not needed, and slow
        for owner, name in ((os, "replace"), (os, "link"), (os, "symlink"), (Path, "unlink")):
            patcher.setattr(owner, name, self._watched(name, getattr(owner, name)))

    def _look(self) -> dict[str, int | str]:
        """name -> inode, or the text of a symbolic link. Each inode is held open, so its number is not used again."""
        names = {}
        for path in self.directory.iterdir():
            if path.is_symlink():
                names[path.name] = os.readlink(path)
                continue
            inode = names[path.name] = path.stat().st_ino
            if inode not in self.open:
                self.open[inode] = open(path, "rb")
        return names

    def _bytes(self, inode: int) -> bytes:
        self.open[inode].seek(0)
        return self.open[inode].read()

    def _watched(self, name, real):
        def call(*args, **kwargs):
            self.cut(f"before {name} {Path(args[0]).name}")
            if name == "unlink" and args[0].name.endswith(g.BACKUP_SUFFIX):
                self.gave_up_the_old = True
            done = real(*args, **kwargs)
            self.cut(f"after {name} {Path(args[0]).name}")
            return done
        return call

    def _flush(self, fd: int) -> None:
        self.cut("before a flush")
        inode = os.fstat(fd).st_ino
        if inode == self.directory.stat().st_ino:
            self.on_disk, self.pending = dict(self.names), []
        else:
            self.flushed[inode] = self._bytes(inode)
        self.cut("after a flush")

    def cut(self, moment: str) -> list[tuple]:
        """Every state the disk can be in if the power goes out now: (moment, gave up the old, contents, names)."""
        names = self._look()
        change = {name: names.get(name) for name in names.keys() | self.names.keys() if names.get(name) != self.names.get(name)}
        if change:
            self.pending.append(change)
        self.names = names
        here = []
        for kept in itertools.product([True, False], repeat=len(self.pending)):
            after = dict(self.on_disk)
            for change in itertools.compress(self.pending, kept):
                after.update(change)
            after = {name: what for name, what in after.items() if what is not None}
            for damage in range(4):
                data = {what: what if isinstance(what, str) else self._after(what, damage) for what in after.values()}
                here.append((moment, self.gave_up_the_old, data, after))
        self.cuts += here
        return here

    def _after(self, inode: int, damage: int) -> bytes:
        seen = self._bytes(inode)
        if self.flushed.get(inode) == seen:
            return seen
        half = len(seen) // 2
        return [b"", seen[:half], seen[:half] + bytes(len(seen) - half), seen][damage]

    def distinct(self) -> list[tuple]:
        return list({(gave_up, tuple(sorted((name, what, data[what]) for name, what in names.items()))): (moment, gave_up, data, names)
                     for moment, gave_up, data, names in self.cuts}.values())


def _power_back(data: dict, names: dict, directory: Path) -> None:
    """Write out one state of a `_Disk`. Two names of one file are two names of one file again."""
    directory.mkdir(parents=True)
    first = {}
    for name, what in names.items():
        path = directory / name
        if isinstance(what, str):
            path.symlink_to(what)
        elif what in first:
            os.link(first[what], path)
        else:
            path.write_bytes(data[what])
            first[what] = path


@pytest.mark.parametrize("how", ["plain", "keep-backup", "symlink", "receipt-fails", "rolled-back"])
def test_a_power_cut_at_any_moment_leaves_a_whole_model_and_the_next_graft_finishes(files, monkeypatch, how):
    cache, name, old, new = files["old"].parent, files["old"].name, files["old_bytes"], files["new"].read_bytes()
    options = {"log": lambda _: None, "keep_backup": how == "keep-backup", "replace_symlink": how == "symlink"}
    if how == "symlink":
        files["old"].symlink_to(files["old"].rename(files["tmp"] / "blob"))
    with monkeypatch.context() as patcher:
        disk = _Disk(cache, patcher)
        if how == "receipt-fails":  # its flush of the directory is then not there to help
            patcher.setattr(g, "_write_atomic", lambda *_: (_ for _ in ()).throw(OSError(28, "No space left on device")))
        if how == "rolled-back":  # what is read after the swap is wrong
            patcher.setattr(g, "tensor_state", _states(g.tensor_state, ["pre", "unknown"]))
            with pytest.raises(g.Refused, match="after the swap"):
                g.graft(files["old"], files["patch"], **options)
        else:
            assert g.graft(files["old"], files["patch"], **options)["status"] == "grafted"
        at_the_end = disk.cut("after the graft returned")

    monkeypatch.setattr(g, "_fsync", lambda fd: None)
    found = set()
    for n, (moment, gave_up, data, names) in enumerate(disk.distinct()):
        target = files["tmp"] / "after" / str(n) / name
        _power_back(data, names, target.parent)
        backup, now = Path(f"{target}{g.BACKUP_SUFFIX}"), target.read_bytes()
        assert now in (old, new), f"{moment}: the model is torn; on the disk: {sorted(names)}"
        assert gave_up or now == old or (backup.exists() and backup.read_bytes() == old), \
            f"{moment}: the old file is gone before the new one was checked; on the disk: {sorted(names)}"
        found.add(now == new)
        assert g.graft(target, files["patch"], **options)["status"] == ("already" if now == new else "grafted"), moment
        assert target.read_bytes() == new and not [p for p in target.parent.iterdir() if ".graft-" in p.name], moment
    assert found == {True, False}, "the cuts fall on both sides of the swap"

    for _, _, data, names in at_the_end:  # what the command reported is still so after a cut
        assert data[names[name]] == (old if how == "rolled-back" else new)
        assert how != "keep-backup" or data[names[name + g.BACKUP_SUFFIX]] == old


def test_a_power_cut_while_a_patch_is_replaced_leaves_the_old_patch_or_the_new_one(files, monkeypatch):
    out = files["patch"]
    before = out.read_bytes()
    with monkeypatch.context() as patcher:
        disk = _Disk(out.parent, patcher)
        g.make_patch(files["old"], files["new"], out, ("blk.40.*", "blk.39.*"))
    after = out.read_bytes()
    assert after != before
    assert {data[names[out.name]] for _, _, data, names in disk.cuts} == {before, after}
@pytest.mark.parametrize("linked", [False, True], ids=["file", "symlink"])
def test_a_graft_killed_at_any_step_can_be_run_again(files, linked):
    """SIGKILL in place of each call that changes the disk or flushes it, one call later every time. The target is
    always one whole file, and the next graft leaves nothing of the dead one but the only copy of the old file."""
    target, new_bytes, blob = files["old"], files["new"].read_bytes(), files["tmp"] / "blob"
    backup, receipt = (Path(str(target) + suffix) for suffix in (g.BACKUP_SUFFIX, g.RECEIPT_SUFFIX))
    driver = files["tmp"] / "driver.py"
    driver.write_text(textwrap.dedent(f"""
        import os, signal, sys
        sys.path.insert(0, {str(SCRIPTS)!r})
        import gguf_delta_graft as g
        left = int(sys.argv[1])
        def dies(real):
            def call(*args, **kwargs):
                global left
                if left == 0:
                    os.kill(os.getpid(), signal.SIGKILL)
                left -= 1
                return real(*args, **kwargs)
            return call
        for name in ("open", "fsync", "link", "symlink", "replace", "unlink"):
            setattr(os, name, dies(getattr(os, name)))
        g.graft({str(target)!r}, {str(files["patch"])!r}, replace_symlink={linked})
    """))
    killed = {"old": 0, "new": 0}
    for step in range(100):
        for path in (target, backup, receipt):
            path.unlink(missing_ok=True)
        (blob if linked else target).write_bytes(files["old_bytes"])
        if linked:
            target.symlink_to(blob)
        done = subprocess.run([sys.executable, str(driver), str(step)], capture_output=True, text=True, timeout=120)
        if done.returncode == 0:
            break
        assert done.returncode == -signal.SIGKILL, done.stderr
        found = {files["old_bytes"]: "old", new_bytes: "new"}.get(target.read_bytes(), "torn")
        assert found != "torn", f"killed at step {step}"
        killed[found] += 1
        kept = [backup.name] if found == "new" and os.path.lexists(backup) else []

        again = g.graft(target, files["patch"], replace_symlink=linked, log=lambda _: None)
        assert again["status"] == {"old": "grafted", "new": "already"}[found], f"killed at step {step}"
        assert (sha(target), litter(target.parent)) == (sha(files["new"]), kept), f"killed at step {step}"
        for old in [backup] * len(kept) + [blob] * linked:
            assert sha(old) == files["manifest"]["base"]["sha256"], f"{old.name}, killed at step {step}"
    assert done.returncode == 0 and min(killed.values()) >= 5, killed


def test_what_a_dead_graft_left_goes_also_when_the_file_is_the_new_one_by_now(files):
    """A graft was killed, and the new file was downloaded instead. What it left is as large as the model."""
    dead = files["old"].with_name(".model.gguf.graft-99999.tmp")
    dead.write_bytes(files["old_bytes"])
    files["old"].write_bytes(files["new"].read_bytes())
    assert g.graft(files["old"], files["patch"], dry_run=True, log=lambda _: None)["status"] == "already"
    assert dead.exists(), "a dry run removes nothing"
    said = []
    assert g.graft(files["old"], files["patch"], log=said.append)["status"] == "already"
    assert not dead.exists() and dead.name in said[0]
    assert sha(files["old"]) == sha(files["new"])


def test_a_leftover_that_cannot_be_removed_does_not_fail_the_graft(files, monkeypatch):
    dead, real, said = files["old"].with_name(".model.gguf.graft-99999.tmp"), Path.unlink, []
    dead.write_bytes(b"x")

    def unlink(self, *args, **kwargs):
        if self == dead:
            raise OSError(30, "Read-only file system")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    for status in ("grafted", "already"):
        assert g.graft(files["old"], files["patch"], log=said.append)["status"] == status
        assert "could not be removed: Read-only file system" in said[0]
        said.clear()
    assert dead.exists() and sha(files["old"]) == sha(files["new"])


def test_the_temporary_file_of_a_dead_graft_does_not_take_the_room_of_the_next_one(files, monkeypatch):
    """The disk has room for one copy, and a killed graft's copy is in it. It is removed before the room is measured."""
    cache, need = files["old"].parent, len(files["old_bytes"]) + g.SPACE_MARGIN
    dead = cache / ".model.gguf.graft-99999.tmp"
    dead.write_bytes(files["old_bytes"])
    monkeypatch.setattr(g, "_free_bytes", lambda d: need - sum(p.stat().st_blocks * 512 for p in Path(d).glob(".*.tmp")))
    assert g.graft(files["old"], files["patch"], dry_run=True, log=lambda _: None)["status"] == "dry-run"
    assert dead.exists(), "a dry run counts it as room and removes nothing"
    assert g.graft(files["old"], files["patch"], log=lambda _: None)["status"] == "grafted"
    assert litter(cache) == [] and sha(files["old"]) == sha(files["new"])


def test_the_temporary_file_of_a_dead_graft_goes_even_when_there_is_nothing_left_to_graft(files):
    """The graft was killed, and then the new file was downloaded in its place."""
    dead = files["old"].with_name(".model.gguf.graft-99999.tmp")
    dead.write_bytes(files["old_bytes"])
    files["old"].write_bytes(files["new"].read_bytes())
    assert g.graft(files["old"], files["patch"], dry_run=True, log=lambda _: None)["status"] == "already" and dead.exists()
    assert g.graft(files["old"], files["patch"], log=lambda _: None)["status"] == "already" and not dead.exists()


def test_the_temporary_files_of_this_target_are_found_whatever_its_name_and_no_others(files):
    """To a glob, `[Q8_0]` is one character out of four."""
    target = files["old"].rename(files["old"].with_name("model[Q8_0].gguf"))
    dead = target.with_name(".model[Q8_0].gguf.graft-99999.tmp")
    others = [target.with_name(name) for name in (".model0.gguf.graft-99999.tmp", ".model[Q8_0].gguf.graft-notes.tmp")]
    for path in (dead, *others):
        path.write_bytes(b"x")
    assert g.graft(target, files["patch"], log=lambda _: None)["status"] == "grafted"
    assert not dead.exists() and all(path.exists() for path in others)


def test_the_backup_another_graft_kept_is_not_taken_for_the_link_of_a_dead_one(files, monkeypatch):
    """The other graft is between its rollback link and its rename when this one starts, and has finished with
    --keep-backup when this one gets the lock. Its backup is then the only copy of the old file."""
    old, backup, real = files["old"], Path(str(files["old"]) + g.BACKUP_SUFFIX), g._locked
    os.link(old, backup)

    def after_the_other_graft(directory):
        monkeypatch.setattr(g, "_locked", real)
        renamed = files["tmp"] / "renamed.gguf"
        renamed.write_bytes(files["new"].read_bytes())
        os.replace(renamed, old)
        return real(directory)

    monkeypatch.setattr(g, "_locked", after_the_other_graft)
    assert g.graft(old, files["patch"], log=lambda _: None)["status"] == "already"
    assert backup.read_bytes() == files["old_bytes"] and sha(old) == sha(files["new"])


def test_a_backup_that_cannot_be_removed_is_reported_and_the_graft_is_still_done(files, monkeypatch, capsys):
    backup, real = Path(str(files["old"]) + g.BACKUP_SUFFIX), Path.unlink

    def unlink(self, *args, **kwargs):
        if self == backup:
            raise OSError(5, "Input/output error")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    assert g.main(["graft", "--target", str(files["old"]), "--patch", str(files["patch"])]) == 0
    said = capsys.readouterr()
    assert "could not be removed: Input/output error" in said.out and "unchanged" not in said.out + said.err
    assert sha(files["old"]) == sha(files["new"]) and backup.read_bytes() == files["old_bytes"]
    assert json.loads(Path(str(files["old"]) + g.RECEIPT_SUFFIX).read_text())["kept_backup"] == str(backup)


def test_a_file_system_without_locks_is_not_called_a_running_graft(files, monkeypatch):
    monkeypatch.setattr(g.fcntl, "flock", lambda *_: (_ for _ in ()).throw(OSError(95, "Operation not supported")))
    with pytest.raises(g.Refused, match="cannot be locked .Operation not supported."):
        g.graft(files["old"], files["patch"], log=lambda _: None)
    assert unchanged(files)


def test_the_temporary_file_reaches_the_disk_before_the_rename_and_the_rename_after(files, monkeypatch):
    """Order is the whole point: a rename that reaches the disk before the file's bytes do is a torn file after a crash."""
    events, directory = [], os.stat(files["old"].parent).st_ino
    real_fsync, real_replace, real_link = g._fsync, os.replace, os.link
    monkeypatch.setattr(g, "_fsync", lambda fd: (events.append(("flush", os.fstat(fd).st_ino)), real_fsync(fd))[1])
    monkeypatch.setattr(g.os, "replace", lambda src, dst: (events.append(("rename", os.stat(src).st_ino)), real_replace(src, dst))[1])
    monkeypatch.setattr(g.os, "link", lambda src, dst: (events.append(("link", os.stat(src).st_ino)), real_link(src, dst))[1])
    old_inode = os.stat(files["old"]).st_ino
    g.graft(files["old"], files["patch"], log=lambda _: None)
    new_inode = os.stat(files["old"]).st_ino
    # The first link is the second name that is tried, and removed, before the temporary file is written.
    assert events[:6] == [("link", old_inode), ("flush", new_inode), ("link", old_inode), ("flush", directory),
                          ("rename", new_inode), ("flush", directory)]


def test_a_patch_that_was_not_written_as_read_is_not_given_its_name(tmp_path, monkeypatch):
    old = write_model(tmp_path / "old.gguf")
    new = write_model(tmp_path / "new.gguf", {name: 1 for name in BLK40})
    real = gguf.GGUFWriter.write_tensor_data

    def one_wrong_byte(self, tensor, *args, **kwargs):
        wrong = np.array(tensor)
        wrong.reshape(-1).view(np.uint8)[5] ^= 0x40
        return real(self, wrong, *args, **kwargs)

    monkeypatch.setattr(gguf.GGUFWriter, "write_tensor_data", one_wrong_byte)
    with pytest.raises(g.Refused, match="the patch is damaged"):
        g.make_patch(old, new, tmp_path / "p.gguf")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["new.gguf", "old.gguf"]


def test_a_longer_file_with_the_same_tensors_in_the_same_places_is_not_the_base(files):
    """Every tensor the manifest names is where the manifest says, with the old bytes. The file has 32 bytes more."""
    longer = files["tmp"] / "cache" / "longer.gguf"
    longer.write_bytes(files["old_bytes"] + bytes(32))
    assert [t for t in g.read_gguf(longer).tensors] == g.read_gguf(files["old"]).tensors
    state, why = g.tensor_state(longer, files["manifest"])
    assert state == "other" and why == f"{len(files['old_bytes']) + 32} bytes, the manifest's file is {len(files['old_bytes'])}"
    with pytest.raises(g.Refused, match="not the file this patch was made from: .* bytes"):
        g.graft(longer, files["patch"], log=lambda _: None)
    assert longer.read_bytes() == files["old_bytes"] + bytes(32)


def test_a_gguf_whose_tensors_overlap_is_bad_input(tmp_path):
    """Two tensors at one offset. The reader this is built on accepts it; a graft of one would write into the other."""
    def name(text: str) -> bytes:
        return struct.pack("<Q", len(text)) + text.encode()

    def info(text: str, offset: int) -> bytes:  # one dimension of 8 float32
        return name(text) + struct.pack("<IQIQ", 1, 8, 0, offset)

    head = b"GGUF" + struct.pack("<IQQ", 3, 2, 0) + info("blk.40.a", 0) + info("blk.40.b", 0)
    head += b"\0" * (-len(head) % 32)
    path = tmp_path / "overlap.gguf"
    path.write_bytes(head + bytes(range(32)))
    assert [t.name for t in gguf.GGUFReader(str(path)).tensors] == ["blk.40.a", "blk.40.b"]
    with pytest.raises(g.BadInput, match="tensor blk.40.b at .* overlaps another"):
        g.read_gguf(path)
    path.write_bytes(head.replace(info("blk.40.b", 0), info("blk.40.b", 32)) + bytes(range(64)))
    assert [t["offset"] for t in g.read_gguf(path).tensors] == [len(head), len(head) + 32]


# ---- check ----------------------------------------------------------------------------------------------------------
BEFORE, AFTER = 1796601600 - 86400, 1796601600 + 86400  # a day either side of 2026-12-07T00:00:00Z


def test_the_default_cutoff_is_midnight_utc_on_the_seventh_of_december():
    assert g.parse_cutoff(g.DEFAULT_CUTOFF) == 1796601600 == g.parse_cutoff("2026-12-07T00:00:00Z")
    assert g.parse_cutoff("2026-12-07T18:30:00-06:00") == 1796601600 + 24 * 3600 + 1800
    with pytest.raises(g.BadInput, match="not a date"):
        g.parse_cutoff("the seventh")


def test_content_settles_it_whatever_the_dates_say(files):
    manifest, when = files["manifest"], g.parse_cutoff(g.DEFAULT_CUTOFF)
    os.utime(files["old"], (AFTER, AFTER))   # an old file copied yesterday
    os.utime(files["new"], (BEFORE, BEFORE))  # the new file with a clock that was wrong
    assert g.check_file(files["old"], manifest, when)["verdict"] == "pre"
    assert g.check_file(files["new"], manifest, when) == {"verdict": "post", "evidence": "content", "why": "3 tensors are the new ones"}
    g.graft(files["old"], files["patch"], log=lambda _: None)
    assert g.check_file(files["old"], manifest, when, full=True)["verdict"] == "post"


def test_the_full_check_reads_the_rest_of_the_file(files):
    manifest, when = files["manifest"], g.parse_cutoff(g.DEFAULT_CUTOFF)
    mixed = write_model(files["tmp"] / "mixed.gguf", {**{name: 1 for name in BLK40}, "output.weight": 9})
    assert g.check_file(mixed, manifest, when)["verdict"] == "post", "the quick check hashes blk.40 only"
    full = g.check_file(mixed, manifest, when, full=True)
    assert full["verdict"] == "unknown" and "not the published" in full["why"]
    odd = write_model(files["tmp"] / "odd.gguf", {"blk.40.norm.weight": 5})
    assert g.check_file(odd, manifest, when)["verdict"] == "unknown"


def test_without_content_a_date_can_only_prove_a_file_old(files):
    when = g.parse_cutoff(g.DEFAULT_CUTOFF)
    os.utime(files["old"], (BEFORE, BEFORE))
    stale = g.check_file(files["old"], None, when)
    assert (stale["verdict"], stale["evidence"]) == ("stale-date", "date") and "2026-12-06 00:00 UTC, before the cutoff" in stale["why"]
    os.utime(files["old"], (AFTER, AFTER))
    assert g.check_file(files["old"], None, when)["verdict"] == "after-cutoff"
    os.utime(files["old"], (when, when))
    assert g.check_file(files["old"], None, when)["verdict"] == "after-cutoff", "written at the cutoff is not before it"
    os.utime(files["old"], (when - 1, when - 1))
    assert g.check_file(files["old"], None, when)["verdict"] == "stale-date"


def test_a_half_written_file_is_not_passed_by_its_date(files):
    when = g.parse_cutoff(g.DEFAULT_CUTOFF)
    torn = files["tmp"] / "torn.gguf"
    whole = files["new"].read_bytes()
    torn.write_bytes(whole[: len(whole) // 2])
    os.utime(torn, (AFTER, AFTER))
    result = g.check_file(torn, None, when)
    assert result["verdict"] == "unknown" and "not a whole GGUF" in result["why"]
    assert g.check_cache([files["tmp"]], date_only=True, log=lambda _: None) is False, \
        "a date after the cutoff cannot pass a file the cut left half written"


def test_a_file_the_manifest_does_not_describe_falls_back_to_its_date(files):
    when = g.parse_cutoff(g.DEFAULT_CUTOFF)
    other = write_model(files["tmp"] / "q4.gguf", tensors=TENSORS[:6])
    os.utime(other, (BEFORE, BEFORE))
    result = g.check_file(other, files["manifest"], when)
    assert result["verdict"] == "stale-date" and "the manifest does not describe this file" in result["why"]
    # float32 (13,) and float16 (26,) are both 52 bytes: the same size of file, and not the manifest's tensor
    retyped = write_model(files["tmp"] / "retyped.gguf", tensors=[(n, "f16", (26,)) if n == "blk.40.norm.weight" else (n, k, s)
                                                                  for n, k, s in TENSORS])
    assert retyped.stat().st_size == files["old"].stat().st_size
    os.utime(retyped, (AFTER, AFTER))
    result = g.check_file(retyped, files["manifest"], when)
    assert result["verdict"] == "after-cutoff" and "tensor blk.40.norm.weight is F16 [26]" in result["why"]
    weights = files["tmp"] / "model.safetensors"
    weights.write_bytes(b"\0" * 64)
    os.utime(weights, (AFTER, AFTER))
    assert g.check_file(weights, files["manifest"], when)["verdict"] == "after-cutoff"


def _hub(root: Path, repo: str, name: str, source: Path, written: float) -> Path:
    """A Hugging Face hub cache holding one file: snapshots/<rev>/<name> is a link to blobs/<sha256>."""
    home = root / ("models--" + repo.replace("/", "--"))
    (home / "blobs").mkdir(parents=True, exist_ok=True)
    blob = home / "blobs" / sha(source)
    blob.write_bytes(source.read_bytes())
    os.utime(blob, (written, written))
    link = home / "snapshots" / "0123abcd" / name
    link.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(os.path.relpath(blob, link.parent), link)
    return link


def test_the_hub_cache_is_searched_and_a_link_is_dated_by_the_file_it_names(files, monkeypatch):
    hub = files["tmp"] / "hub"
    link = _hub(hub, "unsloth/Qwen4-35B-A3B-GGUF", "UD-Q4_K_XL/model.gguf", files["old"], BEFORE)
    assert g.hf_snapshots("unsloth/Qwen4-35B-A3B-GGUF", hub) == hub / "models--unsloth--Qwen4-35B-A3B-GGUF" / "snapshots"
    monkeypatch.setenv("HF_HOME", str(files["tmp"]))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    assert g.hf_snapshots("unsloth/Qwen4-35B-A3B-GGUF") == hub / "models--unsloth--Qwen4-35B-A3B-GGUF" / "snapshots"
    with pytest.raises(g.BadInput, match="not ORG/NAME"):
        g.hf_snapshots("../etc")
    assert g.find_models([hub / "models--unsloth--Qwen4-35B-A3B-GGUF" / "snapshots"]) == [link]

    said = []
    assert g.check_cache([hub], log=said.append) is False
    assert said[0].startswith(f"STALE  {link}: last written 2026-12-06")
    said.clear()
    assert g.check_cache([hub], manifest=files["manifest"], log=said.append) is False
    assert said == [f"STALE  {link}: 3 tensors are the old ones; graft the patch, or download the file again"]


def test_the_cache_passes_only_when_every_file_does(files):
    cache, manifest = files["old"].parent, files["manifest"]
    second = cache / "copy.gguf"
    second.write_bytes(files["new"].read_bytes())
    said = []
    assert g.check_cache([cache], manifest=manifest, log=said.append) is False
    assert [line.split()[0] for line in said] == ["PASS", "STALE"]
    g.graft(files["old"], files["patch"], log=lambda _: None)
    assert g.check_cache([cache], manifest=manifest, full=True, log=lambda _: None) is True

    third = write_model(cache / "odd.gguf", {"blk.40.norm.weight": 5})  # neither the old blk.40 nor the new
    said.clear()
    assert g.check_cache([cache], manifest=manifest, log=said.append) is False
    assert [line.split()[0] for line in said] == ["PASS", "PASS", "UNKNOWN"]
    third.unlink()

    for path in (files["old"], second):
        os.utime(path, (AFTER, AFTER))
    said.clear()
    assert g.check_cache([cache], log=said.append) is False, "a date after the cutoff is not proof"
    assert all(line.startswith("UNVERIFIED") and "--manifest" in line for line in said)
    assert g.check_cache([cache], date_only=True, log=lambda _: None) is True
    os.utime(second, (BEFORE, BEFORE))
    assert g.check_cache([cache], date_only=True, log=lambda _: None) is False


def test_a_link_whose_file_is_gone_is_not_passed_over(files):
    """One shard of two was pruned from the hub cache. The other one is new, and the retrain would still fail."""
    hub = files["tmp"] / "hub"
    first = _hub(hub, "o/m", "model-00001-of-00002.gguf", files["new"], AFTER)
    second = first.with_name("model-00002-of-00002.gguf")
    os.symlink("../../blobs/0000", second)
    release = release_table(files["tmp"] / "release.json", {"Q4/model.gguf": (files["old"], files["new"])})
    for how in ({"manifest": files["manifest"]}, {"date_only": True}, {"release": release}):
        said = []
        assert g.check_cache([hub], log=said.append, **how) is False
        assert said[1:] == [f"MISSING  {second}: a link to ../../blobs/0000, which is not there; download the file again"]


@pytest.mark.parametrize("blocked_shard", [False, True], ids=["absent", "directory"])
def test_a_missing_shard_is_not_passed_over(files, capsys, blocked_shard):
    """A download that died between the shards: what is there is right, and it is half a model."""
    cache = files["tmp"] / "download"
    cache.mkdir()
    first, second = (cache / f"model-0000{n}-of-00002.gguf" for n in (1, 2))
    first.write_bytes(files["new"].read_bytes())
    os.utime(first, (AFTER, AFTER))
    if blocked_shard:
        second.mkdir()
    release = release_table(files["tmp"] / "release.json", {first.name: (files["old"], files["new"])})
    for how in ({"manifest": files["manifest"]}, {"date_only": True}, {"release": release}):
        said = []
        assert g.check_cache([cache], log=said.append, **how) is False
        assert len(said) == 2 and said[0].startswith("PASS") and said[1].startswith(f"MISSING  {second}: ")
        assert g.check_cache([first], log=lambda _: None, **how) is True, "a shard asked for by name answers for itself"
    assert g.main(["check", str(cache), "--release-file", str(files["tmp"] / "release.json")]) == 1
    assert "REFUSED  do not retrain" in capsys.readouterr().out
    if blocked_shard:
        second.rmdir()
    second.write_bytes(files["new"].read_bytes())
    assert g.check_cache([cache], release=release, log=lambda _: None) is True


def test_a_linked_directory_is_searched_once(files):
    cache, disk = files["old"].parent, files["tmp"] / "disk"
    disk.mkdir()
    files["old"].rename(disk / "old.gguf")
    (cache / "new.gguf").write_bytes(files["new"].read_bytes())
    os.symlink(disk, cache / "more")
    os.symlink(cache, disk / "back")  # and a link that leads round in a circle
    assert g.find_models([cache]) == [cache / "more" / "old.gguf", cache / "new.gguf"]
    assert g.check_cache([cache], manifest=files["manifest"], log=lambda _: None) is False


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every directory")
def test_a_directory_that_cannot_be_read_is_not_an_empty_one(files, capsys):
    closed = files["new"].parent / "closed"
    closed.mkdir()
    (closed / "old.gguf").write_bytes(files["old_bytes"])
    closed.chmod(0)
    try:
        assert g.main(["check", str(files["new"].parent), "--manifest", str(files["patch"])]) == 1
    finally:
        closed.chmod(0o700)
    said = capsys.readouterr()
    assert "Permission denied" in said.err and "PASS" not in said.out


def test_an_empty_or_missing_cache_is_not_a_pass(tmp_path):
    (tmp_path / "empty").mkdir()
    (tmp_path / "empty" / "notes.txt").write_text("no model here")
    with pytest.raises(g.BadInput, match="nothing was checked"):
        g.check_cache([tmp_path / "empty"])
    with pytest.raises(g.BadInput, match="no such file or directory"):
        g.check_cache([tmp_path / "absent"])
    (tmp_path / "empty" / "model.safetensors").write_bytes(b"\0" * 8)
    os.utime(tmp_path / "empty" / "model.safetensors", (BEFORE, BEFORE))
    assert g.check_cache([tmp_path / "empty"], globs=("*.gguf", "*.safetensors"), log=lambda _: None) is False


@pytest.mark.parametrize("damage, says", [
    (lambda m: m.update(schema="selfforge-gguf-graft/0"), "schema is not"),
    (lambda m: m["result"].update(sha256="abc"), "result needs a size and a sha256"),
    (lambda m: m["base"].update(size=m["base"]["size"] + 1), "differ in size"),
    (lambda m: m.update(tensors=[]), "no tensors"),
    (lambda m: m["tensors"][0].pop("old_sha256"), "blk.40.attn_q.weight is incomplete"),
    (lambda m: m["tensors"][0].update(n_bytes=True), "incomplete"),
    (lambda m: m["tensors"][0].update(offset=m["base"]["size"]), "runs past the end"),
    (lambda m: m["tensors"].append(dict(m["tensors"][0])), "listed twice"),
])
def test_a_manifest_that_is_not_one_is_bad_input(files, tmp_path, damage, says):
    manifest = json.loads(json.dumps(files["manifest"]))
    damage(manifest)
    path = tmp_path / "m.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(g.BadInput, match=says):
        g.load_manifest(path)
    path.write_text("{not json")
    with pytest.raises(g.BadInput, match="not JSON"):
        g.load_manifest(path)


@pytest.mark.parametrize("data", [b'{"schema": "\xff"}', b"[" * 200_000], ids=["not-utf8", "too-deep"])
def test_a_manifest_that_cannot_be_read_exits_as_bad_input_and_not_as_a_refusal(files, tmp_path, capsys, data):
    path = tmp_path / "m.json"
    path.write_bytes(data)
    assert g.main(["check", str(files["new"]), "--manifest", str(path)]) == 2
    assert "the manifest is not JSON" in capsys.readouterr().err
    assert g.main(["check", str(files["new"]), "--release-file", str(path)]) == 2
    assert "not a release table (not JSON" in capsys.readouterr().err


def test_a_patch_whose_manifest_text_is_damaged_is_bad_input(files, capsys):
    data = files["patch"].read_bytes()
    assert data.count(g.SCHEMA.encode()) == 1
    files["patch"].write_bytes(data.replace(g.SCHEMA.encode(), b"\xff" + g.SCHEMA.encode()[1:]))
    assert g.main(["graft", "--target", str(files["old"]), "--patch", str(files["patch"])]) == 2
    assert f"the text of {g.MANIFEST_KEY} is not UTF-8" in capsys.readouterr().err
    assert unchanged(files)


# ---- the command line -----------------------------------------------------------------------------------------------
def test_the_commands_end_to_end_with_their_exit_codes(tmp_path, capsys):
    for name in ("cache", "upstream"):
        (tmp_path / name).mkdir()
    old = write_model(tmp_path / "cache" / "model.gguf")
    new = write_model(tmp_path / "upstream" / "model.gguf", {name: 1 for name in BLK40})
    patch = tmp_path / "blk40.gguf"
    os.utime(old, (AFTER, AFTER))

    assert g.main(["make-patch", "--old", str(old), "--new", str(new), "--out", str(patch)]) == 0
    out = capsys.readouterr().out
    assert f"new sha256 {sha(new)}" in out and "3 tensors" in out

    assert g.main(["check", str(tmp_path / "cache")]) == 1
    assert "UNVERIFIED" in capsys.readouterr().out
    assert g.main(["check", str(tmp_path / "cache"), "--date-only"]) == 0
    capsys.readouterr()
    assert g.main(["check", str(tmp_path / "cache"), "--manifest", str(patch) + ".json"]) == 1
    out = capsys.readouterr().out
    assert "STALE" in out and out.strip().endswith("REFUSED  do not retrain on this cache")

    assert g.main(["graft", "--target", str(old), "--patch", str(patch), "--dry-run"]) == 0
    assert sha(old) != sha(new)
    assert g.main(["graft", "--target", str(old), "--patch", str(patch)]) == 0
    assert sha(old) == sha(new)
    capsys.readouterr()
    assert g.main(["check", str(old), "--manifest", str(patch), "--full"]) == 0
    assert capsys.readouterr().out.strip().endswith("PASS  the retrain may read this cache")

    assert g.main(["graft", "--target", str(new), "--patch", str(new)]) == 2
    assert "BAD INPUT" in capsys.readouterr().err
    write_model(old, {"blk.40.norm.weight": 4})
    assert g.main(["graft", "--target", str(old), "--patch", str(patch)]) == 1
    assert "REFUSED" in capsys.readouterr().err
    assert g.main(["check"]) == 2
    assert g.main(["check", str(tmp_path / "cache"), "--cutoff", "soon"]) == 2
    assert g.main(["check", "--repo", "unsloth/Qwen4-35B-A3B-GGUF", "--hf-cache", str(tmp_path / "hub")]) == 2


# ---- fetch-patch: the changed tensors alone, by byte range ----------------------------------------------------------
REPO, REVISION = "org/Tiny-GGUF", "b" * 40


class _Hub(http.server.BaseHTTPRequestHandler):
    """Serves one file the way the hub does: `resolve` redirects, and the second address answers byte ranges."""

    def do_GET(self):  # noqa: N802  (the name http.server calls)
        s = self.server
        s.seen.append((self.path, self.headers.get("Range"), dict(self.headers)))
        if self.path == f"/{REPO}/resolve/{REVISION}/Q4/model.gguf":
            self.send_response(302)
            self.send_header("Location", "/cdn/blob")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path != "/cdn/blob" or s.status:
            self.send_error(s.status or 404)
            return
        first, last = map(int, self.headers["Range"].removeprefix("bytes=").split("-"))
        body = s.data if s.ignore_range else s.data[first:last + 1]
        self.send_response(200 if s.ignore_range else 206)
        if not s.ignore_range:
            # lie_range answers 206 with a well-formed Content-Range that is not the one the
            # client asked for, and the body it did ask for: only the header lies.
            self.send_header("Content-Range", f"bytes 0-{len(s.data) - 1}/{len(s.data)}"
                             if s.lie_range else f"bytes {first}-{last}/{len(s.data)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if s.drops:
            s.drops -= 1
            body = body[:s.drop_after]
        self.wfile.write(body)
        s.sent += len(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def hub(files, monkeypatch):
    """`files`, with the published file behind a loopback server and a release table that names it."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Hub)
    server.data, server.seen, server.sent = files["new"].read_bytes(), [], 0
    server.drops, server.drop_after, server.ignore_range, server.status, server.lie_range = 0, 0, False, None, False
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    monkeypatch.setattr(g, "HUB", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setattr(g, "RETRY_WAIT", 0)
    other = write_model(files["tmp"] / "upstream" / "other.gguf", title="a shard the update left alone")
    server.other = other
    server.table = files["tmp"] / "release.json"
    server.release = release_table(server.table, {"Q4/model.gguf": (files["old"], files["new"]), "Q4/other.gguf": (other, other)})
    server.out = files["tmp"] / "patches" / "fetched.gguf"
    yield server
    server.shutdown()
    server.server_close()


def release_table(path: Path, pairs: dict[str, tuple[Path, Path]]) -> dict:
    path.write_text(json.dumps({
        "schema": g.RELEASE_SCHEMA, "repo": REPO, "old_revision": "a" * 40, "new_revision": REVISION, "select": ["blk.40.*"],
        "files": [{"path": name, "size": new.stat().st_size, "old_sha256": sha(old), "new_sha256": sha(new)}
                  for name, (old, new) in pairs.items()]}))
    return g.load_release(path)


def no_patch(hub) -> bool:
    return not hub.out.exists() and not Path(f"{hub.out}.json").exists() and litter(hub.out.parent) == []


@pytest.mark.parametrize("gap", [64 << 10, 0])  # one request for the block, or one for each tensor
def test_a_fetched_patch_is_the_one_made_from_both_files_for_the_price_of_its_tensors(files, hub, monkeypatch, gap):
    monkeypatch.setattr(g, "MERGE_GAP", gap)
    monkeypatch.setenv("HF_TOKEN", "hf_not_to_be_sent")
    manifest = g.fetch_patch(files["old"], hub.out, hub.release, log=lambda _: None)
    assert manifest["tensors"] == files["manifest"]["tensors"]
    for side in ("base", "result"):
        assert manifest[side]["sha256"] == files["manifest"][side]["sha256"]
    changed = sum(t["n_bytes"] for t in manifest["tensors"])
    assert changed <= hub.sent < changed + 32 * len(BLK40)  # the tensors and at most their padding
    assert not any("Authorization" in headers for _, _, headers in hub.seen)
    assert files["old"].read_bytes() == files["old_bytes"] and litter(hub.out.parent) == []

    g.graft(files["old"], hub.out, log=lambda _: None)
    assert files["old"].read_bytes() == files["new"].read_bytes()


def test_tensors_far_apart_are_fetched_without_what_lies_between(files, hub, monkeypatch):
    monkeypatch.setattr(g, "MERGE_GAP", 32)
    names = ["blk.0.attn_q.weight", "blk.40.ffn_up.weight", "output.weight"]
    new = write_model(files["new"], {name: 1 for name in names})
    hub.data = new.read_bytes()
    release = release_table(hub.table, {"Q4/model.gguf": (files["old"], new)})
    release["select"] = names
    manifest = g.fetch_patch(files["old"], hub.out, release, log=lambda _: None)
    assert hub.sent == sum(t["n_bytes"] for t in manifest["tensors"])
    g.graft(files["old"], hub.out, log=lambda _: None)
    assert files["old"].read_bytes() == new.read_bytes()


def test_a_dropped_download_goes_on_where_it_stopped(files, hub):
    hub.drops, hub.drop_after = g.TRIES + 3, 1000  # each try gets somewhere, so none of them is the last
    g.fetch_patch(files["old"], hub.out, hub.release, log=lambda _: None)
    starts = [int(r.removeprefix("bytes=").split("-")[0]) for path, r, _ in hub.seen if path == "/cdn/blob"]
    assert [b - a for a, b in zip(starts, starts[1:])] == [1000] * (g.TRIES + 3)
    g.graft(files["old"], hub.out, log=lambda _: None)
    assert files["old"].read_bytes() == files["new"].read_bytes()


def test_a_fetch_that_is_killed_leaves_nothing(files, hub):
    """A real process, killed with SIGKILL when the tensors are on the disk and before there is a patch."""
    driver = textwrap.dedent(f"""
        import os, signal, sys
        sys.path.insert(0, {str(SCRIPTS)!r})
        import gguf_delta_graft as g
        g.HUB = {g.HUB!r}
        g._write_patch = lambda *_: os.kill(os.getpid(), signal.SIGKILL)
        g.fetch_patch({str(files["old"])!r}, {str(hub.out)!r}, g.load_release({str(hub.table)!r}))
    """)
    done = subprocess.run([sys.executable, "-c", driver], capture_output=True, text=True, timeout=120)
    assert done.returncode == -signal.SIGKILL and hub.sent > 0, done.stderr
    assert no_patch(hub)


@pytest.mark.parametrize("break_it, error, says, tries", [
    (lambda s: vars(s).update(drops=99, drop_after=0), OSError, "closed early", g.TRIES),
    (lambda s: vars(s).update(status=503), OSError, "503", g.TRIES),
    (lambda s: vars(s).update(status=403), g.Refused, "403", 1),
    (lambda s: vars(s).update(ignore_range=True), g.Refused, "answered 200", 1),
    (lambda s: vars(s).update(data=s.data + b"\0"), g.Refused, "asked for", 1),
])
def test_a_download_that_cannot_be_had_leaves_nothing(files, hub, break_it, error, says, tries):
    break_it(hub)
    with pytest.raises(error, match=says):
        g.fetch_patch(files["old"], hub.out, hub.release, log=lambda _: None)
    assert sum(path == "/cdn/blob" for path, _, _ in hub.seen) == tries
    assert no_patch(hub) and files["old"].read_bytes() == files["old_bytes"]


def test_damage_on_the_way_and_a_change_outside_the_block_make_no_patch(files, hub):
    good = hub.data
    at = files["manifest"]["tensors"][1]["offset"] + 5
    hub.data = good[:at] + bytes([good[at] ^ 1]) + good[at + 1:]
    with pytest.raises(g.Refused, match="is not the published file"):
        g.fetch_patch(files["old"], hub.out, hub.release, log=lambda _: None)
    assert no_patch(hub)

    for versions, title in (({"output.weight": 1}, "tiny-qwen4"), ({"blk.0.attn_q.weight": 1}, "tiny-qwen4"), ({}, "tiny-qwen5")):
        new = write_model(files["new"], {**{name: 1 for name in BLK40}, **versions}, title=title)
        hub.data = new.read_bytes()
        with pytest.raises(g.Refused, match="changed more than blk.40"):
            g.fetch_patch(files["old"], hub.out, release_table(hub.table, {"Q4/model.gguf": (files["old"], new)}), log=lambda _: None)
        assert no_patch(hub)


def test_nothing_is_downloaded_for_a_file_a_patch_cannot_help(files, hub, monkeypatch):
    cache = files["old"].parent
    data = bytearray(files["old_bytes"])
    data[-1] ^= 1
    files["old"].write_bytes(data)
    with pytest.raises(g.Refused, match="from before the update"):
        g.fetch_patch(files["old"], hub.out, hub.release)
    files["old"].write_bytes(files["new"].read_bytes())
    with pytest.raises(g.Refused, match="already the published file"):
        g.fetch_patch(files["old"], hub.out, hub.release)
    (cache / "other.gguf").write_bytes(hub.other.read_bytes())
    with pytest.raises(g.Refused, match="did not change"):
        g.fetch_patch(cache / "other.gguf", hub.out, hub.release)
    (cache / "renamed.gguf").write_bytes(files["old_bytes"])
    with pytest.raises(g.BadInput, match="not the name of a file"):
        g.fetch_patch(cache / "renamed.gguf", hub.out, hub.release)
    files["old"].write_bytes(files["old_bytes"])
    monkeypatch.setattr(g, "_free_bytes", lambda _: g.SPACE_MARGIN)
    with pytest.raises(g.Refused, match="bytes free"):
        g.fetch_patch(files["old"], hub.out, hub.release)
    assert hub.seen == [] and no_patch(hub)


def test_a_patch_is_not_written_over_a_file_it_is_made_from(files, hub):
    link = files["tmp"] / "patches" / "link.gguf"
    os.link(files["old"], link)
    for out in (files["old"], link):
        with pytest.raises(g.BadInput, match="made from"):
            g.make_patch(files["old"], files["new"], out)
        with pytest.raises(g.BadInput, match="made from"):
            g.fetch_patch(files["old"], out, hub.release)
    with pytest.raises(g.BadInput, match="made from"):
        g.make_patch(files["old"], files["new"], files["new"])
    assert files["old"].read_bytes() == files["old_bytes"] and hub.seen == []


# ---- check --release: every shard by its hash -----------------------------------------------------------------------
def test_a_shard_the_update_left_alone_passes_by_its_hash_and_not_by_its_date(files, hub):
    """The Qwen4 cache after a graft: shard 1 is new, shard 2 is right and was written before the cutoff."""
    cache = files["old"].parent
    shard2 = cache / "other.gguf"
    shard2.write_bytes(hub.other.read_bytes())
    os.utime(shard2, (BEFORE, BEFORE))
    said = []
    assert not g.check_cache([cache], release=hub.release, log=said.append)
    assert [line.split()[0] for line in said] == ["STALE", "PASS"] and "did not change" in said[1]

    g.graft(files["old"], files["patch"], log=lambda _: None)
    assert g.check_cache([cache], release=hub.release, log=lambda _: None)
    said.clear()
    assert not g.check_cache([cache], manifest=files["manifest"], log=said.append)  # a manifest knows one file only
    assert "--release" in said[1]

    shard2.write_bytes(shard2.read_bytes()[:-1] + b"?")
    said.clear()
    assert not g.check_cache([cache], release=hub.release, log=said.append)
    assert [line.split()[0] for line in said] == ["PASS", "UNKNOWN"]


def test_a_release_table_is_not_mixed_with_weaker_evidence(files, hub):
    for more in ({"manifest": files["manifest"]}, {"date_only": True}):
        with pytest.raises(g.BadInput, match="settles every file"):
            g.check_cache([files["new"]], release=hub.release, **more)


def test_a_blob_linked_from_two_snapshots_is_hashed_once(files, hub, monkeypatch):
    for name in ("one", "two"):
        (files["tmp"] / "snapshots" / name).mkdir(parents=True)
        (files["tmp"] / "snapshots" / name / "model.gguf").symlink_to(files["new"])
    hashed = []
    whole = g.hash_file
    monkeypatch.setattr(g, "hash_file", lambda path: hashed.append(path) or whole(path))
    assert g.check_cache([files["tmp"] / "snapshots"], release=hub.release, log=lambda _: None)
    assert len(hashed) == 1


def test_the_commands_fetch_graft_and_check(files, hub, capsys):
    cache, table = str(files["old"].parent), ["--release-file", str(hub.table)]
    assert g.main(["check", cache, *table]) == 1
    assert g.main(["fetch-patch", "--target", str(files["old"]), "--out", str(hub.out), *table]) == 0
    assert f"new sha256 {sha(files['new'])}" in capsys.readouterr().out
    assert g.main(["graft", "--target", str(files["old"]), "--patch", str(hub.out)]) == 0
    assert g.main(["check", cache, *table]) == 0
    assert g.main(["fetch-patch", "--target", str(files["old"]), "--out", str(hub.out), *table]) == 1
    assert g.main(["check", cache, *table, "--date-only"]) == 2
    assert g.main(["check", cache, "--release"]) == 1  # the table in the repository does not know this file
    assert "unsloth/Qwen4-35B-A3B-GGUF" in capsys.readouterr().out


def test_the_table_in_the_repository_describes_the_update_of_7_december():
    release = g.load_release()
    files = {f["path"]: f for f in release["files"]}
    changed = {path for path, f in files.items() if f["old_sha256"] != f["new_sha256"]}
    shard = "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-0000{}-of-00002.gguf"
    assert shard.format(1) in changed and shard.format(2) not in changed
    assert files[shard.format(1)]["size"] + files[shard.format(2)]["size"] == 36_239_364_384
    assert (len(files), len(changed)) == (51, 24)


@pytest.mark.parametrize("break_it, error, says", [
    # 206 whose Content-Range names bytes the client did not ask for, body correct: only the header lies.
    (lambda s: vars(s).update(lie_range=True), g.Refused, "asked for"),
    (lambda s: vars(s).update(status=416), g.Refused, "416"),
])
def test_a_range_answer_that_does_not_name_the_asked_bytes_writes_no_patch(files, hub, break_it, error, says):
    break_it(hub)
    with pytest.raises(error, match=says):
        g.fetch_patch(files["old"], hub.out, hub.release, log=lambda _: None)
    assert no_patch(hub) and files["old"].read_bytes() == files["old_bytes"]


def test_a_corrupt_patch_or_target_header_refuses_and_leaves_the_target_whole(files, tmp_path):
    """A header that no reader accepts must fail before anything is written, on either file."""
    target = files["tmp"] / "cache" / "model.gguf"
    good_patch = tmp_path / "patches" / "good.patch.gguf"
    g.make_patch(files["old"], files["new"], good_patch)

    raw = bytearray(files["patch"].read_bytes())
    raw[0:8] = b"NOTGGUF!"
    files["patch"].write_bytes(raw)
    whole = sha(target)
    with pytest.raises(g.BadInput, match="not a GGUF file that can be read"):
        g.graft(target, files["patch"])
    assert sha(target) == whole and litter(target.parent) == []

    raw = bytearray(target.read_bytes())
    raw[0:8] = b"NOTGGUF!"
    target.write_bytes(raw)
    corrupt = sha(target)
    with pytest.raises(g.BadInput, match="not a GGUF file that can be read"):
        g.graft(target, good_patch)
    assert sha(target) == corrupt and litter(target.parent) == []


@pytest.mark.parametrize("change", [
    {"schema": "x"}, {"repo": "nope"}, {"repo": "a/b/../c"}, {"new_revision": "main"}, {"select": []}, {"files": []},
    {"files": [{"path": "a.gguf", "size": 1, "old_sha256": "0" * 64}]},
    {"files": [{"path": p, "size": 1, "old_sha256": "0" * 64, "new_sha256": "1" * 64} for p in ("x/a.gguf", "y/a.gguf")]},
])
def test_a_damaged_release_table_is_bad_input(tmp_path, change):
    path = tmp_path / "release.json"
    path.write_text(json.dumps({**json.loads(g.DEFAULT_RELEASE.read_text()), **change}))
    with pytest.raises(g.BadInput, match="not a release table"):
        g.load_release(path)
    path.write_text("{not json")
    with pytest.raises(g.BadInput, match="not JSON"):
        g.load_release(path)
    with pytest.raises(g.BadInput):
        g.load_release(tmp_path / "missing.json")
def test_check_with_no_paths_is_bad_input(tmp_path, capsys):
    assert g.main(["check"]) == 2
    assert "check needs a file, a directory or --repo" in capsys.readouterr().err


def test_a_selection_that_matches_no_tensor_is_refused(files, tmp_path, capsys):
    assert g.main(["make-patch", "--old", str(files["old"]), "--new", str(files["new"]),
                   "--out", str(tmp_path / "none.gguf"), "--tensors", "does-not-exist.*"]) == 1
    err = capsys.readouterr().err
    assert "no tensor in" in err and "does-not-exist.*" in err and str(files["old"]) in err


def test_changes_outside_the_selection_are_refused_with_a_widen_hint(files, tmp_path, capsys):
    (tmp_path / "upstream2").mkdir()
    wider = write_model(tmp_path / "upstream2" / "model.gguf",
                        {**{n: 1 for n in BLK40}, "token_embd.weight": 3})
    assert g.main(["make-patch", "--old", str(files["old"]), "--new", str(wider),
                   "--out", str(tmp_path / "wide.gguf"), "--tensors", "blk.40.*"]) == 1
    err = capsys.readouterr().err
    assert "the files also differ outside" in err and "widen --tensors" in err


def test_the_decoy_and_an_unchanged_selection_name_the_problem(files, tmp_path, capsys):
    (tmp_path / "upstream3").mkdir()
    decoy = write_model(tmp_path / "upstream3" / "model.gguf", {"blk.400.decoy.weight": 4})
    assert g.main(["make-patch", "--old", str(files["old"]), "--new", str(decoy),
                   "--out", str(tmp_path / "decoy.gguf"), "--tensors", "blk.40.*"]) == 1
    err = capsys.readouterr().err
    assert "the files also differ outside" in err and "blk.400.decoy.weight" in err

    (tmp_path / "upstream4").mkdir()
    same = write_model(tmp_path / "upstream4" / "model.gguf")
    assert g.main(["make-patch", "--old", str(files["old"]), "--new", str(same),
                   "--out", str(tmp_path / "same.gguf"), "--tensors", "blk.40.*"]) == 1
    assert "same in both files: nothing to graft" in capsys.readouterr().err


# ---- a model file is told by what it holds, and a flag that could do nothing is refused --------------------------------
@pytest.mark.parametrize("name", ["9a246475f213489e57de82cea4838838f71d82c1", "MODEL.GGUF", "model.gguf.pre-graft"],
                         ids=["hub-blob", "upper-case", "kept-backup"])
def test_an_old_model_under_a_name_without_gguf_is_stale_and_not_passed_by_its_date(files, name, capsys):
    """The hub cache keeps a model as a blob named by its hash. With the manifest at hand the old one was judged by
    its date: UNVERIFIED with the advice to pass --manifest, and a pass with --date-only."""
    blob = files["tmp"] / "blobs" / name
    blob.parent.mkdir()
    blob.write_bytes(files["old_bytes"])
    os.utime(blob, (AFTER, AFTER))
    when = g.parse_cutoff(g.DEFAULT_CUTOFF)
    assert g.check_file(blob, files["manifest"], when) == {"verdict": "pre", "evidence": "content", "why": "3 tensors are the old ones"}
    assert g.main(["check", str(blob), "--manifest", str(files["patch"]), "--date-only"]) == 1
    assert f"STALE  {blob}" in capsys.readouterr().out
    assert g.check_cache([blob.parent], manifest=files["manifest"], date_only=True, globs=("*",), log=lambda _: None) is False
    blob.write_bytes(files["new"].read_bytes())
    os.utime(blob, (BEFORE, BEFORE))  # the new file with a clock that was wrong
    assert g.check_file(blob, files["manifest"], when, full=True)["verdict"] == "post"


def test_half_a_model_under_a_name_without_gguf_is_not_passed_by_its_date(files):
    half = files["tmp"] / "blobs" / "395c2816afa6350a6ad980d892c562912962d59c"
    half.parent.mkdir()
    half.write_bytes(files["old_bytes"][: len(files["old_bytes"]) // 2])
    os.utime(half, (AFTER, AFTER))
    result = g.check_file(half, None, g.parse_cutoff(g.DEFAULT_CUTOFF))
    assert result["verdict"] == "unknown" and "not a whole GGUF" in result["why"]
    assert g.check_cache([half], date_only=True, log=lambda _: None) is False
    # what is no GGUF by its name or by its first bytes is still judged by its date, as --date-only is there for
    note = files["tmp"] / "blobs" / "model.gguf.graft.json"
    note.write_text("{}")
    os.utime(note, (AFTER, AFTER))
    assert g.check_file(note, files["manifest"], g.parse_cutoff(g.DEFAULT_CUTOFF))["verdict"] == "after-cutoff"


def test_full_without_a_published_hash_is_bad_input_and_not_a_check_by_date(files, capsys):
    """--full hashes the whole file against the manifest's result. Without a manifest it did nothing, and with
    --date-only the file passed by its date under a flag that asks for every byte."""
    os.utime(files["old"], (AFTER, AFTER))
    for extra in ([], ["--date-only"]):
        assert g.main(["check", str(files["old"]), "--full", *extra]) == 2
        assert "--full hashes each whole file against the published one" in capsys.readouterr().err
    with pytest.raises(g.BadInput, match="give --manifest"):
        g.check_cache([files["old"]], full=True, date_only=True, log=lambda _: None)
    assert g.check_cache([files["new"]], manifest=files["manifest"], full=True, log=lambda _: None) is True


def test_the_hint_of_a_file_the_manifest_does_not_describe_does_not_ask_for_the_manifest(files, capsys):
    other = write_model(files["tmp"] / "q4.gguf", tensors=TENSORS[:6])
    os.utime(other, (AFTER, AFTER))
    assert g.main(["check", str(other), "--manifest", str(files["patch"])]) == 1
    out = capsys.readouterr().out
    assert "the manifest does not describe this file" in out and "pass --manifest" not in out
    assert "--date-only accepts the date" in out
    assert g.main(["check", str(other)]) == 1
    assert "pass --manifest to check its content" in capsys.readouterr().out


@pytest.mark.parametrize("command", ["make-patch", "fetch-patch"])
def test_the_manifest_beside_the_patch_is_not_written_over_a_file_the_patch_is_made_from(files, hub, command):
    """OUT.json is written as well as OUT. A model whose name is the patch's name with .json was replaced by it."""
    model = files["tmp"] / "cache" / "p.gguf.json"
    os.link(files["old"], model)  # the cached model under a second name, which is the name of the manifest
    out = files["tmp"] / "cache" / "p.gguf"
    with pytest.raises(g.BadInput, match=r"p\.gguf\.json, the manifest beside --out, is .*which the patch is made from"):
        if command == "make-patch":
            g.make_patch(model, files["new"], out)
        else:
            g.fetch_patch(files["old"], out, hub.release, log=lambda _: None)
    assert model.read_bytes() == files["old_bytes"] and not out.exists()


@pytest.mark.parametrize("change", ["same-tensors", "same-file"])
def test_a_manifest_that_changes_nothing_is_bad_input_and_does_not_pass_the_old_file(files, tmp_path, change, capsys):
    """Its "new" tensors are the old ones, so `check` said PASS for the file from before the update."""
    manifest = json.loads(json.dumps(files["manifest"]))
    if change == "same-tensors":
        for tensor in manifest["tensors"]:
            tensor["new_sha256"] = tensor["old_sha256"]
    else:
        manifest["result"]["sha256"] = manifest["base"]["sha256"]
    path = tmp_path / "nothing.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(g.BadInput, match="it changes nothing"):
        g.load_manifest(path)
    assert g.main(["check", str(files["old"]), "--manifest", str(path)]) == 2
    assert "it changes nothing" in capsys.readouterr().err
