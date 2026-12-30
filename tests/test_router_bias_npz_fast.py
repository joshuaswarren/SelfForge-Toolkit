"""Parity tests for the npz fast path in ``router_bias_reload_guard``.

The scan used to reopen ``ZipFile`` per member (O(members^2) directory
parses) and reopen it again per tensor read. These tests pin the shipped
single-handle + local-header read path to byte-identical behavior against
the verbatim pre-change chain (imported from the ABBA bench): stored and
deflated members, big-endian payloads, tensor reads, and full receipts.

Pure stdlib: no numpy, no torch.
"""
import json
import struct
import sys
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import bench_router_bias_npz as bench  # noqa: E402
import router_bias_reload_guard as g  # noqa: E402


def _npy(shape, descr="<f4", fill=0):
    n = 1
    for d in shape:
        n *= d
    width = int(descr[-1])
    data = bytes((i * 7 + fill) % 256 for i in range(n * width))
    hdr = repr({"descr": descr, "fortran_order": False,
                "shape": shape}).encode("latin1")
    pad = 64 - ((10 + len(hdr)) % 64)
    hdr += b" " * (pad - 1) + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr)) + hdr + data


def _npz(path, members, compress=zipfile.ZIP_STORED):
    with zipfile.ZipFile(path, "w", compress) as zf:
        for i in range(members):
            if i % 10 == 0:
                zf.writestr(f"model/layers/{i}/mlp/gate/"
                            f"e_score_correction_bias.npy",
                            _npy((384,), fill=i))
            elif i % 10 == 3:
                zf.writestr(f"model/layers/{i}/mlp/gate/router_bias.npy",
                            _npy((8,), descr=">f4"))
            else:
                zf.writestr(f"model/layers/{i}/attn/wq.npy", _npy((64,)))
    return path


def test_scan_npz_matches_old_chain_member_for_member():
    with tempfile.TemporaryDirectory() as td:
        p = _npz(Path(td) / "m.npz", 120)
        new_t, new_total = g._scan_npz([p])
        old_t, old_total = bench._old_scan_npz([p])
        assert new_total == old_total
        assert [(t.name, t.variant, t.layer, t.shape, t.dtype, t.nbytes,
                 t.data_offset, t.zip_data_offset, t.swap_width)
                for t in new_t] == [
                (t.name, t.variant, t.layer, t.shape, t.dtype, t.nbytes,
                 t.data_offset, t.zip_data_offset, t.swap_width)
                for t in old_t]


def test_deflated_members_still_scan_and_read():
    with tempfile.TemporaryDirectory() as td:
        p = _npz(Path(td) / "d.npz", 30, zipfile.ZIP_DEFLATED)
        tensors, total = g._scan_npz([p])
        assert total == 30 and len(tensors) == 6
        for t in tensors:
            assert not g.tensor_is_zero(t)
            assert g.tensor_sha256(t)


def test_tensor_reads_match_old_chain():
    with tempfile.TemporaryDirectory() as td:
        p = _npz(Path(td) / "m.npz", 40)
        tensors, _ = g._scan_npz([p])
        for t in tensors:
            new_zero = g.tensor_is_zero(t)
            new_sha = g.tensor_sha256(t)
            saved = g._iter_tensor_bytes
            g._iter_tensor_bytes = bench._old_iter_tensor_bytes
            try:
                old_zero = g.tensor_is_zero(t)
                old_sha = g.tensor_sha256(t)
            finally:
                g._iter_tensor_bytes = saved
            assert (new_zero, new_sha) == (old_zero, old_sha)


def test_big_endian_member_payload_byteswaps_like_old():
    with tempfile.TemporaryDirectory() as td:
        p = _npz(Path(td) / "m.npz", 40)
        tensors, _ = g._scan_npz([p])
        be = [t for t in tensors if t.swap_width]
        assert be, "expected >f4 members to keep swap_width"
        for t in be:
            new = b"".join(g._iter_tensor_bytes(t))
            saved = g._iter_tensor_bytes
            g._iter_tensor_bytes = bench._old_iter_tensor_bytes
            try:
                old = b"".join(g._iter_tensor_bytes(t))
            finally:
                g._iter_tensor_bytes = saved
            assert new == old


def test_full_receipt_identical_to_old_chain():
    with tempfile.TemporaryDirectory() as td:
        p = _npz(Path(td) / "model.npz", 60)
        new = g.check_checkpoint(p)
        g._scan_npz = bench._old_scan_npz
        g._iter_tensor_bytes = bench._old_iter_tensor_bytes
        try:
            old = g.check_checkpoint(p)
        finally:
            g._scan_npz = bench._scan_npz_new
            g._iter_tensor_bytes = bench._iter_tensor_bytes_new
        assert json.dumps(new, sort_keys=True) == json.dumps(old, sort_keys=True)


@pytest.fixture
def opened_archives(monkeypatch):
    opened = []
    zipfile_cls = zipfile.ZipFile

    def track_open(*args, **kwargs):
        archive = zipfile_cls(*args, **kwargs)
        if archive.mode == "r":
            opened.append(archive)
        return archive

    monkeypatch.setattr(zipfile, "ZipFile", track_open)
    return opened


def test_npz_handle_is_reused_and_closed(tmp_path, opened_archives):
    path = _npz(tmp_path / "model.npz", 20)
    report = g.check_checkpoint(path, require_router_bias=True)
    assert len(report["tensors"]) == 4
    assert len(opened_archives) == 2  # one scan, one shared payload archive
    assert all(archive.fp is None for archive in opened_archives)


def test_standalone_read_closes_npz_archive(tmp_path, opened_archives):
    path = _npz(tmp_path / "model.npz", 10)
    tensor = g.scan_checkpoint(path).router_tensors[0]
    assert g.decode_float_values(tensor)
    assert len(opened_archives) == 2
    assert all(archive.fp is None for archive in opened_archives)


def test_concurrent_checks_own_separate_handles(tmp_path, monkeypatch, opened_archives):
    path = _npz(tmp_path / "model.npz", 10)
    scan = g._scan_npz
    ready = Barrier(2, timeout=10)

    def scan_together(files):
        result = scan(files)
        ready.wait()
        return result

    monkeypatch.setattr(g, "_scan_npz", scan_together)
    with ThreadPoolExecutor(2) as executor:
        left, right = executor.map(g.check_checkpoint, [path, path])
    assert left == right
    assert len(opened_archives) == 4
    assert all(archive.fp is None for archive in opened_archives)


def _npy_payload(shape, descr, payload):
    hdr = repr({"descr": descr, "fortran_order": False,
                "shape": shape}).encode("latin1")
    pad = 64 - ((10 + len(hdr)) % 64)
    hdr += b" " * (pad - 1) + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr)) + hdr + payload


def test_atomic_replace_at_same_path_invalidates_cached_handle():
    """check_checkpoint must not read a stale inode: an atomically replaced
    checkpoint at the same path is a different archive (review repro)."""
    import os
    bias_member = "model/layers/0/mlp/gate/router_bias.npy"
    live = _npy_payload((8,), "<f4", struct.pack("<8f", *([0.5] * 8)))
    dead = _npy_payload((8,), "<f4", b"\x00" * 32)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ck.npz"
        with zipfile.ZipFile(p, "w") as zf:
            zf.writestr(bias_member, live)
        r1 = g.check_checkpoint(p, require_router_bias=True)
        assert r1["ok"] is True, r1
        staging = Path(td) / "ck.tmp"
        with zipfile.ZipFile(staging, "w") as zf:
            zf.writestr(bias_member, dead)
        os.replace(staging, p)
        r2 = g.check_checkpoint(p, require_router_bias=True)
        assert r2["ok"] is False, r2
        assert any(t["zeroed"] for t in r2["tensors"]
                   if "router_bias" in t["name"])


def test_stored_member_npy_header_never_reads_past_member():
    """A stored member whose declared size is smaller than its npy header
    must fail the header read instead of sliding into the next member's
    bytes — the raw-archive read is bounded to the member's region."""
    import struct as st
    live = _npy_payload((4,), "<f4", st.pack("<4f", *([0.5] * 4)))
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "t.npz"
        with zipfile.ZipFile(p, "w") as zf:
            zf.writestr("a.npy", live)
            zf.writestr("b.npy", live)
        with zipfile.ZipFile(p) as zf:
            a_off = zf.getinfo("a.npy").header_offset
        blob = bytearray(p.read_bytes())
        new_size = 8  # magic + version only: the hlen field overruns the member
        st.pack_into("<I", blob, a_off + 18, new_size)  # local header size
        pos = blob.find(b"PK\x01\x02")
        while pos != -1:
            nlen = st.unpack_from("<H", blob, pos + 28)[0]
            if bytes(blob[pos + 46:pos + 46 + nlen]) == b"a.npy":
                st.pack_into("<I", blob, pos + 20, new_size)  # central dir size
                break
            pos = blob.find(b"PK\x01\x02", pos + 1)
        p.write_bytes(blob)
        with pytest.raises(g.CheckpointError, match="truncated"):
            g._scan_npz([p])
