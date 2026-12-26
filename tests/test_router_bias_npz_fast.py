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
from pathlib import Path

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


def test_npz_handle_is_reused_not_reopened():
    with tempfile.TemporaryDirectory() as td:
        p = _npz(Path(td) / "m.npz", 20)
        g._NPZ_HANDLES.clear()
        tensors, _ = g._scan_npz([p])
        for t in tensors:
            g.tensor_is_zero(t)
        assert len(g._NPZ_HANDLES) == 1
        assert g._npz_for(p) is g._NPZ_HANDLES[str(p)]
        g._NPZ_HANDLES.clear()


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


def test_handles_close_when_the_invocation_completes():
    """Archive handles are scoped to the outermost public call."""
    import os
    bias_member = "model/layers/0/mlp/gate/router_bias.npy"
    live = _npy_payload((8,), "<f4", struct.pack("<8f", *([0.5] * 8)))
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ck.npz"
        with zipfile.ZipFile(p, "w") as zf:
            zf.writestr(bias_member, live)
        g.check_checkpoint(p, require_router_bias=True)
        assert not g._NPZ_HANDLES and not g._NPZ_SIGS
        assert g._NPZ_DEPTH[0] == 0
        os.unlink(p)  # no open handle pins the file
