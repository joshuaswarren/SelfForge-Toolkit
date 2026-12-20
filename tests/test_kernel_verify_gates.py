"""Tests for scripts/kernel_verify_gates.py (wxray 4-gate port).

The bounds gate hands the candidate a raw (addr, length) pointer contract,
matching wxray's C kernels; overruns are exercised with ctypes writes.
"""
from __future__ import annotations

import ctypes

import pytest

from kernel_verify_gates import (
    check_bounds,
    cold_copy_bandwidth,
    guarded_buffer,
    roofline_pct,
    sha256_parity,
    verify_kernel,
)


def test_guard_page_allocates_user_len_with_guard_page():
    mm, view, offset = guarded_buffer(64)
    try:
        # the usable region ends exactly at the guard boundary (page 4096)
        assert offset == 4096 - 64 and len(view) == 64
        view[:64] = b"a" * 64  # in-bounds write is fine
    finally:
        view.release()
        mm.close()


def test_check_bounds_catches_guard_page_overrun():
    """A candidate that writes one byte past its length faults on the
    PROT_NONE guard page; the fork-isolated grader reports it as a fail."""

    def overrunner(addr, length):  # pragma: no cover - runs in the child
        ctypes.memset(addr, 0xAA, length + 64)  # crosses the guard page

    report = check_bounds(overrunner, user_len=64, timeout=15.0)
    assert report["pass"] is False
    assert "crashed" in report["detail"]


def test_check_bounds_passes_in_bounds_memset():
    def in_bounds(addr, length):  # pragma: no cover - runs in the child
        ctypes.memset(addr, 0x41, length)

    report = check_bounds(in_bounds, user_len=1024, timeout=15.0)
    assert report["pass"] is True


def test_parity_bit_exact_and_mismatch():
    ok = sha256_parity(bytes.upper, bytes.upper, [b"abc", b"xyz"])
    assert ok["pass"] and ok["payloads"] == 2
    bad = sha256_parity(bytes.upper, bytes.lower, [b"abc"])
    assert not bad["pass"] and bad["mismatches"] == [0]


def test_cold_ring_bandwidth_is_positive_and_sane():
    bw = cold_copy_bandwidth(ring_bytes=256 << 20, rounds=1)
    # DRAM copy on any 2020s machine is >= 1 GB/s; python slice-copy is
    # slower than memmove but should stay above 100 MB/s.
    assert 1e8 < bw < 1e11


def test_cold_ring_rejects_warm_sizes():
    with pytest.raises(ValueError):
        cold_copy_bandwidth(ring_bytes=4 << 20)


def test_roofline_pct_bounds():
    bw = cold_copy_bandwidth(rounds=1)
    assert roofline_pct(bw * 0.5, ref_bw=bw) == pytest.approx(50.0, abs=0.1)
    with pytest.raises(ValueError):
        roofline_pct(-1)


def test_verify_kernel_end_to_end():
    rep = verify_kernel(bytes.upper, b"hello gates", b"HELLO GATES")
    assert rep["schema"] == "kernel-verify-gates/1"
    assert rep["pass"] is True
    assert rep["roofline_pct"] is not None and 0 < rep["roofline_pct"] < 200
    assert {g["gate"] for g in rep["gates"]} >= {"bounds", "parity"}


def test_verify_kernel_bounds_gate_catches_faulting_candidate():
    """wA regression: the bounds gate must run the CANDIDATE, not an
    internal safe helper. A candidate that memsets far past its own small
    buffer segfaults inside the forked child; verify_kernel must report the
    bounds gate failed and the overall pass as False."""

    def crasher(x: bytes) -> bytes:  # pragma: no cover - child body
        import ctypes

        buf = ctypes.create_string_buffer(4)
        ctypes.memset(buf, 0x41, 65536)  # guaranteed overrun -> SIGSEGV
        return x.upper()

    rep = verify_kernel(crasher, b"boom", b"BOOM")
    bounds = [g for g in rep["gates"] if g["gate"] == "bounds"][0]
    assert bounds["pass"] is False
    assert rep["pass"] is False
