#!/usr/bin/env python3
"""Four kernel-verification gate helpers for the OptBench / RSI-3 grader.

Ported from CerebralCoding/wxray (MIT), csrc/harness/neon_runner.cpp:
  - GuardedBuffer        guard-page bounds checking (PROT_NONE page flush
                         against the user buffer's end)
  - fork_isolate_parity  run the candidate in a forked child so a SIGSEGV
                         or overrun is a captured failure, not a dead grader
  - cold DRAM ring       a >=256 MB sequential ring that exceeds Apple
                         Silicon SLC (128 MB) so bandwidth numbers are
                         DRAM-cold, not cache-warm
  - Sha256Streamer       streaming bit-exact output parity
Upstream (c) CerebralCoding, MIT License. This port is MIT, same license;
upstream copyright and permission notice preserved per the MIT terms.

Python-grader adaptations: the candidate is any callable operating on a
bytes/bytearray buffer; guard pages come from mmap; fork isolation uses
multiprocessing with the fork start method; the copy-bandwidth roofline is
measured with the platform memmove (slice assignment), matching wxray's
"express kernel throughput as a percentage of empirical copy bandwidth".

Usage from the grader:

    from kernel_verify_gates import verify_kernel

    report = verify_kernel(candidate, input_bytes, expected_output_bytes)
    assert report["pass"], report

or standalone:

    python3 scripts/kernel_verify_gates.py --selfcheck
"""
from __future__ import annotations

import gc
import hashlib
import math
import mmap
import multiprocessing
import os
import statistics
import struct
import sys
import tempfile
import time
from pathlib import Path

SCHEMA = "kernel-verify-gates/1"

# WXRAY-MIT-NOTICE: portions ported from CerebralCoding/wxray
# (https://github.com/CerebralCoding/wxray), csrc/harness/neon_runner.cpp,
# Copyright (c) CerebralCoding, MIT License.
# Permission is hereby granted, free of charge, to any person obtaining a
# copy of this software and associated documentation files (the "Software"),
# to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense,
# and/or sell copies of the Software, and to permit persons to whom the
# Software is furnished to do so, subject to the following conditions: the
# above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.

PAGE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
PROT_NONE = 0x0  # Linux; mmap.PROT_NONE is absent from the stdlib stubs


def guarded_buffer(user_len: int) -> tuple[mmap.mmap, memoryview, int]:
    """Allocate user_len bytes flush against a trailing PROT_NONE page.

    Mirrors wxray GuardedBuffer: the user region is placed so its exact end
    abuts the guard page, so a single byte of SIMD/vector tail overrun
    faults instead of silently corrupting the heap.
    Returns (mm, view, offset) - the usable region starts at mm-offset.
    """
    body_pages = (user_len + PAGE - 1) // PAGE
    total = (body_pages + 1) * PAGE  # body pages + one guard page
    mm = mmap.mmap(-1, total, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    guard_at = body_pages * PAGE
    offset = guard_at - user_len  # user buffer flush against the guard page
    # Re-protect the trailing page as NONE; mmap.prot is fixed at creation on
    # Linux, so carve via a second mapping trick: mprotect through ctypes.
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    export = ctypes.c_char.from_buffer(mm)
    addr = ctypes.addressof(export) + guard_at
    rc = libc.mprotect(ctypes.c_void_p(addr), ctypes.c_size_t(PAGE),
                      ctypes.c_int(PROT_NONE))
    del export  # release the from_buffer export so close() works later
    if rc != 0:
        mm.close()
        raise OSError("mprotect(PROT_NONE) failed")
    return mm, memoryview(mm)[offset:guard_at], offset


def _child_bounds_check(fn, user_len: int, out_path: str) -> None:
    """Child body: build the guarded buffer, hand fn a raw (addr, len)
    contract like wxray's kernels get pointers, report via exit code.

    No pickling: the fork start method inherits the callable from the
    parent, so closures and test-local functions work."""
    import ctypes

    mm, view, offset = guarded_buffer(user_len)
    export = ctypes.c_char.from_buffer(mm)
    base = ctypes.addressof(export) + offset  # user region start
    try:
        fn(base, user_len)
        Path(out_path).write_bytes(b"ok")
    finally:
        del export      # release the from_buffer export
        view.release()  # the memoryview is an export too
        mm.close()


def check_bounds(fn, user_len: int, timeout: float = 30.0) -> dict:
    """Gate 1+2 (fork-isolated guard-page bounds): run fn(addr, user_len)
    against a guarded buffer inside a forked child. The callable gets a raw
    address (wxray pointer contract), so a tail overrun faults the child and
    the grader survives to report the failure."""
    ctx = multiprocessing.get_context("fork")
    out_path = Path(os.environ.get("TMPDIR", "/tmp")) / f"kvg-bounds-{os.getpid()}-{time.monotonic_ns()}"
    proc = ctx.Process(target=_child_bounds_check,
                       args=(fn, user_len, str(out_path)), daemon=True)
    proc.start()
    proc.join(timeout)
    if proc.is_alive():
        proc.kill()
        proc.join()
        return {"gate": "bounds", "pass": False,
                "detail": f"timeout after {timeout}s"}
    crashed = proc.exitcode not in (0,)
    if crashed:
        out_path.unlink(missing_ok=True)
        return {"gate": "bounds", "pass": False,
                "detail": f"child crashed (exitcode {proc.exitcode}) - "
                          "guard-page overrun or SIGSEGV captured"}
    ok = out_path.exists() and out_path.read_bytes() == b"ok"  # a child can exit 0 without finishing
    out_path.unlink(missing_ok=True)
    return {"gate": "bounds", "pass": ok,
            "detail": "ran clean inside guard pages" if ok else "child wrote no result"}


def cold_copy_bandwidth(ring_bytes: int = 256 << 20, rounds: int = 3) -> float:
    """Gate 3 (cold-cache ring): sequential memmove over a ring larger than
    Apple Silicon's 128 MB SLC (wxray: 256 MB) so the measured bandwidth is
    DRAM-cold. Returns bytes per second."""
    if ring_bytes < (128 << 20):
        raise ValueError("ring must exceed the 128 MB SLC to be cold")
    buf = bytearray(ring_bytes)
    half = ring_bytes // 2
    rates = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        buf[:half] = buf[half:]          # memmove of half the ring
        dt = time.perf_counter() - t0
        rates.append(half / dt)
    return statistics.median(rates)


def sha256_parity(fn_a, fn_b, payloads: list[bytes]) -> dict:
    """Gate 4a (bit-exact parity): sha256(fn_a(x)) == sha256(fn_b(x)) for
    every payload, mirroring wxray's raw/unpacked streamer pair. No payloads
    is a fail: nothing was compared."""
    mismatches = []
    for i, x in enumerate(payloads):
        ha = hashlib.sha256(fn_a(x)).hexdigest()
        hb = hashlib.sha256(fn_b(x)).hexdigest()
        if ha != hb:
            mismatches.append(i)
    return {"gate": "parity", "pass": bool(payloads) and not mismatches,
            "payloads": len(payloads), "mismatches": mismatches}


def roofline_pct(achieved_bytes_per_s: float, ring_bytes: int = 256 << 20,
                 ref_bw: float | None = None) -> float:
    """Gate 4b (roofline normalization): express achieved throughput as a
    percentage of the empirical copy bandwidth (wxray normalize-to-roofline).
    Pass ref_bw to reuse a bandwidth measured earlier; otherwise one is
    measured here."""
    if not isinstance(achieved_bytes_per_s, (int, float)) or isinstance(achieved_bytes_per_s, bool) \
            or not math.isfinite(achieved_bytes_per_s) or achieved_bytes_per_s <= 0:
        raise ValueError(f"achieved must be a positive finite number, got {achieved_bytes_per_s!r}")
    bw = ref_bw if ref_bw is not None else cold_copy_bandwidth(ring_bytes)
    if not isinstance(bw, (int, float)) or isinstance(bw, bool) or not math.isfinite(bw) or bw <= 0:
        raise ValueError(f"reference bandwidth {bw!r} is not a positive finite number")
    return round(100.0 * achieved_bytes_per_s / bw, 2)


def verify_kernel(candidate, input_bytes: bytes, expected: bytes,
                  ring_bytes: int = 256 << 20) -> dict:
    """All four gates in one call: bounds, parity vs expected, and the
    achieved throughput as a percentage of empirical copy bandwidth.

    The CANDIDATE runs only in the forked child, on the real input, and the
    child sends back its output and time. One that crashes, raises, hangs or
    corrupts its heap cannot take the grader with it. The candidate gets a
    bytes copy, so the guard page does not catch a small overread of its
    input; a kernel that takes a raw pointer belongs in ``check_bounds``."""
    import ctypes

    def run(addr, length):  # pragma: no cover - runs in the child
        buf = (ctypes.c_char * length).from_address(addr)
        buf.raw = input_bytes
        data = buf.raw
        warm = bytes(candidate(data))  # warm-up, so the timed run is not the first
        t0 = time.perf_counter()
        out = bytes(candidate(data))
        dt = time.perf_counter() - t0
        if warm != out:
            raise ValueError("candidate output changes between two calls on one input")
        if len(out) > length:
            raise ValueError("candidate output exceeds the guarded page")
        buf[: len(out)] = out
        gc.collect()  # walks the heap, so a candidate that overwrote it faults here
        result.write_bytes(struct.pack("d", dt) + out)

    report: dict = {"schema": SCHEMA, "gates": []}
    with tempfile.TemporaryDirectory(prefix="kvg-") as tmp:
        result = Path(tmp) / "result"
        bounds = check_bounds(run, len(input_bytes))
        report["gates"].append(bounds)
        if not bounds["pass"]:
            report["gates"].append({"gate": "parity", "pass": False,
                                    "detail": "skipped: candidate failed the "
                                              "bounds gate"})
            report["pass"] = False
            return report
        sent = result.read_bytes()
    (dt,), out = struct.unpack("d", sent[:8]), sent[8:]
    parity = sha256_parity(lambda x: out, lambda x: expected, [input_bytes])
    report["gates"].append(parity)

    achieved = len(out) / max(1e-9, dt)
    report["achieved_bytes_per_s"] = round(achieved, 1)
    try:
        report["roofline_pct"] = roofline_pct(achieved, ring_bytes)
    except (ValueError, OSError):
        report["roofline_pct"] = None
    report["pass"] = bounds["pass"] and parity["pass"]
    return report


def _selfcheck() -> int:
    """Run all four gates on a trivial candidate (bytes.upper)."""
    rep = verify_kernel(bytes.upper, b"hello guard page", b"HELLO GUARD PAGE")
    print(json.dumps(rep, indent=1) if (json := __import__("json")) else rep)
    return 0 if rep["pass"] else 1


def main() -> int:
    if "--selfcheck" in sys.argv:
        return _selfcheck()
    print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
